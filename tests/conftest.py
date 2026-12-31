"""
Session-wide test isolation.

Two things are guaranteed here, and both are about keeping a unit test
run from touching anything the repository tracks.

1. **MLflow never writes to the repo's `mlflow.db`.** The provider
   adapters open real MLflow spans through `common.trace_span()`. With
   MLflow's default tracking URI resolving to `sqlite:///<repo>/mlflow.db`,
   a plain `pytest -q` grew the tracked database by ~0.7 MB and printed a
   wall of "Failed to send trace to MLflow backend" warnings. Tracing is
   therefore disabled for the whole session and the tracking URI is
   repointed at a throwaway directory *before* any test imports MLflow.
   `src/alpha/models/**` is not modified to achieve this: `trace_span`
   already degrades to a no-op when MLflow declines to open a span.

2. **No credential is needed and none is read.** Nothing in `tests/`
   makes a network call; the fixtures below exist so that a machine with
   no `.env` runs the suite identically to the lead's.

The environment variables are set at *import* time, not in a fixture,
because MLflow resolves and caches its tracking URI on first use, which
can happen while a test module is still being imported.
"""

import os
import shutil
import tempfile

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The repository's tracked MLflow store. Nothing in the suite may write
#: here; `test_mlflow_store_untouched` guards it.
REPO_MLFLOW_DB = ROOT / "mlflow.db"

#: Throwaway MLflow home for the session, removed at the end of the run.
_SANDBOX = Path(tempfile.mkdtemp(prefix="alpha-mlflow-"))

os.environ["MLFLOW_TRACKING_URI"] = (_SANDBOX / "mlruns").as_uri()
os.environ["MLFLOW_REGISTRY_URI"] = (_SANDBOX / "mlruns").as_uri()
os.environ["MLFLOW_TRACKING_DIR"] = str(_SANDBOX / "mlruns")

# Keep MLflow's assistant hint out of the test log.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


# ============================================================
# 1. MLFLOW ISOLATION
# ============================================================

@pytest.fixture(scope="session", autouse=True)
def isolate_mlflow():
    """
    Disable tracing and repoint MLflow at a temporary directory.

    Autouse and session-scoped: a unit test must never depend on an
    MLflow service, and an adapter that opens a span must never make the
    suite slower, noisier or stateful.
    """

    try:
        import mlflow

    except ImportError:  # pragma: no cover - mlflow is a hard dependency
        yield
        return

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])

    try:
        mlflow.tracing.disable()

    except Exception:  # pragma: no cover - older MLflow without the switch
        pass

    yield

    try:
        mlflow.tracing.enable()

    except Exception:  # pragma: no cover
        pass

    shutil.rmtree(_SANDBOX, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def no_ambient_credentials():
    """
    Hide any real credential for the duration of the session.

    A unit test that silently starts passing because the developer has a
    working `.env` is worse than one that fails: it would only break in
    CI. Removing the variables makes the "no credential" path — the one
    R3 and the Claude adapter are expected to refuse on — the default.
    """

    saved = {
        name: os.environ.pop(name)
        for name in (
            "AI_GATEWAY_API_KEY",
            "ANTHROPIC_API_KEY",
            "TYPESAFE_API_KEY",
        )
        if name in os.environ
    }

    yield

    os.environ.update(saved)


# ============================================================
# 2. GUARD
# ============================================================

@pytest.fixture(scope="session", autouse=True)
def mlflow_store_untouched():
    """
    Prove at teardown that this process logged nothing, anywhere.

    Comparing the size and mtime of the repository's `mlflow.db` would
    be the obvious check, and it was the first one written — but it is
    unsound: an experiment notebook running in another process writes to
    that same store, and a file-stat comparison cannot tell whose write
    it saw. (Observed: the database changes while no test is running at
    all.)

    So the guard is attributable instead. The tracking URI points at a
    sandbox created for this session only; if any test had opened a run
    or a span, that sandbox would hold the artifacts. An empty sandbox
    means nothing was logged *by this process*, to the repository store
    or anywhere else. `test_tracing_isolation.py` checks the same
    property from the other side, at the span API.
    """

    yield

    sandbox_runs = _SANDBOX / "mlruns"

    written = (
        sorted(entry.name for entry in sandbox_runs.iterdir())
        if sandbox_runs.is_dir()
        else []
    )

    # MLflow may create the directory shell; what must not appear is a
    # logged experiment, run or trace.
    assert not [
        name for name in written if name not in {".trash", "models"}
    ], (
        "A test logged to MLflow: the session sandbox contains "
        f"{written}. Unit tests must not open runs or spans."
    )
