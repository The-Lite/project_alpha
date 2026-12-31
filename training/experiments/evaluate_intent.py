"""
Evaluate the conversational intent prompt with real Claude calls.

A case passes when the basket obtained after applying the answer is exactly
the expected one, with the right message type, preferences and warnings.

    .vev/Scripts/python.exe -m training.experiments.evaluate_intent
    .vev/Scripts/python.exe -m training.experiments.evaluate_intent --file

The first form uses the version pinned in MLflow and logs a run. `--file`
tests the matching text file without logging, before it is registered.
"""

import argparse
import hashlib
import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor

import mlflow

from dotenv import load_dotenv

from src.alpha.agents.nodes import apply_changes
from src.alpha.llm import (
    INTENT_PROMPT_NAME,
    INTENT_PROMPT_VERSION,
    IntentExtractor,
)
from src.alpha.memory import same_product
from src.alpha.schemas.schema_intent import ConversationBasket, Preferences
from src.alpha.tools.semantic_filter import (
    REPO_ROOT,
    load_registered_prompt,
    mlflow_store_uri,
)

DATASET = REPO_ROOT / "training" / "datasets" / "intent_fr.jsonl"
PROMPT_FILE = REPO_ROOT / "training" / "prompts" / (
    f"intent_v{INTENT_PROMPT_VERSION}.txt"
)


def same_text(first: str | None, second: str | None) -> bool:
    if first is None or second is None:
        return first is second
    return same_product(first, second)


def same_basket(first: ConversationBasket, second: ConversationBasket) -> bool:

    if len(first.products) != len(second.products):
        return False

    if (first.budget_cents, first.max_stores, first.price_match_enabled) != (
        second.budget_cents,
        second.max_stores,
        second.price_match_enabled,
    ):
        return False

    return all(
        same_text(a.name, b.name)
        and same_text(a.brand, b.brand)
        and same_text(a.size, b.size)
        and same_text(a.amount, b.amount)
        for a, b in zip(first.products, second.products)
    )


def check(case: dict, extractor: IntentExtractor) -> dict:
    """Return the four checks for one case."""

    expected = case["expected"]
    start = ConversationBasket.model_validate(case["basket"])
    started_at = time.perf_counter()

    try:
        intent = extractor.extract(
            case["message"], start, case["pending_question"]
        )
    except Exception as error:
        return {"id": case["id"], "passed": False, "answer": repr(error)}

    seconds = time.perf_counter() - started_at
    basket, _, question = apply_changes(start, intent, Preferences())
    remembered = intent.remember.model_dump() if intent.remember else None

    checks = {
        "kind": intent.kind.value == expected["kind"],
        "basket": question is None
        and same_basket(
            basket, ConversationBasket.model_validate(expected["basket"])
        ),
        "remember": remembered == expected["remember"],
        "unsupported": bool(intent.unsupported) == expected["unsupported"],
    }

    return {
        "id": case["id"],
        "passed": all(checks.values()),
        **checks,
        "seconds": seconds,
        "answer": intent.model_dump_json(exclude_defaults=True),
    }


def main() -> None:

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", action="store_true")
    from_file = parser.parse_args().file

    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(REPO_ROOT / ".env")
    store_uri = mlflow_store_uri()

    if from_file:
        prompt_text, prompt_uri = PROMPT_FILE.read_text(encoding="utf-8"), None
    else:
        prompt = load_registered_prompt(
            INTENT_PROMPT_NAME, INTENT_PROMPT_VERSION
        )
        prompt_text, prompt_uri = prompt.text, prompt.uri

    # One run is logged at the end; per-call traces are not needed here.
    mlflow.set_tracking_uri(store_uri)
    mlflow.tracing.disable()

    extractor = IntentExtractor(prompt_text, prompt_uri=prompt_uri)
    data = DATASET.read_text(encoding="utf-8")
    cases = [json.loads(line) for line in data.splitlines()]

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda case: check(case, extractor), cases))

    for row in rows:
        if not row["passed"]:
            print("FAILED", json.dumps(row, ensure_ascii=False))

    passed = sum(row["passed"] for row in rows)
    print(f"{passed}/{len(rows)} cases passed")

    if from_file:
        return

    mlflow.set_experiment("alpha-intent-conversation")

    with mlflow.start_run(run_name=f"intent-v{INTENT_PROMPT_VERSION}"):
        mlflow.log_params(
            {
                "prompt_uri": prompt_uri,
                "model": extractor.config.model,
                "dataset_size": len(rows),
                "dataset_sha256": hashlib.sha256(data.encode()).hexdigest(),
            }
        )
        mlflow.log_metric("pass_rate", passed / len(rows))
        for name in ("kind", "basket", "remember", "unsupported"):
            correct = sum(bool(row.get(name)) for row in rows)
            mlflow.log_metric(f"{name}_accuracy", correct / len(rows))
        answered = [row["seconds"] for row in rows if "seconds" in row]
        if answered:
            mlflow.log_metric("latency_mean_s", sum(answered) / len(answered))


if __name__ == "__main__":
    main()
