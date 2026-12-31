"""
Register every prompt file in MLflow, with matching version numbers.

`intent_v4.txt` becomes version 4 of `alpha-grocery-intent`, and so on.
Versions already registered are compared with their file and never changed,
so this script can be run again safely.

    .vev/Scripts/python.exe -m training.experiments.register_prompt
"""

import mlflow

from mlflow import MlflowClient

from src.alpha.tools.semantic_filter import REPO_ROOT, mlflow_store_uri

PROMPT_DIR = REPO_ROOT / "training" / "prompts"

# Prompt name -> (file pattern, component)
PROMPTS = {
    "alpha-grocery-intent": ("intent_v{}.txt", "intent-agent"),
    "alpha-semantic-relevance": ("semantic_relevance_v{}.txt", "semantic-filter"),
    "alpha-semantic-relevance-jev": (
        "semantic_relevance_jev_v{}.txt",
        "semantic-filter",
    ),
}


def register_all(store_uri: str) -> None:

    mlflow.set_tracking_uri(store_uri)
    mlflow.set_registry_uri(store_uri)
    client = MlflowClient(tracking_uri=store_uri, registry_uri=store_uri)

    for name, (pattern, component) in PROMPTS.items():

        try:
            found = client.search_prompt_versions(name)
            registered = {int(prompt.version): prompt.template for prompt in found}
        except mlflow.exceptions.MlflowException:
            registered = {}

        version = 1

        while (path := PROMPT_DIR / pattern.format(version)).is_file():

            with path.open(encoding="utf-8", newline="") as file:
                text = file.read()

            if version not in registered:
                created = mlflow.genai.register_prompt(
                    name=name,
                    template=text,
                    commit_message=f"Registered from {path.name}",
                    tags={
                        "project": "alpha",
                        "component": component,
                        "language": "fr-CA",
                    },
                )
                if int(created.version) != version:
                    raise RuntimeError(
                        f"{path.name} was registered as version "
                        f"{created.version}. Check the registry."
                    )
                print(f"CREATED  {name} v{version}")

            elif registered[version].split() == text.split():
                print(f"OK       {name} v{version}")

            else:
                print(f"DIFFERS  {name} v{version}: the registry was kept.")

            version += 1


if __name__ == "__main__":
    register_all(mlflow_store_uri())
