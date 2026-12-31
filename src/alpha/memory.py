"""
Long-term memory: a few lasting preferences in a local JSON file.

This is separate from the conversation memory, which LangGraph keeps in RAM
and which disappears when the program stops.
"""

from pathlib import Path

from pydantic import ValidationError

from src.alpha.schemas.schema_intent import Preferences, ProductPreference
from src.alpha.tools.search import ProductSearch

# `runtime/` is ignored by Git: preferences are personal.
DEFAULT_PREFERENCES_PATH = (
    Path(__file__).resolve().parents[2] / "runtime" / "preferences.json"
)


def same_product(first: str, second: str) -> bool:
    """Compare two product names, ignoring accents, case and plurals."""

    return ProductSearch._normalize(first) == ProductSearch._normalize(second)


class PreferenceStore:
    """Read, update and clear the saved preferences."""

    def __init__(self, path: Path = DEFAULT_PREFERENCES_PATH) -> None:
        self.path = Path(path)

    def load(self) -> Preferences:

        if not self.path.is_file():
            return Preferences()

        try:
            return Preferences.model_validate_json(
                self.path.read_text(encoding="utf-8")
            )

        except (ValidationError, UnicodeDecodeError):
            # Keep the unreadable file aside instead of overwriting it.
            self.path.replace(self.path.with_suffix(".invalid.json"))
            return Preferences()

    def remember(self, new: Preferences) -> Preferences:
        """Merge new preferences into the saved ones and write the file."""

        saved = self.load()

        if new.max_stores is not None:
            saved.max_stores = new.max_stores

        for preference in new.products:

            existing = self.find(saved, preference.product)

            if existing is None:
                saved.products.append(preference)
                continue

            existing.brand = preference.brand or existing.brand
            existing.size = preference.size or existing.size

        self._write(saved)

        return saved

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    @staticmethod
    def find(preferences: Preferences, product: str) -> ProductPreference | None:
        """Return the saved preference for this product, if any."""

        for preference in preferences.products:
            if same_product(preference.product, product):
                return preference

        return None

    def _write(self, preferences: Preferences) -> None:

        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Write next to the file, then swap: a crash cannot leave half a file.
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            preferences.model_dump_json(indent=2), encoding="utf-8"
        )
        temporary.replace(self.path)
