"""Lasting preferences in the local JSON file."""

from src.alpha.memory import PreferenceStore
from src.alpha.schemas.schema_intent import Preferences, ProductPreference


def preference(product, **fields):
    return Preferences(products=[ProductPreference(product=product, **fields)])


def test_preferences_survive_a_restart(tmp_path):
    path = tmp_path / "folder" / "preferences.json"
    PreferenceStore(path).remember(preference("œufs", brand="Ferme Dorée"))
    PreferenceStore(path).remember(Preferences(max_stores=1))

    saved = PreferenceStore(path).load()
    assert saved.max_stores == 1
    assert saved.products[0].brand == "Ferme Dorée"


def test_a_new_preference_updates_the_same_product(tmp_path):
    store = PreferenceStore(tmp_path / "p.json")
    store.remember(preference("Lait", brand="A", size="2 L"))
    store.remember(preference("lait", brand="B"))

    [saved] = store.load().products
    assert (saved.brand, saved.size) == ("B", "2 L")


def test_clear(tmp_path):
    store = PreferenceStore(tmp_path / "p.json")
    store.clear()
    store.remember(Preferences(max_stores=1))
    store.clear()

    assert store.load().is_empty


def test_an_unreadable_file_is_kept_aside(tmp_path):
    path = tmp_path / "p.json"
    path.write_text("{broken", encoding="utf-8")

    assert PreferenceStore(path).load().is_empty
    kept = tmp_path / "p.invalid.json"
    assert kept.read_text(encoding="utf-8") == "{broken"
