"""
Shared text processing for the retrieval variants.

Scope and boundaries
--------------------
This module is used by **R2 and R3 only**. R1 is the frozen baseline: it
keeps calling `ProductSearch._normalize`, `ProductSearch._tokenize` and
`ProductSearch._simplify_plural`, so nothing here can change R1's
behaviour. The normalization *approach* is deliberately identical to the
frozen one (NFKD, combining-mark removal, case folding, ligature
replacement, whitespace collapse) so that the two never disagree about
accents; what this module adds on top is richer French morphology, a
stop-word list and lexicon-driven query expansion.

Everything here is pure: no catalogue, no I/O except loading the
lexicon JSON once, no global mutable state beyond memoisation caches.
"""

from __future__ import annotations

import json
import re
import unicodedata

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path


# ============================================================
# 1. CONSTANTS
# ============================================================

#: Default location of the curated fr-CA lexicon. Production data lives
#: under ``src/alpha`` so it ships with the package.
DEFAULT_LEXICON_PATH = (
    Path(__file__).resolve().parents[2]
    / "resources"
    / "fr_ca_lexicon.json"
)

NORMALIZATION_CACHE_SIZE = 8192

#: French function words. They carry no retrieval signal: requiring them
#: to be present is what makes "blanc de poulet" and "poitrine de poulet"
#: look further apart than they are, and keeping them in a coverage ratio
#: silently rewards long noun phrases.
STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "au", "aux", "avec", "d", "dans", "de", "des", "du",
        "en", "et", "l", "la", "le", "les", "ou", "par", "pour",
        "sans", "sur", "un", "une", "y",
    }
)

#: Words whose final "s" or "x" belongs to the stem, not to a plural
#: mark. Stripping it would create a false token ("ananas" -> "anana").
PLURAL_INVARIANTS: frozenset[str] = frozenset(
    {
        "ananas", "anchois", "bas", "brebis", "cassis", "concours",
        "cours", "couscous", "croix", "dos", "gras", "houmous", "jus",
        "mais", "mars", "mois", "noix", "os", "ours", "pays", "plus",
        "poids", "pois", "prix", "puits", "repas", "riz", "sans",
        "souris", "tapas", "temps", "velours", "voix",
    }
)

#: A French "-aux" plural is ambiguous: it can come from "-al"
#: (cheval -> chevaux) or from "-au" (gruau -> gruaux). No rule can tell
#: them apart, so the common grocery "-au" reading is the default and the
#: "-al" nouns that could plausibly appear on a food label are listed.
AUX_TO_AL_STEMS: frozenset[str] = frozenset(
    {
        "animal", "bocal", "canal", "cereal", "local", "metal",
        "mineral", "regional", "vegetal",
    }
)


# ============================================================
# 2. NORMALIZATION
# ============================================================

@lru_cache(maxsize=NORMALIZATION_CACHE_SIZE)
def normalize(text: str) -> str:
    """
    Fold text to a comparable form.

    Mirrors the frozen `ProductSearch._normalize` exactly: Unicode
    decomposition, combining-mark removal, case folding, French ligature
    replacement, whitespace collapse.

    Examples:
        "Mélange de légumes surgelés" -> "melange de legumes surgeles"
        "Œufs gros"                   -> "oeufs gros"
        "melon d’eau"                 -> "melon d’eau"   (apostrophe kept;
                                         `tokenize` is what splits on it)
    """

    text = unicodedata.normalize("NFKD", text)

    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )

    text = text.casefold()

    text = text.replace("œ", "oe").replace("æ", "ae")

    return " ".join(text.split())


# ============================================================
# 3. MORPHOLOGY
# ============================================================

@lru_cache(maxsize=NORMALIZATION_CACHE_SIZE)
def simplify_plural(word: str) -> str:
    """
    Reduce a French word to a plural-insensitive stem.

    Handles the three regular patterns plus the invariant list:

        - "-aux" -> "-au"   : "gruaux" -> "gruau", "gateaux" -> "gateau",
          except for the listed "-al" nouns: "bocaux" -> "bocal"
        - any other "-x" drops it: "choux" -> "chou"
        - "-s"     -> ""    : "poitrines" -> "poitrine"
        - invariants are returned untouched: "jus", "pois", "noix"

    The frozen baseline only implements the "-s" rule; "-x" plurals and
    invariants are what this adds.
    """

    if len(word) <= 3:
        return word

    if word in PLURAL_INVARIANTS:
        return word

    if word.endswith("aux"):

        al_stem = f"{word[:-3]}al"

        if al_stem in AUX_TO_AL_STEMS:
            return al_stem

        return word[:-1]

    if word.endswith("x"):
        # "choux" -> "chou", "bijoux" -> "bijou".
        return word[:-1]

    if word.endswith("s"):
        return word[:-1]

    return word


def tokenize(text: str, *, drop_stop_words: bool = False) -> list[str]:
    """
    Split text into normalized, plural-insensitive word tokens.

    Order is preserved (callers that need a set can build one), because
    phrase-level lexicon lookup needs to know what sat next to what.

    Example:
        "Petits pois surgelés" -> ["petit", "pois", "surgele"]
    """

    words = re.findall(r"[a-z0-9]+", normalize(text))

    tokens = [simplify_plural(word) for word in words]

    if drop_stop_words:
        tokens = [token for token in tokens if token not in STOP_WORDS]

    return tokens


def content_tokens(text: str) -> frozenset[str]:
    """Meaningful tokens only, as a set — the unit matching works on."""

    return frozenset(tokenize(text, drop_stop_words=True))


# ============================================================
# 4. FUZZY TOKEN SIMILARITY
# ============================================================

@lru_cache(maxsize=NORMALIZATION_CACHE_SIZE)
def token_similarity(left: str, right: str) -> float:
    """Character-level similarity of two tokens, in [0, 1]."""

    return SequenceMatcher(None, left, right).ratio()


def best_fuzzy_match(
    token: str,
    candidates: frozenset[str],
    cutoff: float,
) -> tuple[str | None, float]:
    """
    Find the candidate token closest to `token`, above `cutoff`.

    Short tokens are excluded on purpose: at three characters or fewer a
    0.75 ratio is almost meaningless ("the" vs "thé" vs "tee"), and a
    typo-tolerance mechanism that fires on function words is noise.
    """

    if len(token) <= 3:
        return None, 0.0

    best_token: str | None = None
    best_score = 0.0

    for candidate in sorted(candidates):

        if abs(len(candidate) - len(token)) > 3:
            continue

        score = token_similarity(token, candidate)

        if score > best_score:
            best_token, best_score = candidate, score

    if best_score < cutoff:
        return None, 0.0

    return best_token, best_score


# ============================================================
# 5. THE fr-CA LEXICON
# ============================================================

@dataclass(frozen=True)
class SynonymGroup:
    """A set of mutually interchangeable surface forms."""

    phrases: tuple[frozenset[str], ...]
    register: str
    note: str


@dataclass(frozen=True)
class HypernymEntry:
    """A category and the members it may be widened to. One-way."""

    category: frozenset[str]
    members: tuple[frozenset[str], ...]
    note: str


@dataclass(frozen=True)
class QueryVariant:
    """
    One rewritten form of a query.

    `tokens` is what gets matched against a product name. `relation` says
    which lexicon relation produced it ("exact", "synonym", "hypernym"),
    which is what the retriever turns into a `MatchSource`. `applied`
    records the human-readable rewrite, for explainability in artifacts.
    """

    tokens: frozenset[str]
    relation: str
    applied: str | None = None


@dataclass
class Lexicon:
    """
    The curated fr-CA vocabulary, normalized and indexed.

    Two relations, kept apart because they are not the same thing:

    * **synonyms** are bidirectional. `gruau` and `flocons d'avoine`
      denote the same product, so either may stand in for the other.
    * **hypernyms** are directional. `pâtes` may be widened to
      `spaghetti`; `spaghetti` is never widened to `pâtes`, and never to
      its sibling `penne`.
    """

    synonyms: tuple[SynonymGroup, ...] = ()
    hypernyms: tuple[HypernymEntry, ...] = ()
    source_path: Path | None = None
    meta: dict = field(default_factory=dict)

    # --------------------------------------------------------
    # Loading
    # --------------------------------------------------------

    @classmethod
    def load(cls, path: Path | None = None) -> "Lexicon":
        """Read and normalize the lexicon JSON."""

        path = Path(path) if path is not None else DEFAULT_LEXICON_PATH

        if not path.is_file():
            raise FileNotFoundError(f"Lexicon file not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8"))

        synonyms = tuple(
            SynonymGroup(
                phrases=tuple(
                    content_tokens(term)
                    for term in entry["terms"]
                    if content_tokens(term)
                ),
                register=entry.get("register", "unspecified"),
                note=entry.get("note", ""),
            )
            for entry in data.get("synonyms", [])
        )

        hypernyms = tuple(
            HypernymEntry(
                category=content_tokens(entry["category"]),
                members=tuple(
                    content_tokens(member)
                    for member in entry["members"]
                    if content_tokens(member)
                ),
                note=entry.get("note", ""),
            )
            for entry in data.get("hypernyms", [])
            if content_tokens(entry["category"])
        )

        return cls(
            synonyms=tuple(group for group in synonyms if len(group.phrases) > 1),
            hypernyms=tuple(entry for entry in hypernyms if entry.members),
            source_path=path,
            meta=data.get("_meta", {}),
        )

    @classmethod
    def empty(cls) -> "Lexicon":
        """A lexicon that expands nothing — the ablation baseline."""

        return cls()

    # --------------------------------------------------------
    # Statistics, for MLflow params
    # --------------------------------------------------------

    @property
    def synonym_group_count(self) -> int:
        return len(self.synonyms)

    @property
    def hypernym_entry_count(self) -> int:
        return len(self.hypernyms)

    @property
    def hypernym_member_count(self) -> int:
        return sum(len(entry.members) for entry in self.hypernyms)

    # --------------------------------------------------------
    # Expansion
    # --------------------------------------------------------

    def expand(
        self,
        query: str,
        *,
        max_variants: int = 64,
    ) -> list[QueryVariant]:
        """
        Rewrite a query into the forms worth matching against.

        The first variant is always the query itself, unexpanded, so a
        caller that ignores the lexicon still sees exact behaviour.

        Synonym substitution runs first and is transitive within a group,
        then hypernym widening is applied to every synonym variant. The
        two passes never run in the other order, so a member term can
        never climb to its category: `spaghetti` has no synonym group and
        is not a category, therefore it expands to itself alone.

        Returns at most `max_variants` variants, deterministically
        ordered (exact, then synonyms, then hypernyms), so truncation is
        reproducible and always keeps the most faithful rewrites.
        """

        base = content_tokens(query)

        if not base:
            return []

        variants: list[QueryVariant] = [
            QueryVariant(tokens=base, relation="exact")
        ]

        seen: set[frozenset[str]] = {base}

        # ---- Pass 1: bidirectional synonym substitution. ----

        synonym_variants: list[QueryVariant] = []

        for group in self.synonyms:

            for source in group.phrases:

                if not source <= base:
                    continue

                remainder = base - source

                for target in group.phrases:

                    if target is source:
                        continue

                    tokens = remainder | target

                    if tokens in seen:
                        continue

                    seen.add(tokens)

                    synonym_variants.append(
                        QueryVariant(
                            tokens=tokens,
                            relation="synonym",
                            applied=(
                                f"{' '.join(sorted(source))}"
                                f" -> {' '.join(sorted(target))}"
                            ),
                        )
                    )

        variants.extend(synonym_variants)

        # ---- Pass 2: directional hypernym widening. ----

        hypernym_variants: list[QueryVariant] = []

        for parent in [variants[0], *synonym_variants]:

            for entry in self.hypernyms:

                if not entry.category <= parent.tokens:
                    continue

                remainder = parent.tokens - entry.category

                for member in entry.members:

                    tokens = remainder | member

                    if tokens in seen:
                        continue

                    seen.add(tokens)

                    hypernym_variants.append(
                        QueryVariant(
                            tokens=tokens,
                            relation="hypernym",
                            applied=(
                                f"{' '.join(sorted(entry.category))}"
                                f" -> {' '.join(sorted(member))}"
                            ),
                        )
                    )

        variants.extend(hypernym_variants)

        return variants[:max_variants]
