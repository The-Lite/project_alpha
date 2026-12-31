"""
Guardrails on what goes into and out of the model. Plain code, no model call.

Prices, stores, availability and discounts come from the catalogue and the
solver. The model never knows them, so a text of its own that states one is
wrong by definition, and a fixed sentence replaces it.
"""

import re
import unicodedata

from typing import NamedTuple

from src.alpha.schemas.schema_request import ProductRequest

MAX_MESSAGE_LENGTH = 1000
MAX_REPLY_LENGTH = 500
MAX_NOTE_LENGTH = 200
MAX_FIELD_LENGTH = 80
MAX_PRODUCTS = 25

MESSAGE_TOO_LONG = (
    f"Votre message dépasse {MAX_MESSAGE_LENGTH} caractères. "
    f"Pouvez-vous l'écrire en plus court ?"
)
NO_PRICE = (
    "Je ne donne un prix qu'après avoir calculé un panier. "
    "Quels produits voulez-vous acheter ?"
)
NO_CLAIM = (
    "Je compare les magasins seulement en calculant un panier, et je ne "
    "connais ni les rabais ni les stocks. Quels produits voulez-vous acheter ?"
)
UNUSABLE_REPLY = "Pouvez-vous préciser votre demande ?"
HIDDEN_NOTE = "Une partie de votre demande n'est pas prise en charge."
BAD_PRODUCT = (
    "Je n'ai pas pu lire un des produits. "
    "Pouvez-vous le nommer en quelques mots, sans prix ?"
)
TOO_MANY_PRODUCTS = (
    f"Un panier contient au plus {MAX_PRODUCTS} produits. "
    f"Lesquels voulez-vous garder ?"
)


class Checked(NamedTuple):
    """A text that can be used, and the guardrail that changed it, if any."""

    text: str
    triggered: str | None = None


# ============================================================
# PRICES
# ============================================================

_UNITS = "une?|deux|trois|quatre|cinq|six|sept|huit|neuf"
_TENS = (
    "dix|onze|douze|treize|quatorze|quinze|seize|vingts?|trente|quarante"
    "|cinquante|soixante|septante|huitante|nonante"
)
_WORD_NUMBER = rf"(?:{_UNITS}|{_TENS}|cents?|mille)"
_CURRENCY = r"(?:dollars?|piastres?|piasses?|euros?|cad)\b"
_MEASURE = r"(?:%|kg|g|mg|lb|lbs|l|ml|cl|oz|litres?|kilos?|grammes?|livres?)"

PRICE_PATTERN = re.compile(
    "|".join(
        [
            # 5 $, 5,99 dollars, 99 ¢, 50 cents
            rf"\d\s*(?:[$¢€]|{_CURRENCY}|cents?\b|sous\b(?!-))",
            # $5
            r"[$¢€]\s*\d",
            rf"\bcad\s*\d",
            # cinq dollars, vingt-cinq piasses
            rf"\b{_WORD_NUMBER}\s+{_CURRENCY}",
            # cinquante cents. « cinq cents grammes » is a weight.
            rf"\b(?:{_TENS})(?:[\s-](?:et[\s-])?(?:{_UNITS}|{_TENS}))?\s+(?:cents?|sous)\b(?!-)",
            rf"\b(?:{_UNITS})\s+(?:cents?|sous)\s*(?:[.!?,;]|$)",
            # 5,99 without a currency, unless it is a measure: 1,89 L
            rf"(?<![\d.,])\d{{1,4}}[.,]\d{{2}}(?!\d)(?!\s*{_MEASURE}(?!\w))",
        ]
    ),
    re.IGNORECASE,
)


def find_price(text: str) -> str | None:
    """The first price written in this text, if any."""

    match = PRICE_PATTERN.search(_plain(text))

    return match[0].strip() if match else None


# ============================================================
# STORE, AVAILABILITY AND DISCOUNT CLAIMS
# ============================================================

# Ours, then real ones. A real name is also an ordinary word (« maxi »), so
# it needs its capital letter.
_STORE = re.compile(
    r"(?i:\b(?:[ée]co[ -]?max|famili[ -]?prix|march[ée][ _]ruisseau"
    r"|panier[ _]central|rabais[ _]plus)\b)"
    r"|\b(?:Maxi|Metro|Métro|IGA|Provigo|Walmart|Costco|Super C|Loblaws|Adonis)\b"
)

# A name alone is allowed: « acheter seulement chez Maxi » is a request.
_ASSERTION = re.compile(
    r"\b(?:est|sont|a|ont|vend|vendent|offre|offrent|propose|proposent|co[uû]te"
    r"|co[uû]tent|affiche|affichent|trouverez|allez|achetez|profitez|rendez-vous)\b",
    re.IGNORECASE,
)
_DISCOUNT = re.compile(
    r"\b(?:rabais(?! plus\b)|soldes?|sp[ée]cial|promo|promotions?|aubaines?"
    r"|escomptes?|r[ée]ductions?|liquidation)\b",
    re.IGNORECASE,
)
_DISCOUNT_NUMBER = re.compile(
    r"\d\s*%\s*(?:de\s+)?(?:rabais|r[ée]duction|escompte|moins)"
    r"|\b(?:2|3|deux|trois)\s+pour\s+(?:1|2|une?|deux)\b",
    re.IGNORECASE,
)
_AVAILABILITY = re.compile(
    r"\b(?:est|sont|reste|restent)\b[^.!?]*"
    r"\b(?:disponibles?|en (?:stock|rupture|inventaire))\b",
    re.IGNORECASE,
)
# « il y a », « nous avons » and « profitez » announce a discount.
_ANNOUNCES = re.compile(
    r"\b(?:il y a|nous avons|vous avez|b[ée]n[ée]ficiez)\b", re.IGNORECASE
)
_NEGATION = re.compile(r"\b(?:ne|ni|pas|aucune?|sans)\b|\bn['’]", re.IGNORECASE)
_PRICE_MATCHING = re.compile(
    r"\b(?:[ée]galis\w+|[ée]galer|price match\w*)\b", re.IGNORECASE
)


def _makes_claim(text: str) -> bool:

    # One clause at a time, so that « je ne sais pas » excuses only itself.
    for clause in re.split(r"[.!?;:,\n]|\bmais\b", _plain(text)):

        if _DISCOUNT_NUMBER.search(clause):
            return True

        if _NEGATION.search(clause):
            continue

        # Alpha really does this, so naming the store that does it is true.
        if _PRICE_MATCHING.search(clause) and not _DISCOUNT.search(clause):
            continue

        states = _ASSERTION.search(clause) or _ANNOUNCES.search(clause)

        if _AVAILABILITY.search(clause) or (
            states and (_STORE.search(clause) or _DISCOUNT.search(clause))
        ):
            return True

        # « Lait en solde chez ÉcoMax » has no verb.
        if _DISCOUNT.search(clause) and _STORE.search(clause):
            return True

    return False


# ============================================================
# CHECKS
# ============================================================

def check_input(message: str) -> str | None:
    """Why this message cannot be processed. None when it can."""

    if len(message.strip()) > MAX_MESSAGE_LENGTH:
        return MESSAGE_TOO_LONG

    return None


def check_reply(
    text: str,
    replacement: str | None = None,
    max_length: int = MAX_REPLY_LENGTH,
) -> Checked:
    """
    Check a text written by the model.

    Returns it unchanged, or a fixed French sentence: `replacement` when
    given, otherwise the one for the guardrail that was triggered.
    """

    if len(text) > max_length:
        return Checked(replacement or UNUSABLE_REPLY, "text_too_long")

    if _has_control_characters(text):
        return Checked(replacement or UNUSABLE_REPLY, "odd_characters")

    if find_price(text):
        return Checked(replacement or NO_PRICE, "price")

    if _makes_claim(text):
        return Checked(replacement or NO_CLAIM, "store_or_discount_claim")

    return Checked(text)


def check_note(request: str) -> Checked:
    """
    Check one « unsupported » entry and write its note.

    It repeats what the user asked, so a store name is normal here.
    """

    checked = check_reply(request, HIDDEN_NOTE, MAX_NOTE_LENGTH)

    if checked.triggered:
        return checked

    return Checked(f"Non pris en charge : {request.rstrip('.')}.")


def check_fields(*values: str | None) -> str | None:
    """
    The guardrail triggered by a name, brand, size or amount, if any.

    These are shown on screen, so « lait à 1 $ » is not a product name.
    """

    for value in values:

        if value is None:
            continue

        if len(value) > MAX_FIELD_LENGTH:
            return "product_text_too_long"

        if _has_control_characters(value):
            return "odd_characters"

        if find_price(value):
            return "price"

    return None


def check_products(products: list[ProductRequest]) -> Checked | None:
    """The question to ask instead of using these products. None if fine."""

    if len(products) > MAX_PRODUCTS:
        return Checked(TOO_MANY_PRODUCTS, "too_many_products")

    for product in products:
        triggered = check_fields(
            product.name, product.brand, product.size, product.amount
        )
        if triggered:
            return Checked(BAD_PRODUCT, triggered)

    return None


# ============================================================
# TEXT
# ============================================================

def _plain(text: str) -> str:
    """Undo look-alikes: « ＄５ », or an invisible character inside « 5​$ »."""

    return "".join(
        character
        for character in unicodedata.normalize("NFKC", text)
        if unicodedata.category(character) != "Cf"
    )


def _has_control_characters(text: str) -> bool:
    """Escape codes, for example, can redraw a terminal."""

    return any(
        unicodedata.category(character) == "Cc" and character not in "\n\t\r"
        for character in text
    )
