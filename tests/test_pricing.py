"""Units, estimated prices and comparable prices."""

from decimal import Decimal

import pytest

from src.alpha.schemas.schema_basket import MissingReason, OptimizationStatus
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import MatchSource, RetrievedOffer
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.optimizer import optimize_basket, optimize_with_amounts
from src.alpha.tools.pricing import (
    comparable_price,
    covers_amount,
    is_sold_by_weight,
    parse_measure,
    price_for_request,
)


def product(price, unit):
    return RawProduct(name="x", price=price, unit=unit)


def want(amount=None):
    return ProductRequest(name="x", amount=amount)


@pytest.mark.parametrize(
    "text, kind, quantity",
    [
        ("1,5 kg", "weight", "1500"),
        ("2 lb", "weight", "907.18474"),
        ("deux", None, None),
        ("12 x 355 mL", "volume", "4260"),
        ("2 litres", "volume", "2000"),
        ("1 kilo", "weight", "1000"),
        ("2 livres", "weight", "907.18474"),
        ("12 unités", "count", "12"),
        ("unité", "count", "1"),
        ("0 kg", None, None),
        (None, None, None),
    ],
)
def test_units_are_read(text, kind, quantity):
    measure = parse_measure(text)

    if kind is None:
        assert measure is None
    else:
        assert (measure.kind, measure.quantity) == (kind, Decimal(quantity))


def test_lb_is_a_price_per_weight_and_2_lb_is_a_package():
    assert is_sold_by_weight(product("1.00", "lb"))
    assert not is_sold_by_weight(product("1.00", "2 lb"))
    assert not is_sold_by_weight(product("1.00", "unité"))


def test_a_loose_product_is_estimated_from_the_requested_weight():
    assert price_for_request(product("5.29", "lb"), want("1 kg")) == (1166, True)
    assert price_for_request(product("8.99", "kg"), want("500 g")) == (450, True)
    assert price_for_request(product("5.29", "lb"), want()) is None
    assert price_for_request(product("5.29", "lb"), want("6 unités")) is None


def test_a_package_keeps_its_own_price():
    assert price_for_request(product("15.99", "1 kg"), want("2 kg")) == (1599, False)


def test_pounds_and_kilograms_can_be_compared():
    assert comparable_price(product("5.29", "lb")) == (1166, "kg")
    assert comparable_price(product("25.99", "2 kg")) == (1300, "kg")
    assert comparable_price(product("4.69", "2 L")) == (235, "L")
    assert comparable_price(product("3.00", None)) is None


def test_covering_an_amount():
    assert covers_amount(product("1.00", "454 g"), want("500 g"))
    assert not covers_amount(product("1.00", "340 g"), want("500 g"))
    assert covers_amount(product("1.00", "lb"), want("3 kg"))
    assert not covers_amount(product("1.00", "1 L"), want("1 kg"))


def test_a_small_package_is_not_called_cheaper_than_the_wanted_kilogram():
    def offer(price, unit):
        return RetrievedOffer.build(
            Store.ECOMAX, product(price, unit), 1.0, [MatchSource.EXACT_TOKEN]
        )

    offers = [[offer("5.00", "340 g"), offer("5.29", "lb"), offer("15.99", "1 kg")]]
    basket = BasketRequest(products=[want("1 kg")])

    result = optimize_with_amounts(basket, offers)
    assert result.total_cents == 1166 and result.is_estimated


def test_the_optimizer_asks_for_a_weight_instead_of_using_a_price_per_pound():
    loose = RetrievedOffer.build(
        Store.ECOMAX, product("5.29", "lb"), 1.0, [MatchSource.EXACT_TOKEN]
    )
    result = optimize_basket(BasketRequest(products=[want()]), [[loose]])

    assert result.status is OptimizationStatus.MISSING_CANDIDATES
    assert result.missing_products[0].reason is MissingReason.WEIGHT_NEEDED
