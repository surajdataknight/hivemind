"""the promotion engine: what an offer's rules give for one order. the rules are code, so the answer to "should
this coupon have applied" never comes from a model."""

from datetime import datetime
from typing import Literal

import psycopg

FailedRule = Literal["unknown_code", "not_started", "expired", "first_order_only", "min_cart", "delivery_already_free"]


def evaluate(offer: dict | None, item_total_paise: int, delivery_fee_paise: int, first_order: bool,
             placed_at: datetime) -> tuple[int, FailedRule | None]:
    """the discount the offer gives for this order, or 0 and the rule that stopped it."""
    if offer is None:
        return 0, "unknown_code"
    if placed_at < offer["valid_from"]:
        return 0, "not_started"
    if placed_at >= offer["valid_to"]:
        return 0, "expired"
    if offer["first_order_only"] and not first_order:
        return 0, "first_order_only"
    if item_total_paise < offer["min_cart_paise"]:
        return 0, "min_cart"
    if offer["kind"] == "flat":
        return min(offer["value"], item_total_paise), None
    if offer["kind"] == "percent":
        return min(item_total_paise * offer["value"] // 100, offer["max_discount_paise"]), None
    if delivery_fee_paise == 0:
        return 0, "delivery_already_free"
    return delivery_fee_paise, None


OFFER_COLUMNS = ("code, title, kind, value, max_discount_paise, min_cart_paise, first_order_only, valid_from, "
                 "valid_to, terms")


def fetch_offer(conn: psycopg.Connection, code: str) -> dict | None:
    return conn.execute(f"select {OFFER_COLUMNS} from promotions.offers where code = %s", (code,)).fetchone()


def is_first_order(conn: psycopg.Connection, order: dict) -> bool:
    """no earlier order, on an account younger than the order history the business holds."""
    row = conn.execute(
        "select c.persona = 'new' and not exists (select 1 from orders.orders o where o.customer_id = c.customer_id "
        "and (o.placed_at, o.order_id) < (%s, %s)) as first from customer.customers c where c.customer_id = %s",
        (order["placed_at"], order["order_id"], order["customer_id"]),
    ).fetchone()
    return bool(row and row["first"])


def difference(conn: psycopg.Connection, order: dict, code: str) -> int:
    """what the order should have had off with this code, less what it got (0 when it got all it should)."""
    due, _ = evaluate(fetch_offer(conn, code), order["item_total_paise"], order["delivery_fee_paise"],
                      is_first_order(conn, order), order["placed_at"])
    applied = order["discount_paise"] if order["coupon_code"] == code else 0
    return max(0, due - applied)
