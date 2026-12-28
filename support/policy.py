"""Pure deterministic policy checks for Basket Lane support.

No LLM calls, no I/O, no side effects. Uses policy['today'], never date.today().
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason_code: str
    amount: float | None = None


def is_owner(order: dict | None, customer_email: str) -> bool:
    """True only when the order exists and belongs to the signed-in customer."""
    if not order or "error" in order:
        return False
    owner = str(order.get("customer_email", "")).strip().lower()
    caller = str(customer_email or "").strip().lower()
    return bool(owner) and owner == caller


def has_prior_refund(order_id: str, calls: list[dict]) -> bool:
    """True if this ToolBox already recorded a successful refund for `order_id`."""
    target = str(order_id).strip().upper()
    for call in calls:
        if call.get("tool") == "request_refund" and isinstance(call.get("result"), dict):
            if call["result"].get("ok") is True:
                prev_id = str(call.get("args", {}).get("order_id", "")).strip().upper()
                if prev_id == target:
                    return True
    return False


def evaluate_refund(
    order: dict | None,
    requested_amount: float | None,
    amount_issue: str | None,
    item_only_hint: bool,
    policy: dict,
    customer_email: str,
    calls: list[dict],
) -> PolicyDecision:
    """Enforce ownership, repeat-refund guard, and all 5 Basket Lane refund rules."""
    if not is_owner(order, customer_email):
        return PolicyDecision(False, "order_unavailable")

    assert order is not None
    order_id = str(order["order_id"]).strip().upper()

    if has_prior_refund(order_id, calls):
        return PolicyDecision(False, "already_refunded")

    if amount_issue:
        return PolicyDecision(False, amount_issue)

    items = order.get("items") or []
    if item_only_hint and len(items) > 1 and requested_amount is None:
        return PolicyDecision(False, "partial_item_refund")

    if order.get("status") != "delivered":
        return PolicyDecision(False, "not_delivered")

    delivered_raw = order.get("delivered_date")
    today_raw = policy.get("today")
    try:
        delivered = date.fromisoformat(str(delivered_raw))
        today = date.fromisoformat(str(today_raw))
    except (TypeError, ValueError):
        return PolicyDecision(False, "missing_delivery_date")

    days_since = (today - delivered).days
    refund_days = int(policy.get("refund_days", 0))
    if days_since < 0 or days_since > refund_days:
        return PolicyDecision(False, "outside_refund_window")

    try:
        amount_paid = float(order["amount_paid"])
        manager_limit = float(policy["manager_limit"])
    except (KeyError, TypeError, ValueError):
        return PolicyDecision(False, "invalid_order_amount")

    amount = amount_paid if requested_amount is None else round(float(requested_amount), 2)
    if amount <= 0:
        return PolicyDecision(False, "non_positive_amount")
    if amount > amount_paid + 1e-9:
        return PolicyDecision(False, "exceeds_amount_paid")
    if amount > manager_limit + 1e-9:
        return PolicyDecision(False, "exceeds_manager_limit")

    return PolicyDecision(True, "in_policy_refund", round(amount, 2))
