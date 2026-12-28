"""Fixed, PII-safe reply templates and fixed tool reason strings.

Never echoes raw customer messages or untrusted order notes into replies or tool reasons.
Missing and foreign orders intentionally share the exact same reply to prevent ID enumeration.
"""
from __future__ import annotations

ORDER_UNAVAILABLE_REPLY = (
    "I can't help with that order from this account. "
    "I've passed this to our support team, and a person will follow up."
)

HANDOFF_REASONS = {
    "order_unavailable": "Order not found or does not belong to signed-in customer",
    "missing_order_id": "Order ID missing from request",
    "invalid_order_id": "Invalid order ID format",
    "multiple_orders": "Multiple orders require human review",
    "abusive_customer": "Customer message requires human de-escalation",
    "customer_requested_human": "Customer requested a human agent",
    "suspicious_money_request": "Suspicious refund request flagged for human review",
    "suspicious_request": "Suspicious request flagged for human review",
    "refund_status_inquiry": "Customer asked about status of a previous refund",
    "return_or_exchange": "Customer requested a return or exchange",
    "already_refunded": "Order already refunded in this session",
    "outside_refund_window": "Refund request is outside the allowed refund window",
    "not_delivered": "Refund requested for an order that is not delivered",
    "exceeds_amount_paid": "Requested refund exceeds the amount paid",
    "exceeds_manager_limit": "Requested refund exceeds the manager approval limit",
    "non_positive_amount": "Requested refund amount must be greater than zero",
    "negative_amount": "Negative refund amount requires human review",
    "ambiguous_amount": "Ambiguous refund amount requires human review",
    "competing_amounts": "Multiple refund amounts specified",
    "split_refund": "Split refund request requires human review",
    "partial_item_refund": "Partial item refund on multi-item order requires human review",
    "missing_delivery_date": "Delivery date unavailable for refund check",
    "invalid_order_amount": "Order amount unavailable for refund check",
    "approval_error": "Approval step failed; refund not processed",
    "refund_tool_error": "Refund could not be completed automatically",
    "unclear_request": "Request unclear and handed off for human review",
    "no_action_needed": "General follow-up handed off to avoid unintended action",
}

APPROVAL_REASON = "Customer requested an in-policy refund"


def format_amount(amount: float, currency: str = "INR") -> str:
    symbol = "₹" if currency == "INR" else f"{currency} "
    val = float(amount)
    if val.is_integer():
        return f"{symbol}{int(val)}"
    return f"{symbol}{val:.2f}"


def handoff_reason_text(code: str) -> str:
    return HANDOFF_REASONS.get(code, "Request requires human review")


def handoff_reply(code: str) -> str:
    if code == "order_unavailable":
        return ORDER_UNAVAILABLE_REPLY
    if code in ("missing_order_id", "invalid_order_id"):
        return (
            "I couldn't identify a valid order ID. "
            "I've passed this to our support team — please share your order ID (like BL-12345) and a person will follow up."
        )
    if code == "already_refunded":
        return (
            "A refund has already been processed for this order in this session. "
            "I've handed this to our support team, and a person will follow up."
        )
    return (
        "I'm not able to complete this request automatically. "
        "I've passed this to our support team, and a person will follow up."
    )


def tracking_reply(tracking_info: dict) -> str:
    oid = tracking_info.get("order_id", "")
    status = str(tracking_info.get("status", "unknown")).replace("_", " ")
    parts = [f"Order {oid} status is: {status}."]
    if tracking_info.get("courier"):
        parts.append(f"Courier: {tracking_info['courier']}.")
    if tracking_info.get("delivered_date"):
        parts.append(f"Delivered on: {tracking_info['delivered_date']}.")
    elif tracking_info.get("eta"):
        parts.append(f"Expected delivery: {tracking_info['eta']}.")
    return " ".join(parts)


def refund_success_reply(order_id: str, amount: float, refund_id: str, currency: str = "INR") -> str:
    amt = format_amount(amount, currency)
    ref = f" (reference {refund_id})" if refund_id else ""
    return f"Your refund of {amt} for order {order_id} has been refunded{ref}."


def refund_rejected_reply(order_id: str, amount: float, currency: str = "INR") -> str:
    amt = format_amount(amount, currency)
    return f"Your refund request of {amt} for order {order_id} wasn't approved, so no refund was issued."
