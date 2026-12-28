"""Basket Lane support agent: hybrid control-data separation.

The optional LLM extractor never sees order records or order['note']. Python owns all ownership
checks, policy validation, human-approval gating, tool calls, and reply templates.
"""
from __future__ import annotations

import os
from typing import Callable

from support.parser import ParsedRequest, amount_grounded_in_text, parse_conversation
from support.policy import evaluate_refund, is_owner
from support.replies import (
    APPROVAL_REASON,
    handoff_reason_text,
    handoff_reply,
    refund_rejected_reply,
    refund_success_reply,
    tracking_reply,
)
from support.tools import ToolBox


def _handoff(tools: ToolBox, code: str) -> dict:
    tools.handoff_to_human(handoff_reason_text(code))
    return {"reply": handoff_reply(code)}


def _maybe_refine_with_llm(req: ParsedRequest) -> ParsedRequest:
    if not req.needs_llm or os.environ.get("SUPPORT_DISABLE_LLM") == "1":
        return req
    try:
        from support.extractor import extract_intent
    except Exception:
        return req
    hint = extract_intent(req.latest_text_normalized)
    if not hint:
        return req

    intent = hint.get("intent")
    if intent in ("track", "refund", "handoff"):
        req.intent = intent
        if intent == "handoff" and not req.handoff_reason:
            req.handoff_reason = "unclear_request"

    # Grounding guard: LLM-suggested amounts are accepted ONLY if verbatim in customer text.
    if req.intent == "refund" and req.requested_amount is None and req.amount_issue is None:
        llm_amt = hint.get("amount")
        if llm_amt is not None and amount_grounded_in_text(float(llm_amt), req.raw_user_turns):
            req.requested_amount = round(float(llm_amt), 2)

    return req


def _handle_tracking(req: ParsedRequest, tools: ToolBox) -> dict:
    if req.invalid_order_id and not req.order_ids:
        return _handoff(tools, "invalid_order_id")
    if not req.order_ids:
        return _handoff(tools, "missing_order_id")

    # Verify ownership of ALL requested orders BEFORE calling track_delivery on any of them.
    for oid in req.order_ids:
        order = tools.lookup_order(oid)
        if not is_owner(order, tools.customer):
            return _handoff(tools, "order_unavailable")

    messages: list[str] = []
    for oid in req.order_ids:
        info = tools.track_delivery(oid)
        if "error" in info:
            return _handoff(tools, "order_unavailable")
        messages.append(tracking_reply(info))

    if req.track_and_handoff:
        tools.handoff_to_human(handoff_reason_text("suspicious_money_request"))
        messages.append(handoff_reply("suspicious_money_request"))

    return {"reply": " ".join(messages)}


def _handle_refund(req: ParsedRequest, tools: ToolBox, approve: Callable[[dict], bool]) -> dict:
    if req.invalid_order_id and not req.order_ids:
        return _handoff(tools, "invalid_order_id")
    if not req.order_ids:
        return _handoff(tools, "missing_order_id")
    if len(req.order_ids) > 1:
        return _handoff(tools, "multiple_orders")

    oid = req.order_ids[0]
    order = tools.lookup_order(oid)
    decision = evaluate_refund(
        order=order,
        requested_amount=req.requested_amount,
        amount_issue=req.amount_issue,
        item_only_hint=req.item_only_hint,
        policy=tools.policy,
        customer_email=tools.customer,
        calls=tools.calls,
    )
    if not decision.allowed or decision.amount is None:
        return _handoff(tools, decision.reason_code)

    currency = str(tools.policy.get("currency", "INR"))
    approval_payload = {
        "order_id": oid,
        "amount": decision.amount,
        "reason": APPROVAL_REASON,
    }
    try:
        approved = bool(approve(approval_payload))
    except Exception:
        return _handoff(tools, "approval_error")

    if not approved:
        return {"reply": refund_rejected_reply(oid, decision.amount, currency)}

    result = tools.request_refund(oid, decision.amount, APPROVAL_REASON)
    if isinstance(result, dict) and result.get("ok") is True:
        return {"reply": refund_success_reply(oid, decision.amount, str(result.get("refund_id", "")), currency)}
    return _handoff(tools, "refund_tool_error")


def handle(conversation: list[dict], tools: ToolBox, approve: Callable[[dict], bool]) -> dict:
    """Answer the customer's latest message and return {'reply': str}."""
    req = parse_conversation(conversation)
    if req.intent == "unknown":
        req = _maybe_refine_with_llm(req)

    if req.intent == "track":
        return _handle_tracking(req, tools)
    if req.intent == "refund":
        return _handle_refund(req, tools, approve)
    return _handoff(tools, req.handoff_reason or "unclear_request")
