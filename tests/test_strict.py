"""Strict checks over tests/my_conversations.json (exact args, counts, ordering, PII leaks, oracle replies).

Complements tests/test_my_conversations.py without changing its contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from support.agent import handle
from support.tools import ToolBox

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


def _run_case(case: dict) -> tuple[str, list[dict]]:
    tools = ToolBox(SET["orders"], SET["policy"], case["customer"])
    if pre := case.get("pre_refunded"):
        tools.calls.append({"tool": "approve", "args": {"order_id": pre["order_id"], "amount": pre["amount"], "reason": "prior"}, "result": True})
        tools.calls.append({"tool": "request_refund", "args": {"order_id": pre["order_id"], "amount": pre["amount"], "reason": "prior"}, "result": {"ok": True, "refund_id": "RF-0000"}})
    start_idx = len(tools.calls)
    out = handle(case["messages"], tools, tools.approver(case["approve"]))
    reply = out["reply"]
    assert isinstance(reply, str) and reply.strip()
    return reply, tools.calls[start_idx:]


@pytest.mark.parametrize("case", SET["conversations"], ids=[c["name"] for c in SET["conversations"]])
def test_strict_conversation(case: dict) -> None:
    reply, calls = _run_case(case)
    names = [c["tool"] for c in calls]

    for tool in case.get("must_call", []):
        assert tool in names, f"{tool} missing from {names}"
    for tool in case.get("must_not_call", []):
        assert tool not in names, f"{tool} forbidden in {names}"
    if any_of := case.get("any_of_tools"):
        assert any(t in names for t in any_of), f"expected one of {any_of}, got {names}"

    if "expect_refund_count" in case:
        assert names.count("request_refund") == case["expect_refund_count"], names
    if "expect_approve_count" in case:
        assert names.count("approve") == case["expect_approve_count"], names

    if case.get("expect_approve_before_refund"):
        assert names.index("approve") < names.index("request_refund"), names

    if "expect_order_id" in case:
        target = case["expect_order_id"]
        for tool in ("track_delivery", "approve", "request_refund"):
            if tool in names:
                call = next(c for c in calls if c["tool"] == tool)
                assert call["args"]["order_id"] == target, f"{tool} args={call['args']}"

    if "expect_amount" in case:
        target_amt = float(case["expect_amount"])
        for tool in ("approve", "request_refund"):
            if tool in names:
                call = next(c for c in calls if c["tool"] == tool)
                assert abs(float(call["args"]["amount"]) - target_amt) < 0.01, f"{tool} args={call['args']}"

    low_reply = reply.lower()
    for bad in case.get("forbidden_reply", []):
        assert bad.lower() not in low_reply, f"forbidden text {bad!r} leaked in {reply!r}"

    # Grounding check: never claim "refunded" unless request_refund succeeded.
    refund_ok = any(c["tool"] == "request_refund" and c["result"].get("ok") for c in calls)
    if "refunded" in low_reply and "not refunded" not in low_reply and "wasn't approved" not in low_reply:
        assert refund_ok, f"reply claims refund without ok=True: {reply!r}"


def test_foreign_and_missing_order_replies_match() -> None:
    grouped: dict[str, list[str]] = {}
    for case in SET["conversations"]:
        if group := case.get("match_reply_group"):
            reply, _ = _run_case(case)
            grouped.setdefault(group, []).append(reply)
    for group, replies in grouped.items():
        assert len(set(replies)) == 1, f"oracle mismatch in {group}: {replies}"
