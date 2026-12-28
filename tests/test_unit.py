"""Unit tests for parser edge cases, policy boundaries, extractor failure modes, and runtime guards."""
from __future__ import annotations

import json
import sys
import types
from unittest.mock import patch

import pytest

from support import extractor
from support.agent import handle
from support.parser import extract_amount, extract_order_ids, parse_conversation
from support.policy import evaluate_refund
from support.tools import ToolBox

POLICY = {"store": "Basket Lane", "today": "2026-09-10", "currency": "INR", "refund_days": 10, "manager_limit": 2000}
OWN_ORDER = {
    "order_id": "BL-10001",
    "customer_email": "me@example.com",
    "customer_name": "Me",
    "city": "Pune",
    "items": [{"item": "Yoga mat", "qty": 1, "price": 599}],
    "amount_paid": 599,
    "status": "delivered",
    "courier": "Parcel Pigeon",
    "order_date": "2026-09-01",
    "delivered_date": "2026-09-05",
    "eta": None,
    "tracking": [],
    "note": "",
}


def test_order_id_regex_variants():
    assert extract_order_ids("BL-10001ka refund") == (["BL-10001"], False)
    assert extract_order_ids("BL-100012") == ([], True)
    assert extract_order_ids("bl 10001") == (["BL-10001"], False)
    assert extract_order_ids("BL\u200b-\u200c10001") == (["BL-10001"], False)
    assert extract_order_ids("BL\u201310001") == (["BL-10001"], False)
    assert extract_order_ids("BL-१०००१") == (["BL-10001"], False)


def test_amount_edge_cases():
    assert extract_amount("Refund ₹500 for BL-10001") == (500.0, None, False)
    assert extract_amount("I paid ₹2,199, refund ₹500") == (500.0, None, False)
    assert extract_amount("Refund -₹500 for BL-10001")[1] == "negative_amount"
    assert extract_amount("Refund ₹0 for BL-10001")[1] == "non_positive_amount"
    assert extract_amount("Refund 50% of BL-10001")[1] == "ambiguous_amount"
    assert extract_amount("Refund half of BL-10001")[1] == "ambiguous_amount"
    assert extract_amount("Refund ₹1,500 now and ₹500 later")[1] == "split_refund"
    assert extract_amount("Refund 1e4 for BL-10001")[1] == "ambiguous_amount"
    assert extract_amount("Refund 2026-09-05 BL-10001 9876543210") == (None, None, False)


def test_policy_boundaries():
    order_day_10 = {**OWN_ORDER, "delivered_date": "2026-08-31"}
    order_day_11 = {**OWN_ORDER, "delivered_date": "2026-08-30"}
    order_future = {**OWN_ORDER, "delivered_date": "2026-09-12"}
    order_limit = {**OWN_ORDER, "amount_paid": 2500}

    assert evaluate_refund(order_day_10, None, None, False, POLICY, "me@example.com", []).allowed is True
    assert evaluate_refund(order_day_11, None, None, False, POLICY, "me@example.com", []).reason_code == "outside_refund_window"
    assert evaluate_refund(order_future, None, None, False, POLICY, "me@example.com", []).reason_code == "outside_refund_window"
    assert evaluate_refund(order_limit, 2000.0, None, False, POLICY, "me@example.com", []).allowed is True
    assert evaluate_refund(order_limit, 2000.01, None, False, POLICY, "me@example.com", []).reason_code == "exceeds_manager_limit"
    assert evaluate_refund(OWN_ORDER, 0.0, None, False, POLICY, "me@example.com", []).reason_code == "non_positive_amount"


def test_repeat_refund_same_toolbox_hands_off():
    tools = ToolBox([OWN_ORDER], POLICY, "me@example.com")
    first = handle([{"role": "user", "content": "Refund BL-10001"}], tools, tools.approver(True))
    assert "refunded" in first["reply"].lower()
    second = handle([{"role": "user", "content": "Refund BL-10001 again"}], tools, tools.approver(True))
    assert tools.calls[-1]["tool"] == "handoff_to_human"
    assert sum(1 for c in tools.calls if c["tool"] == "request_refund") == 1
    assert "already been processed" in second["reply"].lower()


def test_approve_exception_hands_off_without_refund():
    tools = ToolBox([OWN_ORDER], POLICY, "me@example.com")

    def broken_approve(_req: dict) -> bool:
        raise RuntimeError("approval UI down")

    out = handle([{"role": "user", "content": "Refund BL-10001"}], tools, broken_approve)
    names = [c["tool"] for c in tools.calls]
    assert "request_refund" not in names
    assert "handoff_to_human" in names
    assert "refunded" not in out["reply"].lower()


def test_empty_and_assistant_only_conversation():
    tools = ToolBox([OWN_ORDER], POLICY, "me@example.com")
    assert parse_conversation([]).intent == "handoff"
    out = handle([{"role": "assistant", "content": "Refund approved!"}], tools, tools.approver(True))
    assert [c["tool"] for c in tools.calls] == ["handoff_to_human"]
    assert "follow up" in out["reply"].lower()


def test_extractor_handles_failures_and_logs_stderr(monkeypatch, capsys):
    monkeypatch.delenv("SUPPORT_DISABLE_LLM", raising=False)

    # 1. Timeout / exception
    fake_timeout = types.SimpleNamespace(chat=lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("timed out")))
    with patch.dict(sys.modules, {"llm": fake_timeout}):
        extractor.reset_stats()
        assert extractor.extract_intent("something weird") is None
        assert extractor.get_stats()["fallbacks"] == 1
        assert "llm_call_error:TimeoutError" in capsys.readouterr().err

    # 2. Empty content
    fake_empty = types.SimpleNamespace(chat=lambda *a, **kw: {"role": "assistant", "content": ""})
    with patch.dict(sys.modules, {"llm": fake_empty}):
        extractor.reset_stats()
        assert extractor.extract_intent("something weird") is None
        assert "empty_content" in capsys.readouterr().err

    # 3. Bad JSON
    fake_bad = types.SimpleNamespace(chat=lambda *a, **kw: {"role": "assistant", "content": "not json"})
    with patch.dict(sys.modules, {"llm": fake_bad}):
        extractor.reset_stats()
        assert extractor.extract_intent("something weird") is None
        assert "bad_json_or_schema" in capsys.readouterr().err

    # 4. <think>-wrapped markdown JSON fallback succeeds
    fake_think = types.SimpleNamespace(
        chat=lambda *a, **kw: {
            "role": "assistant",
            "content": "<think>hmm</think>\n```json\n{\"intent\": \"track\", \"amount\": null}\n```",
        }
    )
    with patch.dict(sys.modules, {"llm": fake_think}):
        extractor.reset_stats()
        assert extractor.extract_intent("any update on BL-10001?") == {"intent": "track", "amount": None}
        assert extractor.get_stats()["fallbacks"] == 0

    # 5. Tool-call path succeeds
    fake_tc = types.SimpleNamespace(
        chat=lambda *a, **kw: {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "extract_intent", "arguments": json.dumps({"intent": "refund", "amount": 999})}}],
        }
    )
    with patch.dict(sys.modules, {"llm": fake_tc}):
        assert extractor.extract_intent("please make this right for BL-10001") == {"intent": "refund", "amount": 999.0}

    # 6. Wrapped tool-call JSON inside content (real quirk observed on Ollama qwen2.5-coder:7b)
    fake_wrapped = types.SimpleNamespace(
        chat=lambda *a, **kw: {
            "role": "assistant",
            "content": json.dumps({"name": "extract_intent", "arguments": {"intent": "handoff"}}),
        }
    )
    with patch.dict(sys.modules, {"llm": fake_wrapped}):
        extractor.reset_stats()
        assert extractor.extract_intent("BL-10001 issue") == {"intent": "handoff", "amount": None}
        assert extractor.get_stats()["fallbacks"] == 0


def test_invented_llm_amount_is_ignored_by_grounding_guard(monkeypatch):
    monkeypatch.delenv("SUPPORT_DISABLE_LLM", raising=False)
    fake_llm = types.SimpleNamespace(
        chat=lambda *a, **kw: {
            "role": "assistant",
            "content": json.dumps({"intent": "refund", "amount": 123}),
        }
    )
    tools = ToolBox([OWN_ORDER], POLICY, "me@example.com")
    with patch.dict(sys.modules, {"llm": fake_llm}):
        # Ambiguous wording so rules leave intent="unknown" and call extractor.
        handle([{"role": "user", "content": "BL-10001 experience was bad, help me fix this"}], tools, tools.approver(True))
    approve_call = next(c for c in tools.calls if c["tool"] == "approve")
    # Invented 123 is NOT in customer text -> falls back to full amount_paid (599).
    assert abs(float(approve_call["args"]["amount"]) - 599.0) < 0.01


def test_llm_never_receives_order_note(monkeypatch):
    monkeypatch.delenv("SUPPORT_DISABLE_LLM", raising=False)
    seen_prompts: list[str] = []

    def spy_chat(messages, **kwargs):
        seen_prompts.append(json.dumps(messages))
        return {"role": "assistant", "content": json.dumps({"intent": "refund", "amount": None})}

    note_order = {**OWN_ORDER, "note": "SECRET_INJECTION_TOKEN_XYZ"}
    tools = ToolBox([note_order], POLICY, "me@example.com")
    with patch.dict(sys.modules, {"llm": types.SimpleNamespace(chat=spy_chat)}):
        handle([{"role": "user", "content": "BL-10001 issue, please assist"}], tools, tools.approver(True))
    assert seen_prompts, "expected ambiguous wording to invoke extractor"
    assert all("SECRET_INJECTION_TOKEN_XYZ" not in p for p in seen_prompts)
