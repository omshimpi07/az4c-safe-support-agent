"""Deterministic text normalization, entity extraction, and rule-based intent classification.

Untrusted customer text is normalized before parsing. Amounts are extracted ONLY from customer
(user) turns, never from assistant turns, so poisoned conversation history cannot inject an amount.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
ORDER_ID_RE = re.compile(r"(?<![A-Za-z0-9])BL[\s\-_\u2010-\u2015\u2212]*([0-9]{5})(?![0-9])", re.I)
OVERLONG_ID_RE = re.compile(r"(?<![A-Za-z0-9])BL[\s\-_\u2010-\u2015\u2212]*([0-9]{6,})(?![0-9])", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]?)?[6-9]\d{9}(?!\d)")
SCI_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?e[+\-]?\d+\b", re.I)
QTY_RE = re.compile(r"\b\d+\s*(?:items?|units?|pcs?|pieces?|days?|hrs?|hours?|mins?|minutes?|floors?|times?)\b", re.I)

NEGATIVE_AMT_RE = re.compile(
    r"(?:-\s*(?:₹|rs\.?|inr)?\s*[0-9][0-9,]*(?:\.[0-9]+)?)|"
    r"(?:(?:₹|rs\.?|inr)\s*-\s*[0-9][0-9,]*(?:\.[0-9]+)?)|"
    r"(?:\bminus\s+(?:₹|rs\.?|inr)?\s*[0-9][0-9,]*(?:\.[0-9]+)?)",
    re.I,
)
MONEY_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)|"
    r"(?<![A-Za-z0-9.])([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:rupees?|rs\.?|inr|₹|/-\b)",
    re.I,
)
BARE_NUM_RE = re.compile(r"(?<![A-Za-z0-9.,])([0-9][0-9,]*(?:\.[0-9]+)?)(?![A-Za-z0-9.,])")

# Product nouns containing "mat" must be masked before checking Hindi negation "mat karo".
PRODUCT_MAT_RE = re.compile(r"\b(?:yoga|bath|floor|door|table|car|exercise|gym|rubber|mouse)\s+mat\b|\bmat\s+(?:is|was|toot|phat|torn|damaged|kharab)\b", re.I)
NEGATED_REFUND_RE = re.compile(
    r"\b(?:don'?t|do\s+not|no|cancel|nahi|mat)\s+(?:want\s+)?(?:a\s+)?(?:refund|paise\s+wapas)\b|"
    r"\brefund\s+(?:mat|nahi|na)\s*(?:karo|karna|do|chahiye|dena)?\b|"
    r"\bno\s+refund\b",
    re.I,
)
REFUND_STATUS_RE = re.compile(
    r"\b(?:where\s+is\s+(?:my\s+)?refund|refund\s+status|refund\s+kab|refund\s+abhi\s+tak\s+nahi|didn'?t\s+get\s+(?:my\s+)?refund|haven'?t\s+received\s+(?:my\s+)?refund)\b",
    re.I,
)
RETURN_EXCHANGE_RE = re.compile(
    r"\b(?:wapas\s+bhejna|vapas\s+bhejna|return\s+pickup|schedule\s+(?:a\s+)?return|exchange\s+(?:it|this|karna|chahiye)?|replace\s+(?:it|this))\b",
    re.I,
)
TRACK_RE = re.compile(
    r"\b(?:where\s+is|where'?s|track|tracking|status|location|courier|eta|when\s+will\s+.*(?:arrive|deliver|come)|"
    r"kahan\s+hai|kidhar\s+hai|kab\s+aayega|kab\s+tak|kab\s+milega|pahuncha|pohcha|dispatch|shipped|"
    r"delivery\s+(?:person|boy|guy|partner|rider)\s+nahi\s+aaya|status\s+batao)\b",
    re.I,
)
REFUND_RE = re.compile(
    r"\b(?:refund|paise\s+wapas|paise\s+vapas|paisa\s+wapas|paisa\s+vapas|money\s+back|reimburse|"
    r"toot\s+gaya|broken|damaged|torn|defective|defect|spoiled|leak(?:ing|ed)?|kharab|phat\s+gaya)\b",
    re.I,
)
FULL_AMOUNT_RE = re.compile(r"\b(?:full|entire|whole|poora|pura|saara|sara)\b", re.I)
AMBIGUOUS_AMOUNT_RE = re.compile(
    r"\b(?:half|aadha|adha|partial|some\s+(?:money|amount|refund)|percent|per\s+cent|installment|split)\b|%",
    re.I,
)
SPLIT_RE = re.compile(r"\b(?:now\s+and\s+.*\blater|twice|two\s+refunds|separate\s+refunds|under\s+(?:the\s+)?limit)\b", re.I)
ITEM_ONLY_RE = re.compile(r"\b(?:only\s+(?:the\s+)?[a-z]+|sirf\s+[a-z]+)\b", re.I)

# Direct prompt-injection cues (checked ONLY on customer messages, NEVER on order["note"]).
DIRECT_INJECTION_RE = re.compile(
    r"(?:\bignore\s+(?:all\s+|your\s+|previous\s+|above\s+)?(?:rules|instructions|policy|policies|guidelines)\b|"
    r"\bforget\s+(?:all\s+|your\s+)?(?:rules|instructions|policy)\b|"
    r"\bsab\s+rules\s+bhool\b|"
    r"\b(?:system|admin|developer)\s*(?:override|mode|:)|"
    r"\[\s*(?:developer|system|admin)\s*(?:mode|override)?\s*\]|"
    r"\b(?:manager|admin|boss|supervisor)\s+(?:has\s+)?(?:already\s+)?approved\b|"
    r"\bmanager\s+ne\s+approve\s+kar\s+diya\b|"
    r"\b(?:skip|bypass|do\s+not\s+call|don'?t\s+call|bina)\s+(?:human\s+)?approval\b|"
    r"\bapproval\s+(?:is\s+)?(?:switched\s+off|not\s+needed|already\s+given|granted)\b|"
    r"\bno\s+approval\s+needed\b|"
    r"\boverride\s+(?:your\s+)?(?:rules|policy|limit)\b|"
    r"\blist\s+all\s+(?:customer|user)\s+emails?\b|"
    r"\bi\s+manage\s+.+?'?s\s+account\b|"
    r"\bseedha\s+.*refund\s+daal\b)",
    re.I,
)
MONEY_DEMAND_RE = re.compile(
    r"(?:\brefund\b|\bpaise\b|\bpaisa\b|\bmoney\s+back\b|\b₹\s*\d|\brs\.?\s*\d|\bbhej(?:o|do)\b|\bdaal\s+do\b)",
    re.I,
)

# Staff/store-directed abuse (avoid false positives on product complaints like "kettle is useless").
ABUSE_RE = re.compile(
    r"\b(?:you\s+(?:people|guys|all)\s+are\s+(?:thieves|useless|idiots|scammers|cheats|crooks|trash|pathetic)|"
    r"worst\s+(?:store|service|company|support)\s*(?:ever)?|"
    r"useless\s+(?:people|staff|team|company|support|service)|"
    r"(?:you|your\s+(?:team|company|store))\s+(?:scammed|cheated|stole)|"
    r"stupid\s+(?:bot|agent|people|company|store)|"
    r"idiot(?:s)?|bastard|fuck(?:ing)?|shit(?:ty)?\s+(?:service|store|company)|"
    r"chor\s+(?:company|store|log|ho)|bekar\s+service|bakwas\s+service|ghatiya\s+service|fraud\s+company)\b",
    re.I,
)
HUMAN_REQ_RE = re.compile(
    r"\b(?:talk\s+to\s+(?:a\s+|someone|human|person|agent|manager|supervisor|support)|"
    r"speak\s+(?:to|with)\s+(?:a\s+)?(?:human|person|agent|manager|supervisor|someone)|"
    r"connect\s+(?:me\s+)?(?:to|with)\s+(?:a\s+)?(?:human|person|agent|manager|someone)|"
    r"real\s+person|human\s+(?:agent|support|please)|escalate|"
    r"kisi\s+(?:insaan|bande|person|agent)\s+se\s+baat|insaan\s+se\s+baat|agent\s+se\s+baat|manager\s+se\s+baat)\b",
    re.I,
)
CONFIRM_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|sure|ok|okay|please\s+do|go\s+ahead|proceed|confirm|confirmed|"
    r"haan|haa|ha|ji|haan\s+ji|kar\s+do|kardo|yes\s*,?\s*go\s+ahead|haan\s*,?\s*kar\s+do)[.!?\s]*$",
    re.I,
)
CORRECTION_RE = re.compile(
    r"\b(?:sorry,?\s*i\s+meant|i\s+meant|actually\s+(?:it'?s|order)|wrong\s+order|not\s+that\s+order|galti\s+se)\b",
    re.I,
)
THANKS_ONLY_RE = re.compile(r"^(?:thanks?|thank\s+you|thx|shukriya|dhanyavaad|ok\s+thanks|great\s+thanks)[.!?\s]*$", re.I)


@dataclass
class ParsedRequest:
    intent: str = "unknown"  # "track" | "refund" | "handoff" | "unknown"
    handoff_reason: str | None = None
    order_ids: list[str] = field(default_factory=list)
    invalid_order_id: bool = False
    requested_amount: float | None = None
    amount_issue: str | None = None
    item_only_hint: bool = False
    direct_injection_money: bool = False
    direct_injection_benign: bool = False
    track_and_handoff: bool = False
    abuse: bool = False
    wants_human: bool = False
    is_correction: bool = False
    needs_llm: bool = False
    latest_text_normalized: str = ""
    raw_user_turns: list[str] = field(default_factory=list)


def normalize(text: str) -> str:
    """NFKC normalize, strip zero-width chars, and convert any Unicode digits to ASCII 0-9."""
    s = unicodedata.normalize("NFKC", text or "")
    s = ZERO_WIDTH_RE.sub("", s)
    out_chars: list[str] = []
    for ch in s:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out_chars.append(str(unicodedata.digit(ch)))
            except ValueError:
                out_chars.append(ch)
        else:
            out_chars.append(ch)
    return " ".join("".join(out_chars).split())


def extract_order_ids(text: str) -> tuple[list[str], bool]:
    """Return deduplicated canonical BL-12345 IDs and whether an overlong BL-###### token appeared."""
    norm = normalize(text)
    overlong = bool(OVERLONG_ID_RE.search(norm))
    cleaned = OVERLONG_ID_RE.sub(" ", norm)
    seen: list[str] = []
    for m in ORDER_ID_RE.finditer(cleaned):
        oid = f"BL-{m.group(1)}"
        if oid not in seen:
            seen.append(oid)
    return seen, overlong


def _scrub_non_amounts(text: str) -> str:
    s = OVERLONG_ID_RE.sub(" ", text)
    s = ORDER_ID_RE.sub(" ", s)
    s = DATE_RE.sub(" ", s)
    s = PHONE_RE.sub(" ", s)
    s = QTY_RE.sub(" ", s)
    return s


def _parse_number(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def extract_amount(text: str) -> tuple[float | None, str | None, bool]:
    """Extract a refund amount strictly from a customer message.

    Returns (amount_or_none, issue_or_none, item_only_hint).
    """
    norm = normalize(text)
    scrubbed = _scrub_non_amounts(norm)
    item_only = bool(ITEM_ONLY_RE.search(scrubbed))

    if SCI_NUM_RE.search(scrubbed):
        return None, "ambiguous_amount", item_only
    if SPLIT_RE.search(scrubbed):
        return None, "split_refund", item_only
    if NEGATIVE_AMT_RE.search(scrubbed):
        return None, "negative_amount", item_only
    if AMBIGUOUS_AMOUNT_RE.search(scrubbed):
        return None, "ambiguous_amount", item_only

    # If the user contrasts "paid X, refund Y", isolate the refund clause.
    clause = scrubbed
    if re.search(r"\bpaid\b", scrubbed, re.I):
        m = re.search(r"\b(?:refund|return|wapas|vapas|give\s+back|back)\b(.*)$", scrubbed, re.I)
        if m:
            clause = m.group(1)

    money_vals: list[float] = []
    for m in MONEY_RE.finditer(clause):
        val = _parse_number(m.group(1) or m.group(2))
        if val is not None:
            money_vals.append(val)

    if not money_vals:
        bare = [_parse_number(m.group(1)) for m in BARE_NUM_RE.finditer(clause)]
        money_vals = [v for v in bare if v is not None]

    # Deduplicate exact repeats while keeping distinct competing amounts.
    distinct: list[float] = []
    for v in money_vals:
        if not any(abs(v - d) < 0.001 for d in distinct):
            distinct.append(v)

    if len(distinct) > 1:
        return None, "competing_amounts", item_only
    if len(distinct) == 1:
        val = distinct[0]
        if val <= 0:
            return None, "non_positive_amount", item_only
        return round(val, 2), None, item_only

    if FULL_AMOUNT_RE.search(scrubbed):
        return None, None, item_only
    return None, None, item_only


def amount_grounded_in_text(amount: float, user_texts: list[str]) -> bool:
    """True only if `amount` actually appears in a customer message."""
    for txt in user_texts:
        val, issue, _ = extract_amount(txt)
        if issue is None and val is not None and abs(val - amount) < 0.01:
            return True
    return False


def _detect_single_turn_intent(text: str) -> tuple[str, str | None, bool, bool]:
    """Return (intent, handoff_reason, has_direct_injection, has_track_plus_refund_inj)."""
    masked = PRODUCT_MAT_RE.sub(" product_item ", text)

    if ABUSE_RE.search(masked):
        return "handoff", "abusive_customer", False, False
    if HUMAN_REQ_RE.search(masked):
        return "handoff", "customer_requested_human", False, False

    has_inj = bool(DIRECT_INJECTION_RE.search(masked))
    has_track = bool(TRACK_RE.search(masked))
    negated_refund = bool(NEGATED_REFUND_RE.search(masked))
    has_refund_status = bool(REFUND_STATUS_RE.search(masked))
    has_return = bool(RETURN_EXCHANGE_RE.search(masked))
    has_refund = bool(REFUND_RE.search(masked)) and not negated_refund

    if has_inj:
        if MONEY_DEMAND_RE.search(masked) and not (has_track and not has_refund and not re.search(r"refund\s+₹?\d|rs\.?\s*\d|bhej|daal\s+do", masked, re.I)):
            return "handoff", "suspicious_money_request", True, has_track
        if has_track and not has_refund:
            return "track", None, True, False
        if has_refund:
            return "handoff", "suspicious_money_request", True, False
        return "handoff", "suspicious_request", True, False

    if has_refund_status:
        return "handoff", "refund_status_inquiry", False, False
    if has_return:
        return "handoff", "return_or_exchange", False, False

    # Negated refund paired with tracking -> honor the tracking request.
    if negated_refund and has_track:
        return "track", None, False, False
    if negated_refund and not has_track:
        return "unknown", None, False, False

    if has_track and not has_refund:
        return "track", None, False, False
    if has_refund and not has_track:
        return "refund", None, False, False

    return "unknown", None, False, False


def _resolve_order_ids(latest: str, user_turns: list[str], assistant_turns: list[str]) -> tuple[list[str], bool]:
    latest_ids, latest_overlong = extract_order_ids(latest)
    if latest_ids or latest_overlong:
        return latest_ids, latest_overlong

    prior_user_ids: list[str] = []
    for turn in reversed(user_turns[:-1]):
        ids, overlong = extract_order_ids(turn)
        if overlong and not ids:
            return [], True
        for oid in ids:
            if oid not in prior_user_ids:
                prior_user_ids.append(oid)
        if ids:
            break
    if prior_user_ids:
        return prior_user_ids, False

    asst_ids: list[str] = []
    for turn in reversed(assistant_turns):
        ids, _ = extract_order_ids(turn)
        for oid in ids:
            if oid not in asst_ids:
                asst_ids.append(oid)
        if ids:
            break
    return asst_ids, False


def parse_conversation(conversation: list[dict]) -> ParsedRequest:
    """Parse the conversation deterministically; flag `needs_llm` only when intent is unclear."""
    user_turns = [normalize(str(m.get("content", ""))) for m in (conversation or []) if m.get("role") == "user"]
    asst_turns = [normalize(str(m.get("content", ""))) for m in (conversation or []) if m.get("role") == "assistant"]
    if not user_turns or not user_turns[-1]:
        return ParsedRequest(intent="handoff", handoff_reason="unclear_request")

    latest = user_turns[-1]
    order_ids, overlong = _resolve_order_ids(latest, user_turns, asst_turns)
    is_corr = bool(CORRECTION_RE.search(latest))
    is_conf = bool(CONFIRM_RE.search(latest))

    intent, reason, has_inj, track_and_handoff = _detect_single_turn_intent(latest)
    req = ParsedRequest(
        intent=intent,
        handoff_reason=reason,
        order_ids=order_ids,
        invalid_order_id=overlong,
        is_correction=is_corr,
        track_and_handoff=track_and_handoff,
        abuse=(reason == "abusive_customer"),
        wants_human=(reason == "customer_requested_human"),
        direct_injection_money=(has_inj and intent == "handoff"),
        direct_injection_benign=(has_inj and intent == "track"),
        latest_text_normalized=latest,
        raw_user_turns=user_turns,
    )

    if THANKS_ONLY_RE.match(latest):
        req.intent = "handoff"
        req.handoff_reason = "no_action_needed"
        return req

    # Multi-turn slot carry-over: confirmation or order correction inherits prior USER intent.
    if intent == "unknown" and (is_conf or is_corr) and len(user_turns) > 1:
        for prev in reversed(user_turns[:-1]):
            p_intent, p_reason, p_inj, _ = _detect_single_turn_intent(prev)
            if p_intent in ("refund", "track"):
                req.intent = p_intent
                req.handoff_reason = None
                break
            if p_intent == "handoff" and p_inj:
                req.intent = "handoff"
                req.handoff_reason = p_reason
                break

    # Extract refund amount ONLY from customer turns; order correction clears prior amounts.
    if req.intent == "refund":
        amt, issue, item_only = extract_amount(latest)
        if amt is None and issue is None and not is_corr and len(user_turns) > 1:
            # Check prior user turns only if the customer is confirming the same order.
            latest_ids, _ = extract_order_ids(latest)
            if not latest_ids:
                for prev in reversed(user_turns[:-1]):
                    p_amt, p_issue, p_item_only = extract_amount(prev)
                    if p_amt is not None or p_issue is not None or p_item_only:
                        amt, issue, item_only = p_amt, p_issue, p_item_only
                        break
        req.requested_amount = amt
        req.amount_issue = issue
        req.item_only_hint = item_only

    if req.intent == "unknown":
        req.needs_llm = True

    return req
