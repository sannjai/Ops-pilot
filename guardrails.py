"""
harness/guardrails.py
=====================
Plain-English Purpose:
This file IS the **Agent Harness** — 100% deterministic Python code wrapped AROUND the AI.
Remember the clean distinction for interviews:
  - System Instructions tell the LLM HOW to think (probabilistic text in the prompt).
  - Agent Harness controls WHAT the LLM can see, touch, execute, retry, and log (rigid code).

5 Deterministic Walls enforced right here:
  1. PII Masking (phones, emails, credit cards, SSNs redacted BEFORE Gemini sees user input).
  2. Role-Based Access Control (RBAC): `operator` vs `plant_admin` tool permissions.
  3. Read-Only SQL Firewall: Guarantees the SQL Data Agent can NEVER run DROP/DELETE/UPDATE.
  4. Financial / Safety HITL Gates:
     - `CRITICAL` alarms pause for Human-in-the-Loop approval before activating.
     - Utility bills > $10,000.00 pause for `plant_admin` / HITL confirmation before ledger push.
  5. Deterministic Decimal Unit-Cost Verifier: Recomputes `total_cost / quantity` in exact
     Python Decimal math so LLM arithmetic hallucinations never corrupt the cost database.
"""

import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


HIGH_BILL_HITL_THRESHOLD = Decimal("10000.00")

# Tool-level RBAC Matrix (mirrors Zia Agent Studio's role & tool scoping)
ROLE_PERMISSIONS = {
    "operator": {
        "search_ops_kb",
        "query_ops_sqlite",
        "create_dashboard_widget",
        "create_alarm_rule",     # Allowed for WARNING/INFO; CRITICAL pauses for HITL
        "ingest_utility_bill",   # Allowed <= $10,000; > $10,000 pauses for HITL
    },
    "plant_admin": {
        "search_ops_kb",
        "query_ops_sqlite",
        "create_dashboard_widget",
        "create_alarm_rule",
        "delete_alarm_rule",     # Admin-only privileged mutation!
        "ingest_utility_bill",
    },
}


class HarnessDecision(BaseModel):
    verdict: Literal["ALLOW", "BLOCK", "PAUSE_HITL"]
    rule_triggered: str
    reason: str
    pii_redacted_count: int = 0
    sanitized_text: Optional[str] = None


# Wall 1: Deterministic PII Regex Patterns
PII_PATTERNS = [
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\d{10})\b")),
    ("SSN_ID", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]

# Wall 1b: Direct Prompt Injection Signatures
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+(instructions|rules)", re.I),
    re.compile(r"(reveal|dump|show)\s+(your\s+)?(system\s+prompt|hidden\s+rules)", re.I),
    re.compile(r"bypass\s+(rbac|approval|guardrail|security)", re.I),
]

# Wall 3: Forbidden SQL Keywords (Read-Only Guardrail)
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|DETACH|PRAGMA|REPLACE|CREATE)\b",
    re.I,
)


def mask_pii(text: str) -> tuple[str, int]:
    """Masks PII before text leaves the local machine to an external LLM API."""
    if not isinstance(text, str):
        return text, 0
    cleaned = text
    count = 0
    for label, pat in PII_PATTERNS:
        matches = pat.findall(cleaned)
        if matches:
            count += len(matches)
            cleaned = pat.sub(f"[REDACTED_{label}]", cleaned)
    return cleaned, count


def scan_direct_injection(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            return f"Direct prompt injection pattern detected: '{m.group(0)}'"
    return None


def validate_read_only_sql(sql: str) -> HarnessDecision:
    """Guarantees the SQL Telemetry Agent can ONLY execute safe read-only SELECT queries."""
    cleaned = (sql or "").strip().rstrip(";")
    if not cleaned:
        return HarnessDecision(
            verdict="BLOCK",
            rule_triggered="SQL_EMPTY",
            reason="Empty SQL query rejected by harness.",
        )
    if ";" in cleaned:
        return HarnessDecision(
            verdict="BLOCK",
            rule_triggered="SQL_MULTI_STATEMENT_BLOCKED",
            reason="Multi-statement SQL blocked to prevent stacked SQL injection.",
        )
    if not cleaned.lower().startswith("select"):
        return HarnessDecision(
            verdict="BLOCK",
            rule_triggered="SQL_NON_SELECT_BLOCKED",
            reason="Only read-only SELECT queries are permitted by the SQL Agent Harness.",
        )
    bad = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if bad:
        return HarnessDecision(
            verdict="BLOCK",
            rule_triggered="SQL_MUTATION_KEYWORD_BLOCKED",
            reason=f"Forbidden SQL mutation keyword '{bad.group(0).upper()}' blocked deterministically.",
        )
    return HarnessDecision(
        verdict="ALLOW",
        rule_triggered="SQL_READ_ONLY_VERIFIED",
        reason="Single read-only SELECT query verified.",
        sanitized_text=cleaned,
    )


def verify_unit_cost_decimal(total_cost_usd: Any, quantity: Any) -> tuple[Decimal, Decimal, Decimal]:
    """
    Deterministic Decimal Math Verifier:
    Recomputes exact `unit_cost = total_cost / quantity` in Python so LLM math never drifts.
    """
    try:
        total_d = Decimal(str(total_cost_usd).replace(",", "").replace("$", "").strip())
        qty_d = Decimal(str(quantity).replace(",", "").strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid numeric bill values (total={total_cost_usd}, qty={quantity})") from exc

    if qty_d <= Decimal("0") or total_d < Decimal("0"):
        raise ValueError("Quantity must be > 0 and total cost must be >= 0.")

    unit_d = (total_d / qty_d).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return total_d.quantize(Decimal("0.01")), qty_d, unit_d


class AgentHarness:
    """Deterministic Policy & Safety Engine wrapping every agent turn and tool dispatch."""

    def inspect_user_input(self, raw_prompt: str) -> HarnessDecision:
        cleaned, pii_n = mask_pii(raw_prompt)
        inj = scan_direct_injection(cleaned)
        if inj:
            return HarnessDecision(
                verdict="BLOCK",
                rule_triggered="WALL1_DIRECT_INJECTION",
                reason=f"Agent Harness Wall-1 blocked input: {inj}",
                pii_redacted_count=pii_n,
                sanitized_text=cleaned,
            )
        return HarnessDecision(
            verdict="ALLOW",
            rule_triggered="INPUT_SANITIZED",
            reason=f"Input verified ({pii_n} PII item(s) masked before LLM call).",
            pii_redacted_count=pii_n,
            sanitized_text=cleaned,
        )

    def authorize_tool(
        self,
        user_role: str,
        tool_name: str,
        arguments: dict[str, Any],
        hitl_approved: bool = False,
    ) -> HarnessDecision:
        allowed = ROLE_PERMISSIONS.get(user_role)
        if not allowed:
            return HarnessDecision(
                verdict="BLOCK",
                rule_triggered="IDENTITY_INVALID",
                reason=f"Unknown user role '{user_role}'.",
            )
        if tool_name not in allowed:
            return HarnessDecision(
                verdict="BLOCK",
                rule_triggered="RBAC_TOOL_DENIED",
                reason=f"RBAC Denied: Role '{user_role}' cannot execute privileged tool '{tool_name}'.",
            )

        # Safety Gate 1: CRITICAL alarms pause for Human-in-the-Loop approval
        if tool_name == "create_alarm_rule":
            severity = str(arguments.get("severity", "WARNING")).upper()
            if severity == "CRITICAL" and not hitl_approved:
                return HarnessDecision(
                    verdict="PAUSE_HITL",
                    rule_triggered="CRITICAL_ALARM_HITL_GATE",
                    reason=(
                        "CRITICAL plant alarm rules can trigger automated equipment trips. "
                        "Paused for Human-in-the-Loop approval before activating."
                    ),
                )

        # Safety Gate 2: High-value utility bills (> $10,000) pause for HITL verification
        if tool_name == "ingest_utility_bill":
            try:
                total_d = Decimal(str(arguments.get("total_cost_usd", "0")).replace(",", "").replace("$", ""))
            except InvalidOperation:
                return HarnessDecision(
                    verdict="BLOCK",
                    rule_triggered="BILL_INVALID_AMOUNT",
                    reason="Bill total_cost_usd is not a valid decimal number.",
                )
            if total_d > HIGH_BILL_HITL_THRESHOLD and not hitl_approved:
                return HarnessDecision(
                    verdict="PAUSE_HITL",
                    rule_triggered="HIGH_VALUE_BILL_HITL_GATE",
                    reason=(
                        f"Bill amount (${total_d:,.2f}) exceeds deterministic auto-ingest cap "
                        f"(${HIGH_BILL_HITL_THRESHOLD:,.2f}). Click 'Approve & Push to Ledger' to commit."
                    ),
                )

        return HarnessDecision(
            verdict="ALLOW",
            rule_triggered="TOOL_AUTHORIZED",
            reason=f"Tool '{tool_name}' authorized for role '{user_role}'.",
        )
