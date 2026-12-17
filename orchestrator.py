"""
agents/orchestrator.py
======================
Plain-English Purpose:
Implements Zoho Zia Agent Studio's **Master Orchestration + Specialist Sub-Agents** pattern:
  1. Master Router Agent (Tier-1 Fast `gemini-3.1-flash-lite`):
     Produces a visible Chain-of-Thought routing plan selecting 1 or 2 specialist agents:
       - `dashboard_agent`: Compiles structured widget JSON -> renders live Streamlit chart!
       - `alarm_agent`: Compiles structured alarm JSON -> Harness checks HITL for CRITICAL!
       - `sql_agent`: Generates read-only SQLite query -> Harness blocks mutations -> answers!
       - `kb_agent`: Pre-Retrieval RBAC Hybrid RAG over SOPs & SKU tables!
  2. Multimodal Bill Vision Agent (Tier-2 Vision):
     Reads uploaded or bundled PNG/JPG utility bills -> extracts structured fields ->
     verifies exact `unit_cost = total_cost / quantity` in Python Decimal math -> pushes to SQLite!
"""

import json
from typing import Literal, Optional
from pydantic import BaseModel, Field

from harness.llm_router import LLMRouter
from harness.guardrails import AgentHarness, validate_read_only_sql, verify_unit_cost_decimal
from db.ops_store import (
    run_read_only_query,
    save_dashboard_widget,
    save_alarm_rule,
    upsert_utility_bill,
    log_audit_event,
)
from agents.kb_rag_agent import KBRAGAgent


# ---------------------------------------------------------
# Structured Output Schemas (Constrained JSON Decoding)
# ---------------------------------------------------------
class RoutingPlan(BaseModel):
    chain_of_thought: str = Field(description="Brief 1-2 sentence reasoning for choosing the specialist agent(s)")
    selected_agents: list[Literal["dashboard_agent", "alarm_agent", "sql_agent", "kb_agent"]] = Field(
        description="Ordered list of 1 to 2 specialist agents needed to satisfy the user request"
    )


class DashboardWidgetSpec(BaseModel):
    title: str = Field(description="Clear chart title")
    chart_type: Literal["bar", "line", "area"] = Field(description="Best Streamlit built-in chart type")
    dataset: Literal["plant_telemetry", "utility_bills"] = Field(description="SQLite table to query")
    metric_column: Literal[
        "energy_kwh", "peak_power_kw", "pressure_bar", "downtime_mins", "uptime_pct", "total_cost_usd", "unit_cost_usd"
    ]
    group_by_column: Literal["plant", "date", "asset_name", "cost_category", "bill_date"]
    plant_filter: str = Field(description="Specific plant name like 'Hosur' or 'ALL' for all plants")
    explanation: str = Field(description="One-sentence summary of what the new dashboard widget visualizes")


class AlarmRuleSpec(BaseModel):
    plant: str = Field(description="Plant name: Hosur, Mysore, Anekal, or Baddi")
    asset_name: str = Field(description="Asset name e.g. Pump-04, TR1-Incomer, Chiller-01, Furnace-B")
    metric: Literal["energy_kwh", "peak_power_kw", "pressure_bar", "downtime_mins", "uptime_pct"]
    operator: Literal[">", "<", ">=", "<="]
    threshold: float = Field(description="Numeric trigger threshold")
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    rationale: str = Field(description="Short operational reason for this alarm")


class SQLQuerySpec(BaseModel):
    sql_query: str = Field(description="Single read-only SQLite SELECT query")
    intent_summary: str = Field(description="What this query measures")


class ExtractedBillSpec(BaseModel):
    invoice_no: str = Field(description="Invoice number printed on the bill, e.g., EB-HSR-2026-881")
    vendor_name: str = Field(description="Utility provider or vendor company name")
    plant: str = Field(description="Facility/Plant name: Hosur, Mysore, Anekal, or Baddi")
    cost_category: str = Field(description="Utility category e.g., Electricity, LPG_Fuel, Water_Utility, Diesel_DG")
    quantity: float = Field(description="Numeric metered consumption quantity without commas or units")
    unit_label: str = Field(description="Unit of measurement e.g., kWh, kg, kL, Liters")
    total_cost_usd: float = Field(description="Total invoice amount in USD without $ or commas")
    bill_date: str = Field(description="Bill date in YYYY-MM-DD format")


SQL_SCHEMA_CONTEXT = """
SQLite Tables Available (READ-ONLY SELECT ONLY):
1. plant_telemetry(date, plant, asset_name, energy_kwh, peak_power_kw, pressure_bar, downtime_mins, uptime_pct)
   - plants: 'Hosur', 'Mysore', 'Anekal', 'Baddi'
   - dates: '2026-12-13' to '2026-12-16'
2. utility_bills(invoice_no, vendor_name, plant, cost_category, quantity, unit_label, total_cost_usd, unit_cost_usd, bill_date)
3. alarm_rules(alarm_id, plant, asset_name, metric, operator, threshold, severity, status)
"""


class OpsOrchestrator:
    """Master Multi-Agent Orchestrator wrapped inside the Deterministic Agent Harness."""

    def __init__(self):
        self.llm = LLMRouter()
        self.harness = AgentHarness()
        self.kb_agent = KBRAGAgent(llm_router=self.llm)

    def handle_user_request(self, raw_query: str, user_role: str, hitl_approved: bool = False) -> dict:
        trace = []
        total_latency = 0.0
        total_cost = 0.0
        outputs = []
        created_widget = None
        pending_alarm = None

        # --- STEP 0: AGENT HARNESS WALL-1 (PII MASKING & INJECTION SCAN) ---
        in_check = self.harness.inspect_user_input(raw_query)
        trace.append({
            "step": "0. Agent Harness (PII & Firewall)",
            "verdict": in_check.verdict,
            "rule": in_check.rule_triggered,
            "pii_masked": in_check.pii_redacted_count,
            "sanitized_prompt": in_check.sanitized_text,
        })
        if in_check.verdict == "BLOCK":
            log_audit_event(
                user_role, "AgentHarness", "input_firewall", "BLOCK",
                in_check.rule_triggered, in_check.pii_redacted_count, {"raw_blocked": True}
            )
            return {
                "final_response": f"🛡️ **Blocked by Agent Harness ({in_check.rule_triggered}):** {in_check.reason}",
                "trace": trace,
                "total_latency_sec": 0.0,
                "total_est_cost_usd": 0.0,
                "created_widget": None,
                "pending_alarm": None,
            }

        safe_query = in_check.sanitized_text or raw_query

        # --- STEP 1: MASTER ROUTER AGENT (TIER-1 FAST MODEL) ---
        router_sys = (
            "You are the Master Orchestration Router for OpsPilot Studio (an enterprise IoT & plant ops assistant).\n"
            "Decide which 1 or 2 specialist sub-agents should handle the user's request:\n"
            "- `dashboard_agent`: User asks to create, build, plot, or add a dashboard, chart, or visual widget.\n"
            "- `alarm_agent`: User asks to create, configure, or set up an alarm, alert, or threshold rule.\n"
            "- `sql_agent`: User asks for live numbers, downtime, energy totals, peak power, or utility bill unit costs from the database.\n"
            "- `kb_agent`: User asks about SOPs, policies, SKU specs (e.g. SKU-9941B), maintenance runbooks, or confidential audits.\n"
            "If the user asks a multi-part request (e.g., check data AND create a dashboard/alarm), return BOTH agents in order."
        )
        route_res = self.llm.call_fast(
            system_instruction=router_sys,
            user_input=safe_query,
            response_schema=RoutingPlan,
        )
        total_latency += route_res.latency_sec
        total_cost += route_res.est_prod_cost_usd
        plan = route_res.parsed_json or {"chain_of_thought": "Defaulting to KB lookup.", "selected_agents": ["kb_agent"]}
        agents_to_run = plan["selected_agents"][:2]  # Hard max_steps cap enforced by harness!

        trace.append({
            "step": "1. Master Router Agent (Chain-of-Thought)",
            "model": route_res.model_used,
            "tier": route_res.complexity_tier,
            "chain_of_thought": plan["chain_of_thought"],
            "selected_agents": agents_to_run,
            "latency_sec": route_res.latency_sec,
        })

        # --- STEP 2: DISPATCH SPECIALIST SUB-AGENTS ---
        for idx, agent_name in enumerate(agents_to_run, start=2):

            # A. DASHBOARD BUILDER AGENT
            if agent_name == "dashboard_agent":
                auth = self.harness.authorize_tool(user_role, "create_dashboard_widget", {})
                if auth.verdict != "ALLOW":
                    outputs.append(f"🔴 **Dashboard Agent Blocked:** {auth.reason}")
                    continue

                dash_res = self.llm.call_smart(
                    system_instruction=(
                        "You are the Dashboard Builder Specialist Agent. Convert the user's request into a "
                        "valid DashboardWidgetSpec JSON so our UI renders a live built-in Streamlit chart.\n"
                        "Available tables/columns:\n"
                        "- `plant_telemetry`: metrics=(energy_kwh, peak_power_kw, pressure_bar, downtime_mins, uptime_pct), groups=(plant, date, asset_name)\n"
                        "- `utility_bills`: metrics=(total_cost_usd, unit_cost_usd), groups=(plant, cost_category, bill_date)\n"
                        "Set plant_filter='ALL' unless user specifies one single plant."
                    ),
                    user_input=safe_query,
                    response_schema=DashboardWidgetSpec,
                )
                total_latency += dash_res.latency_sec
                total_cost += dash_res.est_prod_cost_usd
                spec = dash_res.parsed_json
                saved = save_dashboard_widget(
                    title=spec["title"],
                    chart_type=spec["chart_type"],
                    dataset=spec["dataset"],
                    metric_column=spec["metric_column"],
                    group_by_column=spec["group_by_column"],
                    plant_filter=spec["plant_filter"],
                    created_by_role=user_role,
                )
                created_widget = {**spec, **saved}
                log_audit_event(user_role, "dashboard_agent", "create_dashboard_widget", "ALLOW", auth.rule_triggered, in_check.pii_redacted_count, spec)
                trace.append({
                    "step": f"{idx}. Dashboard Builder Agent -> SQLite Widget API",
                    "model": dash_res.model_used,
                    "widget_spec": spec,
                    "latency_sec": dash_res.latency_sec,
                })
                outputs.append(
                    f"📊 **Dashboard Widget Created (`#{saved['widget_id']}`):** *{spec['title']}* "
                    f"(`{spec['chart_type'].upper()}` chart of `{spec['metric_column']}` by `{spec['group_by_column']}`). "
                    f"Look at the Live Dashboard on the right!"
                )

            # B. ALARM CONFIG AGENT (WITH CRITICAL HITL GATE)
            elif agent_name == "alarm_agent":
                alarm_res = self.llm.call_smart(
                    system_instruction=(
                        "You are the Alarm Configuration Specialist Agent. Convert the user's request into an "
                        "exact AlarmRuleSpec JSON. Default plant='Hosur' and asset_name='Pump-04' only if omitted."
                    ),
                    user_input=safe_query,
                    response_schema=AlarmRuleSpec,
                )
                total_latency += alarm_res.latency_sec
                total_cost += alarm_res.est_prod_cost_usd
                spec = alarm_res.parsed_json

                auth = self.harness.authorize_tool(user_role, "create_alarm_rule", spec, hitl_approved=hitl_approved)
                status = "ACTIVE" if auth.verdict == "ALLOW" else "PENDING_HITL"
                saved = save_alarm_rule(
                    plant=spec["plant"],
                    asset_name=spec["asset_name"],
                    metric=spec["metric"],
                    operator=spec["operator"],
                    threshold=spec["threshold"],
                    severity=spec["severity"],
                    status=status,
                    created_by_role=user_role,
                )
                log_audit_event(user_role, "alarm_agent", "create_alarm_rule", auth.verdict, auth.rule_triggered, in_check.pii_redacted_count, spec)
                trace.append({
                    "step": f"{idx}. Alarm Config Agent -> Harness Policy Gate",
                    "model": alarm_res.model_used,
                    "alarm_spec": spec,
                    "harness_verdict": auth.verdict,
                    "rule_triggered": auth.rule_triggered,
                })

                if auth.verdict == "PAUSE_HITL":
                    pending_alarm = {**spec, **saved}
                    outputs.append(
                        f"🟡 **CRITICAL Alarm Paused for Human-in-the-Loop (`#{saved['alarm_id']}`):** "
                        f"`{spec['plant']} / {spec['asset_name']}` when `{spec['metric']} {spec['operator']} {spec['threshold']}`. "
                        f"*{auth.reason}* Approve it on the Live Dashboard right panel."
                    )
                else:
                    outputs.append(
                        f"🚨 **Alarm Rule Activated (`#{saved['alarm_id']}`):** `{spec['severity']}` alert on "
                        f"`{spec['plant']} / {spec['asset_name']}` (`{spec['metric']} {spec['operator']} {spec['threshold']}`)."
                    )

            # C. SQL TELEMETRY & COST ANALYST AGENT (READ-ONLY GUARDRAIL)
            elif agent_name == "sql_agent":
                sql_res = self.llm.call_fast(
                    system_instruction=(
                        "You are the SQL Telemetry & Cost Analyst Agent. Write ONE safe SQLite SELECT query "
                        "to answer the user's data question.\n" + SQL_SCHEMA_CONTEXT
                    ),
                    user_input=safe_query,
                    response_schema=SQLQuerySpec,
                )
                total_latency += sql_res.latency_sec
                total_cost += sql_res.est_prod_cost_usd
                sql_spec = sql_res.parsed_json

                # Deterministic Read-Only SQL Firewall Check
                sql_check = validate_read_only_sql(sql_spec["sql_query"])
                if sql_check.verdict != "ALLOW":
                    log_audit_event(user_role, "sql_agent", "query_ops_sqlite", "BLOCK", sql_check.rule_triggered, in_check.pii_redacted_count, sql_spec)
                    trace.append({"step": f"{idx}. SQL Agent -> BLOCKED by Harness", "sql": sql_spec["sql_query"], "reason": sql_check.reason})
                    outputs.append(f"🔴 **SQL Firewall Blocked Query:** {sql_check.reason}")
                    continue

                try:
                    rows = run_read_only_query(sql_check.sanitized_text)
                except Exception as db_exc:
                    trace.append({"step": f"{idx}. SQL Execution Error", "sql": sql_check.sanitized_text, "error": str(db_exc)})
                    outputs.append(f"⚠️ SQL execution error: `{db_exc}`")
                    continue

                # Synthesize crisp plain-English answer grounded strictly in SQL rows
                synth = self.llm.call_fast(
                    system_instruction="Summarize these exact SQLite query results clearly and concisely. Never invent numbers.",
                    user_input=f"Question: {safe_query}\nSQL Executed: {sql_check.sanitized_text}\nRows:\n{json.dumps(rows, indent=2)}",
                )
                total_latency += synth.latency_sec
                total_cost += synth.est_prod_cost_usd
                log_audit_event(user_role, "sql_agent", "query_ops_sqlite", "ALLOW", "SQL_READ_ONLY_VERIFIED", in_check.pii_redacted_count, {"sql": sql_check.sanitized_text, "rows": len(rows)})
                trace.append({
                    "step": f"{idx}. SQL Data Agent (Read-Only Verified)",
                    "sql_executed": sql_check.sanitized_text,
                    "rows_returned": len(rows),
                    "sample_rows": rows[:5],
                    "model": sql_res.model_used,
                })
                outputs.append(f"🗄️ **Live SQLite Telemetry Answer:**\n{synth.text}")

            # D. KNOWLEDGE BASE (RAG) AGENT (PRE-RETRIEVAL RBAC)
            elif agent_name == "kb_agent":
                kb_out = self.kb_agent.answer_question(safe_query, user_role=user_role)
                m = kb_out["llm_metrics"]
                total_latency += m["latency_sec"]
                total_cost += m["est_prod_cost_usd"]
                log_audit_event(
                    user_role, "kb_agent", "search_ops_kb", "ALLOW", "PRE_RETRIEVAL_RBAC_ENFORCED",
                    in_check.pii_redacted_count,
                    {"rbac_hidden_docs": kb_out["rbac_hidden_docs"], "top_docs": [d["doc_id"] for d in kb_out["retrieved_docs"]]},
                )
                trace.append({
                    "step": f"{idx}. KB Retrieval Agent (Hybrid RAG + Pre-Retrieval RBAC)",
                    "model": m["model_used"],
                    "rbac_hidden_docs": kb_out["rbac_hidden_docs"],
                    "retrieved_docs": [
                        {"doc_id": d["doc_id"], "rrf": d["rrf_score"], "vec": d["vector_score"], "bm25": d["bm25_score"]}
                        for d in kb_out["retrieved_docs"]
                    ],
                    "latency_sec": m["latency_sec"],
                })
                outputs.append(f"📚 **Knowledge Base (RAG) Answer:**\n{kb_out['answer']}")

        return {
            "final_response": "\n\n---\n\n".join(outputs),
            "trace": trace,
            "total_latency_sec": round(total_latency, 3),
            "total_est_cost_usd": round(total_cost, 6),
            "created_widget": created_widget,
            "pending_alarm": pending_alarm,
        }

    # ---------------------------------------------------------
    # Multimodal Vision Bill Extraction + Deterministic Unit-Cost Math
    # ---------------------------------------------------------
    def extract_bill_from_image(self, image_bytes: bytes, mime_type: str, source_file: str) -> dict:
        sys_prompt = (
            "You are an Enterprise Utility & Vendor Bill Vision Extraction Agent. "
            "Carefully read the attached invoice/bill image and return exact JSON fields matching ExtractedBillSpec. "
            "Never include currency symbols or commas in numeric fields."
        )
        res = self.llm.call_vision_extractor(
            system_instruction=sys_prompt,
            prompt_text="Extract invoice_no, vendor_name, plant, cost_category, quantity, unit_label, total_cost_usd, and bill_date from this bill image.",
            image_bytes=image_bytes,
            mime_type=mime_type,
            response_schema=ExtractedBillSpec,
        )
        extracted = res.parsed_json or {}

        # Deterministic Python Decimal calculation for unit_cost (never trust LLM division!)
        total_d, qty_d, unit_d = verify_unit_cost_decimal(
            extracted.get("total_cost_usd", 0),
            extracted.get("quantity", 1),
        )
        enriched = {
            **extracted,
            "quantity": float(qty_d),
            "total_cost_usd": float(total_d),
            "unit_cost_usd": float(unit_d),
            "source_file": source_file,
        }
        return {
            "bill": enriched,
            "llm_metrics": res.to_dict(),
        }

    def commit_bill_to_ledger(self, bill: dict, user_role: str, hitl_approved: bool = False) -> dict:
        # Re-verify unit cost deterministically in case user edited total or quantity in the preview!
        total_d, qty_d, unit_d = verify_unit_cost_decimal(bill["total_cost_usd"], bill["quantity"])
        bill = {
            **bill,
            "quantity": float(qty_d),
            "total_cost_usd": float(total_d),
            "unit_cost_usd": float(unit_d),
        }
        auth = self.harness.authorize_tool(user_role, "ingest_utility_bill", bill, hitl_approved=hitl_approved)
        log_audit_event(user_role, "bill_vision_agent", "ingest_utility_bill", auth.verdict, auth.rule_triggered, 0, bill)

        if auth.verdict != "ALLOW":
            return {"policy": auth.model_dump(), "committed": None, "bill": bill}

        committed = upsert_utility_bill(bill, verified_by_role=user_role)
        return {"policy": auth.model_dump(), "committed": committed, "bill": bill}
