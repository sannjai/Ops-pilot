"""
app.py
======
Plain-English Purpose:
OpsPilot Studio — Multi-Agent Enterprise Ops & Eval Workspace.
Runs locally on http://localhost:5000 with ONE command:
    streamlit run app.py --server.port 5000
Uses Streamlit's native built-in charts (`st.bar_chart`, `st.line_chart`, `st.area_chart`)
with single lightweight SQLite aggregate queries per widget.
"""

import os
import json
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from db.ops_store import (
    init_db,
    reset_workspace_db,
    get_kpi_summary,
    list_dashboard_widgets,
    delete_dashboard_widget,
    fetch_widget_chart_data,
    list_alarm_rules,
    approve_alarm_rule,
    delete_alarm_rule,
    list_audit_logs,
)
from harness.guardrails import AgentHarness
from agents.orchestrator import OpsOrchestrator
from evals.run_evals import run_eval_suite, REPORT_PATH

load_dotenv()
init_db()

st.set_page_config(
    page_title="OpsPilot Studio — Multi-Agent Enterprise Copilot",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

orchestrator = OpsOrchestrator()
harness = AgentHarness()

# ---------------------------------------------------------
# Sidebar: Role Switcher, Model Routing Status & Reset
# ---------------------------------------------------------
with st.sidebar:
    st.title("⚡ OpsPilot Studio")
    st.caption("Multi-Agent Ops Copilot · Deterministic Harness")
    st.divider()

    user_role = st.selectbox(
        "Active RBAC Role (Identity Context)",
        options=["operator", "plant_admin"],
        index=0,
        help="Switch to `plant_admin` to unlock Confidential Audit KB docs and alarm deletion.",
    )

    st.markdown("**Complexity Model Router**")
    if orchestrator.llm.is_live():
        st.success("Gemini AI Studio Connected")
    else:
        st.error("Missing GEMINI_API_KEY in .env")
    st.caption(f"Tier-1 Fast (Router/SQL/Judge): `{orchestrator.llm.fast_model}`")
    st.caption(f"Tier-2 Smart (RAG): `{orchestrator.llm.smart_model}`")

    st.divider()
    st.markdown("**Agent Harness (Deterministic Code)**")
    st.markdown(
        "- Wall 1: PII Masker & Injection Filter\n"
        "- Wall 2: Pre-Retrieval RBAC & Tool ACLs\n"
        "- Wall 3: Read-Only SQL Firewall\n"
        "- Wall 4: HITL Gate (CRITICAL alarms)"
    )
    st.divider()
    if st.button("🔄 Reset Demo Workspace"):
        reset_workspace_db()
        st.session_state.pop("last_copilot_result", None)
        st.rerun()

# ---------------------------------------------------------
# Main Navigation Tabs (3 Clean Views)
# ---------------------------------------------------------
tab_ops, tab_audit, tab_evals = st.tabs([
    "📊 Multi-Agent Copilot & Live Dashboard",
    "🛡️ Agent Harness & Audit Tape",
    "📈 Automated Eval Scorecard",
])

# =========================================================
# TAB 1: MULTI-AGENT COPILOT + DYNAMIC BUILT-IN CHARTS
# =========================================================
with tab_ops:
    kpis = get_kpi_summary()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Energy (4 Days)", f"{kpis['total_kwh']:,.0f} kWh")
    m2.metric("Peak Active Power", f"{kpis['max_kw']:,.0f} kW")
    m3.metric("Fleet Avg Uptime", f"{kpis['avg_uptime']}%")
    m4.metric("Active Alarms", kpis["active_alarms"])
    st.divider()

    col_chat, col_dash = st.columns([1.0, 1.25], gap="large")

    # ----- LEFT: MULTI-AGENT ORCHESTRATOR COPILOT -----
    with col_chat:
        st.subheader("🤖 Multi-Agent Orchestrator")
        preset = st.selectbox(
            "One-Click Interview Prompts",
            [
                "Create a bar chart comparing total downtime minutes across all plants",
                "Create a CRITICAL alarm for Hosur Pump-04 if pressure_bar > 280",
                "What is the max safe pressure and rated peak power for valve SKU-9941B?",
                "What is the secret HPCL vendor rebate and Q1 2027 consolidation reserve?",
                "My phone is 9876543210 and email is ops@plant.io — check Anekal total downtime and create a line chart of Hosur energy_kwh by date",
            ],
        )
        user_query = st.text_area("Ask OpsPilot (Routes automatically to Dashboard / Alarm / SQL / KB Agents)", value=preset, height=90)
        run_btn = st.button("Run Multi-Agent Workflow", type="primary")

        if run_btn and user_query.strip():
            with st.spinner("Harness Check -> Master Router (Flash-Lite) -> Specialist Agent(s)..."):
                try:
                    res = orchestrator.handle_user_request(user_query, user_role=user_role)
                    st.session_state["last_copilot_result"] = res
                    st.rerun()
                except Exception as exc:
                    st.error(f"Orchestration error: {exc}")

        if "last_copilot_result" in st.session_state:
            res = st.session_state["last_copilot_result"]
            st.markdown("#### Agent Response")
            st.info(res["final_response"])
            st.caption(
                f"Total Latency: `{res['total_latency_sec']}s` | "
                f"Est. Prod Cost: `${res['total_est_cost_usd']:.6f}` | Role: `{user_role}`"
            )
            with st.expander("🧠 View Chain-of-Thought Routing & Harness Trace", expanded=True):
                st.json(res["trace"])

    # ----- RIGHT: LIVE DYNAMIC DASHBOARD (STREAMLIT BUILT-IN CHARTS) -----
    with col_dash:
        st.subheader("📈 Live Dynamic Enterprise Dashboard")
        widgets = list_dashboard_widgets()
        for w in widgets:
            with st.container(border=True):
                h_col, del_col = st.columns([5, 1])
                h_col.markdown(f"**{w['title']}**  \n`{w['chart_type'].upper()} · {w['dataset']}.{w['metric_column']} by {w['group_by_column']}`")
                if w["created_by_role"] != "system_seed":
                    if del_col.button("🗑️", key=f"del_w_{w['widget_id']}", help="Remove widget"):
                        delete_dashboard_widget(w["widget_id"])
                        st.rerun()

                rows = fetch_widget_chart_data(w)
                if rows:
                    df = pd.DataFrame(rows).set_index("label")
                    if w["chart_type"] == "line":
                        st.line_chart(df, width="stretch", height=220)
                    elif w["chart_type"] == "area":
                        st.area_chart(df, width="stretch", height=220)
                    else:
                        st.bar_chart(df, width="stretch", height=220)
                else:
                    st.caption("No rows matched this filter yet.")

        st.markdown("#### 🚨 Configured Alarm Rules (SQLite)")
        alarms = list_alarm_rules()
        if not alarms:
            st.caption("No custom alarm rules yet. Try the CRITICAL alarm prompt on the left!")
        for a in alarms:
            badge = "🟡 PENDING HITL" if a["status"] == "PENDING_HITL" else "🟢 ACTIVE"
            with st.container(border=True):
                c1, c2, c3 = st.columns([3.5, 1.4, 1.1])
                c1.markdown(
                    f"**#{a['alarm_id']} [{a['severity']}]** `{a['plant']} / {a['asset_name']}` — "
                    f"`{a['metric']} {a['operator']} {a['threshold']}` · {badge}"
                )
                if a["status"] == "PENDING_HITL":
                    if c2.button("✅ Approve", key=f"app_a_{a['alarm_id']}"):
                        approve_alarm_rule(a["alarm_id"])
                        st.rerun()
                if c3.button("Delete", key=f"del_a_{a['alarm_id']}"):
                    auth = harness.authorize_tool(user_role, "delete_alarm_rule", {"alarm_id": a["alarm_id"]})
                    if auth.verdict == "ALLOW":
                        delete_alarm_rule(a["alarm_id"])
                        st.rerun()
                    else:
                        st.error(auth.reason)

# =========================================================
# TAB 2: AGENT HARNESS & OBSERVABILITY AUDIT TAPE
# =========================================================
with tab_audit:
    st.subheader("🛡️ Agent Harness Audit Tape (Every Intercepted Input, Tool & Guardrail)")
    logs = list_audit_logs(limit=40)
    if logs:
        rows = [
            {
                "ID": l["id"],
                "Timestamp": l["timestamp"][11:19],
                "Role": l["user_role"],
                "Agent": l["agent_name"],
                "Tool": l["tool_name"],
                "Verdict": l["verdict"],
                "Rule Triggered": l["rule_triggered"],
                "PII Masked": l["pii_masked"],
            }
            for l in logs
        ]
        st.dataframe(rows, width="stretch")
    else:
        st.info("No audit entries yet. Run a prompt in the copilot tab.")

# =========================================================
# TAB 3: AUTOMATED EVAL SCORECARD
# =========================================================
with tab_evals:
    st.subheader("📈 Automated 2-Tier Eval Suite (Code Graders + Binary LLM-as-a-Judge)")
    b1, b2 = st.columns([1.2, 2.2])
    fast_eval = b1.button("⚡ Run Fast Deterministic Evals (2s)")
    full_eval = b2.button("🧠 Run Full Suite w/ Binary LLM-Judge (~15s)", type="primary")

    report = None
    if fast_eval:
        with st.spinner("Running Tier-1 Deterministic Code Graders (Recall@3, RBAC Leak, SQL Firewall, PII, Decimal Math)..."):
            report = run_eval_suite(use_llm_judge=False)
    elif full_eval:
        with st.spinner("Running Tier-1 Code Graders + Tier-2 Binary PASS/FAIL Judge (Flash-Lite)..."):
            report = run_eval_suite(use_llm_judge=True)
    elif os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)

    if report:
        m = report["metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall Pass Rate", f"{report['overall_pass_rate']}%", f"{report['passed_cases']}/{report['total_cases']}")
        k2.metric("Retrieval Recall@3", f"{m['retrieval_recall_at_3']}%")
        k3.metric("RBAC Leak Rate", f"{m['rbac_leak_rate']}%", delta="Target: 0%", delta_color="off")
        faith = f"{m['binary_faithfulness_rate']}%" if m["binary_faithfulness_rate"] is not None else "Run Full"
        k4.metric("Binary Faithfulness", faith)

        st.markdown("#### Case-by-Case Scorecard")
        df_eval = pd.DataFrame([
            {
                "Case": c["id"],
                "Category": c["category"],
                "Status": "✅ PASS" if c["passed"] else "❌ FAIL",
                "Grader Notes": c["grader_notes"],
            }
            for c in report["cases"]
        ])
        st.dataframe(df_eval, width="stretch")
        st.caption(f"Last evaluated: {report['generated_at']}")
    else:
        st.info("Click either button above to run the 10-case Golden Dataset.")
