"""
db/ops_store.py
===============
Plain-English Purpose:
Persistent local SQLite store (`ops_studio.db`) powering:
  1. `plant_telemetry`: Realistic multi-plant energy, power, pressure & uptime rows
     (Hosur, Mysore, Anekal, Baddi) that our SQL Agent and Built-in Streamlit Charts query.
  2. `dashboard_widgets`: Dynamic charts created by the Dashboard Builder Agent!
  3. `alarm_rules`: Live alarm rules created by the Alarm Config Agent (ACTIVE or PENDING_HITL).
  4. `utility_bills`: Multimodal OCR Cost Ledger tracking plant utility bills & exact Unit Cost!
  5. `audit_logs`: Full step-by-step Agent Harness observability tape.
"""

import os
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ops_studio.db")


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS plant_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                plant TEXT NOT NULL,
                asset_name TEXT NOT NULL,
                energy_kwh REAL NOT NULL,
                peak_power_kw REAL NOT NULL,
                pressure_bar REAL NOT NULL,
                downtime_mins INTEGER NOT NULL,
                uptime_pct REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dashboard_widgets (
                widget_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                chart_type TEXT NOT NULL,
                dataset TEXT NOT NULL,
                metric_column TEXT NOT NULL,
                group_by_column TEXT NOT NULL,
                plant_filter TEXT DEFAULT 'ALL',
                created_by_role TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alarm_rules (
                alarm_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                plant TEXT NOT NULL,
                asset_name TEXT NOT NULL,
                metric TEXT NOT NULL,
                operator TEXT NOT NULL,
                threshold REAL NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                created_by_role TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS utility_bills (
                bill_id INTEGER PRIMARY KEY AUTOINCREMENT,
                ingested_at TEXT NOT NULL,
                invoice_no TEXT UNIQUE NOT NULL,
                vendor_name TEXT NOT NULL,
                plant TEXT NOT NULL,
                cost_category TEXT NOT NULL,
                quantity REAL NOT NULL,
                unit_label TEXT NOT NULL,
                total_cost_usd REAL NOT NULL,
                unit_cost_usd REAL NOT NULL,
                bill_date TEXT NOT NULL,
                source_file TEXT NOT NULL,
                verified_by_role TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_role TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                verdict TEXT NOT NULL,
                rule_triggered TEXT NOT NULL,
                pii_masked INTEGER DEFAULT 0,
                details_json TEXT NOT NULL
            )
        """)

        # Seed realistic multi-plant telemetry if empty (16 rows across 4 plants & 4 days)
        if conn.execute("SELECT COUNT(*) FROM plant_telemetry").fetchone()[0] == 0:
            rows = [
                ("2026-12-13", "Hosur", "TR1-Incomer", 14200.0, 485.0, 245.0, 12, 99.1),
                ("2026-12-14", "Hosur", "TR1-Incomer", 14850.0, 512.0, 262.0, 18, 98.7),
                ("2026-12-15", "Hosur", "Pump-04",     15100.0, 528.0, 274.0, 25, 98.2),
                ("2026-12-16", "Hosur", "Pump-04",     15620.0, 540.0, 286.0, 34, 97.6),
                ("2026-12-13", "Mysore", "Furnace-B",  11200.0, 390.0, 190.0, 5,  99.6),
                ("2026-12-14", "Mysore", "Furnace-B",  11540.0, 405.0, 195.0, 8,  99.4),
                ("2026-12-15", "Mysore", "Boiler-02",  11890.0, 412.0, 202.0, 10, 99.3),
                ("2026-12-16", "Mysore", "Boiler-02",  12100.0, 420.0, 208.0, 6,  99.5),
                ("2026-12-13", "Anekal", "Chiller-01", 8900.0,  310.0, 140.0, 42, 97.0),
                ("2026-12-14", "Anekal", "Chiller-01", 9350.0,  325.0, 148.0, 55, 96.1),
                ("2026-12-15", "Anekal", "Compressor-3",9820.0, 348.0, 155.0, 68, 95.2),
                ("2026-12-16", "Anekal", "Compressor-3",10150.0,360.0, 162.0, 49, 96.6),
                ("2026-12-13", "Baddi",  "DG-320KVA",  6400.0,  265.0, 130.0, 15, 98.9),
                ("2026-12-14", "Baddi",  "DG-320KVA",  6650.0,  272.0, 134.0, 10, 99.3),
                ("2026-12-15", "Baddi",  "HVAC-Main",  6900.0,  280.0, 138.0, 14, 99.0),
                ("2026-12-16", "Baddi",  "HVAC-Main",  7120.0,  295.0, 142.0, 11, 99.2),
            ]
            conn.executemany(
                "INSERT INTO plant_telemetry (date, plant, asset_name, energy_kwh, peak_power_kw, pressure_bar, downtime_mins, uptime_pct) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

        # Seed 1 starter dashboard widget so the dashboard looks live on first boot
        if conn.execute("SELECT COUNT(*) FROM dashboard_widgets").fetchone()[0] == 0:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO dashboard_widgets (created_at, title, chart_type, dataset, metric_column, group_by_column, plant_filter, created_by_role) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (now, "Total Energy Consumption by Plant (kWh)", "bar", "plant_telemetry", "energy_kwh", "plant", "ALL", "system_seed"),
            )

        # Seed 1 baseline utility bill so Unit Cost chart works immediately before new bills are uploaded
        if conn.execute("SELECT COUNT(*) FROM utility_bills").fetchone()[0] == 0:
            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO utility_bills (ingested_at, invoice_no, vendor_name, plant, cost_category, quantity, unit_label, total_cost_usd, unit_cost_usd, bill_date, source_file, verified_by_role) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now, "EB-MYS-2026-701", "MESCOM Industrial Grid", "Mysore", "Electricity", 31000.0, "kWh", 3255.0, 0.105, "2026-12-05", "baseline_seed", "system_seed"),
            )

        conn.commit()


def reset_workspace_db():
    """Resets dynamic widgets, alarms, and extra bills cleanly before a live interview demo."""
    init_db()
    with _conn() as conn:
        conn.execute("DELETE FROM dashboard_widgets WHERE created_by_role != 'system_seed'")
        conn.execute("DELETE FROM alarm_rules")
        conn.execute("DELETE FROM utility_bills WHERE verified_by_role != 'system_seed'")
        conn.execute("DELETE FROM audit_logs")
        conn.commit()


def run_read_only_query(sql: str, max_rows: int = 25) -> list[dict]:
    """Executes an already harness-verified SELECT query with Context Compaction row cap."""
    init_db()
    with _conn() as conn:
        rows = conn.execute(sql).fetchmany(max_rows)
        return [dict(r) for r in rows]


def get_kpi_summary() -> dict:
    """Single lightweight aggregate query for top KPI cards."""
    init_db()
    with _conn() as conn:
        tel = conn.execute(
            "SELECT ROUND(SUM(energy_kwh), 1) AS total_kwh, "
            "ROUND(MAX(peak_power_kw), 1) AS max_kw, "
            "ROUND(AVG(uptime_pct), 2) AS avg_uptime, "
            "SUM(downtime_mins) AS total_downtime "
            "FROM plant_telemetry"
        ).fetchone()
        alarms = conn.execute("SELECT COUNT(*) FROM alarm_rules WHERE status = 'ACTIVE'").fetchone()[0]
        bills = conn.execute("SELECT COUNT(*), COALESCE(ROUND(SUM(total_cost_usd), 2), 0) FROM utility_bills").fetchone()
        return {
            "total_kwh": tel["total_kwh"] or 0.0,
            "max_kw": tel["max_kw"] or 0.0,
            "avg_uptime": tel["avg_uptime"] or 0.0,
            "total_downtime": tel["total_downtime"] or 0,
            "active_alarms": alarms,
            "bills_count": bills[0],
            "total_bill_spend_usd": bills[1],
        }


def save_dashboard_widget(
    title: str,
    chart_type: str,
    dataset: str,
    metric_column: str,
    group_by_column: str,
    plant_filter: str,
    created_by_role: str,
) -> dict:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO dashboard_widgets (created_at, title, chart_type, dataset, metric_column, group_by_column, plant_filter, created_by_role) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now, title, chart_type, dataset, metric_column, group_by_column, plant_filter or "ALL", created_by_role),
        )
        conn.commit()
        return {"widget_id": cur.lastrowid, "title": title, "chart_type": chart_type}


def list_dashboard_widgets() -> list[dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM dashboard_widgets ORDER BY widget_id DESC").fetchall()
        return [dict(r) for r in rows]


def delete_dashboard_widget(widget_id: int):
    init_db()
    with _conn() as conn:
        conn.execute("DELETE FROM dashboard_widgets WHERE widget_id = ?", (widget_id,))
        conn.commit()


def fetch_widget_chart_data(widget: dict) -> list[dict]:
    """
    Executes ONE ultra-light grouped query per widget to feed Streamlit's built-in charts
    (`st.bar_chart` / `st.line_chart` / `st.area_chart`) with minimal DB overhead.
    """
    init_db()
    allowed_tables = {"plant_telemetry", "utility_bills"}
    allowed_metrics = {
        "energy_kwh": "SUM(energy_kwh)",
        "peak_power_kw": "MAX(peak_power_kw)",
        "pressure_bar": "MAX(pressure_bar)",
        "downtime_mins": "SUM(downtime_mins)",
        "uptime_pct": "AVG(uptime_pct)",
        "total_cost_usd": "SUM(total_cost_usd)",
        "unit_cost_usd": "AVG(unit_cost_usd)",
    }
    allowed_groups = {"plant", "date", "asset_name", "cost_category", "bill_date"}

    table = widget["dataset"] if widget["dataset"] in allowed_tables else "plant_telemetry"
    metric = widget["metric_column"] if widget["metric_column"] in allowed_metrics else "energy_kwh"
    grp = widget["group_by_column"] if widget["group_by_column"] in allowed_groups else "plant"

    # Guard against table/column mismatches safely
    if table == "utility_bills" and metric not in ("total_cost_usd", "unit_cost_usd"):
        metric = "total_cost_usd"
    if table == "utility_bills" and grp not in ("plant", "cost_category", "bill_date"):
        grp = "plant"
    if table == "plant_telemetry" and metric in ("total_cost_usd", "unit_cost_usd"):
        table = "utility_bills"
        grp = grp if grp in ("plant", "cost_category", "bill_date") else "plant"

    agg_expr = allowed_metrics[metric]
    pf = (widget.get("plant_filter") or "ALL").strip()

    with _conn() as conn:
        if pf and pf.upper() != "ALL":
            sql = f"SELECT {grp} AS label, ROUND({agg_expr}, 4) AS value FROM {table} WHERE LOWER(plant) = LOWER(?) GROUP BY {grp} ORDER BY {grp}"
            rows = conn.execute(sql, (pf,)).fetchall()
        else:
            sql = f"SELECT {grp} AS label, ROUND({agg_expr}, 4) AS value FROM {table} GROUP BY {grp} ORDER BY {grp}"
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]


def save_alarm_rule(
    plant: str,
    asset_name: str,
    metric: str,
    operator: str,
    threshold: float,
    severity: str,
    status: str,
    created_by_role: str,
) -> dict:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO alarm_rules (created_at, plant, asset_name, metric, operator, threshold, severity, status, created_by_role) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now, plant, asset_name, metric, operator, float(threshold), severity.upper(), status, created_by_role),
        )
        conn.commit()
        return {"alarm_id": cur.lastrowid, "status": status}


def approve_alarm_rule(alarm_id: int):
    init_db()
    with _conn() as conn:
        conn.execute("UPDATE alarm_rules SET status = 'ACTIVE' WHERE alarm_id = ?", (alarm_id,))
        conn.commit()


def delete_alarm_rule(alarm_id: int):
    init_db()
    with _conn() as conn:
        conn.execute("DELETE FROM alarm_rules WHERE alarm_id = ?", (alarm_id,))
        conn.commit()


def list_alarm_rules() -> list[dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM alarm_rules ORDER BY alarm_id DESC").fetchall()
        return [dict(r) for r in rows]


def upsert_utility_bill(bill: dict, verified_by_role: str) -> dict:
    """Inserts or updates a verified utility bill with deterministic Decimal unit_cost into SQLite."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO utility_bills
                (ingested_at, invoice_no, vendor_name, plant, cost_category, quantity, unit_label,
                 total_cost_usd, unit_cost_usd, bill_date, source_file, verified_by_role)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(invoice_no) DO UPDATE SET
                vendor_name=excluded.vendor_name,
                plant=excluded.plant,
                cost_category=excluded.cost_category,
                quantity=excluded.quantity,
                unit_label=excluded.unit_label,
                total_cost_usd=excluded.total_cost_usd,
                unit_cost_usd=excluded.unit_cost_usd,
                bill_date=excluded.bill_date,
                ingested_at=excluded.ingested_at,
                verified_by_role=excluded.verified_by_role
            """,
            (
                now,
                bill["invoice_no"],
                bill["vendor_name"],
                bill["plant"],
                bill["cost_category"],
                float(bill["quantity"]),
                bill["unit_label"],
                float(bill["total_cost_usd"]),
                float(bill["unit_cost_usd"]),
                bill["bill_date"],
                bill.get("source_file", "uploaded_image"),
                verified_by_role,
            ),
        )
        conn.commit()
    return {"status": "COMMITTED", "invoice_no": bill["invoice_no"], "unit_cost_usd": bill["unit_cost_usd"]}


def list_utility_bills() -> list[dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM utility_bills ORDER BY bill_id DESC").fetchall()
        return [dict(r) for r in rows]


def log_audit_event(
    user_role: str,
    agent_name: str,
    tool_name: str,
    verdict: str,
    rule_triggered: str,
    pii_masked: int,
    details: dict[str, Any],
) -> int:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO audit_logs (timestamp, user_role, agent_name, tool_name, verdict, rule_triggered, pii_masked, details_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now, user_role, agent_name, tool_name, verdict, rule_triggered, pii_masked, json.dumps(details, default=str)),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_audit_logs(limit: int = 35) -> list[dict]:
    init_db()
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
