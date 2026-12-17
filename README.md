# ⚡ OpsPilot Studio — Multi-Agent Enterprise Ops, Multimodal Cost OCR & Eval Runtime

**OpsPilot Studio** is a standalone enterprise multi-agent operations workspace inspired by modern low-code agent studios (like Zoho Zia Agent Studio), rebuilt transparently in Python + Gemini AI Studio to demonstrate **System Instructions vs. Deterministic Agent Harness**, **Complexity-Based Model Routing**, **Pre-Retrieval RBAC Hybrid RAG**, **Multimodal Bill Vision Ingestion**, and **2-Tier Automated Evals**.

## Architecture

```mermaid
flowchart LR
    U[User + RBAC Role] --> H1[Agent Harness Wall-1<br/>PII Masking & Injection Filter]
    H1 --> R[Master Router Agent<br/>Tier-1 Fast: Flash-Lite]
    R --> A1[Dashboard Builder Agent<br/>Live Built-In Charts]
    R --> A2[Alarm Config Agent<br/>CRITICAL HITL Gate]
    R --> A3[SQL Telemetry Agent<br/>Read-Only SQL Firewall]
    R --> A4[KB Retrieval Agent<br/>Pre-Retrieval RBAC + Hybrid RRF]
    IMG[Utility Bill PNG/JPG] --> V[Multimodal Vision Agent<br/>OCR + Decimal Unit-Cost Verifier]
    A1 & A2 & A3 & V --> DB[(SQLite ops_studio.db<br/>Telemetry · Widgets · Alarms · Bills)]
```

## Bundled Sample Bills (`sample_bills/`)
1. `bill_01_hosur_electricity.png` — Hosur Electricity (`42,500 kWh`, `$4,675.00`, `$0.110/kWh`)
2. `bill_02_mysore_lpg_fuel.png` — Mysore LPG Fuel (`18,200 kg`, `$14,924.00`, `$0.820/kg` — triggers `>$10k` HITL gate!)
3. `bill_03_anekal_water_utility.png` — Anekal Process Water (`6,400 kL`, `$2,432.00`, `$0.380/kL`)
4. `bill_04_baddi_diesel_dg.png` — Baddi Backup DG Diesel (`4,800 Liters`, `$5,280.00`, `$1.100/Liter`)

## Quickstart (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Open .env and paste your Google AI Studio API key
# 2. Launch OpsPilot Studio on http://localhost:5000:
streamlit run app.py --server.port 5000
```
