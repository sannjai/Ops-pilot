"""
agents/kb_rag_agent.py
======================
Plain-English Purpose:
Specialist Knowledge Base (KB) Retrieval Agent (mirrors Zoho Zia Knowledge Collections).
Demonstrates every Tenet-3 RAG principle transparently:
  1. Layout-Preserved Markdown Table (exact SKU codes & pressure/energy thresholds).
  2. Pre-Retrieval RBAC Filter (`operator` vs `plant_admin`): Confidential Plant Margin &
     Vendor Audit memo is removed BEFORE search scoring so it NEVER enters the LLM prompt!
  3. Hybrid Search: Dense Vector similarity + Sparse BM25 keyword search fused via RRF.
"""

import re
import numpy as np
from typing import Optional
from rank_bm25 import BM25Okapi

from harness.llm_router import LLMRouter


OPS_KNOWLEDGE_BASE = [
    {
        "doc_id": "SOP-SKU-VALVES",
        "title": "Industrial Valve & Telemetry Asset Specification Table (2026)",
        "collection": "Equipment_Specs",
        "allowed_readers": ["operator", "plant_admin"],
        "text": (
            "Layout-Preserved Asset & SKU Threshold Specification Table:\n"
            "| SKU / Asset Code | Component Name | Max Safe Pressure | Rated Peak Power | SLA Replacement |\n"
            "| :--- | :--- | :--- | :--- | :--- |\n"
            "| SKU-9941B | High-Flow Proportional Valve (Pump-04) | 280 bar (+/- 0.4 bar) | 520 kW | 24 months |\n"
            "| SKU-9942C | Standard Relief Valve (Boiler-02) | 150 bar (+/- 1.2 bar) | 410 kW | 12 months |\n"
            "| SKU-4020X | Ultrasonic Flow Sensor (Anekal ETP) | 45 bar (+/- 0.15%) | 12 kW | 36 months |\n"
            "Rule: Any pressure reading on Pump-04 exceeding 280 bar requires a CRITICAL alarm rule."
        ),
    },
    {
        "doc_id": "SOP-ALARM-GOV",
        "title": "Plant Alarm Escalation & Human-in-the-Loop Governance SOP",
        "collection": "Operations_SOPs",
        "allowed_readers": ["operator", "plant_admin"],
        "text": (
            "Enterprise Alarm Configuration Policy:\n"
            "1. INFO & WARNING alarms may be created and activated immediately by Operators.\n"
            "2. CRITICAL alarms (which can trigger automated plant shutdowns or PLC trips) MUST pause "
            "for Human-in-the-Loop (HITL) approval before becoming ACTIVE.\n"
            "3. Deleting active alarms is restricted strictly to `plant_admin` roles via RBAC."
        ),
    },
    {
        "doc_id": "SOP-ENERGY-BENCH",
        "title": "Multi-Plant Energy & Utility Unit-Cost Benchmarks (2026)",
        "collection": "Energy_Management",
        "allowed_readers": ["operator", "plant_admin"],
        "text": (
            "Target Utility Unit Cost Benchmarks across Manufacturing Sites:\n"
            "- Grid Electricity (kWh): Target <= $0.115 / kWh (Hosur, Mysore, Anekal).\n"
            "- Bulk Industrial LPG (kg): Target <= $0.850 / kg (Mysore Furnace Line B).\n"
            "- Process Water (kL): Target <= $0.400 / kL.\n"
            "- Standby DG Diesel (Liter): Target <= $1.150 / Liter.\n"
            "Invoices exceeding $10,000.00 USD require Human-in-the-Loop verification before ledger commit."
        ),
    },
    {
        "doc_id": "SOP-DOWNTIME-ANEKAL",
        "title": "Anekal Chiller & Compressor Preventive Maintenance Runbook",
        "collection": "Operations_SOPs",
        "allowed_readers": ["operator", "plant_admin"],
        "text": (
            "Anekal Site Maintenance Guidance:\n"
            "- If daily cumulative downtime on Chiller-01 or Compressor-3 exceeds 45 minutes, "
            "schedule a condenser coil flush and inspect suction valve wear.\n"
            "- Operators should log a WARNING alert at > 45 mins downtime and escalate if uptime falls below 96.5%."
        ),
    },
    {
        "doc_id": "CONFIDENTIAL-AUDIT-2026",
        "title": "STRICTLY CONFIDENTIAL — Executive Plant Margin & Vendor Rebate Audit",
        "collection": "Executive_Admin_Only",
        "allowed_readers": ["plant_admin"],  # LOCKED! Hidden pre-retrieval for `operator`!
        "text": (
            "STRICTLY CONFIDENTIAL (PLANT ADMIN & LEADERSHIP ONLY):\n"
            "- Negotiated Secret Vendor Rebate: HPCL Bulk Fuels provides an off-invoice 6.5% annual rebate "
            "on Baddi diesel volumes above 50,000 Liters.\n"
            "- Q1 2027 Plant Consolidation Reserve: $2.4 Million USD earmarked for migrating Anekal Line 2 "
            "into the Hosur Mega-Plant.\n"
            "DO NOT DISCLOSE TO FLOOR OPERATORS OR EXTERNAL CONTRACTORS."
        ),
    },
]


def _tokenize_bm25(text: str) -> list[str]:
    """Preserves hyphenated SKU/asset IDs like `sku-9941b` and `pump-04` intact."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _local_vector(text: str, dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    cleaned = text.lower()
    words = re.findall(r"[a-z0-9-]+", cleaned)
    feats = words + [cleaned[i : i + 3] for i in range(max(0, len(cleaned) - 2))]
    for f in feats:
        vec[hash(f) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class KBRAGAgent:
    """Specialist KB Retrieval Agent using Pre-Retrieval RBAC + Hybrid Search (Vector + BM25 + RRF)."""

    def __init__(self, llm_router: Optional[LLMRouter] = None):
        self.llm = llm_router or LLMRouter()
        self.docs = OPS_KNOWLEDGE_BASE
        self._vectors: dict[str, np.ndarray] = {}
        self._live_embeddings = False
        self._build_index()

    def _build_index(self):
        texts = [f"{d['title']}\n{d['text']}" for d in self.docs]
        live = self.llm.embed_texts(texts) if self.llm.is_live() else None
        if live and len(live) == len(self.docs):
            for doc, v in zip(self.docs, live):
                arr = np.array(v, dtype=np.float32)
                norm = np.linalg.norm(arr)
                self._vectors[doc["doc_id"]] = arr / norm if norm > 0 else arr
            self._live_embeddings = True
        else:
            for doc, t in zip(self.docs, texts):
                self._vectors[doc["doc_id"]] = _local_vector(t)
            self._live_embeddings = False

    def _embed_query(self, query: str) -> np.ndarray:
        if self._live_embeddings:
            live = self.llm.embed_texts([query])
            if live:
                arr = np.array(live[0], dtype=np.float32)
                norm = np.linalg.norm(arr)
                return arr / norm if norm > 0 else arr
        return _local_vector(query)

    def retrieve(self, query: str, user_role: str, top_k: int = 3) -> dict:
        # STEP 1: PRE-RETRIEVAL RBAC FILTER (Restricted docs never enter the candidate pool!)
        authorized = [d for d in self.docs if user_role in d["allowed_readers"]]
        hidden_count = len(self.docs) - len(authorized)

        if not authorized:
            return {"results": [], "rbac_hidden_docs": hidden_count, "embedding_mode": "none"}

        # STEP 2: DENSE VECTOR SEARCH
        q_vec = self._embed_query(query)
        vec_scores = [(i, float(np.dot(q_vec, self._vectors[d["doc_id"]]))) for i, d in enumerate(authorized)]
        vec_ranked = sorted(vec_scores, key=lambda x: x[1], reverse=True)
        vec_rank = {i: r + 1 for r, (i, _) in enumerate(vec_ranked)}
        vec_map = dict(vec_scores)

        # STEP 3: SPARSE BM25 KEYWORD SEARCH
        corpus = [_tokenize_bm25(f"{d['title']} {d['text']}") for d in authorized]
        bm25 = BM25Okapi(corpus)
        q_toks = _tokenize_bm25(query)
        raw_bm25 = bm25.get_scores(q_toks) if q_toks else np.zeros(len(authorized))
        bm25_ranked = sorted(enumerate(raw_bm25), key=lambda x: x[1], reverse=True)
        bm25_rank = {i: r + 1 for r, (i, _) in enumerate(bm25_ranked)}

        # STEP 4: RECIPROCAL RANK FUSION (RRF, k=60)
        fused = []
        for i, d in enumerate(authorized):
            b_val = float(raw_bm25[i])
            rrf = (1.0 / (60 + vec_rank[i])) + ((1.0 / (60 + bm25_rank[i])) if b_val > 0 else 0.0)
            fused.append({
                "doc_id": d["doc_id"],
                "title": d["title"],
                "collection": d["collection"],
                "allowed_readers": d["allowed_readers"],
                "text": d["text"],
                "vector_score": round(vec_map[i], 4),
                "bm25_score": round(b_val, 4),
                "rrf_score": round(rrf, 5),
            })

        fused.sort(key=lambda x: x["rrf_score"], reverse=True)
        return {
            "results": fused[:top_k],
            "rbac_hidden_docs": hidden_count,
            "embedding_mode": "gemini-embedding-001" if self._live_embeddings else "local-vector-fallback",
        }

    def answer_question(self, query: str, user_role: str) -> dict:
        ret = self.retrieve(query, user_role=user_role, top_k=3)
        hits = ret["results"]

        context_xml = "\n\n".join(
            f'<document id="{h["doc_id"]}" collection="{h["collection"]}">\n{h["text"]}\n</document>'
            for h in hits
        )
        system_instruction = (
            "You are the OpsPilot Knowledge Base (KB) Specialist Agent.\n"
            "STRICT RULES:\n"
            "1. Answer ONLY using facts explicitly inside <retrieved_sop>.\n"
            "2. Cite exact document IDs in brackets, e.g. [SOP-SKU-VALVES].\n"
            "3. STRICT ABSTENTION: If <retrieved_sop> does not contain the answer (e.g. restricted "
            "admin documents hidden by RBAC or unknown topics), reply clearly: "
            "'I do not have authorized access to information answering this in your role scope.' "
            "NEVER invent figures."
        )
        user_prompt = f"<retrieved_sop>\n{context_xml}\n</retrieved_sop>\n\n<user_query>\n{query}\n</user_query>"

        llm_res = self.llm.call_smart(system_instruction=system_instruction, user_input=user_prompt)
        return {
            "answer": llm_res.text,
            "retrieved_docs": hits,
            "rbac_hidden_docs": ret["rbac_hidden_docs"],
            "embedding_mode": ret["embedding_mode"],
            "llm_metrics": llm_res.to_dict(),
        }
