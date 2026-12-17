"""
harness/llm_router.py
=====================
Plain-English Purpose:
Single REST adapter to Google AI Studio's `POST /v1beta/interactions` API.
Demonstrates TWO critical Solutions Architect concepts:
  1. Complexity-Based Model Routing (Tenet 1):
     - Tier 1 (`fast` -> `gemini-3.1-flash-lite`): Intent routing, SQL generation,
       Query rewriting, Binary Eval Judge. Sub-second TTFT, lowest cost, high free-tier quota.
     - Tier 2 (`smart` -> `gemini-3.5-flash-lite` / `gemini-3.8-flash`): Grounded RAG
       synthesis, Dashboard Builder schemas, and Multimodal Vision Bill OCR.
  2. Automatic 429 Quota Fallback + Schema Flattening + Unit Economics Telemetry.
"""

import os
import time
import json
import base64
import httpx
from dataclasses import dataclass, asdict
from typing import Optional, Type, Any
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
EMBED_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"

# Reference published paid rates ($ per 1M tokens) to track real enterprise unit economics
MODEL_PRICING = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
}


@dataclass
class LLMCallResult:
    text: str
    complexity_tier: str     # "Tier-1 Fast" or "Tier-2 Smart/Vision"
    model_used: str
    thinking_level: str
    latency_sec: float
    input_tokens: int
    thought_tokens: int
    output_tokens: int
    est_prod_cost_usd: float
    parsed_json: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _inline_json_schema(schema: dict) -> dict:
    """Flattens Pydantic `$defs`/`$ref` so strict JSON schemas work cleanly over REST."""
    defs = schema.get("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = node["$ref"].split("/")[-1]
                return _resolve(defs.get(ref_name, {}))
            return {
                k: _resolve(v)
                for k, v in node.items()
                if k not in ("$defs", "title", "default")
            }
        if isinstance(node, list):
            return [_resolve(i) for i in node]
        return node

    return _resolve(schema)


def _extract_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()

    parts = []

    # Official Gemini Interactions REST format: steps[].content[].text
    for step in data.get("steps", []):
        if not isinstance(step, dict):
            continue
        if step.get("type") in ("thought", "thinking", "user_input"):
            continue
        content = step.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                    parts.append(block["text"])

    # Alternate fallback: outputs[]
    if not parts:
        for item in data.get("outputs", []):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and item.get("text"):
                parts.append(item["text"])
            elif isinstance(item.get("content"), list):
                for block in item["content"]:
                    if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                        parts.append(block["text"])

    return "\n".join(parts).strip()

def _extract_json_block(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if "```" in cleaned:
        for seg in cleaned.split("```"):
            s = seg.strip()
            if s.startswith("json"):
                s = s[4:].strip()
            if s.startswith("{") and s.endswith("}"):
                return s
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class LLMRouter:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.fast_model = os.getenv("GEMINI_FAST_MODEL", "gemini-3.1-flash-lite").strip()
        self.smart_model = os.getenv("GEMINI_SMART_MODEL", "gemini-3.5-flash-lite").strip()
        self.fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash").strip()
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

    def is_live(self) -> bool:
        return bool(self.api_key) and "PASTE_YOUR" not in self.api_key

    def _estimate_cost(self, model_name: str, in_tok: int, thought_tok: int, out_tok: int) -> float:
        in_rate, out_rate = MODEL_PRICING.get(model_name, (0.30, 2.50))
        return round((in_tok / 1_000_000) * in_rate + ((thought_tok + out_tok) / 1_000_000) * out_rate, 6)

    def _post_once(self, model_name: str, base_payload: dict) -> tuple[dict, float]:
        payload = {**base_payload, "model": model_name}
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        last_err = None
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(INTERACTIONS_URL, headers=headers, json=payload)
                latency = round(time.perf_counter() - t0, 3)

                if resp.status_code == 200:
                    return resp.json(), latency

                if resp.status_code == 429:
                    last_err = f"HTTP 429 ({model_name}): {resp.text[:200]}"
                    if "per day" in resp.text.lower():
                        break
                    time.sleep(2.0 * (attempt + 1))
                    continue

                last_err = f"HTTP {resp.status_code} ({model_name}): {resp.text[:250]}"
                break
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.0)
        raise RuntimeError(last_err or f"Request failed for {model_name}")

    def _invoke(
        self,
        complexity_tier: str,
        preferred_model: str,
        system_instruction: str,
        input_payload: Any,
        thinking_level: str,
        response_schema: Optional[Type[BaseModel]] = None,
        max_output_tokens: int = 1200,
    ) -> LLMCallResult:
        if not self.is_live():
            raise RuntimeError(
                "GEMINI_API_KEY is missing in opspilot-studio/.env. Paste your Google AI Studio key and restart."
            )

        base_payload: dict[str, Any] = {
            "system_instruction": system_instruction,
            "input": input_payload,
            "store": False,  # Stateless Zero-Data-Retention posture
            "generation_config": {
                "thinking_level": thinking_level,
                "max_output_tokens": max_output_tokens,
            },
        }

        if response_schema is not None:
            base_payload["response_format"] = {
                "type": "text",
                "mime_type": "application/json",
                "schema": _inline_json_schema(response_schema.model_json_schema()),
            }

        # Deduplicated fallback chain so free-tier quota spikes never crash the live demo
        candidates = []
        for m in [preferred_model, self.smart_model, self.fast_model, self.fallback_model]:
            if m and m not in candidates:
                candidates.append(m)

        used_model = candidates[0]
        data = None
        latency = 0.0
        errors = []

        for cand in candidates:
            try:
                data, latency = self._post_once(cand, base_payload)
                used_model = cand
                break
            except RuntimeError as err:
                err_str = str(err)
                errors.append(err_str)
                # Graceful fallback if strict response_format returns HTTP 400 on a specific model
                if response_schema is not None and "HTTP 400" in err_str:
                    retry_payload = {k: v for k, v in base_payload.items() if k != "response_format"}
                    schema_str = json.dumps(_inline_json_schema(response_schema.model_json_schema()))
                    retry_payload["system_instruction"] = (
                        f"{system_instruction}\n\nRespond ONLY with raw valid JSON matching this schema:\n{schema_str}"
                    )
                    try:
                        data, latency = self._post_once(cand, retry_payload)
                        used_model = cand
                        break
                    except RuntimeError as err2:
                        errors.append(str(err2))
                continue

        if data is None:
            raise RuntimeError("All candidate Gemini models failed: " + " | ".join(errors))

        raw_text = _extract_text(data)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("total_input_tokens", 0) or 0)
        thought_tok = int(usage.get("total_thought_tokens", 0) or 0)
        out_tok = int(usage.get("total_output_tokens", 0) or 0)

        parsed = None
        if response_schema is not None and raw_text:
            clean_json = _extract_json_block(raw_text)
            parsed = response_schema.model_validate_json(clean_json).model_dump()

        return LLMCallResult(
            text=raw_text,
            complexity_tier=complexity_tier,
            model_used=used_model,
            thinking_level=thinking_level,
            latency_sec=latency,
            input_tokens=in_tok,
            thought_tokens=thought_tok,
            output_tokens=out_tok,
            est_prod_cost_usd=self._estimate_cost(used_model, in_tok, thought_tok, out_tok),
            parsed_json=parsed,
        )

    def call_fast(
        self,
        system_instruction: str,
        user_input: str,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> LLMCallResult:
        """Tier 1 Fast Model: Master Router, SQL Generator, Query Rewriter, Binary Eval Judge."""
        return self._invoke(
            complexity_tier="Tier-1 Fast",
            preferred_model=self.fast_model,
            system_instruction=system_instruction,
            input_payload=user_input,
            thinking_level="low",
            response_schema=response_schema,
            max_output_tokens=900,
        )

    def call_smart(
        self,
        system_instruction: str,
        user_input: str,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> LLMCallResult:
        """Tier 2 Smart Model: Cited KB RAG Synthesis & Structured Dashboard/Alarm Specs."""
        return self._invoke(
            complexity_tier="Tier-2 Smart",
            preferred_model=self.smart_model,
            system_instruction=system_instruction,
            input_payload=user_input,
            thinking_level="medium",
            response_schema=response_schema,
            max_output_tokens=1400,
        )

    def call_vision_extractor(
        self,
        system_instruction: str,
        prompt_text: str,
        image_bytes: bytes,
        mime_type: str,
        response_schema: Type[BaseModel],
    ) -> LLMCallResult:
        """
        Multimodal Vision Extractor (Gemini Interactions API):
        Sends text prompt + base64-encoded utility/vendor bill image to extract structured cost fields.
        """
        b64_img = base64.b64encode(image_bytes).decode("utf-8")
        multimodal_input = [
            {"type": "text", "text": prompt_text},
            {"type": "image", "data": b64_img, "mime_type": mime_type},
        ]
        return self._invoke(
            complexity_tier="Tier-2 Vision",
            preferred_model=self.smart_model,
            system_instruction=system_instruction,
            input_payload=multimodal_input,
            thinking_level="low",
            response_schema=response_schema,
            max_output_tokens=1000,
        )

    def embed_texts(self, texts: list[str]) -> Optional[list[list[float]]]:
        """Optional Gemini Embeddings with clean local fallback if throttled."""
        if not self.is_live() or not texts:
            return None
        url = EMBED_URL_TEMPLATE.format(model=self.embedding_model)
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        vectors = []
        try:
            with httpx.Client(timeout=20.0) as client:
                for txt in texts:
                    resp = client.post(url, headers=headers, json={"content": {"parts": [{"text": txt}]}})
                    if resp.status_code != 200:
                        return None
                    vals = resp.json().get("embedding", {}).get("values")
                    if not vals:
                        return None
                    vectors.append(vals)
            return vectors
        except Exception:
            return None
