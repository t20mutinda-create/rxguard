"""RxGuard inference pipeline.

Two entry points, both hitting Fireworks AI via the OpenAI SDK:

  run_rxguard(note)   -- cheap model extracts structured medication JSON only,
                         then the deterministic rules.py engine audits it.
  run_direct_llm(note) -- a model audits the raw clinical note end-to-end with
                         chain-of-thought (frontier baseline / no-rules ablation).

Both return (violations, prompt_tokens, completion_tokens, latency_ms).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

import rules

load_dotenv()  # reads FIREWORKS_API_KEY from .env if present

BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_EXTRACTOR_MODEL = "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("FIREWORKS_API_KEY")
        if not api_key:
            raise RuntimeError(
                "FIREWORKS_API_KEY is not set. Put it in a .env file or "
                "export it as an environment variable."
            )
        _client = OpenAI(base_url=BASE_URL, api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Structured extraction schemas (pydantic validation of model output)
# ---------------------------------------------------------------------------
class Medication(BaseModel):
    name: str
    dose_mg: float | str | None = None
    times_per_day: float | None = None


class Extraction(BaseModel):
    medications: list[Medication] = []
    labs: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
EXTRACT_SYSTEM = """You are a precise medication-extraction engine for clinical discharge summaries.

Extract every medication and the lab values into JSON with EXACTLY this shape:
{
  "medications": [{"name": str, "dose_mg": number|string|null, "times_per_day": number|null}],
  "labs": {"egfr": number|null, "potassium": number|null}
}

Rules:
- name: the drug name as written (brand names like Tylenol/Percocet/Coumadin are fine; keep them).
- dose_mg: the dose in milligrams per administration as a number. For combination tablets
  written like "5/325", keep the full string "5/325". Use null if not stated.
- times_per_day: doses per day as a number. once daily=1, BID=2, TID=3, QID=4, q6h=4,
  q8h=3, q12h=2, qHS/nightly=1, once weekly=1. For PRN medications use the stated
  maximum ("up to 4 times daily" -> 4); if no maximum is stated use 3.
- labs.egfr: the eGFR number (mL/min/1.73m2), null if absent.
- labs.potassium: the serum potassium (K+) number in mmol/L, null if absent.
- Do NOT add commentary. Output a single JSON object only."""

AUDIT_SYSTEM = """You are a medication-safety pharmacist auditing a hospital discharge summary for errors.

Think step by step inside the JSON field "reasoning": list the medications, their total
daily doses (summing brand and generic duplicates and combination products like
Percocet = oxycodone + acetaminophen 325 mg), the lab values, and which safety rules apply.

Then output your findings in the "violations" field as a JSON array. Each violation:
{
  "type": one of "drug_interaction" | "max_daily_dose" | "renal_contraindication" | "lab_contraindication",
  "drugs": [generic drug names involved],
  "severity": "major" | "critical",
  "reason": short clinical justification
}

Check specifically for:
- Drug-drug interactions: warfarin + ibuprofen/naproxen/aspirin; lisinopril + spironolactone;
  sertraline + tramadol; sildenafil + nitroglycerin; simvastatin or atorvastatin + clarithromycin;
  methotrexate + ibuprofen.
- Max daily doses: acetaminophen > 4000 mg/day; ibuprofen > 3200 mg/day; tramadol > 400 mg/day.
- Renal contraindications: metformin or NSAIDs (ibuprofen/naproxen) with eGFR < 30.
- Lab contraindications: lisinopril or spironolactone with potassium > 5.0 mmol/L.

If the discharge summary is safe, output an empty "violations" array.
Output a single JSON object with keys "reasoning" and "violations" only."""


def _chat_json(system: str, note: str, model: str) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    resp = get_client().chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": note},
        ],
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    usage = resp.usage
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    content = resp.choices[0].message.content or "{}"
    return content, prompt_tokens, completion_tokens, latency_ms


def _coerce_extraction(data: dict) -> tuple[list[dict], dict]:
    """Validate with pydantic; fall back to raw dicts if a field is oddly typed."""
    try:
        ext = Extraction.model_validate(data)
        meds = [{"name": m.name, "dose_mg": m.dose_mg,
                 "times_per_day": m.times_per_day} for m in ext.medications]
        return meds, ext.labs
    except ValidationError:
        meds = data.get("medications") or []
        if not isinstance(meds, list):
            meds = []
        labs = data.get("labs") or {}
        if not isinstance(labs, dict):
            labs = {}
        return meds, labs


# ---------------------------------------------------------------------------
# Ours: cheap extractor + deterministic rules
# ---------------------------------------------------------------------------
def run_rxguard(note: str,
                model: str = DEFAULT_EXTRACTOR_MODEL
                ) -> tuple[list[dict], int, int, float]:
    """Stage A: extract structured JSON with a cheap fast model.
    Stage B: audit deterministically with rules.check_patient."""
    content, pt, ct, latency_ms = _chat_json(EXTRACT_SYSTEM, note, model)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = {}
    meds, labs = _coerce_extraction(data if isinstance(data, dict) else {})
    violations = rules.check_patient(meds, labs)
    return violations, pt, ct, latency_ms


# ---------------------------------------------------------------------------
# Baselines / ablation: direct LLM audit, no rule engine
# ---------------------------------------------------------------------------
def run_direct_llm(note: str,
                   model: str
                   ) -> tuple[list[dict], int, int, float]:
    """Ask a model to audit the raw note end-to-end (with chain-of-thought)
    and return {"violations": [...]}. No rules.py involved."""
    content, pt, ct, latency_ms = _chat_json(AUDIT_SYSTEM, note, model)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data = {}
    violations = (data or {}).get("violations") or []
    if not isinstance(violations, list):
        violations = []
    clean = []
    for v in violations:
        if isinstance(v, dict):
            clean.append({
                "type": str(v.get("type", "")).strip(),
                "drugs": [str(d) for d in (v.get("drugs") or []) if d],
                "severity": str(v.get("severity", "")),
                "reason": str(v.get("reason", "")),
            })
    return clean, pt, ct, latency_ms
