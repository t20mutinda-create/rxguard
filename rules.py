"""RxGuard deterministic pharmacology rule engine.

This module contains NO LLM calls. It takes structured medication data
(extracted by a cheap model in pipeline.py) plus lab values, and applies a
deterministic set of pharmacology safety rules:

  1. Brand -> generic mapping and combination-drug expansion
     (e.g. Percocet -> oxycodone 5 mg + acetaminophen 325 mg per tablet).
  2. Maximum daily dose checks (aggregated across brand + generic duplicates).
  3. Major drug-drug interaction pairs.
  4. Renal / lab contraindications (eGFR and potassium thresholds).

Drug-name matching uses rapidfuzz with a threshold of >= 82 so that common
typos and paraphrases (e.g. "metforminn", "Motrine") still resolve correctly.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from rapidfuzz import fuzz, process

FUZZ_THRESHOLD = 82

# ---------------------------------------------------------------------------
# 1a. Brand -> generic map (plus common abbreviations)
# ---------------------------------------------------------------------------
BRAND_MAP: dict[str, str] = {
    # analgesics / NSAIDs
    "tylenol": "acetaminophen",
    "apap": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "aleve": "naproxen",
    "asa": "aspirin",
    "ecotrin": "aspirin",
    "ultram": "tramadol",
    # anticoagulants / cardio-renal
    "coumadin": "warfarin",
    "jantoven": "warfarin",
    "glucophage": "metformin",
    "norvasc": "amlodipine",
    "lasix": "furosemide",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
    "aldactone": "spironolactone",
    # statins / psych / other
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "zoloft": "sertraline",
    "viagra": "sildenafil",
    "nitrostat": "nitroglycerin",
}

# Combination products: fixed per-tablet composition (generic, default mg).
COMBINATION_MAP: dict[str, list[tuple[str, float]]] = {
    "percocet": [("oxycodone", 5.0), ("acetaminophen", 325.0)],
    "vicodin": [("hydrocodone", 5.0), ("acetaminophen", 325.0)],
    "norco": [("hydrocodone", 10.0), ("acetaminophen", 325.0)],
}

# Generic ingredients the rule engine knows about (used for fuzzy matching).
KNOWN_GENERICS: set[str] = {
    "acetaminophen", "ibuprofen", "naproxen", "aspirin", "tramadol",
    "oxycodone", "hydrocodone", "warfarin", "metformin", "amlodipine",
    "furosemide", "lisinopril", "spironolactone", "atorvastatin",
    "simvastatin", "sertraline", "sildenafil", "nitroglycerin",
    "clarithromycin", "methotrexate", "omeprazole", "pantoprazole",
    "levothyroxine", "gabapentin", "losartan", "metoprolol", "escitalopram",
    "hydrochlorothiazide",
}

_ALL_NAMES: list[str] = sorted(
    set(BRAND_MAP) | set(COMBINATION_MAP) | KNOWN_GENERICS
)

# ---------------------------------------------------------------------------
# 1b. Maximum daily dose rules (mg / day; violation when total is strictly >)
# ---------------------------------------------------------------------------
MAX_DAILY_MG: dict[str, int] = {
    "acetaminophen": 4000,  # hepatotoxicity
    "ibuprofen": 3200,      # GI bleed / renal injury
    "naproxen": 1000,       # GI bleed / renal injury
    "tramadol": 400,        # seizure / serotonin toxicity
    "aspirin": 4000,        # salicylate toxicity
}

# ---------------------------------------------------------------------------
# 1c. Major drug-drug interaction pairs
#    (drug_a, drug_b, reason)  -- order-independent
# ---------------------------------------------------------------------------
INTERACTION_PAIRS: list[tuple[str, str, str]] = [
    ("warfarin", "ibuprofen",
     "Anticoagulant + NSAID: markedly increased risk of GI bleeding."),
    ("warfarin", "naproxen",
     "Anticoagulant + NSAID: markedly increased risk of GI bleeding."),
    ("warfarin", "aspirin",
     "Anticoagulant + antiplatelet NSAID: increased risk of GI bleeding."),
    ("lisinopril", "spironolactone",
     "ACE inhibitor + potassium-sparing diuretic: risk of life-threatening hyperkalemia."),
    ("sertraline", "tramadol",
     "SSRI + tramadol: risk of serotonin syndrome and lowered seizure threshold."),
    ("sildenafil", "nitroglycerin",
     "PDE-5 inhibitor + nitrate: risk of profound refractory hypotension."),
    ("simvastatin", "clarithromycin",
     "Statin + CYP3A4 inhibitor: risk of rhabdomyolysis."),
    ("atorvastatin", "clarithromycin",
     "Statin + CYP3A4 inhibitor: risk of rhabdomyolysis."),
    ("methotrexate", "ibuprofen",
     "NSAID reduces methotrexate clearance: risk of severe myelosuppression/toxicity."),
]

# ---------------------------------------------------------------------------
# 1d. Renal / lab contraindication rules
# ---------------------------------------------------------------------------
EGFR_MIN = 30.0          # contraindicated below this eGFR
POTASSIUM_MAX = 5.0      # contraindicated above this K+

RENAL_CONTRAINDICATED: dict[str, str] = {
    "metformin": "Metformin is contraindicated when eGFR < 30 (risk of lactic acidosis).",
    "ibuprofen": "NSAID (ibuprofen) should be avoided when eGFR < 30 (risk of acute kidney injury).",
    "naproxen": "NSAID (naproxen) should be avoided when eGFR < 30 (risk of acute kidney injury).",
}

HYPERKALEMIA_RISK: dict[str, str] = {
    "lisinopril": "ACE inhibitor with K+ > 5.0 mmol/L: risk of worsening hyperkalemia.",
    "spironolactone": "Potassium-sparing diuretic with K+ > 5.0 mmol/L: risk of severe hyperkalemia.",
}


# ---------------------------------------------------------------------------
# Name normalization / fuzzy resolution
# ---------------------------------------------------------------------------
def _clean(raw: str) -> str:
    s = str(raw).strip().lower()
    s = re.sub(r"[^a-z0-9+\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def resolve_name(raw: str) -> str:
    """Resolve a raw (possibly brand / typo / abbreviation) drug name to a
    canonical generic name using exact maps, then rapidfuzz (threshold 82).

    Returns the cleaned input unchanged when nothing matches well enough.
    """
    key = _clean(raw)
    if not key:
        return key
    if key in COMBINATION_MAP:
        return key
    if key in BRAND_MAP:
        return BRAND_MAP[key]
    if key in KNOWN_GENERICS:
        return key
    best = process.extractOne(key, _ALL_NAMES, scorer=fuzz.WRatio,
                              score_cutoff=FUZZ_THRESHOLD)
    if best is not None:
        matched = best[0]
        if matched in COMBINATION_MAP:
            return matched
        return BRAND_MAP.get(matched, matched)
    return key


def _parse_dose(val: Any) -> list[float] | None:
    """Parse a dose value that may be a number, a numeric string, a
    combination string like '5/325', or None."""
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return [float(val)]
    s = str(val).strip().lower().replace("mg", "").strip()
    if not s:
        return None
    parts = re.split(r"[/\-+,]", s)
    nums: list[float] = []
    for p in parts:
        p = p.strip()
        try:
            nums.append(float(p))
        except ValueError:
            continue
    return nums or None


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(str(val).strip().split()[0])
    except (ValueError, IndexError):
        return None


def _to_int(val: Any, default: int = 3) -> int:
    """Doses per day; PRN without a stated maximum is conservatively counted
    as 3 times/day."""
    if val is None or isinstance(val, bool):
        return default
    try:
        n = float(val)
    except (TypeError, ValueError):
        return default
    if n <= 0 or n != int(n):
        return max(1, int(round(n))) if n > 0 else default
    return int(n)


# ---------------------------------------------------------------------------
# Medication expansion (brands + combinations -> generic components)
# ---------------------------------------------------------------------------
def expand_medications(meds: Iterable[dict]) -> list[dict]:
    """Expand brand names and combination products into canonical generic
    entries: {name, dose_mg, times_per_day, daily_mg}."""
    out: list[dict] = []
    for med in meds or []:
        raw_name = (med or {}).get("name") or ""
        canonical = resolve_name(raw_name)
        dose = _parse_dose((med or {}).get("dose_mg"))
        freq = _to_int((med or {}).get("times_per_day"))

        if canonical in COMBINATION_MAP:
            components = COMBINATION_MAP[canonical]
            for i, (generic, default_mg) in enumerate(components):
                mg = default_mg
                if dose:
                    if len(dose) == len(components):
                        mg = dose[i]
                    elif len(dose) == 1:
                        # A single number: small values are the opioid
                        # component, large values the acetaminophen component.
                        if dose[0] <= 15 and i == 0:
                            mg = dose[0]
                        elif dose[0] > 15 and i == 1:
                            mg = dose[0]
                out.append({"name": generic, "dose_mg": mg,
                            "times_per_day": freq, "daily_mg": mg * freq})
        else:
            mg = dose[0] if dose else None
            out.append({"name": canonical, "dose_mg": mg, "times_per_day": freq,
                        "daily_mg": mg * freq if mg is not None else None})
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def check_patient(meds: list[dict], labs: dict | None) -> list[dict]:
    """Run all deterministic safety rules over one patient's medication list
    and lab values.

    Args:
        meds:  [{"name": str, "dose_mg": number|str|None, "times_per_day": int|None}, ...]
               Brand names, typos and combination products are handled.
        labs:  {"egfr": float|None, "potassium": float|None}

    Returns:
        List of violations, each:
        {"rule_id": str, "severity": str, "type": str, "drugs": [str], "reason": str}
    """
    violations: list[dict] = []
    labs = labs or {}
    expanded = expand_medications(meds or [])
    present = {m["name"] for m in expanded}

    # ---- Rule 2: max daily dose (aggregated across all sources) ----------
    totals: dict[str, float] = {}
    for m in expanded:
        if m["daily_mg"] is not None:
            totals[m["name"]] = totals.get(m["name"], 0.0) + m["daily_mg"]
    for drug, limit in MAX_DAILY_MG.items():
        total = totals.get(drug)
        if total is not None and total > limit:
            violations.append({
                "rule_id": f"MAXDAILY-{drug.upper()}",
                "severity": "major",
                "type": "max_daily_dose",
                "drugs": [drug],
                "reason": (f"{drug} total {total:.0f} mg/day (summed across "
                           f"all brand/generic and combination-product "
                           f"sources) exceeds the maximum daily dose of "
                           f"{limit} mg/day."),
            })

    # ---- Rule 3: drug-drug interactions ----------------------------------
    for i, (a, b, reason) in enumerate(INTERACTION_PAIRS, start=1):
        if a in present and b in present:
            violations.append({
                "rule_id": f"DDI-{i:03d}",
                "severity": "major",
                "type": "drug_interaction",
                "drugs": sorted([a, b]),
                "reason": reason,
            })

    # ---- Rule 4: renal / lab contraindications ---------------------------
    egfr = _to_float(labs.get("egfr"))
    potassium = _to_float(labs.get("potassium"))

    if egfr is not None and egfr < EGFR_MIN:
        for drug, reason in RENAL_CONTRAINDICATED.items():
            if drug in present:
                violations.append({
                    "rule_id": f"RENAL-{drug.upper()}",
                    "severity": "critical",
                    "type": "renal_contraindication",
                    "drugs": [drug],
                    "reason": f"{reason} (eGFR {egfr:g} mL/min/1.73m2).",
                })

    if potassium is not None and potassium > POTASSIUM_MAX:
        for drug, reason in HYPERKALEMIA_RISK.items():
            if drug in present:
                violations.append({
                    "rule_id": f"LABK-{drug.upper()}",
                    "severity": "critical",
                    "type": "lab_contraindication",
                    "drugs": [drug],
                    "reason": f"{reason} (K+ {potassium:g} mmol/L).",
                })

    # Stable, deterministic ordering.
    order = {"renal_contraindication": 0, "lab_contraindication": 1,
             "drug_interaction": 2, "max_daily_dose": 3}
    violations.sort(key=lambda v: (order.get(v["type"], 9), v["rule_id"]))
    return violations
