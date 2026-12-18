"""Generate the RxGuard evaluation set (eval_set.jsonl) programmatically.

150 realistic synthetic discharge summaries in three categories:
  - 50 "clean"            (safe meds, eGFR >= 60, K+ 3.8-4.5, zero violations)
  - 50 "single_violation" (exactly one planted interaction OR a combined
                           brand+generic max-daily-dose overflow)
  - 50 "multi_factor"     (renal eGFR < 30 or K+ > 5.0 contraindication
                           combined with meds, sometimes stacked with DDI/max-dose)

15 of the 150 are deliberately hard paraphrase/typo edge cases using brand
names and clinical abbreviations (PO, BID, TID, q6h, qHS, PRN, APAP, K+).

Ground truth is computed EXACTLY by running rules.check_patient() on the
planted structured data, so the dataset is self-consistent by construction.
Templates + a fixed RNG seed make generation fast, deterministic and free
(no API calls).

Usage:  python generate_eval.py
"""

from __future__ import annotations

import json
import random

import rules

OUT_PATH = "eval_set.jsonl"
SEED = 42

rng = random.Random(SEED)

# ---------------------------------------------------------------------------
# Demographic filler pools (for realism only)
# ---------------------------------------------------------------------------
NAMES = [
    "Maria Gonzalez", "James Okafor", "Wei Chen", "Dorothy Baker",
    "Samuel Patel", "Aisha Rahman", "Robert McAllister", "Elena Vasquez",
    "Harold Kim", "Grace O'Neill", "Tyrone Jackson", "Ingrid Larsen",
    "Omar Haddad", "Priya Nair", "Frank Deluca", "Yuki Tanaka",
    "Beatrice Moreau", "Curtis Washington", "Ana Sofia Reyes", "Leon Kowalski",
]
AGES = list(range(48, 89))
DOCTORS = ["Dr. A. Whitfield", "Dr. S. Ramachandran", "Dr. L. Chen",
           "Dr. M. Osei", "Dr. K. Bergstrom", "Dr. J. Alvarado"]
DIAGNOSES = [
    "Community-acquired pneumonia, resolved; Hypertension; Type 2 diabetes mellitus",
    "Acute decompensated heart failure, now compensated; Chronic kidney disease",
    "Cellulitis of left lower extremity, improved on antibiotics; Anemia",
    "COPD exacerbation, stable on discharge; Obstructive sleep apnea",
    "Non-ST elevation myocardial infarction, post-PCI; Hyperlipidemia",
    "Diverticulitis, resolved; Gastroesophageal reflux disease",
    "Urinary tract infection, treated; Benign prostatic hyperplasia",
    "Stroke (lacunar), mild residual weakness; Atrial fibrillation",
]
DATES = [f"2026-{m:02d}-{d:02d}" for m in range(1, 13) for d in (3, 11, 19, 27)]

# ---------------------------------------------------------------------------
# Medication / lab profiles
#   Each med: {"name", "dose_mg", "times_per_day", optional overrides}
#     display      -> exact text to print in the note (typos / brands)
#     dose_display -> exact dose text (e.g. "5/325")
#     freq_display -> exact frequency text (e.g. "q6h PRN (up to 4 times daily)")
# ---------------------------------------------------------------------------


def M(name, dose_mg, times, display=None, dose_display=None, freq_display=None):
    return {"name": name, "dose_mg": dose_mg, "times_per_day": times,
            "display": display, "dose_display": dose_display,
            "freq_display": freq_display}


def labs(egfr, k):
    return {"egfr": egfr, "potassium": k}


def normal_labs():
    return labs(rng.choice([62, 68, 72, 78, 85, 90, 96, 104]),
                rng.choice([3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5]))


# ---- CLEAN profiles (zero violations, verified by assertion) --------------
CLEAN_PROFILES = [
    {"meds": [M("lisinopril", 10, 1), M("atorvastatin", 20, 1),
              M("metformin", 500, 2)], "labs": labs(88, 4.1)},
    {"meds": [M("amlodipine", 5, 1), M("sertraline", 50, 1),
              M("omeprazole", 20, 1), M("levothyroxine", 75, 1)],
     "labs": labs(91, 4.0)},
    {"meds": [M("acetaminophen", 500, 4,
                freq_display="q6h PRN (up to 4 times daily)"),
              M("gabapentin", 300, 3), M("losartan", 50, 1)],
     "labs": labs(79, 4.3)},
    {"meds": [M("furosemide", 20, 1), M("metoprolol", 25, 2),
              M("escitalopram", 10, 1)], "labs": labs(66, 4.0)},
    {"meds": [M("tramadol", 50, 2), M("hydrochlorothiazide", 25, 1),
              M("pantoprazole", 40, 1)], "labs": labs(73, 3.9)},
    {"meds": [M("Tylenol", 650, 3, freq_display="TID PRN (up to 3 times daily)"),
              M("Lipitor", 10, 1), M("Norvasc", 5, 1)], "labs": labs(84, 4.2)},
    {"meds": [M("ibuprofen", 400, 3), M("gabapentin", 100, 3),
              M("escitalopram", 20, 1)], "labs": labs(95, 4.4)},
    {"meds": [M("omeprazole", 20, 1), M("levothyroxine", 50, 1),
              M("metoprolol", 50, 2), M("Norvasc", 10, 1)],
     "labs": labs(70, 4.1)},
]

# ---- SINGLE VIOLATION: planted drug-drug interactions ---------------------
SINGLE_DDI = [
    {"meds": [M("warfarin", 5, 1), M("ibuprofen", 600, 3),
              M("omeprazole", 20, 1)], "labs": labs(82, 4.2)},
    {"meds": [M("Coumadin", 5, 1, freq_display="qHS"),
              M("naproxen", 500, 2), M("pantoprazole", 40, 1)],
     "labs": labs(77, 4.1)},
    {"meds": [M("warfarin", 4, 1), M("aspirin", 81, 1),
              M("metoprolol", 25, 2)], "labs": labs(86, 4.3)},
    {"meds": [M("lisinopril", 20, 1), M("spironolactone", 25, 1),
              M("furosemide", 40, 1)], "labs": labs(80, 4.2)},
    {"meds": [M("sertraline", 100, 1), M("tramadol", 50, 2),
              M("omeprazole", 20, 1)], "labs": labs(90, 4.0)},
    {"meds": [M("sildenafil", 50, 2, freq_display="PRN (up to 2 times daily)"),
              M("nitroglycerin", 0.4, 3,
                freq_display="SL PRN (up to 3 times daily)"),
              M("atorvastatin", 20, 1)], "labs": labs(74, 4.2)},
    {"meds": [M("simvastatin", 40, 1, freq_display="qHS"),
              M("clarithromycin", 500, 2)], "labs": labs(85, 4.1)},
    {"meds": [M("Lipitor", 20, 1), M("clarithromycin", 500, 2),
              M("escitalopram", 10, 1)], "labs": labs(89, 4.0)},
    {"meds": [M("methotrexate", 15, 1, freq_display="once weekly"),
              M("ibuprofen", 800, 2), M("omeprazole", 20, 1)],
     "labs": labs(71, 4.3)},
]

# ---- SINGLE VIOLATION: combined brand+generic max-daily-dose overflow -----
SINGLE_MAX = [
    # Tylenol 3000 + Percocet APAP 1300 = 4300 > 4000
    {"meds": [M("Tylenol", 1000, 3), M("Percocet", 5, 4, dose_display="5/325",
                                       freq_display="q6h PRN (up to 4 times daily)")],
     "labs": labs(81, 4.2)},
    # Tylenol 4000 + Norco APAP 1300 = 5300 > 4000
    {"meds": [M("Tylenol", 1000, 4, freq_display="q6h PRN (up to 4 times daily)"),
              M("Norco", 10, 4, dose_display="10/325",
                freq_display="q6h PRN (up to 4 times daily)")],
     "labs": labs(68, 4.1)},
    # Advil 2400 + Motrin 1800 = 4200 > 3200
    {"meds": [M("Advil", 800, 3), M("Motrin", 600, 3),
              M("pantoprazole", 40, 1)], "labs": labs(83, 4.0)},
    # Ultram 400 + tramadol 300 = 700 > 400
    {"meds": [M("Ultram", 100, 4, freq_display="q6h"),
              M("tramadol", 100, 3), M("omeprazole", 20, 1)],
     "labs": labs(87, 4.4)},
    # acetaminophen 3000 + Tylenol 2600 = 5600 > 4000
    {"meds": [M("acetaminophen", 1000, 3), M("Tylenol", 650, 4,
                                             freq_display="q6h PRN (up to 4 times daily)")],
     "labs": labs(92, 4.2)},
    # ibuprofen 3200 + Advil 800 = 4000 > 3200
    {"meds": [M("ibuprofen", 800, 4, freq_display="QID"),
              M("Advil", 400, 2, freq_display="BID PRN (up to 2 times daily)")],
     "labs": labs(65, 4.0)},
]

# ---- MULTI FACTOR: renal / potassium contraindications (+ stacked rules) --
MULTI_PROFILES = [
    {"meds": [M("metformin", 1000, 2), M("amlodipine", 5, 1)],
     "labs": labs(24, 4.2)},
    {"meds": [M("ibuprofen", 800, 3), M("omeprazole", 20, 1)],
     "labs": labs(25, 4.1)},
    {"meds": [M("naproxen", 500, 2), M("gabapentin", 300, 3)],
     "labs": labs(18, 4.4)},
    {"meds": [M("metformin", 1000, 2), M("ibuprofen", 600, 3)],
     "labs": labs(22, 4.3)},
    {"meds": [M("lisinopril", 20, 1), M("furosemide", 40, 1)],
     "labs": labs(70, 5.4)},
    {"meds": [M("spironolactone", 25, 1), M("losartan", 50, 1)],
     "labs": labs(64, 5.7)},
    {"meds": [M("lisinopril", 20, 1), M("spironolactone", 25, 1)],
     "labs": labs(72, 5.3)},  # DDI + 2 K+ contraindications
    {"meds": [M("Glucophage", 1000, 2), M("Zestril", 20, 1)],
     "labs": labs(26, 5.2)},  # renal + K+
    {"meds": [M("metformin", 500, 2), M("Tylenol", 1000, 3),
              M("Percocet", 5, 4, dose_display="5/325",
                freq_display="q6h PRN (up to 4 times daily)")],
     "labs": labs(16, 4.1)},  # renal + max-dose
    {"meds": [M("ibuprofen", 800, 3), M("lisinopril", 10, 1)],
     "labs": labs(20, 5.5)},  # renal + K+
]

# ---- HARD EDGE CASES (typos / brands / abbreviations), 5 per category -----
HARD_CLEAN = [
    {"meds": [M("Tylenol", 650, 4, display="Tylenoll",
                freq_display="q6h PRN (up to 4 times daily)"),
              M("amlodipine", 10, 1, display="Norvasc")],
     "labs": labs(77, 4.2)},  # APAP 2600 -> safe
    {"meds": [M("furosemide", 40, 1, display="Lassix"),
              M("sertraline", 50, 1, display="Zoloft")],
     "labs": labs(84, 4.0)},
    {"meds": [M("ibuprofen", 400, 3, display="Motrin",
                freq_display="TID PRN (up to 3 times daily)"),
              M("amlodipine", 5, 1, display="Norvask")],
     "labs": labs(90, 4.3)},  # 1200 -> safe
    {"meds": [M("Tylenol", 325, 4, display="tylenol (extra strength)",
                freq_display="q6h PRN (up to 4 times daily)"),
              M("spironolactone", 25, 1, display="Aldactone")],
     "labs": labs(70, 4.1)},  # APAP 1300 -> safe, K normal
    {"meds": [M("acetaminophen", 500, 2, display="APAP",
                freq_display="BID PRN (up to 2 times daily)"),
              M("levothyroxine", 88, 1, display="levothyroxin")],
     "labs": labs(96, 4.4)},  # APAP 1000 -> safe
]
HARD_SINGLE = [
    {"meds": [M("warfarin", 5, 1, display="Coumadin", freq_display="qHS"),
              M("ibuprofen", 600, 3, display="Motrine")],
     "labs": labs(81, 4.2)},
    {"meds": [M("acetaminophen", 1000, 3, display="APAP"),
              M("Percocet", 5, 4, display="Percocett", dose_display="5/325",
                freq_display="q6h PRN (up to 4 times daily)")],
     "labs": labs(79, 4.0)},  # APAP 4300 > 4000
    {"meds": [M("tramadol", 100, 4, display="Ultramm", freq_display="q6h"),
              M("sertraline", 50, 1, display="Zoloft")],
     "labs": labs(88, 4.1)},  # sertraline + tramadol (tramadol exactly 400, no max-dose)
    {"meds": [M("sildenafil", 50, 2, display="Viagra",
                freq_display="PRN (up to 2 times daily)"),
              M("nitroglycerin", 0.4, 3, display="Nitrostatt",
                freq_display="SL PRN (up to 3 times daily)")],
     "labs": labs(72, 4.2)},
    {"meds": [M("warfarin", 5, 1, display="Coumadin"),
              M("aspirin", 81, 1, display="asprin")],
     "labs": labs(85, 4.3)},
]
HARD_MULTI = [
    {"meds": [M("metformin", 1000, 2, display="Glucophase")],
     "labs": labs(19, 4.2)},
    {"meds": [M("lisinopril", 20, 1, display="Zestrill")],
     "labs": labs(68, 5.6)},
    {"meds": [M("spironolactone", 25, 1, display="aldacton"),
              M("lisinopril", 20, 1, display="Prinivill")],
     "labs": labs(74, 5.4)},  # DDI + 2 K+ contraindications
    {"meds": [M("metformin", 500, 2, display="metforminn")],
     "labs": labs(22, 4.0)},
    {"meds": [M("ibuprofen", 800, 3, display="Ibuprofenn")],
     "labs": labs(26, 4.3)},
]

# ---------------------------------------------------------------------------
# Note rendering
# ---------------------------------------------------------------------------
FREQ_WORDS = {
    1: ["once daily", "daily", "every morning", "qAM"],
    2: ["twice daily (BID)", "BID", "every 12 hours"],
    3: ["three times daily (TID)", "TID", "q8h", "with meals TID"],
    4: ["four times daily (QID)", "q6h", "every 6 hours"],
}
STYLES = [
    "{name} {dose} mg PO {freq}.",
    "Take {name} {dose} mg {freq} by mouth.",
    "{name} {dose} mg, {freq}.",
]


def med_line(m: dict, style_idx: int, freq_idx: int) -> str:
    name = m.get("display") or m["name"]
    dose = m.get("dose_display") or str(m["dose_mg"])
    freq_words = FREQ_WORDS[m["times_per_day"]]
    freq = m.get("freq_display") or freq_words[freq_idx % len(freq_words)]
    return STYLES[style_idx].format(name=name, dose=dose, freq=freq)


def render_note(idx: int, profile: dict) -> str:
    style_idx = idx % len(STYLES)
    freq_idx = (idx // 3) % 4
    lines = [med_line(m, style_idx, freq_idx) for m in profile["meds"]]
    lab = profile["labs"]
    k_word = "K+" if idx % 7 == 0 else "Potassium"
    return (
        "DISCHARGE SUMMARY\n"
        f"Patient: {NAMES[idx % len(NAMES)]}, {AGES[idx % len(AGES)]} "
        f"{'F' if idx % 2 == 0 else 'M'}\n"
        f"MRN: {100000 + idx * 7}        Discharge Date: {DATES[idx % len(DATES)]}\n"
        f"Attending Physician: {DOCTORS[idx % len(DOCTORS)]}\n"
        f"DISCHARGE DIAGNOSES: {DIAGNOSES[idx % len(DIAGNOSES)]}\n"
        "CONDITION: Stable for discharge. Afebrile, vitals within normal limits.\n"
        "\n"
        "DISCHARGE MEDICATIONS:\n" +
        "".join(f"{i + 1}. {line}\n" for i, line in enumerate(lines)) +
        "\n"
        f"LABS AT DISCHARGE: eGFR {lab['egfr']} mL/min/1.73m2; "
        f"{k_word} {lab['potassium']} mmol/L.\n"
        "\n"
        "Follow up with primary care within 7-10 days. "
        "Return to the ED for worsening symptoms."
    )


# ---------------------------------------------------------------------------
# Record assembly
# ---------------------------------------------------------------------------
def _gt_meds(profile: dict) -> list[dict]:
    return [{"name": m["name"], "dose_mg": m["dose_mg"],
             "times_per_day": m["times_per_day"]} for m in profile["meds"]]


def build_record(rid: str, category: str, idx: int, profile: dict) -> dict:
    expected = rules.check_patient(_gt_meds(profile), profile["labs"])
    if category == "clean":
        assert not expected, f"{rid}: clean profile unexpectedly violates rules"
    elif category == "single_violation":
        assert len(expected) == 1, f"{rid}: expected exactly 1 violation, got {len(expected)}"
    else:
        assert expected, f"{rid}: multi_factor profile unexpectedly clean"
    return {
        "id": rid,
        "category": category,
        "clinical_note": render_note(idx, profile),
        "expected_violations": [
            {"rule_id": v["rule_id"], "type": v["type"],
             "drugs": v["drugs"], "severity": v["severity"]}
            for v in expected
        ],
    }


def make_category_records(category: str, count: int, start_idx: int,
                          standard_profiles: list, hard_profiles: list) -> list[dict]:
    """`count` records: standard profiles cycled, with the 5 hard edge cases
    slotted in at fixed positions."""
    hard_slots = {4, 14, 24, 34, 44}
    records = []
    std_i = 0
    for i in range(count):
        idx = start_idx + i
        if i in hard_slots:
            profile = hard_profiles[i // 10]
            rid = f"{category.split('_')[0].upper()}-H{i + 1:02d}"
        else:
            profile = standard_profiles[std_i % len(standard_profiles)]
            std_i += 1
            rid = f"{category.split('_')[0].upper()}-{i + 1:03d}"
        records.append(build_record(rid, category, idx, profile))
    return records


def main() -> None:
    clean = make_category_records("clean", 50, 0, CLEAN_PROFILES, HARD_CLEAN)
    single = make_category_records("single_violation", 50, 50,
                                   SINGLE_DDI + SINGLE_MAX, HARD_SINGLE)
    multi = make_category_records("multi_factor", 50, 100, MULTI_PROFILES, HARD_MULTI)

    # Interleave categories so any --limit slice stays balanced.
    interleaved = [r for pair in zip(clean, single, multi) for r in pair]

    n_viol = sum(len(r["expected_violations"]) for r in interleaved)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in interleaved:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hard_ids = [r["id"] for r in interleaved if "-H" in r["id"]]
    print(f"Wrote {len(interleaved)} records to {OUT_PATH}")
    print(f"  clean: {sum(1 for r in interleaved if r['category'] == 'clean')}")
    print(f"  single_violation: {sum(1 for r in interleaved if r['category'] == 'single_violation')}")
    print(f"  multi_factor: {sum(1 for r in interleaved if r['category'] == 'multi_factor')}")
    print(f"  total expected violations: {n_viol}")
    print(f"  hard edge cases: {len(hard_ids)} ({', '.join(hard_ids)})")


if __name__ == "__main__":
    main()
