# RxGuard

**RxGuard audits unstructured clinical discharge summaries for medication safety errors.**

It pairs a *cheap, fast* Fireworks AI open model (used only to extract structured
medication JSON from free-text notes) with a *deterministic* Python pharmacology
rule engine that verifies:

- **Drug-drug interactions** (e.g. warfarin + NSAID, SSRI + tramadol, statin + clarithromycin)
- **Maximum daily dosing** (e.g. acetaminophen > 4000 mg/day — summed across brand/generic
  and combination-product sources like Tylenol + Percocet)
- **Renal & lab contraindications** (e.g. metformin or NSAIDs when eGFR < 30,
  lisinopril/spironolactone when K+ > 5.0)

Brand names, abbreviations and typos are handled via a brand→generic map and
`rapidfuzz` fuzzy matching (threshold ≥ 82).

## Architecture

```
discharge note ──► cheap LLM extractor (nemotron-lightning-3p5-30b-a3b, temp 0, JSON mode)
                      │  {"medications": [...], "labs": {egfr, potassium}}
                      ▼
                rules.check_patient()   ← deterministic, zero-cost, auditable
                      │
                      ▼
                structured violations [{rule_id, severity, type, drugs, reason}]
```

## Project layout

| File | Purpose |
|---|---|
| `rules.py` | Deterministic pharmacology rule engine (brands, combos, max doses, DDIs, renal/lab rules) |
| `generate_eval.py` | Generates `eval_set.jsonl`: 150 synthetic discharge summaries (50 clean / 50 single-violation / 50 multi-factor, incl. 15 hard typo/brand/abbreviation edge cases) with exact ground truth — no API calls |
| `pipeline.py` | `run_rxguard()` (extract + rules) and `run_direct_llm()` (direct-audit baseline) |
| `benchmark.py` | Runs all 3 setups, computes metrics, writes `results_table.md` |
| `eval_set.jsonl` | Generated evaluation dataset |
| `results_table.md` | Latest benchmark output |

## How to run

```bash
python -m venv .venv && .venv\Scripts\activate     # optional
pip install -r requirements.txt

# 1. Set your Fireworks API key (or export FIREWORKS_API_KEY)
echo FIREWORKS_API_KEY=fw_... > .env

# 2. Generate the eval dataset (free, deterministic, no API calls)
python generate_eval.py

# 3. Smoke-test on 10 charts
python benchmark.py --limit 10

# 4. Full 150-chart run
python benchmark.py
```

The benchmark compares:

1. **Frontier Baseline** — `accounts/fireworks/models/kimi-k3` auditing the raw note directly (chain-of-thought, no rules)
2. **Cheap Model Alone (no rules)** — `accounts/fireworks/models/glm-5p3-flash` direct audit (ablation)
3. **Ours: RxGuard** — `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b` extractor + `rules.py`

Each setup's model can be overridden with `--frontier-model`, `--cheap-model`
and `--ours-model`. This matters if your API key is on a router-only plan: keys
whose plan only includes the Nexus routers get `403` on the specific model IDs
above; in that case pass the router aliases instead, e.g.:

```bash
python benchmark.py --limit 10 --frontier-model nexus --cheap-model firerouter --ours-model auto
```

Metrics: Critical Recall (catch-rate), False Positive Rate, False Positives per chart,
Avg tokens/chart, estimated cost per 100 charts (in-code Fireworks spot pricing table),
and P99 latency.

## Audit Workstation (`frontend/`)

A Vite + React + Tailwind CSS clinical audit cockpit that reads `/results.json`
(schema produced by `make_results.py` into `frontend/public/results.json`).

```bash
python make_results.py            # regenerate frontend/public/results.json

cd frontend
npm install
npm run dev                       # local dev server
npm run build && npm run preview  # production build + preview (serves /results.json)
```

Features: KPI pills (critical recall vs baseline, cost / 100 charts, P99 latency,
savings multiplier), dual recharts comparison strip, filterable case sidebar
(All / Baseline Missed / Multi-Factor / Clean, defaulting to the first Baseline
Missed chart), highlighted discharge notes (drugs, doses, eGFR/K⁺), a
side-by-side baseline-vs-RxGuard diff, and an "Extracted JSON" tab showing the
structured extractor output.

## Results

See [`results_table.md`](results_table.md) for the latest run.

Note: the included `results_table.md` is a `--limit 10` verification run made
with a router-only API key (model aliases `nexus` / `firerouter` / `auto`
instead of the specific model IDs above), so its rows compare routing tiers
rather than the intended kimi / glm / nemotron models. Re-run
`python benchmark.py` with a key that has direct model access for the
definitive comparison.

<!-- RESULTS_TABLE_PLACEHOLDER -->

## Limitations

- **RxGuard only catches the rules encoded in `rules.py`.** The interaction
  pair list, dose ceilings and lab thresholds are a deliberately minimal
  demo formulary. Any hazard outside it (allergies, duplicate therapy beyond
  the mapped drugs, pediatric/geriatric dosing, pregnancy contraindications,
  pharmacogenomics, IV/Topical dosing, etc.) is invisible to RxGuard and will
  be silently passed as "safe".
- **Extraction quality bounds recall.** If the cheap extractor model misses or
  mis-parses a medication, the rule engine cannot audit it.
- The synthetic evaluation set is template-generated; real clinical notes are
  messier, and measured numbers here will not transfer directly to production.
- The pricing table is a hard-coded snapshot and may drift from actual pricing.

**RxGuard is a research/benchmark artifact and does not replace a licensed
pharmacist or an approved clinical decision support system. Do not use it to
make medication decisions for real patients.**
