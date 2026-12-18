"""RxGuard benchmark harness.

Runs the eval set across 3 setups and reports:
  - Critical Recall (Catch-Rate)  : % of ground-truth violations detected
  - False Positive Rate           : % of predicted violations that are not in ground truth
  - False Positives per Chart
  - Avg Tokens / Chart            : prompt + completion
  - Est. Cost per 100 Charts      : using the spot pricing table below
  - P99 Latency (ms)

Setups:
  1) Frontier Baseline : kimi-k3 direct audit (no rules)
  2) Cheap LLM alone   : glm-5p3-flash direct audit (no rules)  [ablation]
  3) Ours (RxGuard)    : nemotron-lightning-3p5-30b-a3b extractor + rules.py

Usage:
  python benchmark.py --limit 10     # quick smoke test
  python benchmark.py                # full 150-chart run
"""

from __future__ import annotations

import argparse
import json
import time

from tabulate import tabulate

import pipeline
import rules

EVAL_PATH = "eval_set.jsonl"
RESULTS_PATH = "results_table.md"

# --- Spot pricing table: USD per 1M tokens (prompt, completion) -------------
SPOT_PRICING = {  # $/1M tokens, Fireworks spot pricing (update as needed)
    "accounts/fireworks/models/kimi-k3": (0.60, 2.50),
    "accounts/fireworks/models/glm-5p3-flash": (0.07, 0.25),
    "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b": (0.08, 0.25),
}

FRONTIER_MODEL = "accounts/fireworks/models/kimi-k3"
CHEAP_MODEL = "accounts/fireworks/models/glm-5p3-flash"
RXGUARD_MODEL = "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"


def build_setups(frontier: str, cheap: str, ours: str) -> list[tuple[str, str, object]]:
    return [
        ("Frontier Baseline (direct LLM)", frontier, pipeline.run_direct_llm),
        ("Cheap LLM alone (no rules)", cheap, pipeline.run_direct_llm),
        ("Ours: RxGuard (extract + rules)", ours, pipeline.run_rxguard),
    ]


def canon(name: str) -> str:
    """Canonicalize a drug name (brands/typos -> generic) for scoring."""
    try:
        return rules.resolve_name(name).lower()
    except Exception:
        return str(name).strip().lower()


def violation_matches(pred: dict, exp: dict) -> bool:
    """A predicted violation matches ground truth if the type is identical and
    the involved drug sets overlap (after canonicalization)."""
    if (pred.get("type") or "").strip() != (exp.get("type") or "").strip():
        return False
    p = {canon(d) for d in (pred.get("drugs") or []) if d}
    e = {canon(d) for d in (exp.get("drugs") or []) if d}
    return bool(p & e)


def load_records(limit: int | None) -> list[dict]:
    with open(EVAL_PATH, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return records[:limit] if limit else records


def run_setup(setup_name: str, model: str, fn, records: list[dict]) -> dict:
    n = len(records)
    tp = fp = expected_total = errors = 0
    pt_total = ct_total = 0
    lat_list: list[float] = []
    token_total = 0
    t_start = time.perf_counter()

    for i, rec in enumerate(records, start=1):
        try:
            preds, pt, ct, lat = fn(rec["clinical_note"], model=model)
        except Exception as exc:  # network / API errors: count and continue
            preds, pt, ct, lat = [], 0, 0, 0.0
            errors += 1
            print(f"    [error] {rec['id']}: {type(exc).__name__}: {exc}")
        pt_total += pt
        ct_total += ct
        token_total += pt + ct
        lat_list.append(lat)

        exps = rec["expected_violations"]
        expected_total += len(exps)
        used: set[int] = set()
        matched = 0
        for e in exps:
            for j, p in enumerate(preds):
                if j not in used and violation_matches(p, e):
                    used.add(j)
                    matched += 1
                    break
        tp += matched
        fp += len(preds) - matched

        if i % 10 == 0 or i == n:
            print(f"    {i}/{n} charts done "
                  f"({time.perf_counter() - t_start:.0f}s elapsed)", flush=True)

    wall_s = time.perf_counter() - t_start

    # P99 latency (nearest-rank on successful+failed runs alike)
    lats = sorted(lat_list)
    p99 = lats[min(n - 1, int(round(0.99 * (n - 1))))] if lats else 0.0

    price = SPOT_PRICING.get(model)
    cost_per_100 = (None if price is None else
                    (pt_total * price[0] + ct_total * price[1]) / 1_000_000
                    * (100 / max(n, 1)))

    recall = 100.0 * tp / expected_total if expected_total else 0.0
    total_pred = tp + fp
    fpr = 100.0 * fp / total_pred if total_pred else 0.0

    return {
        "setup": setup_name,
        "model": model.split("/")[-1],
        "n": n,
        "recall_pct": recall,
        "fpr_pct": fpr,
        "fp_per_chart": fp / max(n, 1),
        "avg_tokens": token_total / max(n, 1),
        "cost_per_100": cost_per_100,
        "p99_latency_ms": p99,
        "avg_latency_ms": sum(lat_list) / max(n, 1),
        "errors": errors,
        "tp": tp, "fp": fp, "expected": expected_total,
        "wall_s": wall_s,
    }


def format_table(results: list[dict]) -> str:
    headers = ["Setup", "Model", "Critical Recall", "False Positive Rate",
               "FP / Chart", "Avg Tokens / Chart", "Cost / 100 Charts",
               "P99 Latency (ms)", "Errors"]
    rows = []
    for r in results:
        rows.append([
            r["setup"],
            r["model"],
            f"{r['recall_pct']:.1f}%",
            f"{r['fpr_pct']:.1f}%",
            f"{r['fp_per_chart']:.2f}",
            f"{r['avg_tokens']:.0f}",
            f"${r['cost_per_100']:.2f}" if r["cost_per_100"] is not None else "n/a",
            f"{r['p99_latency_ms']:.0f}",
            r["errors"],
        ])
    return tabulate(rows, headers=headers, tablefmt="github",
                    colalign=("left", "left", "right", "right", "right",
                              "right", "right", "right", "right"))


def main() -> None:
    ap = argparse.ArgumentParser(description="RxGuard benchmark")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only run the first N charts (e.g. --limit 10)")
    ap.add_argument("--eval", type=str, default=None)
    ap.add_argument("--frontier-model", default=FRONTIER_MODEL)
    ap.add_argument("--cheap-model", default=CHEAP_MODEL)
    ap.add_argument("--ours-model", default=RXGUARD_MODEL)
    args = ap.parse_args()

    global EVAL_PATH
    if args.eval:
        EVAL_PATH = args.eval
    setups = build_setups(args.frontier_model, args.cheap_model, args.ours_model)

    records = load_records(args.limit)
    cats = {c: sum(1 for r in records if r["category"] == c)
            for c in ("clean", "single_violation", "multi_factor")}
    print(f"Loaded {len(records)} charts: "
          f"{cats['clean']} clean / {cats['single_violation']} single_violation / "
          f"{cats['multi_factor']} multi_factor")
    print(f"Total ground-truth violations: "
          f"{sum(len(r['expected_violations']) for r in records)}\n")

    results = []
    for setup_name, model, fn in setups:
        print(f"=== {setup_name}  [{model}] ===")
        results.append(run_setup(setup_name, model, fn, records))
        print()

    table = format_table(results)
    print(table)

    md = (
        "# RxGuard Benchmark Results\n\n"
        f"Charts evaluated: **{len(records)}**"
        + (f" (limited run of {args.limit})" if args.limit else "")
        + f" — {cats['clean']} clean / {cats['single_violation']} single_violation / "
        f"{cats['multi_factor']} multi_factor\n\n"
        "Critical Recall = matched ground-truth violations / total ground-truth "
        "violations. FPR = unmatched predictions / total predictions "
        "(type + overlapping drug must match ground truth).\n\n"
        f"{table}\n\n"
        "Costs estimated from the in-code Fireworks **spot** pricing table "
        "(USD per 1M prompt/completion tokens); models absent from that table "
        "are shown as n/a.\n"
    )
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nSaved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
