# RxGuard Benchmark Results

Charts evaluated: **10** (limited run of 10) — 4 clean / 3 single_violation / 3 multi_factor

Critical Recall = matched ground-truth violations / total ground-truth violations. FPR = unmatched predictions / total predictions (type + overlapping drug must match ground truth).

| Setup                           | Model      |   Critical Recall |   False Positive Rate |   FP / Chart |   Avg Tokens / Chart |   Cost / 100 Charts |   P99 Latency (ms) |   Errors |
|---------------------------------|------------|-------------------|-----------------------|--------------|----------------------|---------------------|--------------------|----------|
| Frontier Baseline (direct LLM)  | nexus      |            100.0% |                  0.0% |            0 |                 1026 |                 n/a |               2255 |        0 |
| Cheap LLM alone (no rules)      | firerouter |            100.0% |                  0.0% |            0 |                 1060 |                 n/a |               7067 |        0 |
| Ours: RxGuard (extract + rules) | auto       |            100.0% |                  0.0% |            0 |                  618 |                 n/a |               1635 |        0 |

Costs estimated from the in-code Fireworks **spot** pricing table (USD per 1M prompt/completion tokens); models absent from that table are shown as n/a.
