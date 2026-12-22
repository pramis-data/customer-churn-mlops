#!/usr/bin/env python3
"""Reproduce the six fixed-threshold, post-selection profit-bootstrap rows.

The code uses exactly 94,669 archived final test predictions and a deterministic
xorshift32 row-index generator. It does NOT reselect thresholds per replicate,
account for scenario-parameter uncertainty, or validate prospective profit.

python scripts/reproduce_profit_bootstrap.py \
 evidence/final_model_comparison/12_final_test_prediction_evidence.csv \
 --out evidence/profit_evaluation/08_bootstrap_profit_intervals.csv
"""
import argparse
import csv
import math
from pathlib import Path

SCENARIOS = (
    ("Random Forest", "conservative", 1.00, 60.0, 0.10, 8.0, 1.0, "manual_probability"),
    ("Random Forest", "expected", 0.64, 120.0, 0.20, 8.0, 0.5, "manual_probability"),
    ("Random Forest", "optimistic", 0.53, 180.0, 0.30, 8.0, 0.0, "manual_probability"),
    ("Azure AutoML selected model", "conservative", 1.00, 60.0, 0.10, 8.0, 1.0, "automl_probability"),
    ("Azure AutoML selected model", "expected", 0.33, 120.0, 0.20, 8.0, 0.5, "automl_probability"),
    ("Azure AutoML selected model", "optimistic", 0.15, 180.0, 0.30, 8.0, 0.0, "automl_probability"),
)

def quantile(values, p):
    a = sorted(values)
    index = p * (len(a) - 1)
    lo = int(index)
    return a[lo] + (a[min(lo + 1, len(a)-1)] - a[lo]) * (index - lo)

def reanalyse(source):
    with source.open(newline="", encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    if len(data) != 94669:
        raise ValueError("Expected exactly 94,669 test predictions")
    weights = []
    for name, scenario, threshold, value, success, contact, fp_penalty, column in SCENARIOS:
        scores = []
        for r in data:
            y = int(r["actual_class"])
            p = float(r[column])
            scores.append((value * success - contact if y else -contact - fp_penalty) if p >= threshold else 0.0)
        weights.append(scores)
    state = 42
    replicates = [[] for _ in SCENARIOS]
    for repeat in range(300):
        sums = [0.0] * len(SCENARIOS)
        for _ in range(len(data)):
            state ^= (state << 13) & 0xFFFFFFFF
            state ^= state >> 17
            state ^= (state << 5) & 0xFFFFFFFF
            state &= 0xFFFFFFFF
            index = (state * len(data)) // 4294967296
            for j in range(len(SCENARIOS)):
                sums[j] += weights[j][index]
        for j, total in enumerate(sums):
            replicates[j].append(total)
    rows = []
    for j, spec in enumerate(SCENARIOS):
        a = replicates[j]
        rows.append(dict(model=spec[0],scenario=spec[1],threshold=spec[2],
            bootstrap_iterations=300,net_profit_lower_95=quantile(a,.025),
            net_profit_median=quantile(a,.5),net_profit_upper_95=quantile(a,.975),
            probability_profit_positive=sum(x>0 for x in a)/len(a),
            bootstrap_method="xorshift32-index-bootstrap-seed42"))
    return rows

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = reanalyse(a.archive)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} archive-bootstrap rows to {a.out}")
