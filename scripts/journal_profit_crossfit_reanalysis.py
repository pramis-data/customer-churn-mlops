"""Research reproducibility companion for the AutoML churn manuscript.

Input: final same-test prediction archive from https://github.com/pramis-data/customer-churn-mlops
  evidence/final_model_comparison/12_final_test_prediction_evidence.csv

IMPORTANT: Cross-fitting here is a retrospective threshold-stability diagnostic on
an already-inspected test archive, NOT an independent prospective performance test.
If a genuinely independent validation-prediction file becomes available, provide
--validation-predictions to select a single threshold there and evaluate it on
this original test archive. All financial inputs are assumed, not realised uplift.

Example:
 python AutoML_Journal_Profit_Crossfit_Reanalysis.py \
  --predictions 12_final_test_prediction_evidence.csv \
  --output_dir journal_reanalysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

SEEDS = (42, 73, 101, 2026, 8191)
THRESHOLDS = np.round(np.linspace(0.0, 1.0, 101), 2)
MODEL_COLUMNS = {
    "Random Forest": "manual_probability",
    "Voting Ensemble": "automl_probability",
}
SCENARIOS = {
    "conservative": {"value": 60., "success": 0.10, "contact": 8., "fp_penalty": 1.},
    "expected": {"value": 120., "success": 0.20, "contact": 8., "fp_penalty": 0.5},
    "optimistic": {"value": 180., "success": 0.30, "contact": 8., "fp_penalty": 0.},
}


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"actual_class", *MODEL_COLUMNS.values()}
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or not df["actual_class"].isin([0, 1]).all():
        raise ValueError("actual_class must be non-empty and binary")
    for col in MODEL_COLUMNS.values():
        if (not np.isfinite(df[col].values).all()
                or not df[col].between(0, 1).all()):
            raise ValueError(f"Invalid probabilities in {col}")
    return df


def fold_hash(index: np.ndarray, seed: int) -> np.ndarray:
    """Stable 32-bit integer mixing matching the published analysis implementation."""
    x = (index.astype(np.uint64) + np.uint64(0x9E3779B9)
         + np.uint64(seed - 42)) & np.uint64(0xFFFFFFFF)
    x = ((x ^ (x >> np.uint64(16))) * np.uint64(0x85EBCA6B)) & np.uint64(0xFFFFFFFF)
    x = ((x ^ (x >> np.uint64(13))) * np.uint64(0xC2B2AE35)) & np.uint64(0xFFFFFFFF)
    x = (x ^ (x >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    return (x % np.uint64(5)).astype(np.int8)


def profit_at(y: np.ndarray, p: np.ndarray, threshold: float, scenario: dict) -> dict:
    contact = p >= threshold
    tp = int(np.count_nonzero((y == 1) & contact))
    fp = int(np.count_nonzero((y == 0) & contact))
    customers = tp + fp
    value = tp * scenario["value"] * scenario["success"]
    cost = customers * scenario["contact"] + fp * scenario["fp_penalty"]
    return {"threshold": float(threshold), "true_positives": tp,
            "false_positives": fp, "contacts": customers,
            "estimated_net_gbp": round(float(value - cost), 2)}


def choose_threshold(y: np.ndarray, p: np.ndarray, scenario: dict) -> dict:
    rows = [profit_at(y, p, float(t), scenario) for t in THRESHOLDS]
    # Explicit tie-breaking: larger profit; fewer contacts; larger threshold.
    return sorted(rows, key=lambda x: (-x["estimated_net_gbp"],
                                      x["contacts"], -x["threshold"]))[0]


def probability_quality(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict:
    width_bin = np.minimum((p * bins).astype(int), bins - 1)
    counts = np.bincount(width_bin, minlength=bins)
    sums_p = np.bincount(width_bin, weights=p, minlength=bins)
    sums_y = np.bincount(width_bin, weights=y, minlength=bins)
    valid = counts > 0
    ece = np.sum(counts[valid] / len(y) *
                 np.abs(sums_p[valid] / counts[valid] - sums_y[valid] / counts[valid]))
    return {"brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(log_loss(y, p)), "ece": float(ece),
            "mean_probability": float(np.mean(p)),
            "observed_prevalence": float(np.mean(y))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--validation-predictions", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("journal_reanalysis"))
    args = parser.parse_args()
    df = load_predictions(args.predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    y = df["actual_class"].to_numpy(dtype=np.int8)
    prediction_cols = {name: df[col].to_numpy(dtype=np.float64)
                       for name, col in MODEL_COLUMNS.items()}
    results, folds = [], []
    for model, p in prediction_cols.items():
        for sname, scenario in SCENARIOS.items():
            full = choose_threshold(y, p, scenario)
            fixed = profit_at(y, p, 0.5, scenario)
            for seed in SEEDS:
                f = fold_hash(np.arange(len(y), dtype=np.uint64), seed)
                totals = {"true_positives": 0, "false_positives": 0,
                          "contacts": 0, "estimated_net_gbp": 0.0}
                for j in range(5):
                    train = f != j
                    selected = choose_threshold(y[train], p[train], scenario)
                    held = profit_at(y[~train], p[~train], selected["threshold"], scenario)
                    for key in totals:
                        totals[key] += held[key]
                    folds.append({"model": model, "scenario": sname, "seed": seed,
                                  "fold": j + 1, "selected_threshold": selected["threshold"],
                                  **{k: v for k, v in held.items() if k != "threshold"}})
                results.append({"model": model, "scenario": sname, "seed": seed,
                                "n": len(y), "same_test_optimised_threshold": full["threshold"],
                                "same_test_optimised_gbp": full["estimated_net_gbp"],
                                "fixed_0_5_gbp": fixed["estimated_net_gbp"],
                                "crossfit_gbp": round(totals["estimated_net_gbp"], 2),
                                "crossfit_contacts": totals["contacts"],
                                "crossfit_true_positives": totals["true_positives"],
                                "crossfit_false_positives": totals["false_positives"]})
    pd.DataFrame(results).to_csv(args.output_dir / "five_seed_crossfit_summary.csv", index=False)
    pd.DataFrame(folds).to_csv(args.output_dir / "crossfit_fold_details.csv", index=False)
    calibration = {model: probability_quality(y, p)
                   for model, p in prediction_cols.items()}
    with open(args.output_dir / "probability_quality.json", "w", encoding="utf-8") as fh:
        json.dump({"n": len(y), "source": str(args.predictions),
                   "models": calibration}, fh, indent=2)
    if args.validation_predictions is not None:
        val = load_predictions(args.validation_predictions)
        vy = val["actual_class"].to_numpy(dtype=np.int8)
        independent_rows = []
        for model, col in MODEL_COLUMNS.items():
            vp = val[col].to_numpy(dtype=np.float64)
            for sname, scenario in SCENARIOS.items():
                chosen = choose_threshold(vy, vp, scenario)
                test_result = profit_at(y, prediction_cols[model], chosen["threshold"], scenario)
                independent_rows.append({"model": model, "scenario": sname,
                                         "selection_split": "validation", "evaluation_split": "test",
                                         "validation_selected_threshold": chosen["threshold"],
                                         **{k: v for k, v in test_result.items() if k != "threshold"}})
        pd.DataFrame(independent_rows).to_csv(args.output_dir / "validation_selected_test_results.csv", index=False)
    print("Saved retrospective cross-fitting and probability-quality analyses to", args.output_dir)
    print("IMPORTANT: Crossfit uses the previously evaluated test archive; no external validation claimed.")


if __name__ == "__main__":
    main()