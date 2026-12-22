# Final journal release-candidate audit — 22 December 2026

**Status:** archive-level reproduction passed; release candidate only, not a published/tagged release or author sign-off.

## Independent replay
Input: final test CSV, Git blob `ab325799893401708b1db484b37eb0150c1a18fb` (4,222,067 bytes; 94,669 observations, 8,514 positives). Retrieved from prior main commit `ba3b4517024732c2f0443ca9011ac9d173ee1746` and verified byte-for-byte by Git blob hash. Replayed with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0; expanded local suite: 21 passed. The previous main CI run [51093049915](https://github.com/pramis-data/customer-churn-mlops/actions/runs/51093049915) passed (20 tests and full-score crossfit). Expanded CI is to be checked on the candidate commit.

| Quantity | RF | Registered Voting Ensemble |
|---|---:|---:|
| Accuracy | 0.9464027295 | 0.9700641181 |
| Balanced accuracy | 0.9013293845 | 0.8783413601 |
| Churn precision | 0.6567626686 | 0.8852414542 |
| Churn recall | 0.8463706836 | 0.7665022316 |
| Churn F1 | 0.7396079236 | 0.8216039280 |
| ROC-AUC | 0.9654362142 | 0.9759427954 |
| Average precision | 0.8426263905 | 0.8921715833 |
| Log loss | 0.2303287913 | 0.0916335548 |
| Brier | 0.0587994453 | 0.0237965789 |
| ECE (10 equal-width bins) | 0.1395540041 | 0.0069142242 |
| TN, FP, FN, TP | 82389, 3766, 1308, 7206 | 85309, 846, 1988, 6526 |

The exact paired error result (799 RF-only correct; 3039 ensemble-only correct; p ≈ 8.35e-305) and paired Brier difference / normal-approximation interval also reproduce. Stored binary labels agree with threshold 0.50.

## Economic replay — retrospective only
Every numeric field of all 606 grid rows and all derived optima, selected-threshold, default comparison, near-optimal-range and recommended-model summaries matched archive arithmetic. All six fixed-threshold 300-resample profit bootstrap rows reproduced; for ensemble expected scenario, interval £97,365.1875–£102,471.3375.

| Model/scenario | Same-archive optimum | Crossfit mean | Across-repeat range | Selected fold thresholds |
|---|---:|---:|---:|---:|
| RF expected | £93,011.50 @ 0.64 | £92,778.10 | £92,675–£92,813 | 0.64–0.67 |
| Ensemble expected | £100,032.50 @ 0.33 | £99,967.00 | £99,951–£99,989.50 | 0.32–0.33 |
| RF optimistic | £302,218 @ 0.53 | £301,909.20 | £301,744–£302,020 | 0.51–0.56 |
| Ensemble optimistic | £317,098 @ 0.15 | £316,925.60 | £316,764–£317,098 | 0.14–0.17 |

Five seeds, five folds each, both models and all three scenarios: 30 repeat summaries and 150 held-fold rows now frozen. Profit is hypothetical; thresholds are post-selected and uncertainty intervals condition on the fixed threshold and scenario.

## Additional corrections
- Original-test ensemble drift-context values were stale; replaced by the final score archive's baseline only. Historical RF shift rows were not modified; no ensemble shift rescore exists.
- RF and registered-ensemble top-ten SHAP lists intersect at eight features, not seven (the proxy-model comparison). The 100-case ensemble reconstruction was checked from its saved probabilities; this is not a rerun of Azure SHAP or proof of explanation stability.
- CI now preserves the tracked source summary and writes newly calculated summaries to separate artifacts, replays the profit bootstrap and compares every crossfit output and the full profit grid to frozen evidence.
- Historical notebook outputs and old figures are explicitly marked superseded where applicable. Original executed manual model-comparison notebook remains missing.

## Latest manuscript cross-check and gates
The reconciled 22 December manuscript's Tables 3–6 numerical claims agree with the archived-score replay to displayed rounding. Tables 1–2 are consistent with saved aggregate partition and validation summaries, not independently reconstructed. Table 7 RF synthetic shift agrees with saved stress-run metrics, but the underlying perturbed predictions/features are not included. Section 5.5 states validation-to-test prediction PSI 0.000127; the saved RF evidence records **0.0001434258386548873** (round to 0.000143 or 0.0001). Correct the manuscript; do not change historic drift evidence to force agreement with the paper. Update the manuscript's release URL, commit and test count only after the candidate is merged, verified and formally released. The six predictive bootstrap interval rows also reproduce to floating-point precision using an independently reconstructed procedure: 300 IID n-out-of-n row-index draws with NumPy default_rng, seed 42 (RF) and 43 (ensemble), linear 2.5/50/97.5th percentiles, and fixed threshold 0.50. See scripts/reproduce_predictive_bootstrap.py. Original executed code remains unavailable; this is numerical reproduction, not recovered source provenance. Validation stage, overlap, feature drift, synthetic shift and model lineage remain supported by exported aggregates/metadata only; original raw features, identifiers, predictions on validation/drifted data and model registry assets were not independently inspected. The primary score CSV has no customer-ID column, so original row alignment is not independently auditable from it.

Author must still confirm source data redistribution terms, retrieve the original executed notebook and raw/model assets if claiming full reproduction, review authorship/ethics/funding/AI declarations and journal format, and approve the exact release. External/temporal validation, prospective campaign impact and ensemble drift are untested. No tag was created by this audit.
