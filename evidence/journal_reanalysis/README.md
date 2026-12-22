# Source-to-table evidence map (22 December 2026)

Final 94,669-row archive: `evidence/final_model_comparison/12_final_test_prediction_evidence.csv` (Git blob `ab325799893401708b1db484b37eb0150c1a18fb`). This reconciliation supersedes earlier derived profit and ci-summary values; original versions remain recoverable in Git history.

- Test classification/AUC/AP: `final_prediction_audit.json`, `../final_model_comparison/11_final_same_test_comparison.csv` and the archived test probabilities.
- Calibration Brier/ECE: `final_prediction_audit.json`; retrospective, not prospective reliability.
- Scenario profit/threshold tables and profit curve data: `../profit_evaluation/02_profit_by_threshold.csv`, `03_optimal_thresholds_by_scenario.csv`, `04_selected_threshold_test_results.csv`, `05_default_vs_profit_aware_threshold.csv`, `06_robust_threshold_ranges.csv`, `09_recommended_business_thresholds.csv`.
- SHAP: `../explainability/automl_voting_ensemble/` (100 validation cases, 40 background samples).
- Controlled synthetic drift: `../drift_monitoring/` (Random Forest only).
- Historic predictive bootstrap intervals: `../final_model_comparison/16_bootstrap_confidence_intervals.csv`.
- Historic paired errors: `../final_model_comparison/17_paired_error_comparison.csv`.
- Historic tests: `../../test-results/pytest-results.xml` (15 cases, June 2026); workflow `https://github.com/pramis-data/customer-churn-mlops/actions/runs/29090286266` succeeded 10 July 2026. New branch CI has not yet been confirmed.
- Azure registered model `automl-riyadh-safe-v3-rai:1`; parent `automl-riyadh-safe-v3-rai-01`; child `automl-riyadh-safe-v3-rai-01_18`.

## Limitations
Random partitions are not a temporal holdout; all threshold-selection diagnostics reuse already-inspected test predictions; SHAP is sample-limited and non-causal; synthetic drift was applied only to Random Forest. `08_bootstrap_profit_intervals.csv` was regenerated from the final archive with a deterministic, documented xorshift32 index bootstrap (300 draws; seed 42); see `bootstrap_method.md` and `scripts/reproduce_profit_bootstrap.py`. The old 07 PNG profit figures remain historical and should not be cited as the final manuscript figure: use `profit_expected_reconciled.svg` or plot `02_profit_by_threshold.csv`. All bootstrap profit intervals condition on fixed, post-selected thresholds. A branch is not an immutable release tag. Do not publish a tagged research release without finishing checks.
