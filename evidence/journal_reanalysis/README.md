# Source-to-table evidence map (22 December 2026)

Final 94,669-row archive: `evidence/final_model_comparison/12_final_test_prediction_evidence.csv` (Git blob `ab325799893401708b1db484b37eb0150c1a18fb`). This reconciliation supersedes earlier derived profit and ci-summary values; original versions remain recoverable in Git history.

- Test classification/AUC/AP: `final_prediction_audit.json`, `../final_model_comparison/11_final_same_test_comparison.csv` and the archived test probabilities.
- Calibration Brier/ECE: `final_prediction_audit.json`; retrospective, not prospective reliability.
- Scenario profit/threshold tables and profit curve data: `../profit_evaluation/02_profit_by_threshold.csv`, `03_optimal_thresholds_by_scenario.csv`, `04_selected_threshold_test_results.csv`, `05_default_vs_profit_aware_threshold.csv`, `06_robust_threshold_ranges.csv`, `09_recommended_business_thresholds.csv`.
- SHAP: `../explainability/automl_voting_ensemble/` (100 validation cases, 40 background samples).
- Controlled synthetic drift: `../drift_monitoring/` (Random Forest only).
- Reproduced predictive bootstrap intervals (reconstructed method, RF seed 42 and ensemble seed 43; see scripts/reproduce_predictive_bootstrap.py): `../final_model_comparison/16_bootstrap_confidence_intervals.csv`.
- Recomputed paired errors: `../final_model_comparison/17_paired_error_comparison.csv`.
- Historic tests: `../../test-results/pytest-results.xml` (15 cases, June 2026); workflow `https://github.com/pramis-data/customer-churn-mlops/actions/runs/29090286266` succeeded 10 July 2026. The merged 20-test and full-archive replay also passed on 22 December 2026 ([run 51093049915](https://github.com/pramis-data/customer-churn-mlops/actions/runs/51093049915)); see the new release-candidate audit for the separate replay and expanded gates.
- Azure registered model `automl-riyadh-safe-v3-rai:1`; parent `automl-riyadh-safe-v3-rai-01`; child `automl-riyadh-safe-v3-rai-01_18`.

## Limitations
Random partitions are not a temporal holdout; all threshold-selection diagnostics reuse already-inspected test predictions; SHAP is sample-limited and non-causal; synthetic drift was applied only to Random Forest. `08_bootstrap_profit_intervals.csv` was regenerated from the final archive with a deterministic, documented xorshift32 index bootstrap (300 draws; seed 42); see `bootstrap_method.md` and `scripts/reproduce_profit_bootstrap.py`. The old 07 PNG profit figures remain historical and should not be cited as the final manuscript figure: use `profit_expected_reconciled.svg` or plot `02_profit_by_threshold.csv`. All bootstrap profit intervals condition on fixed, post-selected thresholds. A branch is not an immutable release tag. Do not publish a tagged research release without finishing checks.


## Journal release candidate follow-up

- Frozen companion outputs: `recomputed/probability_quality.json`, `recomputed/five_seed_crossfit_summary.csv` (30 rows), and `recomputed/crossfit_fold_details.csv` (150 rows). CI now writes fresh outputs under `test-results/` and compares them to the frozen files, without replacing the tracked source-provenance summary.
- The ensemble original-test context in `../drift_monitoring/09_model_performance_context.csv` is aligned to the archive; the original historical stress results remain unchanged. The stored validation–test Random Forest prediction PSI is 0.0001434258386548873, not 0.000127.
- The RF vs Voting Ensemble top-ten SHAP overlap has eight shared features (80%), calculated from the two saved rankings; the earlier seven-feature comparison used the XGBoost proxy. This does not establish rank stability across cohorts.
- See [the release-candidate audit](../../JOURNAL_AUDIT_2026-12-22.md) for checks, limitations and manuscript corrections. No raw-customer/model rerun or author sign-off is asserted.
