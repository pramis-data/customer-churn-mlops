# Journal evidence package — release candidate (22 December 2026)

**Not yet a tagged release.** Primary source is `evidence/final_model_comparison/12_final_test_prediction_evidence.csv`, Git blob `ab325799893401708b1db484b37eb0150c1a18fb`, n=94,669 (8,514 observed churners).

## Key reconciliation
- Voting Ensemble: ROC-AUC 0.9759427954, AP 0.8921715833, accuracy 0.9700641181, churn F1 0.8216039280, log loss 0.0916335548.
- Random Forest: ROC-AUC 0.9654362142, AP 0.8426263905, accuracy 0.9464027295, churn F1 0.7396079236.
- Confusion matrices: RF TN 82,389, FP 3,766, FN 1,308, TP 7,206; Voting Ensemble TN 85,309, FP 846, FN 1,988, TP 6,526.
- Brier: RF 0.0587994453, Voting Ensemble 0.0237965789; paired mean difference approximately 0.03500287, normal-approx 95% interval [0.0343260, 0.0356797].
- Ten-bin ECE: RF 0.1395540, Voting Ensemble 0.0069142. This is retrospective descriptive calibration, not future calibration.
- Same-test scenario optima: expected Voting Ensemble threshold 0.33, hypothetical GBP 100,032.50; optimistic 0.15, hypothetical GBP 317,098.00. This is not observed business profit.
- The original manuscript's five-seed five-fold expected-scenario crossfit on the same archived test file has fold-selected thresholds 0.32–0.33; repeat totals GBP 99,951–99,989.50. These are **not** independent confidence intervals.

## Table/figure source mapping
See `evidence/journal_reanalysis/README.md` and `final_prediction_audit.json`. The print-friendly SVG profit figure is `evidence/journal_reanalysis/profit_expected_reconciled.svg`. The older `evidence/profit_evaluation/07_profit_curve_*.png` files should be treated as historical superseded visuals.

## Repeatable procedures
```bash
pip install -r requirements.txt
pytest -q
python scripts/validate_evidence.py
python scripts/journal_profit_crossfit_reanalysis.py --predictions evidence/final_model_comparison/12_final_test_prediction_evidence.csv --output_dir evidence/journal_reanalysis/recomputed
python scripts/reproduce_profit_bootstrap.py evidence/final_model_comparison/12_final_test_prediction_evidence.csv --out evidence/profit_evaluation/08_bootstrap_profit_intervals.csv
```

Original model registration: `automl-riyadh-safe-v3-rai:1`, parent job `automl-riyadh-safe-v3-rai-01`, child job `automl-riyadh-safe-v3-rai-01_18`. SHAP: Voting Ensemble 100 validation cases, 40 background cases. Synthetic perturbation drift tested **Random Forest only**. Random split is not a temporal holdout.

## Immutable release gate
After GitHub CI passes, merge the evidence PR; independently rerun the scripts locally; verify reference/data licensing, authorship and declarations; then use GitHub **Releases → Draft a new release → Choose a tag → Create new tag** targeting the exact merged commit, publishing the release with this note. Cite that exact tag and commit in the journal manuscript. A branch/PR is NOT an immutable release.
