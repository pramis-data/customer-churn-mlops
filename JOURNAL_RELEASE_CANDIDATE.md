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
python scripts/journal_profit_crossfit_reanalysis.py --predictions evidence/final_model_comparison/12_final_test_prediction_evidence.csv --output_dir test-results/journal-replay
python scripts/reproduce_profit_bootstrap.py evidence/final_model_comparison/12_final_test_prediction_evidence.csv --out test-results/profit-bootstrap-replay.csv
python scripts/verify_journal_release.py --replay-dir test-results/journal-replay --bootstrap test-results/profit-bootstrap-replay.csv
python scripts/reproduce_predictive_bootstrap.py evidence/final_model_comparison/12_final_test_prediction_evidence.csv --reference evidence/final_model_comparison/16_bootstrap_confidence_intervals.csv --out test-results/predictive-bootstrap-replay.csv
```

Original model registration: `automl-riyadh-safe-v3-rai:1`, parent job `automl-riyadh-safe-v3-rai-01`, child job `automl-riyadh-safe-v3-rai-01_18`. SHAP: Voting Ensemble 100 validation cases, 40 background cases. Synthetic perturbation drift tested **Random Forest only**. Random split is not a temporal holdout.

## Immutable release gate
A separate complete archive replay and 21-test run passed on 22 December 2026 (see JOURNAL_AUDIT_2026-12-22.md). After the expanded GitHub CI passes, merge the evidence PR; have the author review the replay and original-source/licensing, authorship and declarations; then use GitHub **Releases → Draft a new release → Choose a tag → Create new tag** targeting the exact merged commit, publishing the release with this note. Cite that exact tag and commit in the journal manuscript. A branch/PR is NOT an immutable release.


## Final candidate follow-up
The 606-row grid, six scenario optima, default comparison, near-optimal ranges, recommendations, archived-score classification/calibration, paired error and fixed-threshold profit bootstrap were independently reproduced. All six predictive bootstrap rows additionally match a reconstructed 300-draw default_rng procedure (RF seed 42, ensemble seed 43) to floating-point precision. The RF/ensemble top-ten SHAP overlap is 8/10 (earlier 7/10 was the proxy); the stale ensemble original-test row in the drift context was corrected. The frozen full cross-fit outputs are included. Historical training/validation and shifted data, original executed predictive-bootstrap notebook (numeric reproduction now provided), fitted models and final executed manual comparison notebook are not bundled; the archived summaries are not a new model run. The manuscript's Section 5.5 validation–test prediction PSI must be corrected to 0.0001434258386548873 per the saved drift evidence before publication. Review and update the manuscript's release URL, exact commit and current CI test count after final release; do not represent a candidate branch as an immutable release.

## 23 December 2026 — additional temporal validity gate

The [temporal diagnostics](evidence/temporal_audit/README.md) supplement the archival replay. They expose potential prediction-time overlap: 2,416 customers have activity or transactions after a single candidate expiry, with a single anchor available for only 13,233 of 946,686 labelled customers. A controlled reduced-feature Random Forest comparison gives test ROC-AUC 0.672271 (28 February) and 0.969215 (31 March), but the earlier cutoff has no listening records and much less transaction history. The comparison does not quantify leakage, and the candidate expiry is not an authoritative label anchor. Full prospective temporal validity remains unestablished. The same-archive metrics, explanations, simulated drift and profit analysis remain retrospective only.

Do not publish the earlier draft release as the final journal package. First align the manuscript with this new evidence, confirm distribution permission for existing derived artefacts, review the exact merged commit and its CI, and obtain author sign-off. If prospective claims are retained, a properly anchored independent temporal evaluation is required. Revise the release target and final test count only after those checks; the prior 21-test result is historical.
