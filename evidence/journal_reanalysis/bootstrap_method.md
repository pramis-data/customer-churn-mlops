# Fixed-threshold profit bootstrap, reconciled 22 December 2026

Primary prediction source is the 94,669-row final test archive, Git blob `ab325799893401708b1db484b37eb0150c1a18fb`. `08_bootstrap_profit_intervals.csv` was recomputed using 300 nonparametric iid row resamples with a documented deterministic xorshift32 sampler, seed 42. Reproduce using `python scripts/reproduce_profit_bootstrap.py evidence/final_model_comparison/12_final_test_prediction_evidence.csv --out evidence/profit_evaluation/08_bootstrap_profit_intervals.csv`.

The bootstrap **holds each scenario-selected threshold fixed**. It does not account for the threshold search, economic parameter uncertainty, treatment efficacy, temporal dependence or external generalisation. Its 95% intervals are descriptive conditional sampling intervals, not confidence intervals for realised campaign profit. Historical bootstrap outputs remain available through Git history.
