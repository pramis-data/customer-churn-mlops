# Azure AutoML selection evidence

The 21 June 2026 classification job selected VotingEnsemble (iteration 18) by maximising validation weighted AUC across 20 scored trials. Its score of 0.975548 is distinct from the subsequent 94,669-row test ROC-AUC of 0.975943. Iteration 1 was XGBoost (0.975097). The separate [validation record](../final_model_comparison/09_azure_automl_validation_metrics.csv) identifies the winning child job.

## Evidence and scope

- [Training settings](settings.json) summarise selected fields from the parent job YAML and run JSON. Asset names and versions replace full URIs. The time budget was six hours with 59 minutes per trial and up to two concurrent trials. The parent ran for about 85 minutes. Separate training and validation assets were supplied. The test input and cross-validation count were unset. These settings alone cannot rule out leakage during data preparation.
- [Trial scores](trials.csv) preserve the exported iteration order. The iteration, preprocessor, algorithm, score and training percentage arrays in the parent job tags agreed across both exports. The two ensemble rows had blank preprocessor entries. Training percentages refer to the training asset.
- [Ensemble weights](ensemble.csv) were transcribed in display order from the five Azure ML Studio ensemble detail views. Algorithm names follow the trial labels. Two LightGBM entries share the same displayed preprocessing label. No individual trial IDs were inferred from those labels. XGBoost accounts for 73.33% of the weight, LightGBM 20% and Random Forest 6.67%. Weights describe prediction aggregation and do not measure feature importance.

Run `python -m pytest -q tests/test_azure_training.py` from the repository root to check internal consistency. These summaries omit cloud resource identifiers, credentials, raw inputs and fitted objects. They do not capture all hyperparameters or provide a runnable training job. The tests cannot authenticate the private exports or recreate training.

## Correction to the historical drift audit

The [December audit](../../JOURNAL_AUDIT_2026-12-22.md) cited the [repository export](../drift_monitoring/08_prediction_drift_summary.csv), which records Random Forest validation-to-test prediction PSI of 0.0001434258386548873. A subsequently recovered executed drift notebook displayed 0.000127 and its companion ZIP recorded 0.00012724634775058968 in the file of the same name. Both values have source evidence. The difference exceeds rounding at six decimals. Both fall below the 0.10 screening threshold. The cause remains unresolved without a matched replay of the original scores and bin assignments.

Both exports report synthetic prediction PSI of 6.390620268812589. Only the manual Random Forest was rescored under simulated shift. The Voting Ensemble entry in the repository's model context table provides baseline information only. Historical files remain unchanged.
