# Temporal validity diagnostics (23 December 2026)

**Status: exploratory author-run diagnostics; temporal validity remains unresolved.**
These results supplement, rather than replace, the independently reconciled 94,669-row archived prediction evaluation in [the journal audit](../../JOURNAL_AUDIT_2026-12-22.md). The two JSON files are the aggregate outputs supplied by the author after running the accompanying scripts on the local dataset. The original raw inputs, individual prediction scores from the new experiments, exact competition label anchors and runtime package versions are not bundled. The repository validates aggregate arithmetic and exercises the scripts on synthetic data; it does not independently replay these two experiments on the full source dataset.

## Candidate-expiry chronology

The source description supplied by the author states that labelled customers' subscriptions expired in March 2017 and the competition test cohort expired in April. Churn is defined as no valid new subscription within 30 days of expiry. The original analysis used the fixed 31 March 2017 extract cutoff. Enforcing that cutoff does not establish that all events were available at an individual's prediction time.

`audit_customer_chronology.py` searches for **distinct candidate** March expiry dates in non-cancel transactions recorded no later than the stated expiry. It considers post-candidate and same-day events only for customers with exactly one candidate date. The candidate is not a confirmed ground-truth label anchor. Dates only, not intraday ordering, are available.

| Diagnostic | Customers |
|---|---:|
| Labelled cohort | 946,686 |
| Labelled churners | 85,147 |
| No candidate March expiry | 932,705 |
| Multiple candidate March expiries | 748 |
| Single candidate March expiry | 13,233 |
| Single candidate earlier than 31 March | 2,826 |
| Single candidate on 31 March | 10,407 |
| Post-candidate transaction by cutoff | 1,053 |
| Post-candidate activity by cutoff | 2,360 |
| Post-candidate transaction OR activity by cutoff | 2,416 |

Among customers with a single earlier candidate, 2,416/2,826 (85.49%) have post-candidate events. Single-candidate coverage is only 1.40% of the labelled cohort; 98.52% have no candidate and 0.08% have multiple. The audit scanned 18,396,362 source log rows and found zero invalid or post-cutoff transaction/log dates **among labelled customers**. The post-candidate counts are a possible timing-overlap signal, not a measured population leakage rate, a causal test, or verified renewal labels. In particular, the potential extension proxy is not the competition's actual definition of renewal.

## Fixed Random Forest cutoff sensitivity

`audit_cutoff_sensitivity.py` compares two new CPU-trained Random Forests on the same labelled cohort, with fixed 17 numeric feature definitions, identical seed-42 stratified random partitions (757,348 train, 94,669 validation, 94,669 test) and the same hyperparameters (150 trees, max depth 14, min leaf 10, sqrt features, balanced_subsample class weighting). Medians are fitted on training data only; all-missing training columns receive zero. The predictor matrix excludes expiry/cancellation, identifiers and mutable profile values. Registration date is assumed to be a dated historical event. Both variants use the same split indices, but the match to the original archived score rows cannot be independently established. This reduced-feature diagnostic is not a retraining of the original 29-feature pipeline or the Azure ensemble.

| Coverage, entire labelled cohort | 28 February | 31 March |
|---|---:|---:|
| Customers with transaction history | 90,385 (9.55%) | 910,234 (96.15%) |
| Customers with activity history | 0 (0%) | 735,748 (77.72%) |
| Customers without transaction or activity history | 856,301 (90.45%) | 8,348 (0.88%) |

| Held-out random test, threshold 0.50 | 28 February | 31 March |
|---|---:|---:|
| Accuracy | 0.731697 | 0.950913 |
| Balanced accuracy | 0.620575 | 0.903649 |
| ROC-AUC | 0.672271 | 0.969215 |
| Average precision | 0.310479 | 0.863928 |
| Precision | 0.164241 | 0.683461 |
| Recall | 0.485083 | 0.846018 |
| F1 | 0.245395 | 0.756101 |
| Log loss | 0.602675 | 0.197845 |
| Brier score | 0.206628 | 0.051843 |
| TN / FP / FN / TP | 65139 / 21016 / 4384 / 4130 | 82819 / 3336 / 1311 / 7203 |

The test prevalence is 8,514/94,669 (8.99%); an all-renewal classifier has 91.01% accuracy, so accuracy must not be interpreted alone. March minus February ROC-AUC is 0.296943; AP increases by 0.553448. These differences mix availability of historical predictors, extraction-window changes and possible post-anchor information. The February cutoff contains no listening records and much less transaction history. It is a conservative pre-March diagnostic, not independently validated point-in-time ground truth, and the performance difference is not an estimate of leakage attributable to any one factor. Neither model establishes prospective generalisation, deployment readiness, or intervention effects.

## Reproduction and evidence boundary

Install repository requirements and privately obtain the original competition files through the authorised source. Do not commit or share the raw CSVs, identifiers, customer-level features, individual scores or executed notebooks containing them. Run from repository root using a new output directory (the scripts refuse to overwrite existing reports):

```bash
python -m pip install -r requirements.txt
python scripts/audit_customer_chronology.py --data-dir /path/to/local/data --output test-results/temporal-replay/customer_chronology_audit.json
python scripts/audit_cutoff_sensitivity.py --data-dir /path/to/local/data --output test-results/temporal-replay/cutoff_sensitivity_audit.json
python -m unittest discover -s tests -p test_temporal_audit.py -v
pytest -q
```

Inputs: `train_data.csv`, `transactions.csv`, `user_logs.csv`; the cutoff experiment also reads `members.csv`. Both scripts scan logs in chunks. The output contains aggregate counts and metrics only. Timing and exact numeric results may depend on local package versions. For independent numerical verification of AUC/AP/log loss/Brier, an authorised local full replay is necessary. No prediction archive from these diagnostic models has been uploaded.

### SHA-256 of supplied artefacts

- `scripts/audit_customer_chronology.py`: `54b68f0ece7b9d70850ab7c3accb3e59ae05c59d5a583ba65142ae36dc137edf`
- `scripts/audit_cutoff_sensitivity.py`: `1ccb1c446609f26ee4dd3badd918051dd6e949c1946f673ae30613e02605b398`
- `customer_chronology_audit.json`: `627db8cec98c963290d262c60e4a3e606b29b45a6fc3ba320a3864f0c5a0e534`
- `cutoff_sensitivity_audit.json`: `fb23ee3d9e1765d5032bb12661455838b63b2e96bba3c29b9b7aea402cba7f7d`

## Release and manuscript implication

Treat the original archived AutoML scores, explanation, monitoring and economic simulations as retrospective evidence only. Explicitly report these diagnostics and their limitations in the manuscript; do not claim fully leakage-free or validated pre-expiry forecasting. Authoritative expiry/label anchors and a correctly aligned independent temporal assessment would be needed for a stronger forecasting claim. Before publishing a journal release, verify manuscript alignment, dataset and derived-evidence redistribution permission, author sign-off and CI on the exact merged commit. The previous archive audit is numerically valid for its frozen inputs; passing CI is not evidence of point-in-time validity.
