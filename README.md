# Explainable AutoML Customer-Churn MLOps Project

See the [Azure training evidence](evidence/azure_training/README.md) for the search settings, all 20 validation scores, five ensemble weights and a correction about the two historical Random Forest PSI exports.

## Author and citation

Pramis Adhikari · [ORCID 0009-0000-0557-3172](https://orcid.org/0009-0000-0557-3172)

To cite this software, use [CITATION.cff](CITATION.cff) and include the commit you used.

## Project overview

This repository contains the reproducibility, testing and CI/CD evidence for an MSc Data Science project comparing a manually engineered Random Forest pipeline with an Azure AutoML churn model.

The technical workflow covered:

- customer-level train, validation and test partitioning;
- manual Logistic Regression and Random Forest modelling;
- Azure AutoML comparison;
- same-test evaluation;
- bootstrap confidence intervals and paired error analysis;
- global and local SHAP explanations;
- profit-aware threshold sensitivity analysis;
- observed and simulated drift monitoring;
- automated model-quality checks.

## Final same-test performance

| Metric | Random Forest | Azure AutoML Voting Ensemble |
|---|---:|---:|
| Accuracy | 0.9464 | 0.9701 |
| Balanced accuracy | 0.9013 | 0.8783 |
| Precision for churn | 0.6568 | 0.8852 |
| Recall for churn | 0.8464 | 0.7665 |
| F1 for churn | 0.7396 | 0.8216 |
| ROC-AUC | 0.9654 | 0.9759 |
| Average precision | 0.8426 | 0.8922 |
| Log loss | 0.2303 | 0.0916 |

Azure AutoML produced the stronger overall accuracy, precision, F1, ROC-AUC and average precision. The Random Forest achieved higher recall and balanced accuracy, showing a different operational trade-off.

## Repository structure

```text
customer-churn-mlops/
├── src/                       Reusable validation and monitoring code
├── tests/                     Unit tests and model-quality gates
├── scripts/                   Repository evidence-validation script
├── notebooks/                 Final analytical notebooks
├── evidence/                  Selected dissertation evidence
├── .github/workflows/         GitHub Actions workflow
├── requirements.txt
├── model_card.md
├── config.json.example
└── README.md
```

## Automated quality gates

The workflow verifies archived predictions and saved summaries (not original training or deployment) and checks that:

- required prediction columns exist;
- the target contains only 0 and 1;
- probabilities are complete and lie within 0 and 1;
- the final prediction file contains 94,669 test records;
- ROC-AUC is at least 0.90 for both models;
- average precision is at least 0.70 for both models;
- customer overlap is zero;
- PSI values are non-negative;
- the final comparison contains both models.

The workflow does not retrain on the original 757,348-row training partition. It checks reusable code and frozen evidence so that CI remains fast and reproducible.

## Run locally

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS or Linux:

```bash
source .venv/bin/activate
```

Install and test:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest -q
python scripts/validate_evidence.py
python scripts/verify_journal_release.py
```

## CI/CD workflow

GitHub Actions runs on pushes and pull requests to `main`. It installs Python 3.10, runs the test suite, validates the frozen evidence and uploads the JUnit report and CI summary as an artefact.

## Data governance

Raw customer-level datasets, saved production models, Azure configuration files and secrets are excluded from version control. The repository contains selected aggregate evidence and archived prediction outputs without a customer identifier column. Author confirmation of redistribution permission for existing derived artefacts remains a release gate.

## Important limitations

- Profit estimates are scenario-based sensitivity results, not audited company profit forecasts.
- Profit thresholds were selected using the available final test predictions and require future validation.
- The drift stress test was synthetic and severe; it was not a forecast of real customer behaviour.
- The local drift stress test rescored the Random Forest pipeline. Azure AutoML should be monitored through its isolated scoring environment or deployed endpoint.


The primary AutoML explanation uses model-agnostic permutation SHAP for the complete Voting Ensemble.


## Journal-stage evidence reconciliation (December 2026)

The final 94,669-row test archive is the source of truth: `evidence/final_model_comparison/12_final_test_prediction_evidence.csv` (Git blob `ab325799893401708b1db484b37eb0150c1a18fb`). The current journal reconciliation is documented in `evidence/journal_reanalysis/README.md` and `JOURNAL_RELEASE_CANDIDATE.md`. The audit reproduces final metrics, ECE, Brier, expected-profit thresholds, and 300-draw profit-bootstrap summaries and adds regression tests. GitHub Actions additionally replays five-seed threshold cross-fitting against the full archived test prediction file. These analyses are retrospective and **not** independent validation, live intervention evidence, a new model-training run, or proof of Voting Ensemble robustness under shift.


The release candidate additionally freezes all companion replay outputs, tests every value in the 606-row profit grid against the original score archive, replays the 300-draw fixed-threshold profit bootstrap and all six predictive bootstrap intervals in CI, and distinguishes newly computed scores from historical source-run outputs. See [the journal audit](JOURNAL_AUDIT_2026-12-22.md) and [release candidate](JOURNAL_RELEASE_CANDIDATE.md). The final executed manual comparison notebook, original raw customer assets, ethics/redistribution confirmation and manuscript author sign-off remain author-controlled; do not infer full end-to-end retraining or publication approval.

## Temporal validity diagnostics (23 December 2026)

The original scores above are retrospective archive results, not demonstrated prospective pre-expiry forecasting. A new author-run [chronology and cutoff sensitivity audit](evidence/temporal_audit/README.md) found 2,416 customers with transactions or activity after a single candidate March expiry by the fixed 31 March cutoff; the candidate anchor is not authoritative and coverage is only 1.40% of the labelled cohort. A new 17-feature Random Forest diagnostic has held-out ROC-AUC 0.6723 at the 28 February cutoff versus 0.9692 at 31 March. February has zero listening history and limited transaction history, so this comparison does not isolate leakage. Both diagnostics and their aggregate JSON are preserved, with consistency and synthetic-input tests included in the existing pytest CI. The earlier 29-feature/AutoML archive is unchanged. CI does not re-run the raw-data experiments or establish temporal validity. No customer identifiers or additional row-level data are included in this update. See the audit for local reproduction instructions and release conditions.
