"""Journal-stage regression guards against stale evidence summaries.

These checks use the archived 94,669 predictions as the authority.
They DO NOT claim temporal/external validation, business uplift or deployment.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score
from src.evaluation import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
P = pd.read_csv(EV / "final_model_comparison/12_final_test_prediction_evidence.csv")
Y = P.actual_class.to_numpy()
PAIRS = (("Random Forest", "manual_probability", "manual_test_metrics"),
         ("Azure AutoML selected model", "automl_probability", "automl_test_metrics"))

def test_manuscript_final_metrics_match_primary_scores():
    summary = json.loads((EV / "ci_summary.json").read_text())
    assert len(P) == 94669 and int(Y.sum()) == 8514
    for _, col, key in PAIRS:
        calc = classification_metrics(P.actual_class, P[col])
        for metric in ("accuracy", "roc_auc", "average_precision", "f1_churn", "log_loss", "recall_churn", "precision_churn"):
            assert float(summary[key][metric]) == pytest.approx(calc[metric], abs=1e-10)

def test_primary_confusion_matrices_and_disagreement():
    correct = []
    for _, col, _ in PAIRS:
        hat = (P[col].to_numpy() >= .5).astype(int)
        correct.append(hat == Y)
    conf = [[82389,3766,1308,7206],[85309,846,1988,6526]]
    for j, (_, col, _) in enumerate(PAIRS):
        hat = (P[col].to_numpy() >= .5).astype(int)
        observed = [int(((Y==0)&(hat==0)).sum()),int(((Y==0)&(hat==1)).sum()),
                    int(((Y==1)&(hat==0)).sum()),int(((Y==1)&(hat==1)).sum())]
        assert observed == conf[j] and sum(observed)==94669
    rf_only = int((correct[0] & ~correct[1]).sum())
    auto_only = int((correct[1] & ~correct[0]).sum())
    assert (rf_only,auto_only)==(799,3039)
    assert binomtest(rf_only,rf_only+auto_only,.5).pvalue == pytest.approx(8.354674117486346e-305, rel=1e-6)

def test_calibration_and_paired_brier_are_source_reproducible():
    audit = json.loads((EV / "journal_reanalysis/final_prediction_audit.json").read_text())
    for j, (name,col,_) in enumerate(PAIRS):
        p = P[col].to_numpy()
        assert np.mean((p-Y)**2) == pytest.approx(audit["metrics"][j]["brier_score"], abs=1e-10)
        for bins in (5,10,20):
            ids = np.minimum((p*bins).astype(int), bins-1)
            ece = sum((ids==k).sum()/len(Y)*abs(p[ids==k].mean()-Y[ids==k].mean()) for k in range(bins) if (ids==k).any())
            assert ece == pytest.approx(audit["ece"]["Voting Ensemble" if name.startswith("Azure") else name][str(bins)], abs=1e-10)
    d=(P.manual_probability.to_numpy()-Y)**2-(P.automl_probability.to_numpy()-Y)**2
    ci=[d.mean()-1.96*d.std(ddof=1)/np.sqrt(len(d)),d.mean()+1.96*d.std(ddof=1)/np.sqrt(len(d))]
    assert ci == pytest.approx(audit["brier_normal_approx_interval"], abs=1e-9)

def test_reconciled_profit_grid_matches_predictions():
    assumptions=pd.read_csv(EV / "profit_evaluation/01_profit_assumptions.csv").set_index("scenario")
    opt=pd.read_csv(EV / "profit_evaluation/03_optimal_thresholds_by_scenario.csv")
    grid=pd.read_csv(EV / "profit_evaluation/02_profit_by_threshold.csv")
    assert len(opt)==6 and len(grid)==606
    assert opt[(opt.model=="Azure AutoML selected model")&(opt.scenario=="expected")].iloc[0].net_profit == pytest.approx(100032.5)
    assert opt[(opt.model=="Azure AutoML selected model")&(opt.scenario=="optimistic")].iloc[0].threshold == pytest.approx(.15)
    for row in opt.itertuples():
        col="manual_probability" if row.model=="Random Forest" else "automl_probability"
        contact=P[col].to_numpy()>=row.threshold
        tp=int(((Y==1)&contact).sum());fp=int(((Y==0)&contact).sum())
        sc=assumptions.loc[row.scenario]
        net=tp*sc.intervention_success_rate*sc.retained_customer_value-(tp+fp)*sc.cost_per_contact-fp*sc.false_positive_penalty
        assert row.net_profit==pytest.approx(net,abs=1e-8)
        assert row.true_churners_contacted==tp and row.false_interventions==fp
        candidate=grid[(grid.model==row.model)&(grid.scenario==row.scenario)]
        assert row.net_profit==pytest.approx(candidate.net_profit.max(),abs=1e-8)

def test_model_provenance_is_explicit():
    m=json.loads((EV / "final_model_comparison/28_run_metadata.json").read_text())
    assert m["automl_registered_model"]=="automl-riyadh-safe-v3-rai:1"
    assert m["automl_parent_job"]=="automl-riyadh-safe-v3-rai-01"
    assert m["automl_child_job_name"]=="automl-riyadh-safe-v3-rai-01_18"
    x=json.loads((EV / "explainability/automl_voting_ensemble/11_voting_ensemble_shap_metadata.json").read_text())
    assert x["sample_rows"]==100 and x["background_rows"]==40
