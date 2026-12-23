import csv
import json
from math import isclose
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
AZURE = EVIDENCE / "azure_training"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_azure_selection_matches_validation_record():
    settings = json.loads((AZURE / "settings.json").read_text(encoding="utf-8"))
    trials = rows(AZURE / "trials.csv")
    record, = rows(EVIDENCE / "final_model_comparison" / "09_azure_automl_validation_metrics.csv")
    assert settings["primaryMetric"] == "AUCWeighted"
    assert settings["trainingData"] != settings["validationData"]
    assert settings["testData"] is None and settings["nCrossValidations"] is None
    assert settings["limitSettings"]["maxTrials"] == len(trials) == 20
    assert [int(t["iteration"]) for t in trials] == list(range(20))
    assert all(0 <= float(t["AUC_weighted"]) <= 1 for t in trials)
    winner = max(trials, key=lambda t: float(t["AUC_weighted"]))
    assert record["evaluation_split"] == "validation"
    assert winner["algorithm"] == record["algorithm"] == "VotingEnsemble"
    assert record["parent_job_name"] == settings["parent_job"]
    child = f'{settings["parent_job"]}_{winner["iteration"]}'
    assert child == settings["best_child"] == record["child_job_name"]
    assert float(winner["AUC_weighted"]) == float(record["roc_auc"])


def test_ensemble_composition():
    members = rows(AZURE / "ensemble.csv")
    assert [int(m["position"]) for m in members] == [1, 2, 3, 4, 5]
    weights = [float(m["weight"]) for m in members]
    assert all(w > 0 for w in weights)
    assert isclose(sum(weights), 1, abs_tol=1e-14, rel_tol=0)
    expected = [
        ("MaxAbsScaler", "LightGBM", 1),
        ("StandardScalerWrapper", "RandomForest", 1),
        ("StandardScalerWrapper", "XGBoostClassifier", 1),
        ("MaxAbsScaler", "XGBoostClassifier", 10),
        ("MaxAbsScaler", "LightGBM", 2),
    ]
    for member, weight, (scaler, model, units) in zip(members, weights, expected):
        assert (member["preprocessor"], member["algorithm"]) == (scaler, model)
        assert isclose(weight, units / 15, abs_tol=1e-14, rel_tol=0)
