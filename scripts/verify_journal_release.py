"""Fail closed on inconsistent journal evidence; never overwrite frozen outputs.

Archive-level verification only. Historical training, drift rescoring, SHAP
generation and raw-customer overlap cannot be rerun without the original assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_validation import validate_prediction_frame
from src.evaluation import classification_metrics
from scripts.journal_profit_crossfit_reanalysis import probability_quality, SCENARIOS

EV = ROOT / "evidence"
ARCHIVE = EV / "final_model_comparison/12_final_test_prediction_evidence.csv"
BLOB = "ab325799893401708b1db484b37eb0150c1a18fb"
MODELS = (
    ("Random Forest", "Random Forest", "manual", "manual_test_metrics"),
    ("Azure AutoML Voting Ensemble", "Azure AutoML selected model", "automl", "automl_test_metrics"),
)

def require(ok, label):
    if not ok:
        raise ValueError(f"Journal evidence mismatch: {label}")

def eq(a, b, label, atol=1e-9):
    if pd.isna(a) and pd.isna(b):
        return
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        require(np.isclose(a, b, rtol=1e-10, atol=atol), f"{label}: {a!r} != {b!r}")
    else:
        require(a == b, f"{label}: {a!r} != {b!r}")

def compare_row(actual, expected, label):
    for key, value in expected.items():
        require(key in actual, f"{label}: missing {key}")
        eq(actual[key], value, f"{label}/{key}")

def load_csv(relative):
    return pd.read_csv(EV / relative)

def read_json(relative):
    return json.loads((EV / relative).read_text())

def one(df, **keys):
    for k, v in keys.items():
        df = df[df[k] == v]
    require(len(df) == 1, f"expected one row for {keys}")
    return df.iloc[0]

def profit_row(y, p, threshold, sc):
    """Independent arithmetic for every cell in the published 101-point grid."""
    selected = p >= threshold
    n = len(y); positives = int(y.sum())
    tp = int(np.sum(selected & (y==1))); fp = int(np.sum(selected & (y==0)))
    contacts = tp+fp; retained = tp*sc.intervention_success_rate
    value = retained*sc.retained_customer_value
    cost = contacts*sc.cost_per_contact; penalty = fp*sc.false_positive_penalty
    fixed = sc.fixed_campaign_cost if contacts else 0.
    total = cost+penalty+fixed; net = value-total
    return dict(sample_size=n,total_churners=positives,customers_contacted=contacts,
        contact_rate=contacts/n,true_churners_contacted=tp,false_interventions=fp,
        missed_churners=positives-tp,true_nonchurners_not_contacted=n-positives-fp,
        campaign_precision=tp/contacts if contacts else np.nan,churn_capture_rate=tp/positives,
        expected_retained_customers=retained,expected_retained_value=value,
        contact_cost=cost,false_positive_cost=penalty,fixed_campaign_cost=fixed,
        total_campaign_cost=total,net_profit=net,roi=net/total if total else np.nan,
        profit_per_contacted_customer=net/contacts if contacts else np.nan,
        profit_per_1000_customers=1000*net/n)

def verify(replay_dir=None, bootstrap_path=None):
    raw = ARCHIVE.read_bytes()
    sha = hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    require(sha == BLOB, "archive Git blob identity")
    p = validate_prediction_frame(pd.read_csv(ARCHIVE))
    y = p.actual_class.to_numpy()
    require(len(y)==94669 and y.sum()==8514, "archive size and prevalence")
    summary = read_json("ci_summary.json")
    audit = read_json("journal_reanalysis/final_prediction_audit.json")
    eq(summary["source_git_blob_sha"], sha, "CI source identity")
    eq(audit["source_git_blob_sha"], sha, "audit source identity")
    comparison = load_csv("final_model_comparison/11_final_same_test_comparison.csv")
    require(len(comparison)==2,"comparison model count")
    drift = load_csv("drift_monitoring/09_model_performance_context.csv")
    correct = []
    results = {}
    for j,(name,profitname,prefix,key) in enumerate(MODELS):
        prob = p[f"{prefix}_probability"].to_numpy()
        hat = (prob >= .5).astype(int)
        require(np.array_equal(hat,p[f"{prefix}_prediction"].to_numpy()),f"{name}: stored labels")
        correct.append(hat==y)
        metrics = classification_metrics(y,prob)
        tn,fp,fn,tp = map(int,confusion_matrix(y,hat,labels=[0,1]).ravel())
        metrics.update(brier_score=brier_score_loss(y,prob),tn=tn,fp=fp,fn=fn,tp=tp)
        compare_row(summary[key],metrics,f"{name} CI summary")
        compare_row(audit["metrics"][j],metrics,f"{name} audit")
        final = dict(metrics); final.pop("brier_score")
        for old,new in (("tn","true_negative"),("fp","false_positive"),("fn","false_negative"),("tp","true_positive")):
            final[new]=final.pop(old)
        final.update(specificity=tn/(tn+fp),f1_weighted=f1_score(y,hat,average="weighted"))
        compare_row(one(comparison,model=name,evaluation_split="test"),final,f"{name} final comparison")
        drift_row=one(drift,model="Random Forest" if j==0 else profitname,condition="original_test")
        compare_row(drift_row,{k:v for k,v in metrics.items() if k in drift_row.index},f"{name} drift baseline")
        eq(drift_row.mean_probability,prob.mean(),f"{name} baseline mean risk")
        eq(drift_row.predicted_churn_rate,hat.mean(),f"{name} baseline positive share")
        label = "Random Forest" if j==0 else "Voting Ensemble"
        for bins in (5,10,20):
            eq(probability_quality(y,prob,bins)["ece"],audit["ece"][label][str(bins)],f"{label} ECE {bins}")
        results[label] = {**metrics, **probability_quality(y,prob)}
    rf_only=int(np.sum(correct[0]&~correct[1])); ve_only=int(np.sum(correct[1]&~correct[0]))
    pair=load_csv("final_model_comparison/17_paired_error_comparison.csv").iloc[0]
    compare_row(pair,dict(manual_only_correct=rf_only,automl_only_correct=ve_only,
        discordant_predictions=rf_only+ve_only),"paired error")
    pval=binomtest(rf_only,rf_only+ve_only,.5).pvalue
    require(np.isclose(pair.two_sided_p_value,pval,rtol=1e-6,atol=0),"paired exact p-value")
    compare_row(audit["paired_error"],dict(rf_only_correct=rf_only,ensemble_only_correct=ve_only),"paired audit")
    d=(p.manual_probability-y)**2-(p.automl_probability-y)**2
    eq(d.mean(),audit["brier_RF_minus_ensemble"],"paired Brier difference")
    for actual,expected in zip(audit["brier_normal_approx_interval"],[d.mean()-1.96*d.std(ddof=1)/np.sqrt(len(d)),d.mean()+1.96*d.std(ddof=1)/np.sqrt(len(d))]):
        eq(actual,expected,"paired Brier interval")
    assumptions=load_csv("profit_evaluation/01_profit_assumptions.csv")
    grid=load_csv("profit_evaluation/02_profit_by_threshold.csv")
    opt=load_csv("profit_evaluation/03_optimal_thresholds_by_scenario.csv")
    selected=load_csv("profit_evaluation/04_selected_threshold_test_results.csv")
    default=load_csv("profit_evaluation/05_default_vs_profit_aware_threshold.csv")
    robust=load_csv("profit_evaluation/06_robust_threshold_ranges.csv")
    recommend=load_csv("profit_evaluation/09_recommended_business_thresholds.csv")
    require(len(grid)==606 and all(len(x)==6 for x in (opt,selected,default,robust)) and len(recommend)==3,"profit table sizes")
    require(set(assumptions.scenario)==set(SCENARIOS) and len(assumptions)==3,"scenario count")
    for sc in assumptions.itertuples():
        compare_row(SCENARIOS[sc.scenario],dict(value=sc.retained_customer_value,success=sc.intervention_success_rate,
            contact=sc.cost_per_contact,fp_penalty=sc.false_positive_penalty),"companion assumptions")
        eq(sc.fixed_campaign_cost,0,"companion fixed cost")
        eq(sc.expected_value_per_true_positive,sc.retained_customer_value*sc.intervention_success_rate,"assumption arithmetic")
        for _,model,prefix,_ in MODELS:
            prob=p[f"{prefix}_probability"].to_numpy()
            g=grid[(grid.model==model)&(grid.scenario==sc.scenario)]
            require(len(g)==101 and set(g.threshold)==set(np.round(np.linspace(0,1,101),2)),"complete unique threshold grid")
            for _,r in g.iterrows():
                compare_row(r,profit_row(y,prob,r.threshold,sc),f"{model}/{sc.scenario}/{r.threshold}")
            best=g.sort_values(["net_profit","customers_contacted","threshold"],ascending=[False,True,False]).iloc[0]
            # Floating-point ties at the all-zero decision are resolved by the higher threshold.
            common=dict(model=model,scenario=sc.scenario)
            o=one(opt,**common); s=one(selected,**common); de=one(default,**common)
            compare_row(o,best.to_dict(),f"optimum {common}")
            compare_row(s,{k:v for k,v in best.items() if k!="evaluation_dataset"},f"selected {common}")
            eq(s.threshold_selection_source,"same_test_exploratory","selection scope")
            if model.startswith("Azure") and sc.scenario in ("expected","optimistic"):
                compare_row(audit["profit"][sc.scenario],best.to_dict(),f"audit optimum {sc.scenario}")
            base=one(g,threshold=.5)
            compare_row(de,dict(default_threshold=.5,selected_threshold=best.threshold,default_net_profit=base.net_profit,
                selected_net_profit=best.net_profit,profit_improvement=best.net_profit-base.net_profit,
                default_customers_contacted=base.customers_contacted,selected_customers_contacted=best.customers_contacted,
                default_churn_capture_rate=base.churn_capture_rate,selected_churn_capture_rate=best.churn_capture_rate),"default comparison")
            near=g[g.net_profit >= (.95*best.net_profit if best.net_profit>0 else best.net_profit)]
            compare_row(one(robust,**common),dict(maximum_net_profit=best.net_profit,near_optimal_threshold_min=near.threshold.min(),
                near_optimal_threshold_max=near.threshold.max(),number_of_near_optimal_thresholds=len(near)),"near-optimal ranges")
        rec=one(recommend,scenario=sc.scenario)
        o=one(opt,model=rec.recommended_model,scenario=sc.scenario)
        eq(o.net_profit,opt[opt.scenario==sc.scenario].net_profit.max(),"scenario best model")
        compare_row(rec,dict(recommended_threshold=o.threshold,expected_net_profit=o.net_profit,customers_contacted=o.customers_contacted,
            contact_rate=o.contact_rate,churn_capture_rate=o.churn_capture_rate,campaign_precision=o.campaign_precision,
            threshold_selection_source="same_test_exploratory"),"recommendation")
    # Stored SHAP sample arithmetic, not a new scoring run.
    shap=load_csv("explainability/automl_voting_ensemble/10_voting_ensemble_shap_prediction_evidence.csv")
    require(len(shap)==100,"SHAP sample size")
    differences=(shap.model_probability-shap.shap_reconstructed_probability).abs()
    require(np.allclose(differences,shap.absolute_difference,rtol=0,atol=2e-16),"SHAP sample reconstruction")
    fidelity=load_csv("explainability/automl_voting_ensemble/04_probability_faithfulness.csv").iloc[0]
    meta=read_json("explainability/automl_voting_ensemble/11_voting_ensemble_shap_metadata.json")
    eq(meta["sample_rows"],len(shap),"SHAP metadata sample")
    eq(meta["background_rows"],40,"SHAP metadata background")
    eq(differences.max(),fidelity.maximum_absolute_difference,"SHAP maximum",atol=2e-16)
    eq(differences.mean(),fidelity.mean_absolute_difference,"SHAP mean",atol=2e-16)
    rf=load_csv("manual_explainability/20_manual_grouped_shap_importance.csv").nlargest(10,"mean_absolute_shap")
    ve=load_csv("explainability/automl_voting_ensemble/05_voting_ensemble_global_shap_importance.csv").nlargest(10,"mean_absolute_shap")
    shared=sorted(set(rf.original_feature)&set(ve.feature))
    overlap=load_csv("manual_explainability/26_manual_automl_shap_overlap.csv").iloc[0]
    compare_row(overlap,dict(manual_top_10=10,automl_top_10=10,shared_top_10=len(shared),
        overlap_percentage=10*len(shared),shared_features=", ".join(shared)),"actual ensemble SHAP overlap")
    require(read_json("final_model_comparison/28_run_metadata.json")["shared_manual_automl_top_features"]==shared,"SHAP metadata overlap")
    if replay_dir:
        for name in ("five_seed_crossfit_summary.csv","crossfit_fold_details.csv","probability_quality.json"):
            saved=EV/"journal_reanalysis/recomputed"/name
            replay=Path(replay_dir)/name
            if name.endswith(".csv"):
                pd.testing.assert_frame_equal(pd.read_csv(saved),pd.read_csv(replay),check_exact=False,check_dtype=False,rtol=1e-10,atol=1e-9)
            else:
                a=json.loads(saved.read_text()); b=json.loads(replay.read_text())
                eq(a["n"],b["n"],"replay rows")
                for model,metrics in a["models"].items(): compare_row(b["models"][model],metrics,f"replay {model}")
    if bootstrap_path:
        pd.testing.assert_frame_equal(load_csv("profit_evaluation/08_bootstrap_profit_intervals.csv"),pd.read_csv(bootstrap_path),
            check_exact=False,check_dtype=False,rtol=1e-10,atol=1e-9)
    return {"archive_git_blob_sha":sha,"archive_rows":len(y),"churners":int(y.sum()),"models":results,
        "profit_grid_rows_verified":len(grid),"crossfit_replayed":bool(replay_dir),"profit_bootstrap_replayed":bool(bootstrap_path),
        "scope":"Archived scores and saved summaries only; no independent raw-data/model rerun, external cohort or realised profit."}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay-dir",type=Path)
    parser.add_argument("--bootstrap",type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.replay_dir,args.bootstrap),indent=2))
