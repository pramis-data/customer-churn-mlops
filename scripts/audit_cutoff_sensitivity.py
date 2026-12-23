#!/usr/bin/env python3
"""Retrospective cutoff-sensitivity experiment on the Riyadh churn data.

Compares February 28 and March 31, 2017 using the same original labelled cohort,
deterministic stratified 80/10/10 row split, feature definitions, train-only
median imputation and fixed Random Forest. This is a new, deliberately reduced
feature-set diagnostic, NOT a replay of the original 29-feature Azure model
and NOT an independent prospective or external evaluation.

No membership expiry/cancellation, label-derived features, IDs, or mutable profile
values (city, gender, age) are used as predictors. A historical registration
date is assumed to represent a dated registration event. Missing history may
reflect the dataset's limited extraction window, not no customer activity.
Only aggregate JSON is written. Requires pandas, NumPy and scikit-learn.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

CUTOFFS = ("2017-02-28", "2017-03-31")
MISSING_LOW = np.iinfo(np.int64).min
MISSING_HIGH = np.iinfo(np.int64).max

def dates(x):
    return pd.to_datetime(x.astype("string").str.strip().str.replace(r"\.0$", "", regex=True),
                          format="%Y%m%d", errors="coerce")

def day_number(x):
    return x.to_numpy(dtype="datetime64[D]").astype(np.int64)

def cutoff_number(c):
    return int(np.datetime64(c, "D").astype(np.int64))

def mean_from(sum_, count):
    out = np.full(len(sum_), np.nan, dtype=np.float32)
    np.divide(sum_, count, out=out, where=count > 0, casting="unsafe")
    return out

def read_inputs(data_dir, chunksize):
    paths = {name: data_dir/name for name in
             ("train_data.csv","members.csv","transactions.csv","user_logs.csv")}
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(f"Missing input: {p}")
    labels = pd.read_csv(paths["train_data.csv"], usecols=["msno","is_churn"],
                         dtype={"msno":"string"})
    if labels.msno.isna().any() or labels.msno.duplicated().any() or not labels.is_churn.isin([0,1]).all():
        raise ValueError("Expected unique, non-missing IDs and binary labels")
    # Maintain label-file ordering (original left-joined customer table).
    ids = pd.Index(labels.msno.astype("string"))
    target = labels.is_churn.to_numpy(dtype=np.int8)
    n = len(ids)
    print(f"Label rows: {n:,}; churners: {target.sum():,}",flush=True)

    # Registration date is a dated event only; mutable/snapshot demographics excluded.
    print("Reading registration history...",flush=True)
    reg = np.full(n,MISSING_HIGH,dtype=np.int64)
    for part in pd.read_csv(paths["members.csv"], usecols=["msno","registration_init_time"],
                            dtype={"msno":"string","registration_init_time":"string"},
                            chunksize=chunksize):
        pos=ids.get_indexer(part.msno.str.strip())
        dd=day_number(dates(part.registration_init_time))
        ok=(pos>=0)&(dd!=MISSING_LOW)
        np.minimum.at(reg,pos[ok],dd[ok])
    print("Reading transaction history...",flush=True)
    txcols=["msno","transaction_date","payment_plan_days","plan_list_price","actual_amount_paid","is_auto_renew"]
    tx=pd.read_csv(paths["transactions.csv"],usecols=txcols,dtype={"msno":"string","transaction_date":"string"})
    tx["pos"]=ids.get_indexer(tx.msno.str.strip())
    tx["day"]=day_number(dates(tx.transaction_date))
    tx=tx.loc[(tx.pos>=0)&(tx.day!=MISSING_LOW)].drop(columns=["msno","transaction_date"])
    for col in txcols[2:]:
        tx[col]=pd.to_numeric(tx[col],errors="coerce")
        if col=="is_auto_renew":
            tx.loc[~tx[col].isin([0,1]),col]=np.nan
        else:
            tx.loc[tx[col]<0,col]=np.nan

    # Scan log data once, aggregate both cutoffs; never keep the raw log file in memory.
    names=["num_100","num_unq","total_secs"]
    logs={}
    for c in CUTOFFS:
        logs[c]=dict(count=np.zeros(n,dtype=np.int32),
                     first=np.full(n,MISSING_HIGH,dtype=np.int64),
                     last=np.full(n,MISSING_LOW,dtype=np.int64),
                     sums={k:np.zeros(n,dtype=np.float64) for k in names},
                     valid={k:np.zeros(n,dtype=np.int32) for k in names})
    n_logs=0
    print("Scanning activity logs in chunks...",flush=True)
    for part in pd.read_csv(paths["user_logs.csv"],usecols=["msno","date"]+names,
                            dtype={"msno":"string","date":"string"},chunksize=chunksize):
        n_logs+=len(part)
        pos=ids.get_indexer(part.msno.str.strip())
        dd=day_number(dates(part.date))
        vals={k:pd.to_numeric(part[k],errors="coerce").to_numpy(dtype=float) for k in names}
        for cutoff in CUTOFFS:
            a=logs[cutoff]
            ok=(pos>=0)&(dd!=MISSING_LOW)&(dd<=cutoff_number(cutoff))
            pp,ds=pos[ok],dd[ok]
            np.add.at(a["count"],pp,1)
            np.minimum.at(a["first"],pp,ds)
            np.maximum.at(a["last"],pp,ds)
            for k in names:
                val=vals[k][ok]
                good=np.isfinite(val)&(val>=0)
                np.add.at(a["sums"][k],pp[good],val[good])
                np.add.at(a["valid"][k],pp[good],1)
    print(f"Scanned {n_logs:,} log rows",flush=True)
    # Feature ordering fixed across variants.
    data={}
    coverage={}
    for c in CUTOFFS:
        cd=cutoff_number(c)
        have_reg=(reg!=MISSING_HIGH)&(reg<=cd)
        reg_age=np.full(n,np.nan,dtype=np.float32);reg_age[have_reg]=(cd-reg[have_reg])
        # Aggregate historical transactional fields only; no expiry or cancellation.
        t=tx.loc[tx.day<=cd]
        group=t.groupby("pos")
        ag=group.agg(tx_count=("day","size"),tx_first=("day","min"),tx_last=("day","max"),
                     payment_plan_days_mean=("payment_plan_days","mean"),
                     plan_list_price_mean=("plan_list_price","mean"),
                     actual_amount_paid_mean=("actual_amount_paid","mean"),
                     is_auto_renew_mean=("is_auto_renew","mean")).reindex(np.arange(n))
        have_tx=ag.tx_count.notna().to_numpy()
        a=logs[c];have_log=a["count"]>0
        lastlog=np.full(n,np.nan,dtype=np.float32)
        loghist=np.full(n,np.nan,dtype=np.float32)
        lastlog[have_log]=cd-a["last"][have_log]
        loghist[have_log]=a["last"][have_log]-a["first"][have_log]
        f=pd.DataFrame({
            "registration_available":have_reg.astype(np.float32),
            "membership_age_days":reg_age,
            "has_transaction_history":have_tx.astype(np.float32),
            "tx_count":ag.tx_count.fillna(0).to_numpy(),
            "payment_plan_days_mean":ag.payment_plan_days_mean.to_numpy(),
            "plan_list_price_mean":ag.plan_list_price_mean.to_numpy(),
            "actual_amount_paid_mean":ag.actual_amount_paid_mean.to_numpy(),
            "is_auto_renew_mean":ag.is_auto_renew_mean.to_numpy(),
            "days_since_last_transaction":(cd-ag.tx_last).to_numpy(),
            "transaction_history_days":(ag.tx_last-ag.tx_first).to_numpy(),
            "has_activity_history":have_log.astype(np.float32),
            "log_count":a["count"],
            "num_100_mean_per_record":mean_from(a["sums"]["num_100"],a["valid"]["num_100"]),
            "num_unq_mean_per_record":mean_from(a["sums"]["num_unq"],a["valid"]["num_unq"]),
            "total_secs_mean_per_record":mean_from(a["sums"]["total_secs"],a["valid"]["total_secs"]),
            "days_since_last_activity":lastlog,
            "activity_history_days":loghist
        },dtype=np.float32)
        data[c]=f
        coverage[c]={
            "registration_available_customers":int(have_reg.sum()),
            "transaction_history_customers":int(have_tx.sum()),
            "transaction_rows":int(len(t)),
            "activity_history_customers":int(have_log.sum()),
            "activity_rows":int(a["count"].sum()),
            "customers_without_any_transaction_or_activity_history":int((~have_tx&~have_log).sum())
        }
        print(c,coverage[c],flush=True)
    assert list(data[CUTOFFS[0]].columns)==list(data[CUTOFFS[1]].columns)
    return data,target,coverage,n_logs

def metric(y,p):
    pred=(p>=0.5).astype(np.int8)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":float(accuracy_score(y,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "roc_auc":float(roc_auc_score(y,p)),
            "average_precision":float(average_precision_score(y,p)),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "log_loss":float(log_loss(y,p,labels=[0,1])),
            "brier_score":float(brier_score_loss(y,p)),
            "confusion_matrix":{"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}}

def run(data_dir,chunksize,trees,n_jobs):
    data,y,coverage,n_logs=read_inputs(data_dir,chunksize)
    # Same two-stage stratified random split as original notebook on label-file order.
    tr,tmp=train_test_split(np.arange(len(y)),test_size=.20,random_state=42,stratify=y)
    va,te=train_test_split(tmp,test_size=.50,random_state=42,stratify=y[tmp])
    results={}
    config=dict(n_estimators=trees,max_depth=14,min_samples_leaf=10,
                max_features="sqrt",class_weight="balanced_subsample",random_state=42,n_jobs=n_jobs)
    feature_names=list(data[CUTOFFS[0]].columns)
    for c in CUTOFFS:
        print(f"Training Random Forest for cutoff {c} (CPU only)...",flush=True)
        start=time.monotonic()
        X=data[c].to_numpy(dtype=np.float32,copy=True)
        X[~np.isfinite(X)]=np.nan
        # Fit each median on training indices only. Entirely absent features get zero.
        med=[]
        empty=[]
        for j,name in enumerate(feature_names):
            col=X[tr,j];valid=np.isfinite(col)
            med.append(float(np.median(col[valid])) if valid.any() else 0.0)
            if not valid.any():empty.append(name)
        bad=np.isnan(X)
        for j,m in enumerate(med):
            X[bad[:,j],j]=m
        forest=RandomForestClassifier(**config)
        forest.fit(X[tr],y[tr])
        results[c]={
            "validation":metric(y[va],forest.predict_proba(X[va])[:,1]),
            "held_out_test":metric(y[te],forest.predict_proba(X[te])[:,1]),
            "all_training_values_missing_before_imputation":empty,
            "train_seconds":round(time.monotonic()-start,2)
        }
        print(c,"test ROC-AUC:",results[c]["held_out_test"]["roc_auc"],flush=True)
        del X,forest
    a,b=(results[c]["held_out_test"] for c in CUTOFFS)
    return {"audit_type":"Retrospective cutoff sensitivity using fixed Random Forest and reduced numeric feature set",
            "labelled_customers":len(y),"churners":int(y.sum()),"raw_log_rows_scanned":n_logs,
            "partition_counts":{k:{"rows":len(s),"churners":int(y[s].sum())} for k,s in [("train",tr),("validation",va),("test",te)]},
            "feature_count":len(feature_names),"features":feature_names,
            "model_hyperparameters":config,"coverage":coverage,"results":results,
            "march31_minus_feb28_held_out_metrics":{k:b[k]-a[k] for k in a if k!="confusion_matrix"},
            "limitations":[
                "Same historically labelled cohort and random split; no independent temporal or external assessment.",
                "The new fixed Random Forest uses 17 reduced numeric predictors, not the original 29-feature pipeline or Azure ensemble.",
                "February 28 is a conservative candidate pre-March cutoff based on the dataset's stated March label cohort; exact label anchoring remains unavailable.",
                "The dataset may contain very little pre-March history; performance differences mix feature availability and possible timing overlap, not a causal estimate of leakage.",
                "Registration date is treated as a historical dated event; mutable demographic fields have been excluded.",
                "No identifiers, predictions, labels, row-level features or raw data are exported."
            ]}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir",required=True,type=Path)
    ap.add_argument("--output",type=Path,default=Path("cutoff_sensitivity_audit.json"))
    ap.add_argument("--chunk-size",type=int,default=250000)
    ap.add_argument("--trees",type=int,default=150)
    ap.add_argument("--n-jobs",type=int,default=4)
    args=ap.parse_args()
    if args.output.suffix.lower()!=".json" or args.output.exists():
        ap.error("Choose a new .json output path; existing files are not overwritten.")
    if min(args.chunk_size,args.trees,args.n_jobs)<1:
        ap.error("Chunk size, trees and jobs must be positive.")
    r=run(args.data_dir,args.chunk_size,args.trees,args.n_jobs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f: json.dump(r,f,indent=2);f.write("\n")
    print("Completed cutoff sensitivity:",args.output,flush=True)
    print("Share the aggregate JSON only.",flush=True)

if __name__=="__main__":
    main()
