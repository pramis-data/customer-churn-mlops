#!/usr/bin/env python3
"""Read-only diagnostic of possible overlap between a March expiry and March-31 features.

This does NOT reconstruct Kaggle's authoritative per-user target/expiry anchor.
Candidate expiry dates come from non-cancel transactions recorded on/before their
stated expiry. Counts describe potential overlap, not proven label leakage.
No user IDs, input records, or credentials are written to the output.
Requirements: Python 3.9+ and pandas.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

START = pd.Timestamp("2017-03-01")
CUTOFF = pd.Timestamp("2017-03-31")


def read_date(s):
    return pd.to_datetime(s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True),
                          format="%Y%m%d", errors="coerce")


def group_counts(mask, labels):
    """Aggregate a Boolean series on a label-indexed, unique customer cohort."""
    return {
        "all": int(mask.sum()),
        "churn_1": int((mask & labels.eq(1)).sum()),
        "renewal_0": int((mask & labels.eq(0)).sum()),
    }


def audit(data_dir, chunk_size):
    paths = {name: data_dir / name for name in ("train_data.csv", "transactions.csv", "user_logs.csv")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    # Strip whitespace just as the notebook does for transaction/log identifiers.
    labels = pd.read_csv(paths["train_data.csv"], usecols=["msno", "is_churn"], dtype={"msno":"string"})
    labels["msno"] = labels["msno"].str.strip()
    if labels["msno"].isna().any() or labels["msno"].duplicated().any():
        raise ValueError("Missing or duplicate label IDs; check source data.")
    if not labels["is_churn"].isin([0,1]).all():
        raise ValueError("Labels must be binary.")
    y = labels.set_index("msno")["is_churn"]
    print(f"Label cohort: {len(y):,} unique customers", flush=True)

    # Transactions are much smaller than the logs; retain only the columns necessary
    # for this diagnostic and only labelled customers in the original cutoff.
    tx = pd.read_csv(paths["transactions.csv"],
                     usecols=["msno","transaction_date","membership_expire_date","is_cancel","payment_plan_days"],
                     dtype={"msno":"string"})
    tx["msno"] = tx["msno"].str.strip()
    tx = tx.loc[tx["msno"].isin(y.index)].copy()
    tx["transaction_date"] = read_date(tx["transaction_date"])
    tx["membership_expire_date"] = read_date(tx["membership_expire_date"])
    tx["is_cancel"] = pd.to_numeric(tx["is_cancel"], errors="coerce")
    tx["payment_plan_days"] = pd.to_numeric(tx["payment_plan_days"], errors="coerce")
    valid_tx = tx["transaction_date"].notna()
    n_invalid_tx = int((~valid_tx).sum())
    n_after_cutoff_tx = int((valid_tx & tx["transaction_date"].gt(CUTOFF)).sum())
    tx = tx.loc[valid_tx & tx["transaction_date"].le(CUTOFF)].copy()
    print(f"Label-cohort transaction rows on/before cutoff: {len(tx):,}", flush=True)

    # One distinct March expiry date is a reproducible *candidate*, not necessarily
    # the exact event the competition used when assigning is_churn.
    cand = tx.loc[
        tx["is_cancel"].eq(0)
        & tx["membership_expire_date"].between(START,CUTOFF)
        & tx["transaction_date"].le(tx["membership_expire_date"]),
        ["msno","membership_expire_date"]
    ].drop_duplicates()
    candidates = cand.groupby("msno")["membership_expire_date"].agg(["nunique","min","max"])
    n_candidates = candidates["nunique"].reindex(y.index, fill_value=0)
    anchors = candidates.loc[candidates["nunique"].eq(1),"min"]
    anchor_y = anchors.reindex(y.index)
    early = anchor_y.notna() & anchor_y.lt(CUTOFF)
    is_single = n_candidates.eq(1)
    is_multiple = n_candidates.gt(1)
    print(f"Single candidate March expiry: {int(is_single.sum()):,}; multiple: {int(is_multiple.sum()):,}", flush=True)

    # Post-candidate-expiry events would be available to the fixed cutoff features
    # but not to a forecast made at the candidate expiry.
    tx_anchor = tx["msno"].map(anchors)
    tx_post = tx_anchor.notna() & tx["transaction_date"].gt(tx_anchor)
    post_tx_ids = pd.Index(tx.loc[tx_post,"msno"].unique())
    # A stronger proxy: a non-cancel transaction with a positive plan length and
    # a later membership expiry. It is still not an authoritative valid renewal.
    extends = tx_post & tx["is_cancel"].eq(0) & tx["payment_plan_days"].gt(0) & tx["membership_expire_date"].gt(tx_anchor)
    extending_ids = pd.Index(tx.loc[extends,"msno"].unique())
    tx_post_mask = pd.Series(y.index.isin(post_tx_ids), index=y.index)
    extends_mask = pd.Series(y.index.isin(extending_ids), index=y.index)
    # A same-day transaction may also be relevant because raw dates lack time of day.
    same_day_ids = pd.Index(tx.loc[tx_anchor.notna() & tx["transaction_date"].eq(tx_anchor),"msno"].unique())
    same_day_mask = pd.Series(y.index.isin(same_day_ids), index=y.index)
    print("Scanning activity logs in chunks; this may take several minutes...", flush=True)

    post_log_ids = set()
    same_day_log_ids = set()
    n_log_rows = 0
    n_post_logs = 0
    n_bad_log_dates = 0
    n_logs_after_cutoff = 0
    for part in pd.read_csv(paths["user_logs.csv"], usecols=["msno","date"],
                            dtype={"msno":"string"}, chunksize=chunk_size):
        n_log_rows += len(part)
        part["msno"] = part["msno"].str.strip()
        # Counts of invalid/post-cutoff dates are for labelled users only.
        part = part.loc[part["msno"].isin(y.index)].copy()
        part["date"] = read_date(part["date"])
        n_bad_log_dates += int(part["date"].isna().sum())
        n_logs_after_cutoff += int(part["date"].gt(CUTOFF).sum())
        log_anchor = part["msno"].map(anchors)
        eligible = log_anchor.notna() & part["date"].notna() & part["date"].le(CUTOFF)
        post = eligible & part["date"].gt(log_anchor)
        same = eligible & part["date"].eq(log_anchor)
        n_post_logs += int(post.sum())
        post_log_ids.update(part.loc[post,"msno"].tolist())
        same_day_log_ids.update(part.loc[same,"msno"].tolist())
    log_mask = pd.Series(y.index.isin(post_log_ids), index=y.index)
    same_day_log = pd.Series(y.index.isin(same_day_log_ids), index=y.index)
    either = tx_post_mask | log_mask
    report = {
        "audit_type":"exploratory candidate-expiry chronology diagnostic; not authoritative label reconstruction",
        "cutoff":"2017-03-31",
        "labelled_customers":len(y),
        "churners":int(y.eq(1).sum()),
        "renewals":int(y.eq(0).sum()),
        "labelled_transaction_rows_with_invalid_date":n_invalid_tx,
        "labelled_transaction_rows_after_cutoff_excluded":n_after_cutoff_tx,
        "labelled_log_rows_with_invalid_date":n_bad_log_dates,
        "labelled_log_rows_after_cutoff_excluded":n_logs_after_cutoff,
        "raw_log_rows_scanned":n_log_rows,
        "candidate_anchor_definition":"Distinct March expiry dates on non-cancel transactions made on/before their stated expiry and on/before March 31; examine only users with exactly one distinct candidate date.",
        "no_candidate_march_expiry":group_counts(n_candidates.eq(0),y),
        "multiple_candidate_march_expiries":group_counts(is_multiple,y),
        "single_candidate_march_expiry":group_counts(is_single,y),
        "single_candidate_before_march31":group_counts(early,y),
        "single_candidate_on_march31":group_counts(is_single & anchor_y.eq(CUTOFF),y),
        "post_candidate_transaction_by_cutoff":group_counts(tx_post_mask,y),
        "post_candidate_potential_subscription_extension_by_cutoff":group_counts(extends_mask,y),
        "post_candidate_activity_by_cutoff":group_counts(log_mask,y),
        "post_candidate_transaction_or_activity_by_cutoff":group_counts(either,y),
        "same_day_candidate_transaction":group_counts(same_day_mask,y),
        "same_day_candidate_activity":group_counts(same_day_log,y),
        "post_candidate_activity_rows":n_post_logs,
        "limitations":[
            "March expiry dates recorded in transactions are candidate anchors, not the competition's documented exact per-customer label anchor.",
            "Users with zero or multiple candidate dates are not assigned an anchor; no leakage-free claim can be made for them from this report.",
            "A post-candidate event may overlap the target window, but the date alone does not establish actual leakage or causality.",
            "Potential extension is a diagnostic proxy (non-cancel, positive plan length, later expiry), not a validated Kaggle renewal.",
            "Same-day ordering cannot be resolved from dates alone.",
            "No model has been retrained, labels regenerated or performance reassessed."
        ]
    }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir",type=Path,required=True,help="Folder containing the original Kaggle CSVs")
    ap.add_argument("--output",type=Path,default=Path("customer_chronology_audit.json"),help="Aggregate JSON file")
    ap.add_argument("--chunk-size",type=int,default=250000)
    args = ap.parse_args()
    if args.chunk_size < 1:
        ap.error("--chunk-size must be positive")
    if args.output.suffix.lower() != ".json":
        ap.error("--output must be a JSON file")
    if args.output.exists():
        ap.error(f"Output already exists: {args.output}. Choose another --output path.")
    report = audit(args.data_dir,args.chunk_size)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive write prevents overwriting input or a previous report.
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(f"Completed candidate chronology diagnostic: {args.output}",flush=True)
    print("Share the aggregate JSON only; do not share raw identifiers.",flush=True)

if __name__=="__main__":
    main()
