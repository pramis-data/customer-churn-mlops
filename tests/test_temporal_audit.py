"""Check aggregate evidence and synthetic input behaviour; not a raw-data replay."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.audit_customer_chronology import audit
from scripts.audit_cutoff_sensitivity import CUTOFFS, run

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence" / "temporal_audit"


def read_report(name):
    return json.loads((EV / name).read_text())


class TemporalAuditTests(unittest.TestCase):
    def test_frozen_artifact_hashes(self):
        expected = {
            ROOT / "scripts/audit_customer_chronology.py": "54b68f0ece7b9d70850ab7c3accb3e59ae05c59d5a583ba65142ae36dc137edf",
            ROOT / "scripts/audit_cutoff_sensitivity.py": "1ccb1c446609f26ee4dd3badd918051dd6e949c1946f673ae30613e02605b398",
            EV / "customer_chronology_audit.json": "627db8cec98c963290d262c60e4a3e606b29b45a6fc3ba320a3864f0c5a0e534",
            EV / "cutoff_sensitivity_audit.json": "fb23ee3d9e1765d5032bb12661455838b63b2e96bba3c29b9b7aea402cba7f7d",
        }
        # Derive Windows CRLF bytes for the two author-run files if Git checkout
        # normalises newline endings. Source files were originally LF.
        for path, digest in expected.items():
            raw = path.read_bytes()
            raw = raw.replace(b"\r\n", b"\n")
            if path.suffix == ".json":
                raw = raw.replace(b"\n", b"\r\n")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, str(path))

    def test_chronology_counts_and_candidate_coverage(self):
        d = read_report("customer_chronology_audit.json")
        self.assertEqual((d["labelled_customers"], d["churners"], d["renewals"]),
                         (946686, 85147, 861539))
        self.assertEqual(d["raw_log_rows_scanned"], 18396362)
        for key, value in d.items():
            if isinstance(value, dict):
                self.assertEqual(value["all"], value["churn_1"] + value["renewal_0"], key)
        for key, total in (("all", 946686), ("churn_1", 85147), ("renewal_0", 861539)):
            self.assertEqual(sum(d[k][key] for k in ("no_candidate_march_expiry",
                "single_candidate_march_expiry", "multiple_candidate_march_expiries")), total)
            self.assertEqual(d["single_candidate_march_expiry"][key],
                d["single_candidate_before_march31"][key] + d["single_candidate_on_march31"][key])
            tx = d["post_candidate_transaction_by_cutoff"][key]
            logs = d["post_candidate_activity_by_cutoff"][key]
            both_or = d["post_candidate_transaction_or_activity_by_cutoff"][key]
            self.assertLessEqual(max(tx, logs), both_or)
            self.assertLessEqual(both_or, min(tx+logs, d["single_candidate_before_march31"][key]))
            self.assertLessEqual(d["post_candidate_potential_subscription_extension_by_cutoff"][key], tx)
        self.assertEqual(d["single_candidate_march_expiry"]["all"], 13233)
        self.assertEqual(d["post_candidate_transaction_or_activity_by_cutoff"]["all"], 2416)

    def test_cutoff_coverage_and_partition_counts(self):
        d = read_report("cutoff_sensitivity_audit.json")
        c = read_report("customer_chronology_audit.json")
        for key in ("labelled_customers", "churners", "raw_log_rows_scanned"):
            self.assertEqual(d[key], c[key])
        for key, value in (("rows", 946686), ("churners", 85147)):
            self.assertEqual(sum(p[key] for p in d["partition_counts"].values()), value)
        self.assertEqual([d["partition_counts"][p]["rows"] for p in
                         ("train", "validation", "test")], [757348, 94669, 94669])
        self.assertEqual(d["feature_count"], len(set(d["features"])))
        self.assertEqual(d["feature_count"], 17)
        feb, mar = (d["coverage"][k] for k in CUTOFFS)
        for coverage in (feb, mar):
            n = d["labelled_customers"]
            t, l = (coverage[k] for k in ("transaction_history_customers", "activity_history_customers"))
            union = n - coverage["customers_without_any_transaction_or_activity_history"]
            self.assertLessEqual(max(t,l), union)
            self.assertLessEqual(union, min(n,t+l))
        self.assertEqual(feb["activity_rows"], 0)
        self.assertEqual(feb["activity_history_customers"], 0)
        self.assertEqual(feb["transaction_history_customers"], 90385)
        self.assertEqual(mar["transaction_history_customers"], 910234)
        self.assertEqual(mar["activity_history_customers"], 735748)

    def test_cutoff_metric_arithmetic(self):
        d = read_report("cutoff_sensitivity_audit.json")
        for cutoff in CUTOFFS:
            for label, partition in (("validation", "validation"), ("held_out_test", "test")):
                r = d["results"][cutoff][label]
                tn, fp, fn, tp = (r["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp"))
                n = tn+fp+fn+tp
                self.assertEqual(n, d["partition_counts"][partition]["rows"])
                self.assertEqual(fn+tp, d["partition_counts"][partition]["churners"])
                for metric, expected in {
                    "accuracy": (tn+tp)/n,
                    "balanced_accuracy": (tn/(tn+fp)+tp/(tp+fn))/2,
                    "precision": tp/(tp+fp), "recall": tp/(tp+fn),
                    "f1": 2*tp/(2*tp+fp+fn),
                }.items():
                    self.assertAlmostEqual(r[metric], expected, places=12)
                for metric in ("roc_auc", "average_precision", "brier_score"):
                    self.assertTrue(0 <= r[metric] <= 1)
                self.assertGreaterEqual(r["log_loss"], 0)
        feb, mar = (d["results"][k]["held_out_test"] for k in CUTOFFS)
        for key, diff in d["march31_minus_feb28_held_out_metrics"].items():
            self.assertAlmostEqual(diff, mar[key] - feb[key], places=12)
        # These are recorded author-run values, not recomputed ranking metrics.
        self.assertAlmostEqual(feb["roc_auc"], 0.6722712724457822)
        self.assertAlmostEqual(mar["roc_auc"], 0.9692146751038041)

    def test_both_scripts_on_synthetic_data(self):
        n = 60
        ids = [f"synthetic_{i}" for i in range(n)]
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            pd.DataFrame({"msno":ids, "is_churn":[i%2 for i in range(n)]}).to_csv(
                p/"train_data.csv", index=False)
            pd.DataFrame({"msno":ids, "registration_init_time":[20160101]*n}).to_csv(
                p/"members.csv", index=False)
            tx = pd.DataFrame({
                "msno": ids, "transaction_date": [20170225]*n,
                "membership_expire_date": [20170315]*n, "is_cancel": [0]*n,
                "payment_plan_days": [30]*n, "plan_list_price": [100]*n,
                "actual_amount_paid": [100]*n, "is_auto_renew": [i%2 for i in range(n)],
            })
            tx.to_csv(p/"transactions.csv", index=False)
            # Only half have an activity event after the candidate, plus one after
            # the global cutoff that must be excluded by both diagnostics.
            logs = pd.DataFrame({
                "msno": ids[:30]+[ids[-1]], "date": [20170320]*30+[20170401],
                "num_100": [4]*31, "num_unq": [5]*31, "total_secs": [60]*31,
            })
            logs.to_csv(p/"user_logs.csv", index=False)
            chron = audit(p, 11)
            self.assertEqual(chron["single_candidate_march_expiry"]["all"], n)
            self.assertEqual(chron["post_candidate_transaction_or_activity_by_cutoff"]["all"], 30)
            self.assertEqual(chron["labelled_log_rows_after_cutoff_excluded"], 1)
            sensitivity = run(p, 11, 3, 1)
            self.assertEqual(sensitivity["feature_count"], 17)
            self.assertEqual(sensitivity["coverage"][CUTOFFS[0]]["activity_history_customers"], 0)
            self.assertEqual(sensitivity["coverage"][CUTOFFS[1]]["activity_history_customers"], 30)
            self.assertEqual(sensitivity["coverage"][CUTOFFS[1]]["activity_rows"], 30)
            self.assertEqual(sensitivity["partition_counts"]["test"]["rows"], 6)
            self.assertNotIn("synthetic_", json.dumps(chron))
            self.assertNotIn("synthetic_", json.dumps(sensitivity))
