"""Read-only reconciliation of saved scientific evidence. Writes a new audit report."""
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
P6 = ROOT / "results/phase6-seed-42"
P7 = ROOT / "results/phase7-seed-42-v2"


def read(path):
    return json.loads(path.read_text())


def check_metrics(y, pred, metrics, accuracy_key="accuracy"):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    actual = {accuracy_key: accuracy_score(y, pred),
              "balanced_accuracy": balanced_accuracy_score(y, pred),
              "precision": precision, "recall": recall, "f1": f1}
    for key, value in actual.items():
        if key in metrics:
            np.testing.assert_allclose(metrics[key], value, atol=1e-12, rtol=0, err_msg=key)
    if "confusion_matrix" in metrics:
        np.testing.assert_array_equal(metrics["confusion_matrix"], confusion_matrix(y, pred, labels=[0, 1]))


def db_totals(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        row = db.execute("SELECT COUNT(*), SUM(circuits), SUM(shots), SUM(seconds) FROM batches").fetchone()
    return dict(zip(("batches", "circuits", "shots", "aer_seconds"), row))


def main():
    historical = read(P6 / "evaluation/historical_results.json")
    for row in historical:
        stem = f"{row['dataset']}_{row['family']}_{row['variant']}"
        with np.load(P6 / f"evaluation/{stem}.npz", allow_pickle=False) as a:
            assert not set(a["train_indices"]) & set(a["test_indices"])
            check_metrics(a["y_test"], a["historical_predictions"], row, "historical_holdout_accuracy")
            np.testing.assert_allclose(row["train_accuracy"], accuracy_score(a["y_train"], a["train_predictions"]))
    fresh = read(P6 / "evaluation/fresh_results.json")
    for row in fresh:
        stem = f"{row['dataset']}_{row['family']}_{row['variant']}_fresh_{row['seed']}"
        with np.load(P6 / f"evaluation/{stem}.npz", allow_pickle=False) as a:
            check_metrics(a["labels"], a["predictions"], row)
    with sqlite3.connect(f"file:{P6 / 'trials.sqlite'}?mode=ro", uri=True) as db:
        trials = [json.loads(r[0]) for r in db.execute("SELECT payload FROM trials ORDER BY rowid")]
    jsonl = [json.loads(s) for s in (P6 / "trial_history.jsonl").read_text().splitlines()]
    assert trials == jsonl
    assert all(not set(t["train_ids"]) & set(t["validation_ids"]) for t in trials)
    noise = read(P7 / "results.json")
    for row in noise:
        stem = f"{row['dataset']}_{row['family']}_{row['variant']}_{row['mode']}_{row['seed']}"
        base = f"{row['dataset']}_{row['family']}_{row['variant']}"
        with np.load(P6 / f"evaluation/{base}.npz", allow_pickle=False) as a:
            y = a["y_test"].copy()
        with np.load(P7 / f"{stem}.npz", allow_pickle=False) as a:
            if row["family"] == "qsvc":
                for variant, metrics in row["metrics"]["mitigation"].items():
                    check_metrics(y, a[variant + "_predictions"], metrics)
            else:
                check_metrics(y, a["predictions"], row["metrics"])
    primary, optional = db_totals(P7 / "batches.sqlite"), db_totals(P7 / "optional/batches.sqlite")
    assert primary["circuits"] * 2048 == primary["shots"]
    assert sum(r["executed_circuits"] + r["cached_circuits"] for r in noise) == primary["circuits"]
    extra = read(P7 / "optional/results.json")
    assert sum(r["executed_circuits"] + r["cached_circuits"] for r in extra) == optional["circuits"]
    assert sum(r["executed_circuits"] * r["noise"]["shots"] for r in extra) == optional["shots"]
    summary = read(P6 / "search_summary.json")
    assert len(trials) == summary["trials"]
    report = dict(historical_rows=len(historical), fresh_rows=len(fresh), noise_rows=len(noise),
                  trial_records=len(trials), trial_stages=dict(Counter(t["stage"] for t in trials)),
                  planned_progress_total=summary["planned_upper_bound"],
                  search_seconds=summary["elapsed_seconds"], primary=primary, optional=optional,
                  primary_new=sum(r["executed_circuits"] for r in noise),
                  primary_cached=sum(r["cached_circuits"] for r in noise),
                  total_circuits=primary["circuits"]+optional["circuits"],
                  total_shots=primary["shots"]+optional["shots"],
                  completed_invocation_seconds=sum(read(p)["invocation_seconds"] for p in
                      (P7 / "execution_summary.json", P7 / "optional/execution_summary.json")),
                  interrupted_wall_seconds=None, physical_hardware_executions=0)
    dest = ROOT / "docs/phase10/scientific-audit.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
