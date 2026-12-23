"""One frozen evaluation pass. Historical holdouts were previously observed."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from quantumml_lab.data.data_loader import DATASET_NAMES, load_raw_dataset
from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import write_json, save_results
from .search_space import FAMILIES, FRESH_SEEDS, baseline
from .validation import training_data, jsonable, digest
from .models import FoldCache, fit_model
from .circuits import Variational, encode, project


def dump(path, value):
    path.write_text(json.dumps(value, default=jsonable, indent=2, allow_nan=False)+"\n")


def historical_rows(source):
    paths = [source, source.parent/"phase3-seed-42", source.parent/"phase4-seed-42"/"baseline",
             source.parent/"phase5-seed-42"]
    rows = {}
    names = {"SVC_linear":"linear", "SVC_rbf":"rbf", "QSVC":"qsvc", "VQC":"vqc", "Projected SVM":"pqk"}
    for p in paths:
        for row in json.loads((p/"metrics.json").read_text())["runs"]:
            rows[(row["dataset"], names[row["model"]])] = row
    return rows


def evaluate(source, output):
    frozen_path = output/"frozen_configurations.json"
    frozen = json.loads(frozen_path.read_text())
    destination = output/"evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    plan = json.loads((output/"search_plan.json").read_text())
    if frozen["plan_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Frozen configuration fingerprint mismatch")
    historical = historical_rows(source)
    destination.mkdir()
    (destination/"figures").mkdir()
    rows, fresh, geometry = [], [], {}
    for name in DATASET_NAMES:
        raw, y, ids = training_data(source, name)
        prep = make_preprocessor(name, 42)
        X = prep.fit_transform(raw)
        # Only after every dataset's configuration has been frozen.
        snapshot = load_snapshot(source, name)
        T, yt = snapshot["X_test"], snapshot["y_test"]
        np.testing.assert_allclose(X, snapshot["X_train"], atol=1e-10)
        joblib.dump(prep, destination/f"{name}_preprocessor.joblib")
        for family in FAMILIES:
            for variant in ("original", "optimized"):
                cfg = baseline(family) if variant == "original" else frozen["configurations"][name][family]["config"]
                cache = FoldCache(X, X[:1], (name, "final", variant, family, 42))
                start = perf_counter()
                predict, info, params = fit_model(family, cfg, cache, y, 42)
                fit_seconds = perf_counter()-start
                if family == "vqc" and variant == "original":
                    # Preserve the actual Phase 4 fitted weights for historical comparisons.
                    with np.load(source.parent/"phase4-seed-42"/name/"init-42"/"run.npz") as f:
                        weights = f["optimized_weights"].copy()
                    params = dict(weights=weights)
                    def predict(T, cfg=cfg, weights=weights):
                        return Variational(encode(T, cfg), T.shape[1], cfg).predict(weights)
                    info["historical_weights_reused"] = True
                    info["fit_seconds_note"] = "Refit diagnostic time; prediction uses saved Phase 4 weights"
                start = perf_counter()
                pred = predict(T)
                infer_seconds = perf_counter()-start
                train_pred = predict(X)
                metrics = classification_metrics(yt, pred)
                hist = historical[(name, family)]
                row = dict(dataset=name, family=family, variant=variant, config=cfg,
                    train_accuracy=float(np.mean(train_pred == y)),
                    historical_holdout_accuracy=metrics.pop("accuracy"),
                    historical_recorded_accuracy=hist["test_accuracy"],
                    balanced_accuracy=float(balanced_accuracy_score(yt, pred)), **metrics,
                    training_seconds=fit_seconds, inference_seconds=infer_seconds,
                    inference_seconds_per_sample=infer_seconds/len(yt))
                rows.append(row)
                stem = f"{name}_{family}_{variant}"
                dump(destination/f"{stem}_info.json", info)
                np.savez_compressed(destination/f"{stem}.npz", **params, train_predictions=train_pred,
                    historical_predictions=pred, train_indices=ids, test_indices=snapshot["test_indices"],
                    X_train=X, y_train=y, y_test=yt)
                if family in ("qsvc", "pqk"):
                    K, _ = cache.kernel(family, cfg)
                    np.savez_compressed(destination/f"{stem}_kernel.npz", K=K)
                    if family == "pqk":
                        A = cache.encoded(cfg)[0]
                        np.savez_compressed(destination/f"{stem}_features.npz",
                                            Z=project(A, X.shape[1], cfg["observables"]), y=y)
                if name != "wine":
                    axis = np.linspace(0, np.pi, 30)
                    xx, yy = np.meshgrid(axis, axis)
                    grid = np.column_stack((xx.ravel(), yy.ravel()))
                    np.savez_compressed(destination/f"{stem}_grid.npz",
                                        xx=xx, yy=yy, prediction=predict(grid).reshape(xx.shape),
                                        X=X, T=T, y=y, yt=yt)
                if name != "wine":
                    for seed in FRESH_SEEDS:
                        fx, fy, _ = load_raw_dataset(name, seed)
                        fp = predict(prep.transform(fx))
                        fresh.append(dict(dataset=name, seed=seed, family=family, variant=variant,
                                          accuracy=float(np.mean(fp == fy)),
                                          balanced_accuracy=float(balanced_accuracy_score(fy, fp))))
                        np.savez_compressed(destination/f"{stem}_fresh_{seed}.npz", predictions=fp, labels=fy)
    write_json(destination/"historical_results.json", rows)
    write_json(destination/"fresh_results.json", fresh)
    dump(destination/"selected_configurations.json", frozen)
    write_json(destination/"evaluation_protocol.json", dict(
        historical="Previously observed holdout, never used for selection",
        fresh_seeds=list(FRESH_SEEDS), fresh="Independent generated samples; original training fitted models",
        wine="No independent external dataset",
        timing="Final fit includes fold cache construction, quantum simulation and diagnostics; inference includes encoding. Original VQC uses saved Phase 4 weights after refit diagnostics.",
        search_fingerprint=frozen["plan_fingerprint"]))
    from .plots import make_plots
    make_plots(output, rows, fresh)
