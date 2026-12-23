"""Projected kernel experiments on immutable historical splits."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.svm import SVC

from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.data.data_loader import DATASET_NAMES
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import dependency_versions, save_results, write_json
from quantumml_lab.quantum.projected_kernel import (
    ProjectedFeatures, projected_rbf, kernel_diagnostics, feature_diagnostics,
)
from quantumml_lab.quantum.metrics import kernel_target_alignment


def read_rows(path):
    return json.loads((path / "metrics.json").read_text())["runs"]


def audit_vqc(phase4):
    result = {}
    for name in DATASET_NAMES:
        runs = []
        for seed in (42, 7, 19, 73):
            with np.load(phase4 / name / f"init-{seed}" / "run.npz") as f:
                runs.append({k: f[k].copy() for k in ("optimized_weights", "train_probabilities",
                             "train_predictions", "objective_loss", "test_predictions")})
            summary = json.loads((phase4 / name / f"init-{seed}" / "summary.json").read_text())
            runs[-1]["final_loss"] = summary["final_loss"]
        base = runs[0]
        result[name] = [dict(seed=seed,
            max_weight_difference=float(np.max(np.abs(r["optimized_weights"] - base["optimized_weights"]))),
            max_train_probability_difference=float(np.max(np.abs(r["train_probabilities"] - base["train_probabilities"]))),
            train_prediction_disagreements=int(np.sum(r["train_predictions"] != base["train_predictions"])),
            historical_test_prediction_disagreements=int(np.sum(r["test_predictions"] != base["test_predictions"])),
            final_loss=float(r["final_loss"])) for seed, r in zip((42, 7, 19, 73), runs)]
    return result


def run_phase5(source, phase3, phase4, output):
    from quantumml_lab.visualization.projected_plots import plot_projected, plot_comparisons, plot_projected_confusion
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    snapshots = {n: load_snapshot(source, n) for n in DATASET_NAMES}
    historical = read_rows(source) + read_rows(phase3) + read_rows(phase4 / "baseline")
    audit = audit_vqc(phase4)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir()
    write_json(output / "configuration.json", dict(split_seed=42, C=1.0,
        gamma="1 / (3 * number of qubits), predeclared", feature_map="ZZ reps=2 linear",
        simulation="exact local Qiskit Statevector; no shots or noise",
        pauli_order="qubit-major, X Y Z; qubit 0 rightmost in Pauli string",
        source=str(source.resolve()), phase3=str(phase3.resolve()), phase4=str(phase4.resolve()),
        versions=dependency_versions(),
        timing="Cold feature extraction, kernel construction, SVC fit; inference includes test extraction and cross kernel. Historical timings from prior phases."))
    write_json(output / "vqc_audit.json", audit)
    rows, alignments, diagnostics = [], [], {}
    for name, data in snapshots.items():
        X, T, y, yt = (data[k] for k in ("X_train", "X_test", "y_train", "y_test"))
        extractor = ProjectedFeatures(X.shape[1])
        gamma = 1 / (3 * X.shape[1])
        start = perf_counter()
        Z = extractor.transform(X)
        feature_seconds = perf_counter() - start
        start = perf_counter()
        K = projected_rbf(Z, gamma=gamma)
        kernel_seconds = perf_counter() - start
        start = perf_counter()
        svc = SVC(kernel="precomputed", C=1.0, random_state=42).fit(K, y)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        Zt = extractor.transform(T)
        test_feature_seconds = perf_counter() - start
        start = perf_counter()
        Kt = projected_rbf(Zt, Z, gamma)
        cross_seconds = perf_counter() - start
        start = perf_counter()
        pred = svc.predict(Kt)
        predict_seconds = perf_counter() - start
        train_pred = svc.predict(K)
        with np.load(phase3 / name / "kernels_predictions.npz") as f:
            if not np.array_equal(f["train_indices"], data["train_indices"]) or not np.array_equal(f["test_indices"], data["test_indices"]):
                raise ValueError("Fidelity split mismatch")
            fidelity = f["K_train"].copy()
        if Kt.shape != (len(T), len(X)) or not np.all(np.isfinite(Kt)) or Kt.min() < -1e-9 or Kt.max() > 1+1e-9:
            raise ValueError("Invalid cross kernel")
        pd, pe = kernel_diagnostics(K, y)
        fd, fe = kernel_diagnostics(fidelity, y)
        from sklearn.metrics.pairwise import rbf_kernel
        rbf = rbf_kernel(X, gamma=1/(X.shape[1]*X.var()))
        alignments.append(dict(dataset=name, projected=pd["kta"], fidelity=fd["kta"],
                               rbf=kernel_target_alignment(rbf, y)))
        diagnostics[name] = dict(projected=pd, fidelity=fd, features=feature_diagnostics(Z),
                                feature_min=float(Z.min()), feature_max=float(Z.max()))
        scores = classification_metrics(yt, pred)
        row = dict(dataset=name, seed=42, model="Projected SVM", hyperparameters=dict(C=1.0, gamma=gamma),
            train_samples=len(X), test_samples=len(T), features=X.shape[1],
            train_accuracy=float(np.mean(train_pred == y)), test_accuracy=scores.pop("accuracy"), **scores,
            feature_seconds=feature_seconds, kernel_seconds=kernel_seconds, classifier_fit_seconds=fit_seconds,
            test_feature_seconds=test_feature_seconds, cross_kernel_seconds=cross_seconds,
            predict_seconds=predict_seconds, training_seconds=feature_seconds+kernel_seconds+fit_seconds,
            inference_seconds=test_feature_seconds+cross_seconds+predict_seconds,
            inference_seconds_per_sample=(test_feature_seconds+cross_seconds+predict_seconds)/len(T))
        rows.append(row)
        folder = output / name
        folder.mkdir()
        np.savez_compressed(folder / "projected.npz", Z_train=Z, Z_test=Zt, K_train=K, K_test=Kt,
            fidelity_train=fidelity, projected_eigenvalues=pe, fidelity_eigenvalues=fe,
            train_predictions=train_pred, test_predictions=pred, y_train=y, y_test=yt,
            train_indices=data["train_indices"], test_indices=data["test_indices"])
        write_json(folder / "diagnostics.json", diagnostics[name])
        plot_projected_confusion(name, row["confusion_matrix"], figures)
        plot_projected(name, Z, y, fidelity, K, (fe, pe), figures, svc, X, T, yt, extractor)
    save_results(output, rows)
    write_json(output / "alignment.json", alignments)
    comparison = []
    for r in historical + rows:
        label = {"SVC_linear": "Linear SVM", "SVC_rbf": "RBF SVM", "QSVC": "Fidelity QSVC",
                 "VQC": "VQC", "Projected SVM": "Projected SVM"}[r["model"]]
        comparison.append({k: (label if k == "model" else r[k]) for k in (
            "dataset", "model", "seed", "train_accuracy", "test_accuracy", "precision", "recall",
            "f1", "confusion_matrix", "training_seconds", "inference_seconds", "inference_seconds_per_sample")})
    save_results(output / "comparison", comparison)
    plot_comparisons(comparison, alignments, figures)
    write_json(output / "figure_manifest.json", [str(p.relative_to(output)) for p in sorted(figures.glob("*.png"))])
    return rows
