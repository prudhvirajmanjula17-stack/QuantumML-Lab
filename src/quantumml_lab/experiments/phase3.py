"""Phase 3 experiment orchestration using immutable Phase 2 snapshots."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.data.data_loader import DATASET_NAMES
from quantumml_lab.experiments.storage import dependency_versions, write_json, save_results
from quantumml_lab.quantum.feature_maps import make_feature_map, overlap_probability, sample_overlap
from quantumml_lab.quantum.metrics import kernel_target_alignment
from quantumml_lab.quantum.quantum_kernel_clf import (
    ExactStatevectorKernel, train_quantum_svc, validate_gram,
)


def load_snapshot(root: Path, name: str) -> dict:
    if name not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset: {name}")
    folder = root / "datasets" / name
    metadata = json.loads((folder / "metadata.json").read_text())
    indices = json.loads((folder / "split_indices.json").read_text())
    with np.load(folder / "processed.npz", allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in (
            "X_train", "X_test", "y_train", "y_test", "train_indices", "test_indices"
        )}
    if metadata["dataset"] != name or metadata["seed"] != 42:
        raise ValueError("Expected the approved seed-42 Phase 2 snapshot")
    for part in ("train", "test"):
        if not np.array_equal(data[f"{part}_indices"], indices[part]):
            raise ValueError("Snapshot split indices disagree")
        if list(data[f"X_{part}"].shape) != metadata[f"{part}_shape"]:
            raise ValueError("Snapshot shape disagrees with metadata")
    if set(data["train_indices"]) & set(data["test_indices"]):
        raise ValueError("Overlapping train and test indices")
    return {**data, "metadata": metadata}


def save_kernel_artifact(folder: Path, data: dict, K, Kt, Ke, Kte, train_pred, pred):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "kernels_predictions.npz", K_train=K, K_test=Kt,
        K_train_exact=Ke, K_test_exact=Kte, y_train=data["y_train"], y_test=data["y_test"],
        train_indices=data["train_indices"], test_indices=data["test_indices"],
        train_predictions=train_pred, test_predictions=pred,
    )


def run_phase3(source: Path, output: Path):
    from quantumml_lab.visualization.quantum_plots import (
        plot_circuit, plot_kernel, plot_kernel_distribution, plot_qsvc_boundary,
        plot_comparison, plot_alignment,
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    # Validate all inputs before creating output files.
    snapshots = {name: load_snapshot(source, name) for name in DATASET_NAMES}
    baseline = json.loads((source / "metrics.json").read_text())["runs"]
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir()
    rows, validations, alignments, optimized_runs, demos = [], {}, [], [], {}
    for n in (2, 4):
        plot_circuit(make_feature_map(n), figures / f"zz_feature_map_{n}q.png",
                     f"ZZ feature map · {n} qubits · 2 repetitions")
    for name, data in snapshots.items():
        X, T, y, yt = (data[k] for k in ("X_train", "X_test", "y_train", "y_test"))
        feature_map = make_feature_map(X.shape[1])
        exact = ExactStatevectorKernel(feature_map)
        model, precomputed, K, Kt, train_pred, pred, timing = train_quantum_svc(
            X, y, T, data["metadata"]["seed"]
        )
        validation = validate_gram(K)
        if Kt.shape != (len(T), len(X)) or not np.all(np.isfinite(Kt)):
            raise ValueError("Invalid test Gram matrix")
        if Kt.min() < -1e-9 or Kt.max() > 1 + 1e-9:
            raise ValueError("Test Gram matrix outside fidelity bounds")

        # Independent cold-cache optimized timing includes state preparation and kernel work.
        start = perf_counter()
        Ke = exact.evaluate(X)
        kernel_seconds = perf_counter() - start
        start = perf_counter()
        fast_svc = SVC(kernel="precomputed", C=1.0, random_state=42).fit(Ke, y)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        Kte = exact.evaluate(T, X)
        fast_pred = fast_svc.predict(Kte)
        infer_seconds = perf_counter() - start
        train_diff = float(np.max(np.abs(K - Ke)))
        test_diff = float(np.max(np.abs(Kt - Kte)))
        if train_diff > 1e-9 or test_diff > 1e-9 or not np.array_equal(pred, fast_pred):
            raise ValueError("Native and cached exact kernels or predictions disagree")
        validation.update(test_shape=list(Kt.shape), test_min=float(Kt.min()), test_max=float(Kt.max()),
                          optimized_train_max_abs_error=train_diff, optimized_test_max_abs_error=test_diff,
                          precomputed_predictions_equal=True)
        validations[name] = validation
        optimized_runs.append(dict(dataset=name, backend="cached_statevector_precomputed_svc",
                                   train_kernel_seconds=kernel_seconds, classifier_fit_seconds=fit_seconds,
                                   training_seconds=kernel_seconds + fit_seconds,
                                   inference_seconds=infer_seconds,
                                   inference_seconds_per_sample=infer_seconds / len(T),
                                   cache_info=exact.cache_info()._asdict()))
        scores = classification_metrics(yt, pred)
        row = dict(dataset=name, seed=data["metadata"]["seed"], model="QSVC",
                   hyperparameters={"C": 1.0, "feature_map": "zz_feature_map", "reps": 2,
                                    "entanglement": "linear", "sampler": "QMLSampler exact",
                                    "enforce_psd": False, "evaluate_duplicates": "all"},
                   train_samples=len(X), test_samples=len(T), features=X.shape[1],
                   train_accuracy=float(np.mean(train_pred == y)),
                   test_accuracy=scores.pop("accuracy"), **scores, **timing)
        rows.append(row)
        gamma = 1 / (X.shape[1] * X.var()) if X.var() else 1.0
        alignments.append(dict(dataset=name, quantum=kernel_target_alignment(K, y),
                               rbf=kernel_target_alignment(rbf_kernel(X, gamma=gamma), y),
                               rbf_gamma=float(gamma)))
        save_kernel_artifact(output / name, data, K, Kt, Ke, Kte, train_pred, pred)
        plot_kernel(K, y, figures / f"{name}_kernel.png", name)
        plot_kernel_distribution(K, y, figures / f"{name}_kernel_distribution.png", name)
        from quantumml_lab.visualization.plots import plot_confusion
        plot_confusion(name, "qsvc", row["confusion_matrix"], figures)
        if name != "wine":
            plot_qsvc_boundary(name, X, T, y, yt, exact, fast_svc, figures / f"{name}_qsvc_boundary.png")
        x, z = X[0], X[1]
        demos[name] = dict(self_overlap=overlap_probability(feature_map, x, x),
                           pair_circuit=overlap_probability(feature_map, x, z),
                           pair_statevector=float(ExactStatevectorKernel(feature_map).evaluate(X[:1], X[1:2])[0, 0]),
                           pair_sampled=sample_overlap(feature_map, x, z, shots=8192, seed=42),
                           shots=8192, seed=42)
        if name == "moons":
            from quantumml_lab.quantum.feature_maps import overlap_circuit
            plot_circuit(overlap_circuit(feature_map, x, z), figures / "compute_uncompute_2q.png",
                         "Compute–uncompute · bound moons pair")
    save_results(output, rows)
    write_json(output / "validation.json", validations)
    write_json(output / "overlap_verification.json", demos)
    write_json(output / "alignment.json", alignments)
    write_json(output / "optimized_timings.json", optimized_runs)
    write_json(output / "configuration.json", {
        "seed": 42, "source": str(source.resolve()), "dependency_versions": dependency_versions(),
        "simulation": "local exact statevector via QMLSampler compute–uncompute",
        "feature_map": {"reps": 2, "entanglement": "linear"},
        "C": 1.0, "kta": "uncentered Frobenius alignment, labels -1/+1",
        "timing": "single fit and test-batch predict, native kernel costs included; preprocessing and plotting excluded",
        "training_accuracy": "equivalent precomputed SVC using native training Gram",
    })
    plot_comparison(baseline, rows, figures)
    plot_alignment(alignments, figures)
    return rows
