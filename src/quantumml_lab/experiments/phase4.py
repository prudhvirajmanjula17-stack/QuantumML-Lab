"""Phase 4 VQC experiments with fixed splits and predeclared initialization seeds."""

from pathlib import Path
from importlib.metadata import version
import json

import numpy as np
from sklearn.svm import SVC

from quantumml_lab.data.data_loader import DATASET_NAMES
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import dependency_versions, save_results, write_json
from quantumml_lab.quantum.vqc_clf import (
    circuit_probabilities, gradient_descent_demo, make_vqc_circuits, train_vqc, verify_gradients,
)
from quantumml_lab.visualization.vqc_plots import (
    plot_architecture, plot_circuit_blocks, plot_four_accuracy, plot_gates, plot_gradient, plot_gradient_descent_demo,
    plot_probabilities, plot_sensitivity, plot_three_boundaries, plot_training, plot_vqc_confusion,
)

# Declared before the experiment. Only initialization changes across these runs.
INITIALIZATION_SEEDS = (42, 7, 19, 73)


def save_vqc_run(folder: Path, run, data, dataset: str, repeat: bool = False):
    folder.mkdir(parents=True, exist_ok=True)
    summary = {**run.summary, "dataset": dataset, "split_seed": 42, "repeat": repeat}
    write_json(folder / "summary.json", summary)
    np.savez_compressed(
        folder / "run.npz", initial_weights=run.initial, optimized_weights=run.optimized,
        objective_weights=run.history_weights, objective_loss=run.history_loss,
        train_probabilities=run.train_probabilities, test_probabilities=run.test_probabilities,
        train_predictions=run.train_predictions, test_predictions=run.test_predictions,
        y_train=data["y_train"], y_test=data["y_test"], train_indices=data["train_indices"],
        test_indices=data["test_indices"],
    )
    return summary


def run_phase4(source: Path, phase3: Path, output: Path):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    datasets = {name: load_snapshot(source, name) for name in DATASET_NAMES}
    phase2_rows = json.loads((source / "metrics.json").read_text())["runs"]
    phase3_rows = json.loads((phase3 / "metrics.json").read_text())["runs"]
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir()
    write_json(output / "configuration.json", {
        "split_seed": 42, "initialization_seeds": list(INITIALIZATION_SEEDS),
        "repeat_seed": 42, "source": str(source.resolve()), "phase3_source": str(phase3.resolve()),
        "feature_map": {"name": "zz_feature_map", "reps": 2, "entanglement": "linear"},
        "ansatz": {"name": "real_amplitudes", "reps": 3, "entanglement": "linear"},
        "interpretation": "bit-count parity, even=0 odd=1",
        "loss": "Qiskit cross_entropy, log2, probability floor 1e-10",
        "optimizer": {"name": "COBYLA", "maxiter": 150, "rhobeg": 1.0},
        "simulation": "QMLSampler exact local statevector, no shots",
        "initialization": "numpy default_rng(seed).uniform(-pi, pi, n_weights)",
        "timing": "fit and one test predict_proba + argmax; excludes preprocessing, diagnostics and plots",
        "gradient_demo": {"dataset": "moons", "training_rows": 8, "seed": 42, "steps": 5, "learning_rate": 0.05},
        "versions": {**dependency_versions(), "scipy": version("scipy")},
    })
    plot_architecture(figures / "vqc_architecture.png")
    for n in (2, 4):
        feature, ansatz = make_vqc_circuits(n)
        plot_circuit_blocks(n, figures / f"vqc_circuit_{n}q.png")
        plot_gates(ansatz, figures / f"real_amplitudes_{n}q.png", f"RealAmplitudes · {n} qubits")
        plot_gates(feature.compose(ansatz), figures / f"vqc_decomposed_{n}q.png",
                   f"Decomposed parameterized VQC · {n} qubits")

    baseline, sensitivity, repeats, gradients, baseline_by_name = [], [], [], {}, {}
    for name, data in datasets.items():
        X, T, y, yt = (data[k] for k in ("X_train", "X_test", "y_train", "y_test"))
        for seed, repeat in [*((s, False) for s in INITIALIZATION_SEEDS), (42, True)]:
            print(f"Training {name}, initialization {seed}{' (repeat)' if repeat else ''}", flush=True)
            run = train_vqc(X, y, T, yt, seed=seed)
            key = "repeat-42" if repeat else f"init-{seed}"
            summary = save_vqc_run(output / name / key, run, data, name, repeat)
            if repeat:
                first = baseline_by_name[name]
                repeat_check = dict(dataset=name, max_weight_difference=float(np.max(np.abs(first.optimized - run.optimized))),
                                    max_loss_history_difference=float(np.max(np.abs(first.history_loss - run.history_loss)))
                                    if first.history_loss.shape == run.history_loss.shape else None,
                                    predictions_equal=bool(np.array_equal(first.test_predictions, run.test_predictions)))
                repeats.append(repeat_check)
                continue
            sensitivity.append(summary)
            if seed != 42:
                continue
            baseline_by_name[name] = run
            baseline.append(summary)
            plot_training(name, run, figures)
            plot_probabilities(name, run.test_probabilities, yt, figures)
            plot_vqc_confusion(name, summary["confusion_matrix"], figures)

            feature, ansatz = make_vqc_circuits(X.shape[1])
            grad = verify_gradients(X[:3], y[:3], run.initial)
            direct = circuit_probabilities(feature, ansatz, X[:3], run.initial)
            native = run.model.neural_network.forward(X[:3], run.initial)
            grad["native_probability_max_error"] = float(np.max(np.abs(direct - native)))
            if grad["probability_max_error"] > 1e-6 or grad["loss_max_error"] > 1e-5 or grad["native_probability_max_error"] > 1e-9:
                raise ValueError(f"Gradient verification failed for {name}")
            grad_folder = output / name
            np.savez_compressed(grad_folder / "gradient_verification.npz",
                                **{k: v for k, v in grad.items() if isinstance(v, np.ndarray)})
            gradients[name] = {k: float(v) for k, v in grad.items() if np.isscalar(v)}
            plot_gradient(name, grad, figures)

            if name != "wine":
                axis = np.linspace(0, np.pi, 30)
                xx, yy = np.meshgrid(axis, axis)
                grid = np.column_stack((xx.ravel(), yy.ravel()))
                rbf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42).fit(X, y)
                with np.load(phase3 / name / "kernels_predictions.npz", allow_pickle=False) as saved:
                    if not np.array_equal(saved["train_indices"], data["train_indices"]):
                        raise ValueError("Phase 3 split mismatch")
                    qsvc = SVC(kernel="precomputed", C=1.0, random_state=42).fit(saved["K_train"], y)
                    if not np.array_equal(qsvc.predict(saved["K_test"]), saved["test_predictions"]):
                        raise ValueError("Phase 3 prediction mismatch")
                from quantumml_lab.quantum.feature_maps import make_feature_map
                from quantumml_lab.quantum.quantum_kernel_clf import ExactStatevectorKernel
                kernel = ExactStatevectorKernel(make_feature_map(2))
                scores = (rbf.decision_function(grid), qsvc.decision_function(kernel.evaluate(grid, X)),
                          run.model.predict_proba(grid)[:, 1] - 0.5)
                plot_three_boundaries(name, X, T, y, yt, scores, figures)

    demo_data = datasets["moons"]
    demo = gradient_descent_demo(demo_data["X_train"][:8], demo_data["y_train"][:8])
    demo["train_indices"] = demo_data["train_indices"][:8].tolist()
    write_json(output / "gradient_descent_demo.json", demo)
    plot_gradient_descent_demo(demo, figures / "gradient_descent_demo.png")
    save_results(output / "baseline", baseline)
    save_results(output / "sensitivity", sensitivity)
    stats = []
    for name in DATASET_NAMES:
        values = np.array([r["test_accuracy"] for r in sensitivity if r["dataset"] == name])
        losses = np.array([r["final_loss"] for r in sensitivity if r["dataset"] == name])
        stats.append(dict(dataset=name, n_runs=len(values), seeds=list(INITIALIZATION_SEEDS),
                          test_accuracy_mean=float(values.mean()), test_accuracy_std=float(values.std(ddof=1)),
                          final_loss_mean=float(losses.mean()), final_loss_std=float(losses.std(ddof=1)),
                          std_ddof=1))
    write_json(output / "sensitivity_summary.json", stats)
    write_json(output / "reproducibility.json", repeats)
    write_json(output / "gradient_verification.json", gradients)
    plot_sensitivity(sensitivity, figures)
    plot_four_accuracy(phase2_rows + phase3_rows + baseline, figures)
    write_json(output / "figure_manifest.json", [str(p.relative_to(output)) for p in sorted(figures.glob("*.png"))])
    return baseline, stats
