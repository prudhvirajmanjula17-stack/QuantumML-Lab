"""Run the shared-data classical baseline experiment locally."""

from pathlib import Path

from quantumml_lab.classical.svm import train_svm
from quantumml_lab.data.data_loader import DATASET_NAMES, load_dataset
from quantumml_lab.experiments.storage import save_dataset, save_results
from quantumml_lab.visualization.plots import (
    plot_accuracy, plot_boundaries, plot_confusion, plot_dataset,
)


def run_classical(output: Path, seed: int = 42) -> list[dict]:
    """Write a new run directory. Refuse to overwrite existing contents."""
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    figures = output / "figures"
    for name in DATASET_NAMES:
        dataset = load_dataset(name, seed)
        save_dataset(output / "datasets" / name, dataset)
        plot_dataset(dataset, figures)
        models = {kernel: train_svm(dataset, kernel) for kernel in ("linear", "rbf")}
        for kernel, result in models.items():
            rows.append(result.metrics)
            plot_confusion(name, kernel, result.metrics["confusion_matrix"], figures)
        if name != "wine":
            plot_boundaries(dataset, models, figures)
    save_results(output, rows)
    plot_accuracy(rows, figures)
    return rows
