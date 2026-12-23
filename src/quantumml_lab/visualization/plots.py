"""Publication-oriented figures from prepared data and fitted baselines."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from quantumml_lab.classical.svm import BaselineResult
from quantumml_lab.data.data_loader import PreparedDataset, load_raw_dataset

COLORS = ("#0072B2", "#D55E00")
LABELS = ("Class 0", "Class 1")


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _coordinates(dataset: PreparedDataset):
    train, test = dataset.X_train, dataset.X_test
    if dataset.name == "wine":
        raw, _, indices = load_raw_dataset("wine", dataset.seed)
        lookup = {int(index): row for row, index in enumerate(indices)}
        train_rows = raw[[lookup[int(i)] for i in dataset.train_indices]]
        test_rows = raw[[lookup[int(i)] for i in dataset.test_indices]]
        projection = dataset.preprocessor[:-1]
        return projection.transform(train_rows)[:, :2], projection.transform(test_rows)[:, :2]
    return train, test


def _class_handles():
    return [Line2D([], [], marker="o", linestyle="", color=color, label=label)
            for color, label in zip(COLORS, LABELS)]


def plot_dataset(dataset: PreparedDataset, directory: Path):
    _style()
    train, test = _coordinates(dataset)
    xlabel, ylabel = ("PC 1", "PC 2") if dataset.name == "wine" else ("Feature 1 (radians)", "Feature 2 (radians)")
    for split in (False, True):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
        for label, color in enumerate(COLORS):
            if split:
                for coords, labels, marker in ((train, dataset.y_train, "o"), (test, dataset.y_test, "^")):
                    points = coords[labels == label]
                    ax.scatter(points[:, 0], points[:, 1], c=color, marker=marker, s=35,
                               edgecolors="white", linewidths=0.4, alpha=0.85)
            else:
                points = np.concatenate([train[dataset.y_train == label], test[dataset.y_test == label]])
                ax.scatter(points[:, 0], points[:, 1], c=color, s=35,
                           edgecolors="white", linewidths=0.4, alpha=0.85)
        handles = _class_handles()
        if split:
            handles.extend(Line2D([], [], marker=marker, linestyle="", color="#444444", label=label)
                           for marker, label in (("o", "Train"), ("^", "Test")))
        ax.legend(handles=handles, loc="best", frameon=True)
        title = "Train / test split" if split else ("PCA projection" if dataset.name == "wine" else "Dataset")
        ax.set(title=f"{dataset.name.title()} · {title}",
               xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.18)
        suffix = "split" if split else ("pca" if dataset.name == "wine" else "scatter")
        _save(fig, directory / f"{dataset.name}_{suffix}.png")


def plot_boundaries(dataset: PreparedDataset, models: dict[str, BaselineResult], directory: Path):
    """Use decision scores on the handbook's 30 × 30 angle grid."""
    if dataset.name not in {"moons", "circles"}:
        raise ValueError("Decision contours require a two-dimensional synthetic dataset")
    _style()
    axis = np.linspace(0, np.pi, 30)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharex=True, sharey=True)
    for ax, (kernel, result) in zip(axes, models.items()):
        scores = result.model.decision_function(grid).reshape(xx.shape)
        ax.contourf(xx, yy, scores, levels=[-np.inf, 0, np.inf], colors=COLORS, alpha=0.18)
        if scores.min() < 0 < scores.max():
            ax.contour(xx, yy, scores, levels=[0], colors="#333333", linewidths=1.5)
        for coords, labels, marker in ((dataset.X_train, dataset.y_train, "o"),
                                       (dataset.X_test, dataset.y_test, "^")):
            for label, color in enumerate(COLORS):
                points = coords[labels == label]
                ax.scatter(points[:, 0], points[:, 1], c=color, marker=marker, s=26,
                           edgecolors="white", linewidths=0.4)
        ax.set(title=f"{kernel.upper()} SVM", xlabel="Feature 1 (radians)", xlim=(0, np.pi), ylim=(0, np.pi))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Feature 2 (radians)")
    handles = _class_handles() + [
        Line2D([], [], marker=m, linestyle="", color="#444444", label=l)
        for m, l in (("o", "Train"), ("^", "Test"))
    ]
    fig.legend(handles=handles, fontsize=9, loc="outside lower center", ncols=4)
    fig.suptitle(f"{dataset.name.title()} · SVM decision boundaries")
    _save(fig, directory / f"{dataset.name}_boundaries.png")


def plot_confusion(dataset: str, kernel: str, matrix: list, directory: Path):
    _style()
    fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
    values = np.asarray(matrix)
    im = ax.imshow(values, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > values.max() / 2 else "#222222", fontsize=13)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted label", ylabel="True label",
           title=f"{dataset.title()} · {kernel.upper()} SVM")
    fig.colorbar(im, ax=ax, label="Samples", shrink=0.8)
    _save(fig, directory / f"{dataset}_{kernel}_confusion.png")


def plot_accuracy(rows: list[dict], directory: Path):
    _style()
    datasets = [name for name in ("moons", "circles", "wine") if any(r["dataset"] == name for r in rows)]
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    x = np.arange(len(datasets))
    for offset, (kernel, color) in enumerate(zip(("linear", "rbf"), COLORS)):
        values = [next(r["test_accuracy"] for r in rows if r["dataset"] == name and r["model"] == f"SVC_{kernel}")
                  for name in datasets]
        bars = ax.bar(x + (offset - 0.5) * 0.35, values, width=0.35, color=color, label=f"{kernel.upper()} SVM")
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=[name.title() for name in datasets], ylim=(0, 1.12),
           ylabel="Test accuracy", title="Classical baseline comparison")
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=2)
    _save(fig, directory / "accuracy_comparison.png")
