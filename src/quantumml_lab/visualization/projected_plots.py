"""Plots from Phase 5 arrays and diagnostics."""
import numpy as np
from .plots import _style, _save, plt, COLORS


def plot_projected(name, Z, y, fidelity, projected, spectra, path, model, X, T, yt, extractor):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for c in (0, 1):
        axes[0, 0].hist(Z[y == c].ravel(), bins=np.linspace(-1, 1, 25), density=True,
                        histtype="step", lw=2, label=f"Class {c}", color=COLORS[c])
    axes[0, 0].set(title="Training Pauli values", xlabel="Expectation", ylabel="Density")
    axes[0, 0].legend()
    im = axes[0, 1].imshow(Z.T, aspect="auto", vmin=-1, vmax=1, cmap="coolwarm")
    axes[0, 1].set(title="Local Pauli expectations", xlabel="Training row", ylabel="Pauli coordinate")
    fig.colorbar(im, ax=axes[0, 1])
    corr = np.corrcoef(Z.T)
    im = axes[1, 0].imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[1, 0].set(title="Feature correlation", xlabel="Coordinate", ylabel="Coordinate")
    fig.colorbar(im, ax=axes[1, 0])
    for c in (0, 1):
        axes[1, 1].scatter(Z[y == c, 0], Z[y == c, 1], s=22, alpha=.65, label=f"Class {c}", color=COLORS[c])
    axes[1, 1].set(title="Qubit 0 projection", xlabel="X expectation", ylabel="Y expectation")
    axes[1, 1].legend()
    fig.suptitle(f"{name.title()} · Projected features")
    _save(fig, path / f"{name}_features.png")

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    order = np.argsort(y, kind="stable")
    for a, K, title in zip(ax[0], (fidelity, projected), ("Fidelity", "Projected RBF")):
        im = a.imshow(K[np.ix_(order, order)], vmin=0, vmax=1, cmap="viridis")
        a.set(title=title, xlabel="Class-sorted training row", ylabel="Class-sorted training row")
        fig.colorbar(im, ax=a)
    for K, eig, label, color in zip((fidelity, projected), spectra, ("Fidelity", "Projected"), COLORS):
        ax[1, 0].plot(np.arange(1, len(eig)+1), eig[::-1], label=label, color=color)
        i, j = np.triu_indices(len(y), 1)
        same = y[i] == y[j]
        for mask, ls, group in ((same, "-", "within"), (~same, "--", "between")):
            ax[1, 1].hist(K[i[mask], j[mask]], bins=np.linspace(0, 1, 25), density=True,
                          histtype="step", linestyle=ls, color=color, label=f"{label} {group}")
    ax[1, 0].set(title="Eigenvalue spectrum", xlabel="Eigenvalue index", ylabel="Eigenvalue")
    ax[1, 0].legend()
    ax[1, 1].set(title="Off-diagonal similarities", xlabel="Kernel value", ylabel="Density")
    ax[1, 1].legend(fontsize=8)
    fig.suptitle(f"{name.title()} · Kernel diagnostics")
    _save(fig, path / f"{name}_kernels.png")
    if X.shape[1] == 2:
        axis = np.linspace(0, np.pi, 30)
        xx, yy = np.meshgrid(axis, axis)
        grid = extractor.transform(np.column_stack((xx.ravel(), yy.ravel())))
        from quantumml_lab.quantum.projected_kernel import projected_rbf
        scores = model.decision_function(projected_rbf(grid, Z, 1/Z.shape[1])).reshape(xx.shape)
        fig, a = plt.subplots(figsize=(6, 5), layout="constrained")
        a.contourf(xx, yy, scores, levels=[-1e10, 0, 1e10], colors=COLORS[:2], alpha=.18)
        for c in (0, 1):
            a.scatter(X[y == c, 0], X[y == c, 1], color=COLORS[c], s=20, label=f"Train {c}")
            a.scatter(T[yt == c, 0], T[yt == c, 1], color=COLORS[c], marker="x", s=35, label=f"Test {c}")
        a.set(xlim=(0, np.pi), ylim=(0, np.pi), xlabel="Angle 1", ylabel="Angle 2", title=f"{name.title()} · Projected SVM")
        a.legend()
        _save(fig, path / f"{name}_boundary.png")


def plot_comparisons(rows, alignments, path):
    _style()
    import pandas as pd
    df = pd.DataFrame(rows)
    for metric, title, filename in (("test_accuracy", "Test accuracy", "accuracy"),
                                    ("training_seconds", "Training time (s)", "training_time"),
                                    ("inference_seconds", "Batch inference time (s)", "inference_time")):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        df.pivot(index="dataset", columns="model", values=metric).plot.bar(ax=ax, rot=0)
        ax.set(title=title, xlabel="Dataset", ylabel=title)
        if metric != "test_accuracy":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        _save(fig, path / f"{filename}.png")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    pd.DataFrame(alignments).set_index("dataset")[["fidelity", "projected", "rbf"]].plot.bar(ax=ax, rot=0)
    ax.set(title="Training kernel-target alignment", ylabel="Uncentered KTA", xlabel="Dataset")
    _save(fig, path / "alignment.png")


def plot_projected_confusion(name, matrix, path):
    _style()
    fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
    values = np.asarray(matrix)
    im = ax.imshow(values, cmap="Blues", vmin=0)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=13,
                color="white" if v > values.max()/2 else "#222222")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Class 0", "Class 1"],
           yticklabels=["Class 0", "Class 1"], xlabel="Predicted label", ylabel="True label",
           title=f"{name.title()} · Projected SVM")
    fig.colorbar(im, ax=ax, label="Samples", shrink=.8)
    _save(fig, path / f"{name}_projected_svm_confusion.png")
