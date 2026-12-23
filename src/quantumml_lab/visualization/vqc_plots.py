"""Phase 4 figures from fitted models and recorded VQC experiments."""
from pathlib import Path

import numpy as np
from qiskit import transpile
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.lines import Line2D

from .plots import COLORS, _class_handles, _save, _style, plt


def plot_architecture(path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(11, 3.2), layout="constrained")
    labels = ["Features x", "ZZ feature\nmap", "RealAmplitudes\nansatz θ", "Parity\nprobabilities", "Cross-entropy\nloss"]
    for i, label in enumerate(labels):
        x = i * 2.2
        ax.add_patch(FancyBboxPatch((x, 1), 1.8, 0.9, boxstyle="round,pad=0.05",
                                   facecolor="#e0f2fe" if i < 3 else "#e1f3eb", edgecolor="#374151"))
        ax.text(x + 0.9, 1.45, label, ha="center", va="center")
        if i < 4:
            ax.annotate("", xy=(x + 2.2, 1.45), xytext=(x + 1.85, 1.45),
                        arrowprops={"arrowstyle": "->", "color": "#374151"})
    ax.annotate("COBYLA updates θ", xy=(5.3, 0.95), xytext=(8.8, 0.3), ha="center",
                arrowprops={"arrowstyle": "->", "connectionstyle": "angle,angleA=180,angleB=90,rad=0"})
    ax.set(xlim=(-0.2, 10.8), ylim=(0, 2.4), title="Variational quantum classifier")
    ax.axis("off")
    _save(fig, path)


def plot_circuit_blocks(n, path):
    _style()
    fig, ax = plt.subplots(figsize=(8, max(3, n * 0.7 + 1.6)), layout="constrained")
    for q in range(n):
        ax.plot([0, 7], [q, q], color="#4b5563", lw=1)
        ax.text(-0.1, q, f"q{q}", ha="right", va="center")
    for x, label, color in ((1, "ZZ feature map\nreps = 2", "#e0f2fe"),
                            (4, f"RealAmplitudes\nreps = 3 · {4*n} weights", "#e1f3eb")):
        ax.add_patch(FancyBboxPatch((x, -0.35), 2.1, n - 0.3, boxstyle="round,pad=0.04",
                                   facecolor=color, edgecolor="#374151", zorder=3))
        ax.text(x + 1.05, (n - 1) / 2, label, ha="center", va="center", zorder=4)
    ax.set(xlim=(-0.5, 7.2), ylim=(n - 0.25, -0.55), title=f"Parameterized VQC circuit · {n} qubits")
    ax.axis("off")
    _save(fig, path)


def plot_gates(circuit, path, title, columns=14):
    """Render actual decomposed gates in successive wire-ordered sections."""
    _style()
    circuit = transpile(circuit, basis_gates=["h", "p", "cx", "ry", "rz", "rx", "x", "u"],
                        optimization_level=0)
    n = circuit.num_qubits
    last = [-1] * n
    gates = []
    for item in circuit.data:
        qs = [circuit.find_bit(q).index for q in item.qubits]
        slot = max(last[q] for q in qs) + 1
        for q in qs:
            last[q] = slot
        gates.append((slot, qs, item.operation))
    sections = (max(last) + columns) // columns
    fig, axes = plt.subplots(sections, 1, figsize=(11, max(2.8, sections * (n * 0.48 + 1))),
                             layout="constrained", squeeze=False)
    for section, ax in enumerate(axes[:, 0]):
        for q in range(n):
            ax.plot([-0.15, columns], [q, q], color="#4b5563", lw=1)
            ax.text(-0.3, q, f"q{q}", ha="right", va="center", fontsize=9)
        for slot, qs, gate in gates:
            if slot // columns != section:
                continue
            x = slot % columns + 0.45
            if gate.name == "cx":
                c, t = qs
                ax.plot([x, x], [c, t], color="#374151", zorder=2)
                ax.add_patch(Circle((x, c), 0.07, color="#374151", zorder=3))
                ax.add_patch(Circle((x, t), 0.18, facecolor="white", edgecolor="#374151", zorder=3))
                ax.plot([x-0.13, x+0.13], [t, t], color="#374151", zorder=4)
                ax.plot([x, x], [t-0.13, t+0.13], color="#374151", zorder=4)
                continue
            q = qs[0]
            label = gate.name.upper()
            if gate.params:
                param = gate.params[0]
                symbols = sorted(getattr(param, "parameters", []), key=str)
                if symbols:
                    ids = ",".join(str(s).replace("x[", "").replace("θ[", "").replace("]", "") for s in symbols)
                    label = f"RY(θ{ids})" if gate.name == "ry" else f"{label}{ids}"
                else:
                    label += f"({float(param):.1f})"
            ax.add_patch(FancyBboxPatch((x-0.41, q-0.23), 0.82, 0.46, boxstyle="round,pad=0.02",
                                       facecolor="#e0f2fe", edgecolor="#0072B2", zorder=3))
            ax.text(x, q, label, ha="center", va="center", fontsize=8, zorder=4)
        ax.set(xlim=(-0.8, columns + 0.1), ylim=(n-0.4, -0.6))
        ax.axis("off")
    fig.suptitle(title)
    fig.supxlabel("Pᵢ = P(2xᵢ); Pᵢ,ⱼ = P(2(π−xᵢ)(π−xⱼ)); θ denotes trainable angles",
                  fontsize=8)
    _save(fig, path)


def plot_vqc_confusion(name, matrix, directory):
    _style()
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(4.5, 4), layout="constrained")
    im = ax.imshow(values, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=13,
                color="white" if value > values.max() / 2 else "#222222")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Class 0", "Class 1"],
           yticklabels=["Class 0", "Class 1"], xlabel="Predicted label", ylabel="True label",
           title=f"{name.title()} · VQC")
    fig.colorbar(im, ax=ax, label="Samples", shrink=0.8)
    _save(fig, directory / f"{name}_vqc_confusion.png")


def plot_training(name, run, directory):
    _style()
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    ax.plot(np.arange(1, len(run.history_loss)+1), run.history_loss, color=COLORS[0], lw=1.5)
    ax.set(title=f"{name.title()} · COBYLA objective", xlabel="Objective evaluation", ylabel="Cross-entropy (bits)")
    ax.grid(alpha=0.2)
    _save(fig, directory / f"{name}_loss.png")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    x = np.arange(len(run.optimized))
    ax.plot(x, run.initial, "o--", color=COLORS[1], label="Initial")
    ax.plot(x, run.optimized, "o-", color=COLORS[0], label="Optimized")
    ax.set(title=f"{name.title()} · Circuit parameters", xlabel="Weight index", ylabel="Angle (radians)", xticks=x)
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, directory / f"{name}_weights.png")


def plot_probabilities(name, probabilities, labels, directory):
    _style()
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    for label, color in enumerate(COLORS):
        ax.hist(probabilities[labels == label, 1], bins=np.linspace(0, 1, 16),
                histtype="step", linewidth=2, color=color, label=f"True class {label}")
    ax.set(title=f"{name.title()} · Test probabilities", xlabel="Predicted P(class 1)", ylabel="Samples")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, directory / f"{name}_probabilities.png")


def plot_gradient(name, result, directory):
    _style()
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    x = np.arange(len(result["loss_shift"]))
    ax.plot(x, result["loss_shift"], "o-", color=COLORS[0], label="Shift + chain rule")
    ax.plot(x, result["loss_finite"], "x", color=COLORS[1], markersize=8, label="Finite difference")
    ax.set(title=f"{name.title()} · Gradient verification", xlabel="Weight index", ylabel="Loss derivative")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, directory / f"{name}_gradient.png")


def plot_sensitivity(rows, directory):
    _style()
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    seeds = [42, 7, 19, 73]
    x = np.arange(3)
    for i, seed in enumerate(seeds):
        values = [next(r["test_accuracy"] for r in rows if r["dataset"] == name and r["seed"] == seed)
                  for name in ("moons", "circles", "wine")]
        ax.bar(x + (i-1.5)*0.2, values, width=0.2, label=f"Init {seed}")
    ax.set(xticks=x, xticklabels=["Moons", "Circles", "Wine"], ylim=(0, 1.05),
           title="Initialization sensitivity · fixed splits", ylabel="Test accuracy")
    fig.legend(loc="outside lower center", ncols=4)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, directory / "initialization_sensitivity.png")


def plot_gradient_descent_demo(demo, path):
    _style()
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    ax.plot(range(len(demo["loss"])), demo["loss"], "o-", color=COLORS[0])
    ax.set(title="Moons · Training-only gradient descent demo",
           xlabel="Update step", ylabel="Cross-entropy (bits)")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_three_boundaries(name, X, T, y, yt, scores, directory):
    _style()
    axis = np.linspace(0, np.pi, 30)
    xx, yy = np.meshgrid(axis, axis)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained", sharex=True, sharey=True)
    for ax, title, values in zip(axes, ("RBF SVM", "QSVC", "VQC"), scores):
        values = np.asarray(values).reshape(xx.shape)
        ax.contourf(xx, yy, values, levels=[-np.inf, 0, np.inf], colors=COLORS, alpha=0.18)
        if values.min() < 0 < values.max():
            ax.contour(xx, yy, values, levels=[0], colors="#333333", linewidths=1.4)
        for coords, labels, marker in ((X, y, "o"), (T, yt, "^")):
            for label, color in enumerate(COLORS):
                points = coords[labels == label]
                ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker, s=22,
                           edgecolors="white", linewidths=0.4)
        ax.set(title=title, xlabel="Feature 1 (radians)", xlim=(0, np.pi), ylim=(0, np.pi))
        ax.set_aspect("equal")
    axes[0].set_ylabel("Feature 2 (radians)")
    handles = _class_handles() + [Line2D([], [], marker=m, linestyle="", color="#444444", label=l)
                                  for m, l in (("o", "Train"), ("^", "Test"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    fig.suptitle(f"{name.title()} · Decision boundaries")
    _save(fig, directory / f"{name}_three_boundaries.png")


def plot_four_accuracy(rows, directory):
    _style()
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    x = np.arange(3)
    for i, model in enumerate(("SVC_linear", "SVC_rbf", "QSVC", "VQC")):
        values = [next(r["test_accuracy"] for r in rows if r["dataset"] == name and r["model"] == model)
                  for name in ("moons", "circles", "wine")]
        bars = ax.bar(x + (i-1.5)*0.2, values, width=0.2, label=model,
                      color=(COLORS[0], COLORS[1], "#009E73", "#7B61A8")[i])
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=2, fontsize=8)
    ax.set(xticks=x, xticklabels=["Moons", "Circles", "Wine"], ylim=(0, 1.13),
           title="Four-model comparison", ylabel="Test accuracy")
    fig.legend(loc="outside lower center", ncols=4)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, directory / "four_model_accuracy.png")
