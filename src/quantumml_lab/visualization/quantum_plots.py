"""Figures for ideal quantum fidelity experiments."""
from pathlib import Path

import numpy as np
from qiskit import transpile
from matplotlib.patches import Circle, FancyBboxPatch

from .plots import COLORS, _class_handles, _save, _style, plt


def plot_circuit(circuit, path: Path, title: str):
    """Draw decomposed gates, preserving wire dependencies and gate order."""
    _style()
    circuit = transpile(circuit, basis_gates=["h", "p", "cx", "rz", "ry", "rx", "x", "u"],
                        optimization_level=0)
    n = circuit.num_qubits
    last = [-1] * n
    gates = []
    for item in circuit.data:
        qubits = [circuit.find_bit(q).index for q in item.qubits]
        slot = max(last[q] for q in qubits) + 1
        for q in qubits:
            last[q] = slot
        gates.append((slot, qubits, item.operation))
    slots = max(last) + 1
    fig, ax = plt.subplots(figsize=(max(8, slots * 0.78 + 1.3), max(2.8, n * 0.8 + 1.5)),
                           layout="constrained")
    for q in range(n):
        ax.plot([-0.3, slots + 0.2], [q, q], color="#4b5563", lw=1.2, zorder=1)
        ax.text(-0.45, q, f"q{q}", ha="right", va="center")
    for slot, qubits, gate in gates:
        x = slot + 0.3
        if gate.name == "cx":
            control, target = qubits
            ax.plot([x, x], [control, target], color="#374151", lw=1.4, zorder=2)
            ax.add_patch(Circle((x, control), 0.075, color="#374151", zorder=3))
            ax.add_patch(Circle((x, target), 0.19, facecolor="white", edgecolor="#374151", zorder=3))
            ax.plot([x - 0.14, x + 0.14], [target, target], color="#374151", zorder=4)
            ax.plot([x, x], [target - 0.14, target + 0.14], color="#374151", zorder=4)
            continue
        q = qubits[0]
        label = gate.name.upper()
        if gate.params:
            param = gate.params[0]
            symbols = sorted(getattr(param, "parameters", []), key=str)
            if gate.name == "p" and symbols:
                label = "P" + ",".join(str(s).replace("x[", "").replace("]", "") for s in symbols)
            elif len(gate.params) == 1:
                label += f"({float(param):.2f})"
        ax.add_patch(FancyBboxPatch((x - 0.42, q - 0.23), 0.84, 0.46,
                                    boxstyle="round,pad=0.02", facecolor="#e0f2fe",
                                    edgecolor="#0072B2", zorder=3))
        ax.text(x, q, label, ha="center", va="center", fontsize=7.5, zorder=4)
    ax.set(xlim=(-1.0, slots + 0.4), ylim=(n - 0.35, -0.55), title=title)
    ax.axis("off")
    fig.supxlabel("P0 = P(2x₀)  ·  P0,1 = P(2(π−x₀)(π−x₁))  ·  analogous for other pairs"
                  if circuit.num_parameters else "Phase angles in radians", fontsize=8)
    _save(fig, path)


def plot_kernel(K, y, path, name):
    _style()
    order = np.argsort(y, kind="stable")
    fig, ax = plt.subplots(figsize=(5.8, 5), layout="constrained")
    im = ax.imshow(K[np.ix_(order, order)], vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    split = np.count_nonzero(y == 0) - 0.5
    ax.axhline(split, color="white", lw=1)
    ax.axvline(split, color="white", lw=1)
    ax.set(title=f"{name.title()} · Fidelity Gram matrix", xlabel="Training sample (class sorted)",
           ylabel="Training sample (class sorted)")
    fig.colorbar(im, ax=ax, label="Fidelity")
    _save(fig, path)


def plot_kernel_distribution(K, y, path, name):
    _style()
    i, j = np.triu_indices(len(y), k=1)
    same = y[i] == y[j]
    fig, ax = plt.subplots(figsize=(6, 4.3), layout="constrained")
    bins = np.linspace(0, 1, 31)
    for mask, label, color in ((same, "Same class", COLORS[0]), (~same, "Different classes", COLORS[1])):
        ax.hist(K[i[mask], j[mask]], bins=bins, density=True, histtype="step", linewidth=2,
                label=label, color=color)
    ax.set(title=f"{name.title()} · Off-diagonal fidelities", xlabel="Fidelity", ylabel="Density")
    ax.legend()
    ax.grid(alpha=0.15)
    _save(fig, path)


def plot_qsvc_boundary(name, X, T, y, yt, kernel, model, path):
    _style()
    axis = np.linspace(0, np.pi, 30)
    xx, yy = np.meshgrid(axis, axis)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    scores = model.decision_function(kernel.evaluate(grid, X)).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.contourf(xx, yy, scores, levels=[-np.inf, 0, np.inf], colors=COLORS, alpha=0.18)
    if scores.min() < 0 < scores.max():
        ax.contour(xx, yy, scores, levels=[0], colors="#333333", linewidths=1.5)
    for coords, labels, marker in ((X, y, "o"), (T, yt, "^")):
        for label, color in enumerate(COLORS):
            points = coords[labels == label]
            ax.scatter(points[:, 0], points[:, 1], color=color, marker=marker, s=28,
                       edgecolors="white", linewidths=0.4)
    from matplotlib.lines import Line2D
    handles = _class_handles() + [Line2D([], [], marker=m, linestyle="", color="#444444", label=l)
                                  for m, l in (("o", "Train"), ("^", "Test"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=4)
    ax.set(title=f"{name.title()} · QSVC decision boundary", xlabel="Feature 1 (radians)",
           ylabel="Feature 2 (radians)", xlim=(0, np.pi), ylim=(0, np.pi))
    ax.set_aspect("equal")
    _save(fig, path)


def plot_comparison(baseline, quantum, directory):
    _style()
    names = ["moons", "circles", "wine"]
    rows = baseline + quantum
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    x = np.arange(3)
    for offset, model, color in zip((-1, 0, 1), ("SVC_linear", "SVC_rbf", "QSVC"),
                                    (COLORS[0], COLORS[1], "#009E73")):
        values = [next(r["test_accuracy"] for r in rows if r["dataset"] == name and r["model"] == model)
                  for name in names]
        bars = ax.bar(x + offset * 0.25, values, width=0.25, color=color, label=model)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=2, fontsize=8)
    ax.set(xticks=x, xticklabels=[n.title() for n in names], ylim=(0, 1.13),
           ylabel="Test accuracy", title="Classical and quantum classifiers")
    fig.legend(loc="outside lower center", ncols=3)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, directory / "accuracy_comparison.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, key, title in zip(axes, ("training_seconds", "inference_seconds"), ("Training", "Test-batch inference")):
        for offset, model, color in zip((-1, 0, 1), ("SVC_linear", "SVC_rbf", "QSVC"),
                                        (COLORS[0], COLORS[1], "#009E73")):
            values = [next(r[key] for r in rows if r["dataset"] == name and r["model"] == model)
                      for name in names]
            ax.bar(x + offset * 0.25, values, width=0.25, color=color, label=model)
        ax.set(xticks=x, xticklabels=[n.title() for n in names], yscale="log", ylabel="Seconds (log scale)",
               title=title)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Measured execution time · native QSVC includes kernel evaluation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    _save(fig, directory / "execution_time_comparison.png")


def plot_alignment(rows, directory):
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    x = np.arange(len(rows))
    for offset, key, label, color in ((-0.18, "quantum", "Quantum fidelity", COLORS[0]),
                                      (0.18, "rbf", "Classical RBF", COLORS[1])):
        ax.bar(x + offset, [r[key] for r in rows], width=0.36, color=color, label=label)
    ax.set(xticks=x, xticklabels=[r["dataset"].title() for r in rows],
           ylabel="Uncentered alignment", title="Training kernel-target alignment")
    fig.legend(loc="outside lower center", ncols=2)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, directory / "kernel_target_alignment.png")
