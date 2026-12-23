"""Research figures from frozen results and recorded validation trials."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from quantumml_lab.visualization.plots import _style, _save, plt


def make_plots(output, rows, fresh):
    _style()
    dest = output/"evaluation"
    figures = dest/"figures"
    df = pd.DataFrame(rows)
    def bars(frame, index, column, value, title, filename):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        frame.pivot(index=index, columns=column, values=value).plot.bar(ax=ax, rot=0)
        ax.set(title=title, ylabel=value.replace("_", " "), xlabel=index)
        ax.legend(fontsize=8)
        _save(fig, figures/filename)
    for name in ("moons", "circles", "wine"):
        part = df[df.dataset == name]
        bars(part, "family", "variant", "historical_holdout_accuracy",
             f"{name.title()} · Historical holdout", f"{name}_historical.png")
        fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
        for variant, marker in (("original", "o"), ("optimized", "x")):
            p = part[part.variant == variant]
            ax.scatter(p.training_seconds, p.historical_holdout_accuracy, marker=marker, label=variant)
            for r in p.itertuples():
                ax.annotate(r.family, (r.training_seconds, r.historical_holdout_accuracy), fontsize=8)
        ax.set(xscale="log", xlabel="Final training seconds", ylabel="Historical accuracy",
               title=f"{name.title()} · Accuracy and cost")
        ax.legend()
        _save(fig, figures/f"{name}_cost.png")
        for family in ("qsvc", "pqk"):
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
            for ax, variant in zip(axes, ("original", "optimized")):
                with np.load(dest/f"{name}_{family}_{variant}_kernel.npz") as f:
                    K = f["K"]
                im = ax.imshow(K, vmin=0, vmax=1, cmap="viridis")
                ax.set(title=variant, xlabel="Training row", ylabel="Training row")
                fig.colorbar(im, ax=ax)
            fig.suptitle(f"{name.title()} · {family} kernel")
            _save(fig, figures/f"{name}_{family}_kernels.png")
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, variant in zip(axes, ("original", "optimized")):
            with np.load(dest/f"{name}_pqk_{variant}_features.npz") as f:
                Z, y = f["Z"], f["y"]
            for c in (0, 1):
                ax.scatter(Z[y == c, 0], Z[y == c, 1], s=15, label=f"Class {c}")
            ax.set(title=variant, xlabel="First projected coordinate", ylabel="Second coordinate")
            ax.legend()
        fig.suptitle(f"{name.title()} · Training projection")
        _save(fig, figures/f"{name}_projection.png")
        if name != "wine":
            fig, axes = plt.subplots(1, 5, figsize=(16, 3.5), layout="constrained")
            for ax, family in zip(axes, ("linear", "rbf", "qsvc", "vqc", "pqk")):
                with np.load(dest/f"{name}_{family}_optimized_grid.npz") as f:
                    ax.contourf(f["xx"], f["yy"], f["prediction"], levels=[-.5,.5,1.5],
                                cmap="coolwarm", alpha=.3)
                    ax.scatter(f["X"][:,0], f["X"][:,1], c=f["y"], cmap="coolwarm", s=9, vmin=0, vmax=1)
                    ax.scatter(f["T"][:,0], f["T"][:,1], c=f["yt"], cmap="coolwarm", marker="x", s=20, vmin=0, vmax=1)
                ax.set(title=family, xlim=(0,np.pi), ylim=(0,np.pi), xlabel="Angle 1")
            _save(fig, figures/f"{name}_boundaries.png")
    outer = pd.DataFrame(json.loads((output/"outer_scores.json").read_text()))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    groups = list(outer.groupby(["dataset", "family"]))
    ax.boxplot([g.balanced_accuracy for _, g in groups], tick_labels=[" · ".join(k) for k,_ in groups])
    ax.tick_params(axis="x", rotation=90)
    fig.suptitle("")
    ax.set(title="Outer-fold balanced accuracy", ylabel="Balanced accuracy")
    _save(fig, figures/"nested_scores.png")
    trials = pd.read_json(output/"trial_history.jsonl", lines=True)
    screen = trials[(trials.context == "full-training") & (trials.stage == "screen")]
    for name in ("moons", "circles", "wine"):
        part = screen[screen.dataset == name]
        fig, axes = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
        for family in ("qsvc", "pqk", "vqc"):
            sub = part[part.family == family].copy()
            sub["bandwidth"] = sub.config.map(lambda c: c.get("bandwidth"))
            sub["accuracy"] = sub.scores.map(lambda c: c["balanced_accuracy"])
            sub["kta"] = sub["info"].map(lambda c: c.get("kta", np.nan))
            agg = sub.groupby("bandwidth")[["accuracy","kta"]].mean()
            axes[0].plot(agg.index, agg.accuracy, "o-", label=family)
            if agg.kta.notna().any():
                axes[1].plot(agg.index, agg.kta, "o-", label=family)
        for ax, title in zip(axes, ("Inner validation balanced accuracy", "Training KTA")):
            ax.set(title=title, xlabel="Bandwidth multiplier")
            ax.legend()
        fig.suptitle(name.title()+" · All screened configurations by bandwidth")
        _save(fig, figures/f"{name}_bandwidth.png")
        sub = part[part.family == "qsvc"].copy()
        sub["bandwidth"] = sub.config.map(lambda c: c["bandwidth"])
        sub["C"] = sub.config.map(lambda c: c["C"])
        sub["score"] = sub.scores.map(lambda c: c["balanced_accuracy"])
        fig, ax = plt.subplots(figsize=(6,4), layout="constrained")
        table = sub.pivot_table(index="C", columns="bandwidth", values="score")
        im = ax.imshow(table, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set(xticks=range(len(table.columns)), xticklabels=table.columns,
               yticks=range(len(table.index)), yticklabels=table.index,
               title="QSVC screened scores", xlabel="Bandwidth", ylabel="C")
        fig.colorbar(im, ax=ax)
        _save(fig, figures/f"{name}_search_heatmap.png")
    v = trials[(trials.family == "vqc") & (trials.context == "full-training") & (trials.stage == "screen")].copy()
    v["optimizer"] = v.config.map(lambda c: c["optimizer"])
    v["score"] = v.scores.map(lambda c: c["balanced_accuracy"])
    fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
    v.boxplot(column="score", by="optimizer", ax=ax)
    fig.suptitle("")
    ax.set(title="VQC screened validation scores", ylabel="Balanced accuracy")
    _save(fig, figures/"optimizers.png")
    v["depth"] = v.config.map(lambda c: c["ansatz_reps"])
    fig, ax = plt.subplots(figsize=(6,4), layout="constrained")
    ax.scatter(v.depth, v.score, alpha=.5)
    ax.set(title="VQC complexity and validation", xlabel="Ansatz repetitions", ylabel="Balanced accuracy")
    _save(fig, figures/"complexity.png")
    f = pd.DataFrame(fresh).groupby(["dataset","family","variant"], as_index=False).accuracy.mean()
    for name in ("moons","circles"):
        bars(f[f.dataset == name], "family", "variant", "accuracy",
             f"{name.title()} · Fresh seeds mean", f"{name}_fresh.png")
    # Finalist seed variability and convergence use saved search records.
    finalist = trials[(trials.family == "vqc") & (trials.stage == "finalist") &
                      (trials.context == "full-training")].copy()
    finalist["score"] = finalist.scores.map(lambda c: c["balanced_accuracy"])
    fig, ax = plt.subplots(figsize=(7,4), layout="constrained")
    finalist.boxplot(column="score", by="seed", ax=ax)
    fig.suptitle("")
    ax.set(title="VQC finalist initialization sensitivity", ylabel="Balanced accuracy")
    _save(fig, figures/"initialization.png")
    fig, ax = plt.subplots(figsize=(8,5), layout="constrained")
    for _, r in v.groupby(["dataset", "optimizer"], sort=True).head(1).iterrows():
        loss = r["info"]["optimizer"]["history"]
        ax.plot(range(1,len(loss)+1), loss, label=f"{r.dataset} {r.optimizer}")
    ax.set(title="VQC screened loss histories", xlabel="Objective call", ylabel="Cross-entropy (bits)")
    ax.legend(fontsize=7)
    _save(fig, figures/"vqc_convergence.png")
    (dest/"figure_manifest.json").write_text(json.dumps([str(p.relative_to(dest)) for p in sorted(figures.glob("*.png"))], indent=2))
