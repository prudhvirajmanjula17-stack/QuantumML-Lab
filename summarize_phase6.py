"""Summarize frozen Phase 6 results without evaluating the holdout again."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from quantumml_lab.research.circuits import feature_circuit, ansatz_circuit, encode, project
from quantumml_lab.research.search_space import baseline
from quantumml_lab.research.evaluation import dump
from quantumml_lab.visualization.plots import _style, _save, plt

p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/phase6-seed-42")
dest = p/"evaluation"
fig = dest/"figures"
outer = pd.DataFrame(json.loads((p/"outer_scores.json").read_text()))
summary = outer.groupby(["dataset","family"])[["accuracy","balanced_accuracy","f1"]].agg(["mean","std"])
summary.to_csv(p/"nested_summary.csv")
fresh = pd.DataFrame(json.loads((dest/"fresh_results.json").read_text()))
fresh.groupby(["dataset","family","variant"])[["accuracy","balanced_accuracy"]].agg(["mean","std"]).to_csv(dest/"fresh_summary.csv")
hist = pd.DataFrame(json.loads((dest/"historical_results.json").read_text()))
hist.drop(columns=["config"]).to_csv(dest/"historical_summary.csv", index=False)
configs = json.loads((p/"frozen_configurations.json").read_text())["configurations"]
complexity = []
for r in hist.to_dict("records"):
    name, family, variant = r["dataset"], r["family"], r["variant"]
    if family not in ("qsvc","pqk","vqc"):
        continue
    cfg = baseline(family) if variant == "original" else configs[name][family]["config"]
    stem = f"{name}_{family}_{variant}"
    with np.load(dest/f"{stem}.npz") as f:
        X = f["X_train"].copy()
        support = f["support"].copy() if "support" in f else None
        weights = f["weights"].copy() if "weights" in f else None
    circuit = feature_circuit(X.shape[1], cfg)
    if family == "vqc":
        circuit = circuit.compose(ansatz_circuit(X.shape[1], cfg))
    from qiskit import transpile
    circuit = transpile(circuit, basis_gates=["h","p","cx","ry","rz","rx"], optimization_level=0)
    complexity.append(dict(dataset=name, family=family, variant=variant, depth=circuit.depth(),
                           gates=dict(circuit.count_ops()), quantum_weights=0 if weights is None else len(weights),
                           support_vectors=None if support is None else len(support)))
    if family == "pqk":
        Z = project(encode(X,cfg), X.shape[1],cfg["observables"])
        mean, scale = np.zeros(Z.shape[1]), np.ones(Z.shape[1])
        if cfg["standardize"]:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler().fit(Z)
            mean, scale = scaler.mean_, scaler.scale_
        W = (Z-mean)/scale
        distances = np.sum((W[:,None]-W[None,:])**2,axis=2)[np.triu_indices(len(W),1)]
        positive = distances[distances > 1e-12]
        denom = W.shape[1] if cfg["gamma_rule"] == "dimension" else (np.median(positive) if len(positive) else 1.)
        np.savez_compressed(dest/f"{stem}_projection_transform.npz", mean=mean, scale=scale,
                            support_features=W[support], gamma=cfg["gamma"]/denom)
    if family == "qsvc":
        np.savez_compressed(dest/f"{stem}_support_states.npz", states=encode(X[support],cfg))
dump(dest/"circuit_complexity.json", complexity)
_style()
for name in ("moons","circles","wine"):
    figu, ax = plt.subplots(figsize=(7,4.5),layout="constrained")
    for variant in ("original","optimized"):
        info = json.loads((dest/f"{name}_vqc_{variant}_info.json").read_text())
        if variant == "original":
            src = p.parent/"phase4-seed-42"/name/"init-42"/"run.npz"
            with np.load(src) as f:
                losses = f["objective_loss"]
        else:
            losses = info["optimizer"]["history"]
        ax.plot(range(1,len(losses)+1),losses,label=variant)
    ax.set(title=f"{name.title()} · Final VQC training",xlabel="Objective evaluation",ylabel="Cross-entropy (bits)")
    ax.legend()
    _save(figu,fig/f"{name}_vqc_final_loss.png")

trials = pd.read_json(p/"trial_history.jsonl",lines=True)
for name in ("moons","circles","wine"):
    figu, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for family in ("qsvc","pqk","vqc"):
        part = trials[(trials.dataset==name)&(trials.family==family)&
                      (trials.context=="full-training")&(trials.stage=="screen")]
        base = baseline(family)
        part = part[part.config.map(lambda c: all(c.get(k)==v for k,v in base.items() if k!="bandwidth"))].copy()
        part["bandwidth"] = part.config.map(lambda c:c["bandwidth"])
        part["score"] = part.scores.map(lambda s:s["balanced_accuracy"])
        part["kta"] = part["info"].map(lambda i:i.get("kta",np.nan))
        agg = part.groupby("bandwidth")[["score","kta"]].mean()
        axes[0].plot(agg.index,agg.score,"o-",label=family)
        if agg.kta.notna().any():
            axes[1].plot(agg.index,agg.kta,"o-",label=family)
    for a,title in zip(axes,("Inner balanced accuracy","Training KTA")):
        a.set(title=title,xlabel="Input bandwidth multiplier")
        a.legend()
    figu.suptitle(f"{name.title()} · Baseline settings with bandwidth varied")
    _save(figu,fig/f"{name}_bandwidth_controlled.png")
dump(dest/"figure_manifest.json",[str(f.relative_to(dest)) for f in sorted(fig.glob("*.png"))])
print("Summaries and supplementary figures saved.")
