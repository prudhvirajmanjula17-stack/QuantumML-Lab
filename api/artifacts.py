"""Read-only, allowlisted access to historical research outputs."""
from functools import lru_cache
from pathlib import Path
import csv
import json
import sqlite3
import numpy as np
from quantumml_lab.quantum.metrics import kernel_target_alignment
from quantumml_lab.research.search_space import FAMILIES, baseline

ROOT = Path(__file__).resolve().parents[1]
P6 = ROOT / "results/phase6-seed-42"
P7 = ROOT / "results/phase7-seed-42-v2"
P2 = ROOT / "results/phase2-seed-42"
DATASETS = ("moons", "circles", "wine")
DOCS = ("PROJECT_SPEC.md", "ARCHITECTURE.md", "OPTIMIZATION_REPORT.md",
        "NOISE_BENCHMARK_REPORT.md", "NOISE_MODEL_SPEC.md", "IMPLEMENTATION_AUDIT.md",
        "PHASE_6_PROTOCOL.md", "TRACEABILITY.md", "PHASE_8_GUIDE.md",
        "APPLICATION_ARCHITECTURE.md", "API_DOCUMENTATION.md", "DASHBOARD_USER_GUIDE.md")

@lru_cache(maxsize=32)
def read_json(path):
    return json.loads(Path(path).read_text())

def historical():
    return read_json(P6 / "evaluation/historical_results.json")

def noise_rows():
    return read_json(P7 / "results.json")

def configs():
    return read_json(P6 / "frozen_configurations.json")["configurations"]

def config(dataset, family, variant):
    return baseline(family) if variant in ("original", "custom") else configs()[dataset][family]["config"]

def accounting():
    def totals(path):
        if not path.is_file(): raise FileNotFoundError("Benchmark cache unavailable")
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            row = db.execute("SELECT COUNT(*), SUM(circuits), SUM(shots), SUM(seconds) FROM batches").fetchone()
        return dict(batches=row[0], circuits=row[1], shots=row[2], seconds=row[3])
    primary = totals(P7 / "batches.sqlite")
    optional = totals(P7 / "optional/batches.sqlite")
    rows = noise_rows()
    new = sum(r["executed_circuits"] for r in rows)
    cached = sum(r["cached_circuits"] for r in rows)
    templates=set().union(*(set(r.get("gate_metadata",{})) for r in rows))
    return dict(primary=primary, optional=optional, total_circuits=primary["circuits"]+optional["circuits"],
        total_shots=primary["shots"]+optional["shots"], primary_new_in_v2=new,
        primary_cached_in_v2=cached, logical_evaluations=new+cached+
          sum(r["executed_circuits"]+r["cached_circuits"] for r in read_json(P7/"optional/results.json")),
        completed_invocation_seconds=read_json(P7/"execution_summary.json")["invocation_seconds"]+
          read_json(P7/"optional/execution_summary.json")["invocation_seconds"],
        interrupted_wall_seconds=None, unique_bound_circuits=None,
        distinct_primary_compiled_templates=len(templates),
        recorded_aer_submissions=primary["batches"]+optional["batches"],
        note="Counts are sampled circuit instances in distinct cache batches, not globally deduplicated circuits. Physical hardware executions: none.")

def overview_rows():
    rows = historical()
    complexity = {(r["dataset"],r["family"],r["variant"]):r for r in
                  read_json(P6/"evaluation/circuit_complexity.json")}
    return [{**r, "complexity":complexity.get((r["dataset"],r["family"],r["variant"]))} for r in rows]

def noise_summary():
    out=[]
    for r in noise_rows():
        m=r["metrics"]
        s=m["mitigation"]["normalized"] if r["family"]=="qsvc" else m
        timing=m.get("timing", {})
        if r["family"]=="qsvc":
            train=timing.get("train_kernel_seconds")
            infer=timing.get("test_kernel_seconds")
            train=train+s["classifier_fit_seconds"] if train is not None else None
            infer=infer+s["classifier_predict_seconds"] if infer is not None else None
        else:
            train=s.get("training_seconds")
            infer=s.get("inference_seconds")
        test_n=read_json(P2/f"datasets/{r['dataset']}/metadata.json")["test_shape"][0]
        out.append(dict(dataset=r["dataset"], family=r["family"], variant=r["variant"],
            mode=r["mode"], seed=r["seed"], accuracy=s["accuracy"], ideal=m["ideal"]["accuracy"],
            balanced_accuracy=s.get("balanced_accuracy"), precision=s.get("precision"),
            recall=s.get("recall"), f1=s.get("f1"), confusion_matrix=s.get("confusion_matrix"),
            training_seconds=train, inference_seconds=infer,
            inference_seconds_per_sample=infer/test_n if infer is not None else None,
            diagnostics=m.get("raw_diagnostics") if r["family"]=="qsvc" else s.get("diagnostics"),
            probability_mae=m.get("probability_mae"),
            feature_mae=m.get("feature_mae"),
            mitigation={k:v["accuracy"] for k,v in m.get("mitigation",{}).items()}))
    return out

def optimization():
    p=P6
    return dict(nested=read_json(p/"outer_scores.json"), trials=read_json(p/"search_summary.json"),
        selected=configs(), fresh=read_json(p/"evaluation/fresh_results.json"),
        alignment=read_json(ROOT/"results/phase3-seed-42/alignment.json")
        if (ROOT/"results/phase3-seed-42/alignment.json").exists() else None)

@lru_cache(maxsize=16)
def trial_rows(dataset, family):
    out=[]
    with (P6/"trial_history.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            if r["dataset"]==dataset and r["family"]==family:
                out.append({k:r.get(k) for k in ("context","config","seed","stage","index","scores","seconds")})
    return out

def matrix_data(dataset, variant, kind, seed, mode, sorted_view=True):
    if kind in ("fidelity","projected","rbf"):
        if kind=="rbf":
            # Derive the classical Gram matrix from the saved training features and recorded RBF configuration.
            from sklearn.metrics.pairwise import rbf_kernel
            from sklearn.preprocessing import StandardScaler
            with np.load(P6/f"evaluation/{dataset}_rbf_{variant}.npz") as f:
                X=f["X_train"].copy(); labels=f["y_train"].copy()
                if "scale_mean" in f:
                    X=(X-f["scale_mean"])/f["scale_std"]
            cfg=config(dataset,"rbf",variant)
            gamma=cfg["gamma"]/(X.shape[1]*X.var()) if X.var() else cfg["gamma"]
            K=rbf_kernel(X,gamma=gamma)
            source="Derived RBF Gram matrix from saved Phase 6 training features and configuration"
        else:
            family="qsvc" if kind=="fidelity" else "pqk"
            with np.load(P6/f"evaluation/{dataset}_{family}_{variant}_kernel.npz") as f:
                K=f["K"].copy()
            with np.load(P6/f"evaluation/{dataset}_{family}_{variant}.npz") as f:
                labels=f["y_train"].copy()
            source="Phase 6 saved ideal training kernel"
    else:
        stem=f"{dataset}_qsvc_{variant}_{mode}_{seed}"
        path=P7/(stem+".npz")
        if not path.exists(): raise FileNotFoundError("No saved matrix for this mode and seed")
        with np.load(path) as f:
            K=f[{"raw":"raw_train","normalized":"normalized_train","psd":"psd_train"}[kind]].copy()
            labels=f["train_labels"].copy()
        source="Phase 7 saved finite-shot training kernel"
    sym=(K+K.T)/2
    eig=np.linalg.eigvalsh(sym)
    p=np.maximum(eig,0); p=p[p>1e-12]; p=p/p.sum() if len(p) else p
    ii,jj=np.triu_indices(len(K),1)
    same=labels[ii]==labels[jj]
    diag=dict(kta=kernel_target_alignment(sym,labels),
        effective_rank=float(np.exp(-np.sum(p*np.log(p)))) if len(p) else None,
        diagonal_mean=float(np.diag(K).mean()), diagonal_min=float(np.diag(K).min()),
        diagonal_max=float(np.diag(K).max()), within=float(sym[ii[same],jj[same]].mean()),
        between=float(sym[ii[~same],jj[~same]].mean()), min_eigenvalue=float(eig.min()))
    order=np.argsort(labels,kind="stable") if sorted_view else np.arange(len(labels))
    return dict(matrix=K[np.ix_(order,order)].tolist(), labels=labels[order].tolist(),
                eigenvalues=eig.tolist(), diagnostics=diag, source=source)

def boundary(dataset, family, variant):
    if dataset=="wine":
        with np.load(P2/f"datasets/{dataset}/processed.npz") as data, \
             np.load(P6/f"evaluation/{dataset}_{family}_{variant}.npz") as f:
            return dict(X=data["X_train"][:,:2].tolist(),T=data["X_test"][:,:2].tolist(),
                y=data["y_train"].tolist(),yt=data["y_test"].tolist(),predictions=f["historical_predictions"].tolist(),
                projection=True)
    with np.load(P6/f"evaluation/{dataset}_{family}_{variant}_grid.npz") as f:
        result={k:f[k].tolist() for k in ("xx","yy","prediction","X","T","y","yt")}
    with np.load(P6/f"evaluation/{dataset}_{family}_{variant}.npz") as f:
        result["predictions"]=f["historical_predictions"].tolist()
    return result

def download_registry():
    files={f"doc-{name}":ROOT/name for name in DOCS if (ROOT/name).is_file()}
    for key,path in {"historical":P6/"evaluation/historical_results.json",
                     "noise":P7/"metrics.csv","configs":P6/"frozen_configurations.json",
                     "nested":P6/"nested_summary.csv"}.items():
        if path.is_file(): files[key]=path
    for name in read_json(P7/"figure_manifest.json"):
        path=P7/name
        if path.is_file() and path.resolve().is_relative_to((P7/"figures").resolve()):
            files["figure-"+path.name]=path
    for phase in (2,3,4,5,6):
        base=ROOT/f"results/phase{phase}-seed-42"
        folder=base/("evaluation/figures" if phase==6 else "figures")
        for path in sorted(folder.glob("*.png")):
            if path.resolve().is_relative_to(folder.resolve()):
                files[f"figure-p{phase}-{path.name}"]=path
    return files
