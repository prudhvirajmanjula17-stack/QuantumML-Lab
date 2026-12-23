"""Frozen-model Aer benchmarking with resumable measured batches."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score

from quantumml_lab.data.data_loader import DATASET_NAMES
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import write_json, dependency_versions
from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.quantum.metrics import kernel_target_alignment
from quantumml_lab.quantum.noise import (
    NoiseConfig, AerBatches, kernel_template, projection_template, vqc_template, mitigation_variants,
)
from quantumml_lab.research.circuits import encode, fidelity, project, rbf, Variational
from quantumml_lab.research.search_space import baseline

MODES = ("shots", "gate", "readout", "combined")
SEEDS = (42, 7, 19)


def configs():
    path = Path("results/phase6-seed-42/frozen_configurations.json")
    return json.loads(path.read_text())["configurations"]


def config_for(frozen, name, family, variant):
    return baseline(family) if variant == "original" else frozen[name][family]["config"]


def variants():
    for mode in MODES:
        for seed in (SEEDS if mode == "combined" else (42,)):
            yield NoiseConfig(mode=mode, seed=seed)


def kernel_values(X, T, cfg, engine, scope):
    n = X.shape[1]
    circuit, a, b = kernel_template(n,cfg,engine.cfg.transpiler_seed)
    def pairs(A,B):
        values = np.column_stack((np.repeat(A, len(B),axis=0), np.tile(B,(len(A),1)))) * cfg["bandwidth"]
        return values
    t = perf_counter()
    reused = engine.reused_seconds
    K = engine.run(circuit,a+b,pairs(X,X),scope+["train"] )[:,0].reshape(len(X),len(X))
    train_seconds = perf_counter()-t + engine.reused_seconds-reused
    t = perf_counter()
    reused = engine.reused_seconds
    L = engine.run(circuit,a+b,pairs(T,X),scope+["cross"])[:,0].reshape(len(T),len(X))
    d = engine.run(circuit,a+b,np.column_stack((T,T))*cfg["bandwidth"],scope+["test-self"])[:,0]
    return K,L,d,dict(train_kernel_seconds=train_seconds,
        test_kernel_seconds=perf_counter()-t+engine.reused_seconds-reused)


def projected_values(X, T, cfg, engine, scope):
    n = X.shape[1]
    templates = {basis: projection_template(n,cfg,basis,engine.cfg.transpiler_seed) for basis in "XYZ"}
    ids = np.arange(2**n)
    def measure(rows, part):
        columns = {}
        for basis in "XYZ":
            circuit, params = templates[basis]
            probs = engine.run(circuit,params,rows*cfg["bandwidth"],scope+[part,basis])
            for q in range(n):
                columns[q,basis] = probs @ (1-2*((ids>>q)&1))
            if basis == "Z":
                z_probs = probs
        Z = np.stack([columns[q,b] for q in range(n) for b in "XYZ"],axis=1)
        mode = cfg["observables"]
        if mode == "z":
            Z = Z[:,2::3]
        elif mode == "xz":
            Z = Z[:,[i for i in range(3*n) if i%3 != 1]]
        elif mode == "xyz_corr":
            for q in range(n-1):
                Z = np.column_stack((Z,z_probs @ ((1-2*((ids>>q)&1))*(1-2*((ids>>(q+1))&1)))))
        return Z
    t=perf_counter()
    reused=engine.reused_seconds
    A=measure(X,"train")
    train_seconds=perf_counter()-t+engine.reused_seconds-reused
    t=perf_counter()
    reused=engine.reused_seconds
    B=measure(T,"test")
    return A,B,dict(train_feature_seconds=train_seconds,
                    test_feature_seconds=perf_counter()-t+engine.reused_seconds-reused)


def projected_kernel(Z,W,cfg):
    from sklearn.preprocessing import StandardScaler
    t=perf_counter()
    if cfg["standardize"]:
        scaler=StandardScaler().fit(Z)
        Z=scaler.transform(Z)
    if cfg["gamma_rule"]=="dimension":
        gamma=cfg["gamma"]/Z.shape[1]
    else:
        d=np.sum((Z[:,None]-Z[None,:])**2,axis=2)[np.triu_indices(len(Z),1)]
        d=d[d>1e-12]
        gamma=cfg["gamma"]/(float(np.median(d)) if len(d) else 1.)
    K=rbf(Z,Z,gamma)
    train_seconds=perf_counter()-t
    t=perf_counter()
    if cfg["standardize"]:
        W=scaler.transform(W)
    L=rbf(W,Z,gamma)
    return K,L,float(gamma),dict(train_kernel_seconds=train_seconds,test_kernel_seconds=perf_counter()-t)


def metric_row(y,pred,ideal=None):
    result=classification_metrics(y,pred)
    result["balanced_accuracy"]=float(balanced_accuracy_score(y,pred))
    if ideal is not None:
        result["prediction_disagreement"]=float(np.mean(pred!=ideal))
    return result


def diagnostics(K,L,diag,ideal,y):
    sym=(K+K.T)/2
    eig=np.linalg.eigvalsh(sym)
    positive=np.maximum(eig,0)
    p=positive[positive>0]/positive.sum() if positive.sum() else np.array([1.])
    off=~np.eye(len(K),dtype=bool)
    return dict(diagonal_mean=float(np.diag(K).mean()),diagonal_min=float(np.diag(K).min()),
        diagonal_max=float(np.diag(K).max()),test_diagonal_mean=float(np.mean(diag)),
        symmetry_max_error=float(np.max(abs(K-K.T))),min_eigenvalue=float(eig.min()),
        negative_eigenvalues=int(np.sum(eig < -1e-10)),
        effective_rank=float(np.exp(-np.sum(p*np.log(p)))),
        off_diagonal_mae=float(np.mean(abs(K[off]-ideal[off]))),
        kta=kernel_target_alignment(sym,y))


def evaluate_kernel(X,T,y,yt,cfg,engine,scope):
    t=perf_counter()
    exact=encode(X,cfg)
    ideal=fidelity(exact,exact)
    ideal_model=SVC(kernel="precomputed",C=cfg["C"]).fit(ideal,y)
    ideal_train_seconds=perf_counter()-t
    t=perf_counter()
    ex_test=encode(T,cfg)
    ideal_cross=fidelity(ex_test,exact)
    ideal_inference_seconds=perf_counter()-t
    K,L,td,timing=kernel_values(X,T,cfg,engine,scope)
    variants=mitigation_variants(K,L,td)
    ideal_pred=ideal_model.predict(ideal_cross)
    timing.update(ideal_training_seconds=ideal_train_seconds,ideal_inference_seconds=ideal_inference_seconds)
    scores={}
    arrays=dict(raw=K,cross=L,test_diag=td,ideal=ideal,ideal_cross=ideal_cross,
                ideal_predictions=ideal_pred,train_labels=y,test_labels=yt)
    for name,(A,B) in variants.items():
        t=perf_counter()
        model=SVC(kernel="precomputed",C=cfg["C"],max_iter=10000).fit(A,y)
        fit=perf_counter()-t
        t=perf_counter()
        pred=model.predict(B)
        infer=perf_counter()-t
        arrays[name+"_train"]=A
        arrays[name+"_cross"]=B
        arrays[name+"_predictions"]=pred
        scores[name]={**metric_row(yt,pred,ideal_pred), "classifier_fit_seconds":fit,
                      "classifier_predict_seconds":infer,
                      "solver_status":int(model.fit_status_), "solver_iterations":model.n_iter_.tolist(),
                      "diagnostics":diagnostics(A,B,td,ideal,y)}
    return arrays,dict(ideal=metric_row(yt,ideal_pred),mitigation=scores,timing=timing,
                       raw_diagnostics=diagnostics(K,L,td,ideal,y))


def evaluate_projection(X,T,y,yt,cfg,engine,scope):
    A,B,seconds=projected_values(X,T,cfg,engine,scope)
    Z=project(encode(X,cfg),X.shape[1],cfg["observables"])
    W=project(encode(T,cfg),X.shape[1],cfg["observables"])
    K,L,gamma,kernel_times=projected_kernel(A,B,cfg)
    Ki,Li,_,_=projected_kernel(Z,W,cfg)
    t=perf_counter()
    model=SVC(kernel="precomputed",C=cfg["C"]).fit(K,y)
    fit=perf_counter()-t
    t=perf_counter()
    pred=model.predict(L)
    infer=perf_counter()-t
    ip=SVC(kernel="precomputed",C=cfg["C"]).fit(Ki,y).predict(Li)
    eig=np.linalg.eigvalsh(K)
    positive=np.maximum(eig,0)
    prob=positive[positive>0]/positive.sum()
    return dict(Z_train=A,Z_test=B,ideal_Z_train=Z,ideal_Z_test=W,K_train=K,K_test=L,
                predictions=pred,ideal_predictions=ip),dict(**metric_row(yt,pred,ip),
        ideal=metric_row(yt,ip),feature_mae=float(np.mean(abs(np.concatenate((A-Z,B-W))))),
        feature_rmse=float(np.sqrt(np.mean(np.concatenate((A-Z,B-W))**2))),
        kta=kernel_target_alignment(K,y),ideal_kta=kernel_target_alignment(Ki,y),
        effective_rank=float(np.exp(-np.sum(prob*np.log(prob)))),gamma=gamma,
        **seconds,**kernel_times,fit_seconds=fit,predict_seconds=infer,
        training_seconds=seconds["train_feature_seconds"]+kernel_times["train_kernel_seconds"]+fit,
        inference_seconds=seconds["test_feature_seconds"]+kernel_times["test_kernel_seconds"]+infer)


def evaluate_vqc(X,T,y,yt,cfg,weights,engine,scope):
    circuit,params=vqc_template(T.shape[1],cfg,weights,engine.cfg.transpiler_seed)
    t=perf_counter()
    reused=engine.reused_seconds
    probs=engine.run(circuit,params,T*cfg["bandwidth"],scope)
    seconds=perf_counter()-t+engine.reused_seconds-reused
    ids=np.arange(2**T.shape[1])
    mask=(np.array([int(i).bit_count()%2 for i in ids]) if cfg["readout"]=="parity" else ids&1).astype(bool)
    p=probs[:,mask].sum(axis=1)
    actual=np.column_stack((1-p,p))
    ideal_p=Variational(encode(T,cfg),T.shape[1],cfg).probabilities(weights)[0]
    ideal=np.column_stack((1-ideal_p,ideal_p))
    pred=(p>.5).astype(int)
    ip=(ideal_p>.5).astype(int)
    def loss(v):
        return float(-np.log2(np.maximum(v[np.arange(len(yt)),yt],1e-10)).mean())
    return dict(probabilities=actual,ideal_probabilities=ideal,predictions=pred,ideal_predictions=ip),dict(
        **metric_row(yt,pred,ip),ideal=metric_row(yt,ip),cross_entropy=loss(actual),
        ideal_cross_entropy=loss(ideal),probability_mae=float(np.mean(abs(actual-ideal))),
        probability_rmse=float(np.sqrt(np.mean((actual-ideal)**2))),inference_seconds=seconds)


def run(source, output):
    output.mkdir(parents=True,exist_ok=True)
    frozen=configs()
    source=Path(source)
    plan=dict(source=str(source.resolve()),phase6_hash=sha256(Path(
        "results/phase6-seed-42/frozen_configurations.json").read_bytes()).hexdigest(),
        split_hash=sha256(b"".join((source/"datasets"/n/"processed.npz").read_bytes() for n in DATASET_NAMES)).hexdigest(),
        noise=[asdict(c) for c in variants()],versions=dependency_versions(),
        weights_hash=sha256(b"".join(p.read_bytes() for p in sorted(
            Path("results/phase6-seed-42/evaluation").glob("*_vqc_*.npz")))).hexdigest(),
        basis="h,p,cx,ry,rz,rx,x,sdg; optimization_level=0",
        simulation="Aer density_matrix, 1 thread, symmetric readout, CX depolarizing",
        mitigation_solver_max_iter=10000,
        code_hash=sha256(Path(__file__).read_bytes()+Path(
            "src/quantumml_lab/quantum/noise.py").read_bytes()).hexdigest())
    manifest=output/"configuration.json"
    if manifest.exists() and json.loads(manifest.read_text())!=plan:
        raise ValueError("Checkpoint configuration mismatch")
    write_json(manifest,plan)
    db=sqlite3.connect(output/"batches.sqlite")
    all_rows=[]
    start=perf_counter()
    for name in DATASET_NAMES:
        data=load_snapshot(source,name)
        X,T,y,yt=(data[k] for k in ("X_train","X_test","y_train","y_test"))
        for family in ("qsvc","pqk","vqc"):
            for variant in ("original","optimized"):
                cfg=config_for(frozen,name,family,variant)
                weights=None
                if family=="vqc":
                    with np.load(Path("results/phase6-seed-42/evaluation")/f"{name}_vqc_{variant}.npz") as f:
                        weights=f["weights"].copy()
                for noise in variants():
                    stem=f"{name}_{family}_{variant}_{noise.mode}_{noise.seed}"
                    meta=output/(stem+".json")
                    if meta.exists():
                        if not (output/(stem+".npz")).exists():
                            raise ValueError("Incomplete result artifact: "+stem)
                        all_rows.append(json.loads(meta.read_text()))
                        continue
                    engine=AerBatches(noise,db)
                    scope=[name,family,variant,cfg,"split42",noise.mode,noise.seed]
                    print("Running",stem,flush=True)
                    t=perf_counter()
                    if family=="qsvc":
                        arrays,metrics=evaluate_kernel(X,T,y,yt,cfg,engine,scope)
                    elif family=="pqk":
                        arrays,metrics=evaluate_projection(X,T,y,yt,cfg,engine,scope)
                    else:
                        arrays,metrics=evaluate_vqc(X,T,y,yt,cfg,weights,engine,scope)
                    row=dict(dataset=name,family=family,variant=variant,mode=noise.mode,seed=noise.seed,
                             config=cfg,metrics=metrics,executed_circuits=engine.executed,
                             cached_circuits=engine.cached,simulation_seconds=engine.seconds,
                             cached_simulation_seconds=engine.reused_seconds, wall_seconds=perf_counter()-t,gate_metadata=engine.gate_metadata)
                    np.savez_compressed(output/(stem+".npz"),**arrays)
                    write_json(meta,row)
                    all_rows.append(row)
                    print("Saved",stem,"circuits",engine.executed,"seconds",round(row["wall_seconds"],2),flush=True)
    write_json(output/"results.json",all_rows)
    with db:
        totals=db.execute("SELECT SUM(circuits), SUM(shots), SUM(seconds), COUNT(*) FROM batches").fetchone()
    write_json(output/"execution_summary.json",dict(executed_circuits=totals[0],shots=totals[1],
        aer_seconds=totals[2],batches=totals[3],invocation_seconds=perf_counter()-start,
        note="Database totals include completed prior invocations; wall time is this invocation only."))
    db.close()


def estimate(source, output):
    """Measure a small training-only pilot before launching full experiments."""
    output.mkdir(parents=True,exist_ok=True)
    frozen=configs()
    rng=np.random.default_rng(42)
    counts=dict(qsvc=0,pqk=0,vqc=0)
    samples={}
    for name in DATASET_NAMES:
        data=load_snapshot(source,name)
        X,T=data["X_train"],data["X_test"]
        n,t=len(X),len(T)
        counts["qsvc"]+=2*(n*n+t*n+t)
        counts["pqk"]+=2*3*(n+t)
        counts["vqc"]+=2*t
    for qubits in (2,4):
        name="moons" if qubits==2 else "wine"
        data=load_snapshot(source,name)
        X=data["X_train"]
        c,a,b=kernel_template(qubits,config_for(frozen,name,"qsvc","original"))
        values=np.column_stack((X[rng.integers(len(X),size=64)],X[rng.integers(len(X),size=64)]))
        samples[str(qubits)]={}
        for mode in MODES:
            engine=AerBatches(NoiseConfig(mode=mode))
            t=perf_counter()
            engine.run(c,a+b,values,["pilot",name,mode])
            samples[str(qubits)][mode]=(perf_counter()-t)/len(values)
    # Six runs per family, including three combined seeds.
    rough=sum(counts[f]*6*max(v for q in samples.values() for v in q.values()) for f in counts)
    write_json(output/"cost_estimate.json",dict(circuits_per_noise_run=counts,
        noise_runs=6,planned_circuits=6*sum(counts.values()),
        planned_shots=6*sum(counts.values())*2048,pilot_circuits=512,pilot_shots=512*2048,
        pilot_seconds_per_circuit=samples,conservative_seconds=rough,
        note="Single-thread Aer density-matrix pilot on training rows. Estimate uses slowest pilot rate; excludes serialization and plotting."))
