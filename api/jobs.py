"""Bounded, cancellable local processes with persistent job records."""
import json
import multiprocessing as mp
from pathlib import Path
from threading import RLock, Thread
from time import time
from uuid import uuid4
from .schemas import ExperimentRequest, Job
from .artifacts import ROOT

STORE = ROOT / "local_runs"

def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)

def estimate(req):
    from quantumml_lab.data.data_loader import load_dataset
    ds=load_dataset(req.dataset, req.seed)
    n,t=len(ds.y_train),len(ds.y_test)
    if req.noise and req.noise.size=="demo": n,t=min(n,12),min(t,6)
    circuits=0
    if req.noise:
        circuits= n*n+n*t+t if req.model=="qsvc" else (3*(n+t) if req.model=="pqk" else t)
    return dict(train_samples=n,test_samples=t,simulated_circuits=circuits,
                simulated_shots=circuits*(req.noise.shots if req.noise else 0),
                confirmation_required=bool(req.noise and req.noise.size=="full"),
                note="Finite-shot circuit instances; excludes exact training and diagnostics. Runtime depends on the host.")

def execute_job(payload, folder):
    """Runs in a spawned process. Historical directories are never written."""
    import numpy as np
    from time import perf_counter
    from sklearn.model_selection import train_test_split
    from quantumml_lab.data.data_loader import load_dataset
    from quantumml_lab.research.models import FoldCache, fit_model
    from quantumml_lab.classical.svm import classification_metrics
    from quantumml_lab.experiments.phase7 import evaluate_kernel, evaluate_projection, evaluate_vqc
    from quantumml_lab.quantum.noise import NoiseConfig, AerBatches
    from quantumml_lab.experiments.storage import dependency_versions
    from sklearn.metrics import balanced_accuracy_score
    from .artifacts import config
    from quantumml_lab.research.validation import jsonable
    folder=Path(folder)
    try:
        if payload.get("kind") == "custom_dataset":
            from .custom_engine import execute_custom
            execute_custom(payload, folder)
            return
        req=ExperimentRequest.model_validate(payload)
        start=perf_counter()
        ds=load_dataset(req.dataset,req.seed)
        X,T,y,yt=ds.X_train,ds.X_test,ds.y_train,ds.y_test
        cfg=dict(config(req.dataset,req.model,req.variant))
        cfg.update(req.overrides.model_dump(exclude_none=True))
        if req.noise and req.noise.size=="demo":
            a,_=train_test_split(np.arange(len(y)),train_size=12,stratify=y,random_state=req.seed)
            b,_=train_test_split(np.arange(len(yt)),train_size=6,stratify=yt,random_state=req.seed)
            X,y,T,yt=X[a],y[a],T[b],yt[b]
        cache=FoldCache(X,T,(req.dataset,req.seed,"interactive"))
        predict,info,params=fit_model(req.model,cfg,cache,y,req.seed)
        start_infer=perf_counter()
        pred=predict(T)
        inference=perf_counter()-start_infer
        train_pred=predict(X)
        result=dict(dataset=req.dataset,model=req.model,variant=req.variant,seed=req.seed,config=cfg,
            protocol="Local seeded holdout" if not req.noise else "Local synthetic finite-shot simulation",
            metrics={**classification_metrics(yt,pred),"balanced_accuracy":float(balanced_accuracy_score(yt,pred)),
                "train_accuracy":float(np.mean(train_pred==y)),"training_seconds":info["fit_seconds"],
                "inference_seconds":inference,"inference_seconds_per_sample":inference/len(yt)},
            dimensions=dict(train=len(y),test=len(yt),features=X.shape[1]),
            predictions=pred.tolist(),labels=yt.tolist(),diagnostics=info,
            dependency_versions=dependency_versions())
        if req.noise:
            noise=req.noise
            engine=AerBatches(NoiseConfig(mode=noise.mode,cx=noise.cx,readout=noise.readout,
                shots=noise.shots,seed=req.seed,transpiler_seed=req.seed))
            scope=["interactive",req.dataset,req.model,req.seed]
            if req.model=="qsvc": arrays,m=evaluate_kernel(X,T,y,yt,cfg,engine,scope)
            elif req.model=="pqk": arrays,m=evaluate_projection(X,T,y,yt,cfg,engine,scope)
            else: arrays,m=evaluate_vqc(X,T,y,yt,cfg,params["weights"],engine,scope)
            result.update(noise=noise.model_dump(),noise_metrics=m,
                          simulated_circuits=engine.executed,simulated_shots=engine.executed*noise.shots)
            if req.model=="qsvc": result["metrics"]=m["mitigation"]["normalized"]
            else: result["metrics"]=m
            result["predictions"]=arrays.get("normalized_predictions",arrays.get("predictions")).tolist()
            np.savez_compressed(folder/"arrays.npz",**arrays)
        result["elapsed_seconds"]=perf_counter()-start
        (folder/"result.json").write_text(json.dumps(result,default=jsonable,allow_nan=False,indent=2))
    except Exception as exc:
        import traceback
        (folder/"worker.log").write_text(traceback.format_exc())
        (folder/"failure.json").write_text(json.dumps({"error":f"Experiment failed ({type(exc).__name__}). See the local worker log."}))

class JobManager:
    def __init__(self, root=STORE, timeout=600):
        self.root=Path(root)
        self.timeout=timeout
        self.lock=RLock()
        self.jobs={}
        self.processes={}
        self.root.mkdir(parents=True,exist_ok=True)
        for p in self.root.glob("*/job.json"):
            try:
                j=Job.model_validate_json(p.read_text())
                if j.status in ("queued","running"):
                    j.status="failed"; j.error="Service stopped before the job completed"; j.finished_at=time()
                    save(p,j.model_dump())
                self.jobs[j.id]=j
            except (ValueError,OSError):
                continue

    def persist(self,j):
        save(self.root/j.id/"job.json",j.model_dump())

    def submit(self,req):
        with self.lock:
            if self.processes: raise RuntimeError("One experiment is already running")
            j=Job(id=uuid4().hex,status="queued",request=req,created_at=time())
            folder=self.root/j.id
            folder.mkdir()
            self.jobs[j.id]=j
            self.persist(j)
            proc=mp.get_context("spawn").Process(target=execute_job,args=(req.model_dump(),str(folder)),daemon=True)
            try:
                proc.start()
            except Exception:
                j.status="failed"; j.error="Could not start worker"; j.finished_at=time(); self.persist(j)
                raise RuntimeError(j.error)
            j.status="running"; j.started_at=time()
            self.processes[j.id]=proc
            self.persist(j)
            Thread(target=self.monitor,args=(j.id,proc),daemon=True).start()
            return j

    def monitor(self,ident,proc):
        proc.join(self.timeout)
        timed_out=proc.is_alive()
        if timed_out: proc.terminate(); proc.join()
        with self.lock:
            j=self.jobs[ident]
            folder=self.root/ident
            if j.status!="cancelled":
                if timed_out: j.status="failed"; j.error="Execution exceeded the local time limit"
                elif (folder/"result.json").exists():
                    try:
                        j.result=json.loads((folder/"result.json").read_text()); j.status="completed"
                    except (ValueError,OSError):
                        j.status="failed"; j.error="Could not read experiment output"
                else:
                    j.status="failed"
                    try: j.error=json.loads((folder/"failure.json").read_text())["error"]
                    except (OSError,ValueError,KeyError): j.error="Worker exited without a result"
                j.finished_at=time()
            self.processes.pop(ident,None)
            self.persist(j)

    def get(self,ident):
        with self.lock:
            if ident not in self.jobs: raise KeyError(ident)
            return self.jobs[ident].model_copy(deep=True)

    def history(self):
        with self.lock:
            return [j.model_copy(deep=True) for j in sorted(self.jobs.values(),key=lambda j:j.created_at,reverse=True)]

    def cancel(self,ident):
        with self.lock:
            if ident not in self.jobs: raise KeyError(ident)
            j=self.jobs[ident]
            if j.status not in ("queued","running"): return j
            j.status="cancelled"; j.finished_at=time()
            if ident in self.processes and self.processes[ident].is_alive(): self.processes[ident].terminate()
            self.persist(j)
            return j

    def close(self):
        with self.lock:
            for ident in list(self.processes): self.cancel(ident)
