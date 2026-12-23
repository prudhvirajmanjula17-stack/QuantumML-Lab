"""Verify Phase 6 fresh synthetic predictions from exported model parameters."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import joblib
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from quantumml_lab.data.data_loader import load_raw_dataset
from quantumml_lab.research.circuits import encode, project, fidelity, rbf, Variational
from quantumml_lab.research.search_space import baseline

p=Path("results/phase6-seed-42");d=p/"evaluation"
configs=json.loads((p/"frozen_configurations.json").read_text())["configurations"]
count=0
for name in ("moons","circles"):
 prep=joblib.load(d/f"{name}_preprocessor.joblib")
 for seed in (101,202,303):
  raw,y,_=load_raw_dataset(name,seed)
  T=prep.transform(raw)
  for family in ("linear","rbf","qsvc","pqk","vqc"):
   for variant in ("original","optimized"):
    cfg=baseline(family) if variant=="original" else configs[name][family]["config"]
    stem=f"{name}_{family}_{variant}"
    with np.load(d/f"{stem}.npz") as f:
     X=f["X_train"]
     if family=="vqc":
      pred=Variational(encode(T,cfg),T.shape[1],cfg).predict(f["weights"])
     else:
      if family in ("linear","rbf"):
       A=(T-f["scale_mean"])/f["scale_std"] if "scale_mean" in f else T
       train=(X-f["scale_mean"])/f["scale_std"] if "scale_mean" in f else X
       gamma=cfg["gamma"]/(train.shape[1]*train.var()) if train.var() else cfg["gamma"]
       K=A @ f["support_vectors"].T if family=="linear" else rbf_kernel(A,f["support_vectors"],gamma=gamma)
      elif family=="qsvc":
       with np.load(d/f"{stem}_support_states.npz") as s:
        K=fidelity(encode(T,cfg),s["states"])
      else:
       with np.load(d/f"{stem}_projection_transform.npz") as s:
        Z=project(encode(T,cfg),T.shape[1],cfg["observables"])
        K=rbf((Z-s["mean"])/s["scale"],s["support_features"],float(s["gamma"]))
      pred=(K @ f["dual_coef"].ravel()+f["intercept"][0]>0).astype(int)
    with np.load(d/f"{stem}_fresh_{seed}.npz") as saved:
     np.testing.assert_array_equal(y,saved["labels"])
     np.testing.assert_array_equal(pred,saved["predictions"])
    count+=1
print(f"{count} fresh-seed prediction sets reproduced from frozen exports.")
