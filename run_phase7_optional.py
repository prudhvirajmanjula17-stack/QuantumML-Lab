"""Reduced-scale Moons noise and shot sweeps after the primary benchmark."""
import json,sqlite3,sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
from quantumml_lab.quantum.noise import NoiseConfig,AerBatches
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.phase7 import (configs,config_for,evaluate_kernel,evaluate_projection,evaluate_vqc)
from quantumml_lab.experiments.storage import write_json

root=Path("results/phase7-seed-42-v2")
out=root/"optional"
out.mkdir(exist_ok=True)
if not (root/"execution_summary.json").exists():
    raise RuntimeError("Complete the primary benchmark first")
data=load_snapshot(Path("results/phase2-seed-42"),"moons")
X,T,y,yt=(data[k] for k in ("X_train","X_test","y_train","y_test"))
frozen=configs()
levels=[("low",NoiseConfig(cx=.005,readout=.01)),
        ("high",NoiseConfig(cx=.03,readout=.05)),
        ("severe",NoiseConfig(cx=.05,readout=.10))]
tasks=[(level,family,variant,cfg) for level,cfg in levels
       for family in ("qsvc","pqk","vqc") for variant in ("original","optimized")]
tasks += [(f"shots_{shots}","qsvc","original",NoiseConfig(shots=shots))
          for shots in (256,512,1024,4096)]
write_json(out/"plan.json",dict(dataset="moons",tasks=len(tasks),
    planned_circuits=3*2*(10830+360+30)+4*10830,
    estimated_seconds=(3*2*(10830+360+30)+4*10830)*.000885,
    estimate_note="Conservative pilot rate, excludes serialization and plotting.",
    note="Seed 42 only. Noise sweep includes all three quantum families and both variants. Shot sweep uses original QSVC. Handbook/2048 references come from the primary run."))
db=sqlite3.connect(out/"batches.sqlite")
start=perf_counter(); rows=[]
for level,family,variant,noise in tasks:
 stem=f"{level}_{family}_{variant}"
 meta=out/(stem+".json")
 if meta.exists():
  rows.append(json.loads(meta.read_text()));continue
 cfg=config_for(frozen,"moons",family,variant)
 engine=AerBatches(noise,db)
 scope=["optional","moons",level,family,variant,cfg]
 if family=="qsvc":arrays,m=evaluate_kernel(X,T,y,yt,cfg,engine,scope)
 elif family=="pqk":arrays,m=evaluate_projection(X,T,y,yt,cfg,engine,scope)
 else:
  with np.load(Path("results/phase6-seed-42/evaluation")/f"moons_vqc_{variant}.npz") as f:
   w=f["weights"].copy()
  arrays,m=evaluate_vqc(X,T,y,yt,cfg,w,engine,scope)
 row=dict(level=level,family=family,variant=variant,noise=noise.__dict__,metrics=m,
          executed_circuits=engine.executed,cached_circuits=engine.cached,
          simulation_seconds=engine.seconds)
 np.savez_compressed(out/(stem+".npz"),**arrays)
 write_json(meta,row);rows.append(row)
 print("Saved",stem,flush=True)
write_json(out/"results.json",rows)
totals=db.execute("SELECT SUM(circuits),SUM(shots),SUM(seconds) FROM batches").fetchone()
write_json(out/"execution_summary.json",dict(circuits=totals[0],shots=totals[1],
           aer_seconds=totals[2],invocation_seconds=perf_counter()-start))
db.close()
