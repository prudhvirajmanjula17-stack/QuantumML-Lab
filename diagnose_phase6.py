"""Training-only post-search diagnostics and saved-prediction summaries."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
import pandas as pd
from quantumml_lab.research.validation import training_data
from quantumml_lab.research.search_space import baseline
from quantumml_lab.research.circuits import encode, fidelity, project
from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.classical.svm import classification_metrics

p = Path("results/phase6-seed-42")
report = {}
for name in ("moons","circles","wine"):
    X,y,ids = training_data(p.parent/"phase2-seed-42",name)
    X = make_preprocessor(name,42).fit_transform(X)
    states = encode(X,baseline("qsvc"))
    K = fidelity(states,states)
    Z = project(states,X.shape[1],"xyz")
    i,j = np.triu_indices(len(y),1)
    distance = np.linalg.norm(X[i]-X[j],axis=1)
    cross = y[i]!=y[j]
    local_distance = np.linalg.norm(Z[i]-Z[j],axis=1)
    far = distance >= np.quantile(distance,.75)
    def ratio(A):
        center = [A[y==c].mean(axis=0) for c in (0,1)]
        within = np.mean([np.sum((A[k]-center[y[k]])**2) for k in range(len(y))])
        return float(np.linalg.norm(center[0]-center[1])/np.sqrt(within)) if within else 0.
    report[name] = dict(input_centroid_separation=ratio(X), projected_centroid_separation=ratio(Z),
        mean_local_distance_within=float(local_distance[~cross].mean()),
        mean_local_distance_between=float(local_distance[cross].mean()),
        mean_fidelity_within=float(K[i[~cross],j[~cross]].mean()),
        mean_fidelity_between=float(K[i[cross],j[cross]].mean()),
        far_cross_class_pairs=int(np.sum(far & cross)),
        far_cross_class_fidelity_above_095=int(np.sum(far & cross & (K[i,j]>.95))),
        far_cross_class_fidelity_above_099=int(np.sum(far & cross & (K[i,j]>.99))))
(p/"training_separability.json").write_text(json.dumps(report,indent=2))
dest=p/"evaluation"
rows=[]
for name in ("moons","circles"):
 for family in ("linear","rbf","qsvc","pqk","vqc"):
  for variant in ("original","optimized"):
   for seed in (101,202,303):
    with np.load(dest/f"{name}_{family}_{variant}_fresh_{seed}.npz") as f:
     rows.append(dict(dataset=name,family=family,variant=variant,seed=seed,
                      **classification_metrics(f["labels"],f["predictions"])))
(dest/"fresh_metrics.json").write_text(json.dumps(rows,indent=2))
print(json.dumps(report,indent=2))
