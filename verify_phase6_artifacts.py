"""Check exported model parameters on training data only."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from quantumml_lab.research.circuits import encode, project, fidelity, rbf, Variational
from quantumml_lab.research.search_space import baseline

p = Path("results/phase6-seed-42")
d = p/"evaluation"
configs = json.loads((p/"frozen_configurations.json").read_text())["configurations"]
count = 0
for name in ("moons","circles","wine"):
    for family in ("linear","rbf","qsvc","pqk","vqc"):
        for variant in ("original","optimized"):
            cfg = baseline(family) if variant == "original" else configs[name][family]["config"]
            stem = f"{name}_{family}_{variant}"
            with np.load(d/f"{stem}.npz") as f:
                X, expected = f["X_train"], f["train_predictions"]
                if family == "vqc":
                    pred = Variational(encode(X,cfg), X.shape[1],cfg).predict(f["weights"])
                else:
                    if family in ("linear","rbf"):
                        A = (X-f["scale_mean"])/f["scale_std"] if "scale_mean" in f else X
                        scale = 1/(A.shape[1]*A.var()) if A.var() else 1.
                        K = (A @ f["support_vectors"].T if family == "linear" else
                             rbf_kernel(A, f["support_vectors"], gamma=cfg["gamma"]*scale))
                    elif family == "qsvc":
                        with np.load(d/f"{stem}_support_states.npz") as s:
                            K = fidelity(encode(X,cfg),s["states"])
                    else:
                        with np.load(d/f"{stem}_projection_transform.npz") as s:
                            Z = project(encode(X,cfg),X.shape[1],cfg["observables"])
                            K = rbf((Z-s["mean"])/s["scale"],s["support_features"],float(s["gamma"]))
                    decision = K @ f["dual_coef"].ravel() + f["intercept"][0]
                    pred = (decision > 0).astype(int)
                np.testing.assert_array_equal(pred,expected,err_msg=stem)
                count += 1
print(f"{count} exported models reproduce saved training predictions.")
