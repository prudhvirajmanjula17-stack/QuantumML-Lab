"""Verify benchmark arrays against frozen Phase 6 predictions and repair rules."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
import numpy as np
from quantumml_lab.quantum.noise import mitigation_variants
p=Path("results/phase7-seed-42-v2")
rows=json.loads((p/"results.json").read_text())
assert len(rows)==108
for r in rows:
 stem=f'{r["dataset"]}_{r["family"]}_{r["variant"]}_{r["mode"]}_{r["seed"]}'
 with np.load(p/(stem+".npz")) as f:
  with np.load(Path("results/phase6-seed-42/evaluation")/
               f'{r["dataset"]}_{r["family"]}_{r["variant"]}.npz') as hist:
   np.testing.assert_array_equal(f["ideal_predictions"],hist["historical_predictions"],err_msg=stem)
  if r["family"]=="qsvc":
   repaired=mitigation_variants(f["raw"],f["cross"],f["test_diag"])
   for mode,(K,L) in repaired.items():
    np.testing.assert_allclose(f[mode+"_train"],K,atol=1e-10)
    np.testing.assert_allclose(f[mode+"_cross"],L,atol=1e-10)
   assert np.linalg.eigvalsh(f["psd_train"]).min()>-1e-8
  if r["family"]=="vqc":
   np.testing.assert_allclose(f["probabilities"].sum(axis=1),1,atol=1e-12)
  if r["family"]=="pqk":
   assert np.max(abs(f["Z_train"]))<=1+1e-12
print("108 ideal references and all stored repair/probability contracts verified.")
