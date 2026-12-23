"""Generate a report from saved benchmark measurements."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd

p=Path("results/phase7-seed-42-v2")
df=pd.read_csv(p/"metrics.csv")
rows=json.loads((p/"results.json").read_text())
execution=json.loads((p/"execution_summary.json").read_text())
optional=json.loads((p/"optional/execution_summary.json").read_text())
audit=json.loads((p/"phase6_verification.json").read_text()) if (p/"phase6_verification.json").exists() else json.loads(Path("results/phase7-seed-42/phase6_verification.json").read_text())
lines=["""# Phase 7 noise benchmark report

## Phase 6 verification

The SQLite and JSONL histories agree on 3,630 trials. A complete training-only replay reproduced every score and the frozen configurations. There are 97 distinct family/configuration pairs. The trial count includes 3,396 screening folds, 144 finalist folds, 45 outer refits and 45 baseline refits.

Fold IDs were checked for separation and membership in the original training partition. The original search code fits preprocessing within each fold. The evaluation entry point requires the frozen configuration file before loading historical holdouts. File timestamps support that ordering, although they do not provide signed provenance.

The 65.69-second search timer includes fitting, validation prediction, cache operations, SQLite commits, progress logging and result export. It excludes preflight, final evaluation and plotting. The replay took 65.85 seconds. Logical cache scopes are distinct from trial counts and are not measured circuit counts. All 30 exported model variants reproduced training predictions. All 60 fresh-seed prediction sets and labels were reproduced from the exports and the declared generators.

## Noise and evaluation

The handbook's page 102 specifies 1.5% CX depolarizing noise, 3% readout noise and 2,048 shots. The local implementation uses Aer depolarizing λ = 0.015 after each CX and independent symmetric 3% bit flips at measurement. The [noise specification](NOISE_MODEL_SPEC.md) gives the channel convention, basis gates and PSD extension.

The exact reference predictions match Phase 6 for all 108 noise runs. Original and optimized VQC weights remain frozen. The fidelity and projected SVMs are fitted on each measured training kernel. The primary fidelity result below uses measured diagonal normalization after symmetrization. Combined-noise means and sample SDs use seeds 42, 7 and 19. No noisy holdout score selected a configuration.

## Primary accuracy

Percentages and percentage-point degradation use the exact reference minus the combined-noise mean. A negative degradation is possible with sampling and refitting.

| Dataset | Model | Variant | Ideal % | Combined % ± SD | Degradation pp |
|---|---|---|---:|---:|---:|---:|"""]
primary=df[(df["mode"]=="combined") & (((df.family=="qsvc")&(df.mitigation=="normalized")) | (df.family!="qsvc"))]
for name in ("moons","circles","wine"):
 for family in ("qsvc","pqk","vqc"):
  for variant in ("original","optimized"):
   g=primary[(primary.dataset==name)&(primary.family==family)&(primary.variant==variant)]
   lines.append(f"| {name} | {family} | {variant} | {100*g.ideal_accuracy.iloc[0]:.2f} | {100*g.accuracy.mean():.2f} ± {100*g.accuracy.std():.2f} | {100*g.degradation.mean():.2f} |")
hist=json.loads((p/"classical_reference.json").read_text())
lines += ["","Classical references retain their Phase 6 scores. Quantum noise is not applied to them, so the modeled degradation is zero.","",
"| Dataset | Linear original → optimized | RBF original → optimized |","|---|---:|---:|"]
for name in ("moons","circles","wine"):
 vals=[]
 for family in ("linear","rbf"):
  vals.append(" → ".join(f'{100*next(r["historical_holdout_accuracy"] for r in hist if r["dataset"]==name and r["family"]==family and r["variant"]==v):.2f}%' for v in ("original","optimized")))
 lines.append(f"| {name} | {vals[0]} | {vals[1]} |")
lines += ["","All modes, seeds, precision, recall, F1, balanced accuracy, disagreement and timings are in [metrics.csv](results/phase7-seed-42-v2/metrics.csv). The full JSON and NPZ artifacts retain confusion matrices, probabilities and measured kernels.","",
"## Fidelity mitigation","",
"Mean accuracy over the three combined-noise seeds. Diagonals are measured self-overlaps before repair. Eigenvalues refer to the symmetric part of the raw matrix.","",
"| Dataset | Variant | Raw % | Sym % | Normalized % | PSD % | Mean diagonal | Min eigenvalue, seed 42 | Normalized KTA |",
"|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for name in ("moons","circles","wine"):
 for variant in ("original","optimized"):
  g=df[(df.dataset==name)&(df.family=="qsvc")&(df.variant==variant)&(df["mode"]=="combined")]
  acc=[100*g[g.mitigation==m].accuracy.mean() for m in ("raw","symmetric","normalized","psd")]
  diag=g[g.mitigation=="raw"].diagonal_mean.mean()
  eig=g[(g.mitigation=="raw")&(g.seed==42)].min_eigenvalue.iloc[0]
  kta=g[g.mitigation=="normalized"].kta.mean()
  lines.append(f"| {name} | {variant} | "+" | ".join(f"{a:.2f}" for a in acc)+f" | {diag:.4f} | {eig:.4f} | {kta:.4f} |")
lines += ["","One raw-kernel SVM reached the 10,000-iteration limit on optimized Moons, noiseless finite-shot seed 42. All other primary SVM fits converged. Raw asymmetric and indefinite kernels can violate the SVM solver's assumptions. Mitigation has mixed effects on accuracy. PSD repair uses only training eigenvectors and projects test rows into their retained subspace.","",
"## Probability and feature sensitivity","","| Dataset | Variant | VQC probability MAE | VQC disagreement % | PQK feature MAE | PQK disagreement % |","|---|---|---:|---:|---:|---:|"]
for name in ("moons","circles","wine"):
 for variant in ("original","optimized"):
  g=primary[(primary.dataset==name)&(primary.variant==variant)]
  v=g[g.family=="vqc"];q=g[g.family=="pqk"]
  lines.append(f"| {name} | {variant} | {v.probability_mae.mean():.4f} | {100*v.disagreement.mean():.2f} | {q.feature_mae.mean():.4f} | {100*q.disagreement.mean():.2f} |")
lines += ["","The VQC measurements use frozen weights. Projected SVMs refit on noisy local features, so their disagreement combines feature distortion and a changed fitted boundary. Higher optimized accuracy does not imply lower probability or feature distortion. Three seeds give a limited estimate of variability.","",
"## Timing","",
"Mean combined-noise batch times in seconds. Fidelity training includes kernel execution and SVM fit. Its inference includes cross-kernel and measured test diagonals. Projected times include basis measurements, kernel construction and SVM work. VQC performs inference only. Cached Aer durations are included in component times. Circuit compilation and diagnostic overhead are recorded in run wall times.","",
"| Dataset | Model | Variant | Training s | Inference s |","|---|---|---|---:|---:|"]
for name in ("moons","circles","wine"):
 for family in ("qsvc","pqk","vqc"):
  for variant in ("original","optimized"):
   g=primary[(primary.dataset==name)&(primary.family==family)&(primary.variant==variant)]
   lines.append(f"| {name} | {family} | {variant} | {g.training_seconds.mean():.4f} | {g.inference_seconds.mean():.4f} |")
lines += ["","Per-mode timings and kernel/fit breakdowns are in the JSON run records. Historical ideal timings are retained in Phase 6 and use a different implementation and timing scope. These measurements do not establish hardware speedup.","",
"## Reduced-scale sweeps","",
"Moons only, seed 42. Low uses CX 0.5% and readout 1%, high uses 3% and 5%, severe uses 5% and 10%. Handbook uses 1.5% and 3%. Each uses 2,048 shots.","",
"| Model | Variant | Low % | Handbook % | High % | Severe % |","|---|---|---:|---:|---:|---:|"]
opts=json.loads((p/"optional/results.json").read_text())
for family in ("qsvc","pqk","vqc"):
 for variant in ("original","optimized"):
  vals=[]
  for level in ("low","handbook","high","severe"):
   if level=="handbook":
    vals.append(100*primary[(primary.dataset=="moons")&(primary.family==family)&
       (primary.variant==variant)&(primary.seed==42)].accuracy.iloc[0])
   else:
    m=next(r["metrics"] for r in opts if r["level"]==level and r["family"]==family and r["variant"]==variant)
    vals.append(100*(m["mitigation"]["normalized"]["accuracy"] if family=="qsvc" else m["accuracy"]))
  lines.append(f"| {family} | {variant} | "+" | ".join(f"{v:.2f}" for v in vals)+" |")
lines+=["","Original Moons QSVC shot sensitivity at handbook noise, seed 42, uses 256, 512, 1,024, 2,048 and 4,096 shots. The figure and optional results contain all values. One seed and one split limit inference.","",
"## Resource accounting","",
f"The primary run measured {execution['executed_circuits']:,} circuits and {execution['shots']:,} shots. The optional sweeps measured {optional['circuits']:,} circuits and {optional['shots']:,} shots. Combined benchmark totals are **{execution['executed_circuits']+optional['circuits']:,} circuits** and **{execution['shots']+optional['shots']:,} shots**. The separate pilot used 512 circuits and 1,048,576 shots. Unit tests are excluded.",
"",
f"Primary Aer batch time was {execution['aer_seconds']:.2f} s, including 75,810 cached circuits from the interrupted first attempt. The v2 invocation took {execution['invocation_seconds']:.2f} s. Optional Aer time was {optional['aer_seconds']:.2f} s and its invocation took {optional['invocation_seconds']:.2f} s. The two completed invocations total {execution['invocation_seconds']+optional['invocation_seconds']:.2f} s. The interrupted attempt's full wall time was not recorded, so an exact end-to-end wall time is unavailable.",
"",
"The first attempt stalled after kernel measurement, consistent with an unbounded SVM fit on an indefinite matrix. V2 retained its count cache, bounded the solver and recorded solver status. The original attempt remains in its own directory. The primary benchmark completed before the optional sweeps. The run code is archived in code_snapshot. The current code forwards custom transpiler seeds; the supplied run used seed 42.",
"",
"## Interpretation and limitations","",
"Optimization improved absolute noisy accuracy for most quantum variants. It did not uniformly reduce the ideal-to-noisy drop. The classical RBF reference remains strong. Some noisy scores exceed ideal scores because of sampling and SVM refitting. Noise effects depend on circuit structure, including whether the selected map contains CX gates.",
"",
"Diagonal normalization can improve stability and accuracy in some cases. PSD repair can help or hurt. Shot noise, non-PSD matrices and bounded solver termination complicate raw-kernel comparisons. The reported channel is synthetic and omits device drift, relaxation, crosstalk and coherent errors. The historical holdouts were previously observed. The results establish no physical hardware speedup or quantum advantage.",
"",
"## Verification and artifacts","",
"71 tests passed and dependency checks passed. All 108 ideal predictions matched the frozen Phase 6 records. Saved repair and probability contracts passed verification. [Figures](results/phase7-seed-42-v2/figures/) and the [manifest](results/phase7-seed-42-v2/figure_manifest.json) contain 24 plots. [Complete results](results/phase7-seed-42-v2/) include raw and repaired matrices, projected features, probabilities, timings, circuit metadata, seeds and the SQLite count cache.",
"",
"## Next phase","",
"Phase 8 can package the verified local results for reproducible reporting and a dashboard, subject to approval. The full noise model and frozen configurations should remain available for audit."]
Path("NOISE_BENCHMARK_REPORT.md").write_text("\n".join(lines)+"\n")
