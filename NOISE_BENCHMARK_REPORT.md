# Phase 7 noise benchmark report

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
|---|---|---|---:|---:|---:|---:|
| moons | qsvc | original | 76.67 | 74.44 ± 1.92 | 2.22 |
| moons | qsvc | optimized | 100.00 | 97.78 ± 1.92 | 2.22 |
| moons | pqk | original | 53.33 | 47.78 ± 1.92 | 5.56 |
| moons | pqk | optimized | 100.00 | 100.00 ± 0.00 | 0.00 |
| moons | vqc | original | 66.67 | 66.67 ± 0.00 | 0.00 |
| moons | vqc | optimized | 70.00 | 68.89 ± 1.92 | 1.11 |
| circles | qsvc | original | 80.00 | 78.89 ± 1.92 | 1.11 |
| circles | qsvc | optimized | 100.00 | 100.00 ± 0.00 | 0.00 |
| circles | pqk | original | 63.33 | 61.11 ± 1.92 | 2.22 |
| circles | pqk | optimized | 96.67 | 96.67 ± 3.33 | 0.00 |
| circles | vqc | original | 80.00 | 80.00 ± 0.00 | 0.00 |
| circles | vqc | optimized | 86.67 | 86.67 ± 0.00 | 0.00 |
| wine | qsvc | original | 84.85 | 83.84 ± 1.75 | 1.01 |
| wine | qsvc | optimized | 90.91 | 88.89 ± 1.75 | 2.02 |
| wine | pqk | original | 66.67 | 58.59 ± 1.75 | 8.08 |
| wine | pqk | optimized | 87.88 | 89.90 ± 1.75 | -2.02 |
| wine | vqc | original | 81.82 | 80.81 ± 1.75 | 1.01 |
| wine | vqc | optimized | 84.85 | 84.85 ± 3.03 | 0.00 |

Classical references retain their Phase 6 scores. Quantum noise is not applied to them, so the modeled degradation is zero.

| Dataset | Linear original → optimized | RBF original → optimized |
|---|---:|---:|
| moons | 93.33% → 93.33% | 100.00% → 100.00% |
| circles | 53.33% → 50.00% | 100.00% → 100.00% |
| wine | 93.94% → 93.94% | 96.97% → 96.97% |

All modes, seeds, precision, recall, F1, balanced accuracy, disagreement and timings are in [metrics.csv](results/phase7-seed-42-v2/metrics.csv). The full JSON and NPZ artifacts retain confusion matrices, probabilities and measured kernels.

## Fidelity mitigation

Mean accuracy over the three combined-noise seeds. Diagonals are measured self-overlaps before repair. Eigenvalues refer to the symmetric part of the raw matrix.

| Dataset | Variant | Raw % | Sym % | Normalized % | PSD % | Mean diagonal | Min eigenvalue, seed 42 | Normalized KTA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| moons | original | 75.56 | 74.44 | 74.44 | 77.78 | 0.8633 | -0.1150 | 0.0763 |
| moons | optimized | 97.78 | 98.89 | 97.78 | 97.78 | 0.8617 | -0.1145 | 0.1003 |
| circles | original | 78.89 | 77.78 | 78.89 | 77.78 | 0.8624 | -0.1148 | 0.0718 |
| circles | optimized | 100.00 | 100.00 | 100.00 | 100.00 | 0.9410 | -0.1146 | 0.2233 |
| wine | original | 82.83 | 82.83 | 83.84 | 83.84 | 0.6674 | 0.0136 | 0.0731 |
| wine | optimized | 88.89 | 88.89 | 88.89 | 87.88 | 0.6645 | -0.1271 | 0.0835 |

One raw-kernel SVM reached the 10,000-iteration limit on optimized Moons, noiseless finite-shot seed 42. All other primary SVM fits converged. Raw asymmetric and indefinite kernels can violate the SVM solver's assumptions. Mitigation has mixed effects on accuracy. PSD repair uses only training eigenvectors and projects test rows into their retained subspace.

## Probability and feature sensitivity

| Dataset | Variant | VQC probability MAE | VQC disagreement % | PQK feature MAE | PQK disagreement % |
|---|---|---:|---:|---:|---:|
| moons | original | 0.0365 | 0.00 | 0.0493 | 5.56 |
| moons | optimized | 0.0325 | 1.11 | 0.0560 | 0.00 |
| circles | original | 0.0415 | 0.00 | 0.0513 | 2.22 |
| circles | optimized | 0.0549 | 0.00 | 0.0556 | 2.22 |
| wine | original | 0.0536 | 5.05 | 0.0514 | 8.08 |
| wine | optimized | 0.0676 | 4.04 | 0.0534 | 2.02 |

The VQC measurements use frozen weights. Projected SVMs refit on noisy local features, so their disagreement combines feature distortion and a changed fitted boundary. Higher optimized accuracy does not imply lower probability or feature distortion. Three seeds give a limited estimate of variability.

## Timing

Mean combined-noise batch times in seconds. Fidelity training includes kernel execution and SVM fit. Its inference includes cross-kernel and measured test diagonals. Projected times include basis measurements, kernel construction and SVM work. VQC performs inference only. Cached Aer durations are included in component times. Circuit compilation and diagnostic overhead are recorded in run wall times.

| Dataset | Model | Variant | Training s | Inference s |
|---|---|---|---:|---:|
| moons | qsvc | original | 4.1436 | 1.3975 |
| moons | qsvc | optimized | 4.2660 | 1.4279 |
| moons | pqk | original | 0.1349 | 0.0471 |
| moons | pqk | optimized | 0.1391 | 0.0478 |
| moons | vqc | original | 0.0000 | 0.0161 |
| moons | vqc | optimized | 0.0000 | 0.0157 |
| circles | qsvc | original | 4.0815 | 1.3902 |
| circles | qsvc | optimized | 4.0955 | 1.3717 |
| circles | pqk | original | 0.1430 | 0.0489 |
| circles | pqk | optimized | 0.1340 | 0.0458 |
| circles | vqc | original | 0.0000 | 0.0157 |
| circles | vqc | optimized | 0.0000 | 0.0156 |
| wine | qsvc | original | 8.4507 | 2.8982 |
| wine | qsvc | optimized | 8.5487 | 2.9673 |
| wine | pqk | original | 0.2352 | 0.0822 |
| wine | pqk | optimized | 0.2355 | 0.0825 |
| wine | vqc | original | 0.0000 | 0.0304 |
| wine | vqc | optimized | 0.0000 | 0.0297 |

Per-mode timings and kernel/fit breakdowns are in the JSON run records. Historical ideal timings are retained in Phase 6 and use a different implementation and timing scope. These measurements do not establish hardware speedup.

## Reduced-scale sweeps

Moons only, seed 42. Low uses CX 0.5% and readout 1%, high uses 3% and 5%, severe uses 5% and 10%. Handbook uses 1.5% and 3%. Each uses 2,048 shots.

| Model | Variant | Low % | Handbook % | High % | Severe % |
|---|---|---:|---:|---:|---:|
| qsvc | original | 76.67 | 76.67 | 76.67 | 76.67 |
| qsvc | optimized | 100.00 | 100.00 | 100.00 | 100.00 |
| pqk | original | 50.00 | 50.00 | 46.67 | 50.00 |
| pqk | optimized | 100.00 | 100.00 | 100.00 | 100.00 |
| vqc | original | 66.67 | 66.67 | 66.67 | 66.67 |
| vqc | optimized | 73.33 | 70.00 | 70.00 | 73.33 |

Original Moons QSVC shot sensitivity at handbook noise, seed 42, uses 256, 512, 1,024, 2,048 and 4,096 shots. The figure and optional results contain all values. One seed and one split limit inference.

## Resource accounting

The primary run measured 426,072 circuits and 872,595,456 shots. The optional sweeps measured 110,640 circuits and 201,638,400 shots. Combined benchmark totals are **536,712 circuits** and **1,074,233,856 shots**. The separate pilot used 512 circuits and 1,048,576 shots. Unit tests are excluded.

Primary Aer batch time was 232.72 s, including 75,810 cached circuits from the interrupted first attempt. The v2 invocation took 205.51 s. Optional Aer time was 49.90 s and its invocation took 50.84 s. The two completed invocations total 256.35 s. The interrupted attempt's full wall time was not recorded, so an exact end-to-end wall time is unavailable.

The first attempt stalled after kernel measurement, consistent with an unbounded SVM fit on an indefinite matrix. V2 retained its count cache, bounded the solver and recorded solver status. The original attempt remains in its own directory. The primary benchmark completed before the optional sweeps. The run code is archived in code_snapshot. The current code forwards custom transpiler seeds; the supplied run used seed 42.

## Interpretation and limitations

Optimization improved absolute noisy accuracy for most quantum variants. It did not uniformly reduce the ideal-to-noisy drop. The classical RBF reference remains strong. Some noisy scores exceed ideal scores because of sampling and SVM refitting. Noise effects depend on circuit structure, including whether the selected map contains CX gates.

Diagonal normalization can improve stability and accuracy in some cases. PSD repair can help or hurt. Shot noise, non-PSD matrices and bounded solver termination complicate raw-kernel comparisons. The reported channel is synthetic and omits device drift, relaxation, crosstalk and coherent errors. The historical holdouts were previously observed. The results establish no physical hardware speedup or quantum advantage.

## Verification and artifacts

71 tests passed and dependency checks passed. All 108 ideal predictions matched the frozen Phase 6 records. Saved repair and probability contracts passed verification. [Figures](results/phase7-seed-42-v2/figures/) and the [manifest](results/phase7-seed-42-v2/figure_manifest.json) contain 24 plots. [Complete results](results/phase7-seed-42-v2/) include raw and repaired matrices, projected features, probabilities, timings, circuit metadata, seeds and the SQLite count cache.

## Next phase

Phase 8 can package the verified local results for reproducible reporting and a dashboard, subject to approval. The full noise model and frozen configurations should remain available for audit.
