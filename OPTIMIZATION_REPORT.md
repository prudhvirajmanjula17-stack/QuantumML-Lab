# Phase 6 optimization report

## Protocol and cost

The original training partitions were used for all selection. Three outer folds evaluate the selection procedure. Three inner folds select by balanced accuracy. Preprocessing is refitted inside each fold. VQC finalists use three fixed seeds. Settings were frozen before the historical holdout evaluation.

The run recorded **3,630 fold/seed trials** across **97 distinct family/configuration pairs**. This includes outer refits and baseline refits. Search wall time was **65.69 seconds**, excluding the audit, cost pilot, final evaluation and plotting. The initial cost pilot estimated 107 seconds using baseline fits. The original progress estimate omitted 30 baseline refits; the current runner corrects that count.

The fidelity classifier uses a precomputed SVC with exact statevector fidelities. This is equivalent to the verified ideal QSVC kernel. All simulations ran locally. The finite search is described in [PHASE_6_PROTOCOL.md](PHASE_6_PROTOCOL.md). The historical holdout was previously observed and is not an independent confirmation.

## Historical holdout and final costs

Accuracy is in percent. Times include the implemented fit diagnostics and quantum encoding, and batch inference includes encoding. These are single local measurements in seconds. The original VQC prediction uses saved Phase 4 weights; its fit time is a diagnostic refit.

| Dataset | Model | Original → optimized accuracy | Original → optimized fit (s) | Original → optimized inference (s) |
|---|---|---:|---:|---:|
| moons | linear | 93.33 → 93.33 | 0.0005 → 0.0005 | 0.0001 → 0.0001 |
| moons | rbf | 100.00 → 100.00 | 0.0003 → 0.0003 | 0.0001 → 0.0001 |
| moons | qsvc | 76.67 → 100.00 | 0.0153 → 0.0116 | 0.0038 → 0.0036 |
| moons | vqc | 66.67 → 70.00 | 0.0509 → 0.0675 | 0.0043 → 0.0044 |
| moons | pqk | 53.33 → 100.00 | 0.0121 → 0.0119 | 0.0038 → 0.0037 |
| circles | linear | 53.33 → 50.00 | 0.0004 → 0.0005 | 0.0001 → 0.0001 |
| circles | rbf | 100.00 → 100.00 | 0.0004 → 0.0003 | 0.0001 → 0.0001 |
| circles | qsvc | 80.00 → 100.00 | 0.0115 → 0.0078 | 0.0035 → 0.0023 |
| circles | vqc | 80.00 → 86.67 | 0.0590 → 0.0624 | 0.0042 → 0.0042 |
| circles | pqk | 63.33 → 96.67 | 0.0290 → 0.0120 | 0.0041 → 0.0039 |
| wine | linear | 93.94 → 93.94 | 0.0004 → 0.0003 | 0.0001 → 0.0001 |
| wine | rbf | 96.97 → 96.97 | 0.0004 → 0.0003 | 0.0001 → 0.0001 |
| wine | qsvc | 84.85 → 90.91 | 0.0274 → 0.0267 | 0.0084 → 0.0096 |
| wine | vqc | 81.82 → 84.85 | 0.1088 → 0.1071 | 0.0095 → 0.0096 |
| wine | pqk | 66.67 → 87.88 | 0.0272 → 0.0269 | 0.0091 → 0.0089 |

All original historical accuracies match the stored historical records. Precision, recall, F1, balanced accuracy, confusion matrices and per-sample times are in [historical_results.json](results/phase6-seed-42/evaluation/historical_results.json).

## Nested validation

Mean ± sample standard deviation of outer balanced accuracy, in percent. Three folds give limited uncertainty estimates.

| Dataset | Model | Original | Selected procedure |
|---|---|---:|---:|
| moons | linear | 85.56 ± 5.09 | 84.44 ± 5.09 |
| moons | rbf | 93.33 ± 3.33 | 98.89 ± 1.92 |
| moons | qsvc | 75.56 ± 1.92 | 95.56 ± 1.92 |
| moons | vqc | 67.78 ± 5.09 | 71.11 ± 6.94 |
| moons | pqk | 72.22 ± 8.39 | 91.11 ± 6.94 |
| circles | linear | 46.67 ± 10.00 | 46.67 ± 8.82 |
| circles | rbf | 98.89 ± 1.92 | 98.89 ± 1.92 |
| circles | qsvc | 74.44 ± 6.94 | 98.89 ± 1.92 |
| circles | vqc | 73.33 ± 3.33 | 86.67 ± 5.77 |
| circles | pqk | 56.67 ± 5.77 | 97.78 ± 1.92 |
| wine | linear | 96.72 ± 3.15 | 97.70 ± 2.00 |
| wine | rbf | 95.61 ± 1.63 | 96.72 ± 3.15 |
| wine | qsvc | 60.26 ± 10.97 | 86.29 ± 2.58 |
| wine | vqc | 49.78 ± 9.51 | 78.70 ± 2.85 |
| wine | pqk | 46.48 ± 3.06 | 82.14 ± 4.16 |

Fold-level accuracy, balanced accuracy and F1 are in [outer_scores.json](results/phase6-seed-42/outer_scores.json). Aggregates are in [nested_summary.csv](results/phase6-seed-42/nested_summary.csv).

## Frozen selected configurations

Full settings are in [frozen_configurations.json](results/phase6-seed-42/frozen_configurations.json). Values below omit unchanged defaults.

| Dataset | Model | Selected settings |
|---|---|---|
| moons | linear | C=0.1, scale=standard |
| moons | rbf | gamma=4.0 |
| moons | qsvc | bandwidth=0.5, C=10.0 |
| moons | vqc | ansatz=su2, ansatz_reps=2 |
| moons | pqk | bandwidth=0.5, C=10.0 |
| circles | linear | C=0.1, scale=standard |
| circles | rbf | baseline |
| circles | qsvc | map=z |
| circles | vqc | bandwidth=0.5 |
| circles | pqk | bandwidth=0.5, C=10.0 |
| wine | linear | C=0.1 |
| wine | rbf | gamma=0.25 |
| wine | qsvc | bandwidth=0.1 |
| wine | vqc | bandwidth=0.25 |
| wine | pqk | bandwidth=0.25, C=10.0 |

## Fresh synthetic evaluation

Each cell reports original → optimized accuracy for seeds 101, 202 and 303. Models were fitted on the original training partition. The generators share the same underlying geometry and produce new noise realizations. Wine has no independent external dataset.

| Dataset | Model | 101 | 202 | 303 |
|---|---|---:|---:|---:|
| moons | linear | 85.83 → 85.00 | 86.67 → 87.50 | 87.50 → 87.50 |
| moons | rbf | 96.67 → 99.17 | 96.67 → 99.17 | 98.33 → 99.17 |
| moons | qsvc | 79.17 → 96.67 | 76.67 → 95.83 | 84.17 → 97.50 |
| moons | vqc | 72.50 → 78.33 | 70.00 → 71.67 | 69.17 → 77.50 |
| moons | pqk | 70.00 → 95.83 | 63.33 → 91.67 | 66.67 → 95.83 |
| circles | linear | 52.50 → 54.17 | 53.33 → 54.17 | 53.33 → 52.50 |
| circles | rbf | 100.00 → 100.00 | 100.00 → 100.00 | 98.33 → 98.33 |
| circles | qsvc | 82.50 → 100.00 | 76.67 → 99.17 | 80.00 → 99.17 |
| circles | vqc | 85.00 → 85.83 | 76.67 → 87.50 | 76.67 → 85.00 |
| circles | pqk | 64.17 → 98.33 | 66.67 → 98.33 | 62.50 → 98.33 |

[Fresh metrics](results/phase6-seed-42/evaluation/fresh_metrics.json) include confusion matrices, precision, recall and F1.

## Kernel alignment

Training-only uncentered KTA for original → selected kernels.

| Dataset | Fidelity QSVC | Projected SVM |
|---|---:|---:|
| moons | 0.0847 → 0.1082 | 0.0232 → 0.0553 |
| circles | 0.0810 → 0.2344 | 0.0168 → 0.0770 |
| wine | 0.0849 → 0.0883 | 0.0118 → 0.0268 |
 
## VQC and scientific findings

Bandwidth changes helped most consistently in the screened kernel settings. On Wine, changing only the bandwidth to 0.1 raised full-training inner QSVC balanced accuracy from 0.626 to 0.895. The analogous projected candidate rose from 0.513 to 0.851. These scores were used for selection and are descriptive. A Z-only feature map won the Circles QSVC search and has no entangling gates.

Larger COBYLA budgets did not improve the average screened validation score. Across the full-training screens, mean balanced accuracy for budgets 150, 300, 500 and 1000 was 0.639, 0.629, 0.626 and 0.622. These averages combine datasets. SLSQP and L-BFGS-B were also evaluated with verified gradients. All selected VQC refits reached the 150-evaluation limit. Selected final losses were 0.6501, 0.5749 and 0.7138 for Moons, Circles and Wine. The sampled training-probability Jacobian ranks were 8/12, 4/8 and 16/16 respectively. Rank is local to the sampled data and weights.

The original Wine local features had similar within- and between-class distances. Bandwidth adjustment improved the projected classifier's validation performance. The classical RBF baseline remained competitive or stronger on nested Wine validation. The audit found no high-fidelity cross-class collisions in the most distant quarter of original training pairs at a 0.95 threshold. Phase wrapping can still alter geometry. The evidence does not establish a single cause of underperformance.

## Artifacts and verification

The [results directory](results/phase6-seed-42/) contains the search plan, SQLite checkpoint, JSONL trial history, fold assignments, frozen settings, optimizer histories, model exports and predictions. [Circuit complexity](results/phase6-seed-42/evaluation/circuit_complexity.json) records gate counts, depth and trainable quantum weights. [Figure manifest](results/phase6-seed-42/evaluation/figure_manifest.json) lists the figures.

**64 tests passed.** Dependency checks passed. All 30 exported model variants reproduced saved training predictions. See [IMPLEMENTATION_AUDIT.md](IMPLEMENTATION_AUDIT.md) for checks and corrections.

## Limitations and Phase 7

The search covers a finite set of configurations and the selected settings vary by fold. The historical holdout was previously observed. Fresh synthetic seeds share the generator geometry. Wine lacks external confirmation. Small exact simulations provide no evidence of physical quantum speedup or quantum advantage.

Phase 7 should implement the handbook's local Aer noise benchmark with 1.5% CX depolarization, 3% readout noise and 2048 shots. Measure raw diagonals, document normalization and inspect PSD and timing effects. Preserve ideal results and report the noise convention. The benchmark has not been run in Phase 6.

## Initialization and negative findings

VQC finalist scores below are mean inner balanced accuracy across three folds for each seed. Candidate numbers refer to the saved search-space order. These scores are selection data.

| Dataset | Candidate | Seed 42 | Seed 7 | Seed 19 |
|---|---:|---:|---:|---:|
| moons | 1 | 0.744 | 0.744 | 0.744 |
| moons | 10 | 0.756 | 0.744 | 0.778 |
| circles | 2 | 0.878 | 0.878 | 0.878 |
| circles | 18 | 0.878 | 0.878 | 0.878 |
| wine | 1 | 0.824 | 0.776 | 0.822 |
| wine | 18 | 0.700 | 0.610 | 0.626 |

The original linear classifier lost historical accuracy on Circles after selection. The selected RBF settings offered no historical improvement on any dataset. Larger COBYLA budgets lowered average training loss in screening while average validation accuracy declined. These observations support retaining validation-based selection.

## Additional verification

The [90 outer-fold refits](results/phase6-seed-42/outer_detailed_metrics.json) reproduced the recorded nested scores and add precision, recall, confusion matrices, optimizer logs and timings. They took 2.04 seconds separately from the 65.69-second search. Fold predictions are in [outer_predictions](results/phase6-seed-42/outer_predictions/).

The original progress estimate omitted 45 outer baseline refits and included 15 nonexistent full-training refits, producing a net underestimate of 30. The current runner corrects the count.
