# Phase 6 optimization plan

This is a proposal. No search has been run. Historical test scores are already known and remain frozen. All choices below use training data only.

## Implementation audit

The fidelity QSVC uses Qiskit FidelityQuantumKernel with exact QMLSampler, no PSD enforcement and all duplicates evaluated. Phase 3 independently compares its matrices and predictions to direct cached statevector overlaps and a precomputed SVC. Retain these checks when changing circuits. The original C is 1. Kernel bandwidth can cause periodic collisions even with scaled inputs.

The VQC uses an explicit Hamming parity interpretation, a linear RealAmplitudes ansatz and cross-entropy. Its COBYLA callback logs objective evaluations, and its separate parameter-shift checks differentiate probabilities before applying the loss chain rule. Wine reached the 150-evaluation budget in every initialization. Inspect optimizer status and training loss before changing budgets.

The Phase 5 audit compares saved weights, training probabilities and predictions across initializations. For Moons and Circles, weights differ substantially but maximum training probability differences are below 0.0001 and both training and historical test predictions agree. This supports convergence to very similar functions on the observed points. Periodic parameterizations can yield equivalent functions. It does not prove global optimality or identity away from those points. The seed-42 repeat and independent probability/gradient checks give additional evidence against a simple seed or binding bug. Wine shows materially different predictions.

## Validation protocol

Use the original training row IDs to recover raw features with load_raw_dataset. Make stratified outer 3-fold splits with seed 42 and inner 3-fold splits with seed 73. Fit make_preprocessor inside every inner training fold and transform its validation fold. Refit on outer training rows for outer evaluation. Never use the globally processed snapshot for cross-validation. Keep all models on identical folds.

Select by mean inner balanced accuracy, with ties resolved by smaller circuit depth, then smaller C, then declared order. Report outer-fold balanced accuracy and standard deviation, accuracy, F1, timings, and failures. Restrict the outer folds to evaluating the selection procedure. Use a predeclared finite search budget and log every candidate and seed. A genuinely new independent dataset would be needed for fresh final confirmation. Do not repeatedly evaluate the historical test set.

## Candidate spaces

Start with a small staged search, record candidate ordering and cap at 30 candidates per model per inner fold. Stage one uses one-factor changes from the baseline in the order below. Stage two combines the top two settings per factor using only inner scores, deduplicates and truncates in lexicographic order to the remaining budget. Report untested combinations.

- Fidelity QSVC: input angle multiplier {0.5, 1, 2}, ZZ repetitions {1, 2, 3}, entanglement {linear, full}, C {0.1, 1, 10}. Include a separate product-state Z feature map with no entangling gates as an alternative. Apply angle multiplication after fold-local scaling and document periodicity.
- Projected SVM: gamma {0.25/d, 1/d, 4/d} for d projected coordinates, angle multiplier {0.5, 1, 2}, C {0.1, 1, 10}, ZZ repetitions {1, 2, 3}, entanglement {linear, full}. Cache features per fold and circuit only.
- VQC: COBYLA budgets {150, 300, 600}; compare COBYLA with SPSA and L-BFGS-B using verified parameter-shift gradients. Compare ansatz repetitions {1, 3, 5}, uniform and small-normal initialization, seeds {42, 7, 19}, parity and first-qubit interpretation. Use the same initialization seeds for every candidate and select using the mean fold score. Record loss, objective and gradient evaluation counts, termination and wall time. Match evaluation budgets where possible and report actual costs. Check whether clipped cross-entropy probabilities require a zero derivative below the floor.
- Classical controls: linear and RBF SVC with C {0.1, 1, 10}; RBF gamma {0.25, 1, 4} times the training-fold scale. Use the same selection metric and folds.

## Acceptance

Save fold IDs, preprocessing configuration, candidate scores, seeds, circuit settings, timing and optimizer status. Test leakage prevention and split consistency. Report uncertainty and computational cost. No quantum advantage is assumed.
