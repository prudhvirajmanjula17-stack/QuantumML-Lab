# Scientific verification methodology

## Models

Linear SVM uses the inner product x·z. RBF SVM uses exp(−γ‖x−z‖²). Both use scikit-learn's SVC solver. Baseline and optimized settings are recorded with each result.

The fidelity kernel is |⟨φ(x)|φ(z)⟩|². The ideal implementation constructs statevectors from Qiskit circuits and computes overlaps. Phase 3 also checks the native FidelityQuantumKernel and QSVC path. Tests compare direct overlaps with compute–uncompute probabilities and an independent analytic ZZ construction.

VQC applies a trainable ansatz to the encoded state and predicts from the probability of odd parity. Baseline two-qubit RealAmplitudes with three repetitions has eight weights. COBYLA uses a maximum of 150 objective evaluations in the original configuration. The separate parameter-shift gradient shifts probabilities and applies the cross-entropy chain rule. Tests compare against finite differences and native circuit probabilities.

The projected kernel uses local X, Y and Z expectations, followed by an RBF kernel. The representation can discard correlations. Its bandwidth and any standardization are fitted or selected using training data.

## Evaluation

The original holdout is a stratified 75/25 split with seed 42. The Wine subset contains 130 rows and four PCA coordinates. Scaling and PCA fit only on training rows. Held-out coordinates can be clipped to the fitted range.

Nested validation uses three outer folds and three inner folds. Candidate selection uses balanced accuracy on training-only folds. Frozen configurations are evaluated on a previously observed holdout. Fresh Moons and Circles seeds 101, 202 and 303 produce new samples from the same synthetic generators, using models fitted on the original training set. These are not independent real-world datasets. Wine has no external test set.

Accuracy, balanced accuracy, binary precision, recall, F1 and confusion matrices were recomputed from saved predictions. The positive class is 1. The audit verified 30 historical rows, 60 fresh rows and 108 primary noisy rows. Exported model parameters reproduced 30 training prediction sets and 60 fresh prediction sets. The full search and noise simulations were not rerun in Phase 10.

## Accounting

The trial database and JSONL agree on 3,630 records. There are 3,396 screen, 144 finalist, 45 outer and 45 outer-baseline records. The historical progress estimate of 3,600 omitted 30 outer-baseline records. The current code includes those records in its progress estimate. The original summary remains unchanged. Search time was 65.686 seconds for its recorded invocation.

The primary noise database records 426,072 sampled circuit instances and 872,595,456 shots. Of these, the v2 invocation newly executed 350,262 instances and reused 75,810 cached instances. The optional database records 110,640 instances and 201,638,400 shots. Together they contain 536,712 instances and 1,074,233,856 shots across 2,402 recorded batch submissions.

Completed invocation wall times total 256.349 seconds. Database sums of Aer batch time are 232.719 and 49.898 seconds. These scopes differ because of cached work and other processing. The interrupted invocation's full wall time and globally unique bound-circuit count cannot be recovered. Pilot and test runs are excluded. All shots are simulated. No physical hardware executions were recorded.

## Noise and limitations

Aer applies a two-qubit depolarizing channel to CX gates and symmetric per-bit readout errors. Combined settings use 0.015, 0.03 and 2,048 shots. Raw self-pairs are measured. Diagonal normalization and optional training-only PSD repair are separately evaluated. Noise can produce asymmetric or indefinite matrices, and normalization alone does not ensure PSD.

The channel is a synthetic approximation. Results depend on transpilation, sampling and optimizer termination. One historical raw-kernel SVM reached its iteration cap. Small holdouts and repeated historical inspection limit inference. Runtime measurements have different scopes in some historical runs, including cached work. The experiment cannot establish quantum advantage.
