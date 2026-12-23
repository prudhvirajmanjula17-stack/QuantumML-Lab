# Phase 5 — projected quantum kernels

A quantum feature map turns an input into a state vector. Here the ZZ circuit uses two repetitions and linear entanglement. The simulator computes exact states locally.

## Local measurements

Pauli X, Y and Z describe three measurement directions for a qubit. An expectation is the average of outcomes +1 and −1 over repeated preparations. Its value lies between −1 and 1. We calculate it directly from the simulated state, without sampling shots.

Qiskit places qubit 0 at the right of a Pauli string. For two qubits, IX measures X on qubit 0 and XI measures X on qubit 1. Each row contains X, Y, Z for qubit 0, then the same for each subsequent qubit. Two qubits yield six values and four yield twelve. A known state test checks both Y and Z signs and indexing.

## Two kernels

The fidelity kernel is the squared magnitude of the overlap of two full states. The projected kernel keeps only the local expectations z(x) and applies
K(x,y) = exp(−γ ||z(x)−z(y)||²).
We predeclare γ = 1 / (3 × number of qubits) and C = 1. Neither is selected using test accuracy. Local features discard information about joint correlations. Different states can share the same local features. An ordinary RBF SVM on these features performs the classification.

## Alignment and diagnostics

Kernel-target alignment compares a training Gram matrix to the outer product of labels encoded as −1 and +1. We use the uncentered Frobenius inner product divided by the two Frobenius norms. Higher alignment indicates closer agreement under this measure, and does not guarantee better held-out accuracy.

Within-class and between-class similarities exclude the diagonal and count each pair once. The effective rank is the exponential entropy of the normalized nonnegative eigenvalues. Tiny negative numerical eigenvalues are clipped only for this statistic. Correlations between projected coordinates describe linear redundancy. Constant coordinates have correlation zero by convention.

## Limits and reproduction

The simulation uses exact statevectors and contains no device noise or shot uncertainty. Training and inference timings include quantum feature extraction. The five-model chart uses historical timings for earlier phases, so it is a descriptive comparison with different implementations, not a controlled hardware benchmark. The saved test split has already been inspected in earlier phases. Do not use it to select settings.

Run `.venv/bin/python run_phase5.py --output results/phase5-repeat` from the project root. Earlier snapshots must exist. Inspect `configuration.json`, `metrics.csv`, `alignment.json`, `<dataset>/diagnostics.json`, `<dataset>/projected.npz` and `figure_manifest.json` in the output directory. Use a new output directory for each run.
