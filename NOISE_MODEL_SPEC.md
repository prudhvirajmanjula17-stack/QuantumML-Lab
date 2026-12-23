# Phase 7 noise model

## Source and scope

Project 20, handbook PDF page 102, specifies a two-qubit AerSimulator fidelity kernel with 1.5% CX depolarizing noise, 3% readout noise and 2048 shots. The handbook's approximate diagonal of 0.86 is illustrative. The PDF SHA-256 is recorded in PROJECT_SPEC.md and was verified against the local copy.

The primary benchmark covers original and frozen Phase 6 models on all three saved splits. No parameters are selected using noisy holdout scores. This is a synthetic local noise model, not a device calibration.

## Channels

Aer `depolarizing_error(0.015, 2)` is attached after every transpiled CX. Its channel is E(ρ) = (1 − λ)ρ + λ I/4 on the two-qubit subsystem, with λ = 0.015. The probability of a nonidentity Pauli error in this convention is 15λ/16. Single-qubit gates have no gate noise. The symmetric per-bit readout matrix is [[0.97, 0.03], [0.03, 0.97]]. Errors are independent across measurements and qubits.

The simulator uses density matrices, one thread and one parallel experiment. Circuits are transpiled at optimization level 0 to h, p, cx, ry, rz, rx, x and sdg, with seed 42. This preserves CX gates in compute–uncompute circuits even for self-pairs. Some alternative maps have no CX and therefore no gate noise. No relaxation, crosstalk, drift or coherent errors are modeled. Simulator seeds are deterministically derived from the declared seed and batch key.

The modes are exact ideal statevector, finite shots without noise, CX-only, readout-only and combined noise. Primary finite-shot modes use 2048 shots. Combined noise uses seeds 42, 7 and 19. Local X/Y/Z measurements use H, S† followed by H, and no basis rotation respectively. All qubits in a basis are measured together.

## Kernel repair

Each directed training pair and each test-to-training pair is measured, along with test self-pairs. The raw kernel is retained. Symmetrization averages the two measured training directions. Normalization divides the symmetric training matrix by the square root of its measured diagonal outer product. Test rows use their independently measured self-overlaps and the training diagonal. A denominator at or below 10⁻¹² raises an error.

For PSD repair, diagonalize the normalized symmetric training matrix UΛUᵀ and retain λ > 10⁻¹⁰. The repaired training kernel is U₊Λ₊U₊ᵀ. A normalized cross matrix L is transformed to L U₊ U₊ᵀ. This corresponds to training features U₊√Λ₊ and test features L U₊ / √Λ₊. No test labels or test eigendecomposition enter the repair. The repaired diagonal need not remain one. Raw, symmetric, normalized and repaired matrices are saved separately.

The raw and symmetric matrices can be indefinite. A bounded SVC solver is used for all mitigation variants, with its status and iteration count recorded. Early termination limits interpretation of raw-kernel scores. This repair is numerical post-processing and provides no physical quantum error correction.

## References

- [Aer depolarizing channel](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html)
- [Aer readout error](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.ReadoutError.html)
- [AerSimulator](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html)
