# Phase 3 explained

## Qubits and gates

A qubit has a state described by two complex amplitudes, one for 0 and one for 1. Their squared magnitudes sum to one. Measuring gives a classical bit with probabilities determined by those amplitudes.

A gate changes the state. A Hadamard gate H can create a superposition from a basis state. A phase gate P changes relative phase. A controlled-X gate, or CX, flips its target when the control is 1. Suitable gates and inputs can create entanglement, where the joint state cannot be written as separate states of individual qubits.

## Encoding data

The ZZ feature map converts a feature vector x into a state |Φ(x)⟩ by applying a parameterized circuit to all-zero qubits. We use two repetitions, linear entanglement and one qubit per feature. Moons and circles use two qubits. Wine uses four.

Single-feature phase angles are 2xᵢ. Neighboring feature pairs use 2(π−xᵢ)(π−xⱼ). In the decomposed diagrams, a CX–P–CX sequence implements the pair interaction. The diagrams preserve gate order on each wire. Some independent gates are drawn in parallel.

## Fidelity and compute–uncompute

For pure states, fidelity is K(x,z) = |⟨Φ(z)|Φ(x)⟩|². It is between zero and one. A state has unit fidelity with itself.

The compute–uncompute circuit applies U(x), followed by U(z)†. The probability of measuring all zeros equals the squared overlap. The experiment checks the circuit probability against a direct inner product of statevectors. A separate StatevectorSampler run estimates the same probability from 8,192 simulated shots. Sampling introduces random variation.

The main QSVC experiment uses QMLSampler in exact mode, with no finite-shot sampling. All execution is local simulation. The cached implementation also constructs actual Qiskit statevectors, then evaluates overlaps in matrix batches.

## Kernel matrices and QSVC

A Gram matrix contains one fidelity for each pair of training examples. The test matrix has one row per test example and one column per training example. A valid ideal training Gram matrix is symmetric and positive semidefinite, with unit diagonal.

QSVC combines the quantum fidelity kernel with a classical SVM solver. We use Qiskit's FidelityQuantumKernel and ComputeUncompute for the reported native QSVC. A separate scikit-learn SVC with a precomputed kernel checks prediction equivalence. The cached statevector implementation is independently checked against the native matrices and predictions.

For plots, the 30 × 30 grid uses the checked precomputed SVC and cached exact kernel. The plots show decision scores separated at zero, not calibrated probabilities.

## Kernel-target alignment

For binary labels, encode class 0 as −1 and class 1 as +1. Let Y = yyᵀ. We report uncentered alignment

A(K,Y) = Σᵢⱼ KᵢⱼYᵢⱼ / (‖K‖F ‖Y‖F).

The Frobenius norm is the square root of the sum of squared matrix entries. Alignment measures similarity between the kernel and the label matrix. It uses training labels only. The comparison RBF kernel uses the same training data and gamma="scale" as the classical RBF SVM. Alignment is a diagnostic, and its value depends on the centering convention.

## Cost and limitations

For N training examples, a dense Gram matrix has N² entries. Direct compute–uncompute evaluation requires roughly N(N+1)/2 circuit evaluations for a symmetric matrix. The native QSVC prediction path evaluates the test-to-training kernel and includes that work in its timing.

The cached implementation prepares each state once and reuses it. With q qubits, a statevector contains 2ᵠ amplitudes. For G gates per feature circuit, preparation costs roughly O(NG2ᵠ) and dense overlap calculation O(N²2ᵠ). Storing states and the Gram matrix takes O(N2ᵠ + N²) memory. Caching helps these small simulations and still faces exponential statevector cost.

Timing starts from the saved processed arrays. Native training includes kernel evaluation and SVM fitting. Inference includes the test kernel and prediction. The cached comparison reports its own cold training and test-batch times with training states reused at inference. Classical timings come from Phase 2. Single-call timings vary with system load and exclude data loading, plotting and diagnostic checks.

The fixed feature map performed below the RBF baseline on these splits. No parameters, splits or seeds were changed to improve the test scores. These results provide no evidence of quantum advantage or hardware speedup.

## References

- [Qiskit ZZ feature map](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.zz_feature_map)
- [FidelityQuantumKernel](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.kernels.FidelityQuantumKernel.html)
- [QMLSampler](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.primitives.QMLSampler.html)
