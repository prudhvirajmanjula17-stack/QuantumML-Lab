# Phase 4 explained

## Variational quantum classification

A variational quantum circuit has a set of adjustable angles called weights. A feature map encodes each input into a quantum state. The ansatz then applies gates controlled by the weights. Training adjusts those weights to reduce a loss on the training examples.

The feature map uses ZZ interactions, two repetitions and linear entanglement. RealAmplitudes uses trainable Y rotations and CX gates, with three entangling repetitions and a final rotation layer. There are 8 weights for two qubits and 16 for four.

## Measurement and parity

Each possible measurement produces a bit string. We assign even numbers of 1 bits to class 0 and odd numbers to class 1. For example, 11 has even parity and 01 has odd parity. The class probability is the sum of probabilities of all bit strings with that parity.

The installed Qiskit VQC default uses the integer modulo the number of classes. For two classes, that reads the least significant bit. We pass an explicit bit-count parity function to implement the stated interpretation.

All Phase 4 probabilities come from ideal local statevector simulation through QMLSampler. They are exact to numerical precision and contain no shot sampling or hardware noise.

## Cross-entropy and optimization

For each sample, cross-entropy is the negative base-2 logarithm of the probability assigned to its true class. We average this over training samples. Qiskit clips probabilities below 10⁻¹⁰ before taking the logarithm. Lower loss means greater probability assigned to the true labels.

COBYLA proposes weight vectors using local approximations to the objective. It is derivative-free. The budget of 150 is a function-evaluation limit in SciPy's COBYLA. The callback records every objective evaluation, including its weights. The installed solver does not report an iteration count, so `nit` is null. A successful stopping condition does not establish a global optimum.

## Parameter shift

For a single RY rotation angle θ, the derivative of a class probability is half the difference between circuit probabilities evaluated at θ + π/2 and θ − π/2. Each ansatz weight appears in one such rotation here.

The loss is nonlinear. We apply the chain rule to the probability derivative, using −1/(p ln 2) for the derivative of −log₂(p) above the clipping floor. Central finite differences independently check both probability and loss derivatives. The verification uses three training examples per dataset at the baseline initial weights.

A separate five-step gradient-descent demonstration uses the first eight moons training rows. It does not change the COBYLA baseline or use test labels.

## VQC and QSVC

QSVC computes similarities between examples and fits a classical SVM. VQC learns circuit weights and predicts from the resulting class probabilities. Their decision boundaries and computational costs can differ substantially.

## Reading convergence and sensitivity

The loss curve is indexed by objective evaluations. It may rise between evaluations as COBYLA explores. The baseline uses initialization seed 42. Seeds 7, 19 and 73 were declared in advance for sensitivity analysis. All runs use the same saved split and preprocessing. A second seed-42 run checks reproducibility. No run is selected based on test accuracy.

The wine runs reached the evaluation limit. The two-qubit baselines reached the solver's trust-region stopping condition. Variational objectives can have multiple local solutions, and initialization can affect the outcome. Larger circuits may also have difficult gradient landscapes.

## Timing and limitations

Training time measures the VQC fit call, including circuit evaluation and optimization. Inference time measures one test-batch probability prediction and argmax. Per-sample time divides by the batch size. Loading, plotting and verification are excluded. These single-call timings vary with system load.

These small, fixed-split experiments cannot establish generalization across datasets or quantum advantage. The exact simulator scales exponentially in qubit count. The four-qubit wine optimization may benefit from a different evaluation budget, but that experiment was outside the fixed baseline protocol.

## References

- [Qiskit VQC](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.algorithms.VQC.html)
- [Qiskit cross-entropy loss](https://qiskit-community.github.io/qiskit-machine-learning/stubs/qiskit_machine_learning.utils.loss_functions.CrossEntropyLoss.html)
- [SciPy COBYLA](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cobyla.html)
