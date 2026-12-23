# QuantumML Lab — Project 20 specification

## Source

Quantum Computing Projects Handbook, Project 20, PDF pages 96–104 (1-based). The copy read was located in Downloads because the workspace was empty. SHA-256 `120f833ec2f6cf3f445071524a18d42188374efce0efe9f00652d6c60c2a3c2b`. The source PDF remains in its original location.

## Objective

Build a local Python suite comparing a quantum fidelity-kernel SVM and a variational quantum classifier with linear and RBF SVM baselines. Use actual circuit simulation, report measured outcomes and limitations, and evaluate ideal and noisy conditions. No cloud service is required.

## Requirements

| ID | Requirement | Handbook pages |
| --- | --- | --- |
| R01 | Generate make_moons with 120 samples and noise 0.15, and make_circles with 120 samples, noise 0.10 and factor 0.5. Use seeded, stratified 75/25 splits. | 97, 100–101 |
| R02 | Load wine or iris for a real-data benchmark. The build guide specifies wine classes 0 and 1, standardization, PCA to 4 features and scaling to [0, π]. Use 4 qubits. | 97, 100, 102 |
| R03 | Scale quantum inputs to [0, π]. Fit preprocessing only on training data and reuse it for held-out data. | 97, 99–101 |
| R04 | Build a 2-qubit ZZFeatureMap with reps=2 and linear entanglement. Inspect decomposed gates and manually verify compute–uncompute overlap, including self-overlap. | 98, 101 |
| R05 | Compute fidelity Gram matrices with FidelityQuantumKernel and a statevector primitive. Train QSVC and retain train and test matrices. Moons must yield 90 × 90 and 30 × 90 matrices. | 97–98, 100–101 |
| R06 | Compute kernel-target alignment (KTA) and plot a class-sorted training Gram heatmap. | 98, 100–101 |
| R07 | Build VQC with ZZFeatureMap and RealAmplitudes, reps=3, giving 8 weights for 2 qubits. Train with COBYLA (maxiter=150), record objective evaluations and plot loss and test accuracy. Support exact parameter-shift gradients as described in the project purpose. | 97–98, 100–102 |
| R08 | Train linear and RBF SVC baselines and compare accuracy with QSVC and VQC on synthetic and real data. | 97, 100–103 |
| R09 | Produce side-by-side RBF, QSVC and VQC decision contours on a 30 × 30 grid over [0, π]², with train and test points overlaid. Include probability maps where available. | 97, 102 |
| R10 | Compare global fidelity and projected quantum kernels on the 4-feature wine benchmark. Measure local X, Y and Z expectations and apply a classical RBF kernel to them. | 102 |
| R11 | Re-evaluate the 2-qubit kernel with AerSimulator, 1.5% CX depolarizing noise, 3% readout noise and 2048 shots. Measure raw diagonal values and apply diagonal normalization. | 97, 102–103 |
| R12 | Compare test accuracy, decision geometry and inference speed. Save accuracy tables, Gram matrices, loss curves and plots. Benchmark ideal and noisy conditions, including VQC on moons, and record KTA. | 97, 100–103 |
| R13 | Use Python 3.10+, Qiskit SDK 2.x, Qiskit Machine Learning, Aer, scikit-learn, NumPy and Matplotlib. Organize data loading, kernel, VQC, benchmarking and entry point into modules. | 96, 101 |
| R14 | Keep experiments reproducible, locally runnable and scientifically honest. Record seeds, parameters and limitations without assuming reference accuracies. | User requirements, 99, 103–104 |

## Interpretation and scientific corrections

- The handbook's accuracy table is illustrative, with no guaranteed seed or exact protocol. Report observed values and do not use the examples as pass thresholds.
- Min-max scaling does not guarantee an injective quantum embedding. Periodicity and feature-map degeneracies can still cause collisions. Held-out values can exceed the training range unless clipping is explicitly enabled and recorded.
- The handbook mentions three-class real data as an option. The specific wine build guide selects classes 0 and 1, which is the planned primary experiment.
- COBYLA is derivative-free. Provide a separate parameter-shift gradient path and verify it against finite differences. For cross-entropy, shift circuit probabilities or expectations and apply the chain rule, rather than shifting the nonlinear loss itself.
- A noisy compute–uncompute circuit can have a subunit diagonal. Default kernel implementations may impose unit diagonals or symmetry, so measure self-pairs explicitly. The quoted ~0.86 is not a required outcome. Define the readout error per measured bit and the depolarizing channel convention.
- Diagonal normalization alone does not guarantee positive semidefiniteness or better accuracy. Record raw and processed matrices and any PSD correction. Use training data only to fit corrections.
- Entanglement does not establish classical hardness or quantum advantage. Small simulated experiments cannot establish speedup. Kernel concentration depends on the circuit and data, and projected kernels do not universally prevent it.
- The handbook's example runtime claims are not guarantees. Dense kernels scale quadratically in pair count and contour evaluation can be expensive.
- The handbook uses the ZZFeatureMap and RealAmplitudes class names. The installed SDK also provides `zz_feature_map` and `real_amplitudes` circuit constructors. These can express the specified circuits using the current functional API.

## Deliverables

Source modules, configuration and pinned dependencies, tests, experiment outputs in structured formats, plots and a reproducible local entry point are planned in the traceability matrix and roadmap. Phase 1 delivers the foundation only.
