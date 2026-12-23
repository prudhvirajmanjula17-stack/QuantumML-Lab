# Project 20 final compliance matrix

Source reviewed visually, PDF pages 96–104. SHA-256 matches the original recorded in PROJECT_SPEC.md. The handbook PDF is excluded from distribution. R identifiers follow PROJECT_SPEC.md. R14 is an additional reproducibility requirement recorded by the project.

| Original requirement | Implementation | Evidence | Status and limitations |
| --- | --- | --- | --- |
| R01 Moons 120, noise .15; Circles 120, noise .10, factor .5; stratified 75/25 | src/quantumml_lab/data/data_loader.py | results/phase2-seed-42/datasets, tests/test_data.py | Verified with seeded splits |
| R02 Wine or Iris; build guide Wine classes 0/1, four PCA features and qubits | data/data_loader.py, data/preprocessing.py | Phase 2 metadata and Phase 5 projected results | Verified; binary Wine has 130 rows |
| R03 Scale to [0, π], fit preprocessing on training only | data/preprocessing.py | tests/test_data.py, tests/test_custom_dataset.py | Verified; held-out values clipped and counted |
| R04 ZZ map, two qubits, two repetitions, linear entanglement, overlap and self-overlap checks | quantum/feature_maps.py, quantum/quantum_kernel_clf.py | Phase 3 circuit figures and tests/test_quantum_feature_maps.py | Verified; current functional Qiskit constructors represent the map |
| R05 FidelityQuantumKernel with statevector primitive, QSVC, train/test Gram matrices | quantum/quantum_kernel_clf.py | results/phase3-seed-42, tests/test_quantum_kernel.py | Verified; research replay also uses equivalent direct statevector overlaps |
| R06 KTA and class-sorted Gram heatmap | quantum/metrics.py, visualization/plots.py | Phase 3 alignment and kernel figures | Verified; uncentered normalized alignment |
| R07 ZZ plus RealAmplitudes, three repetitions and eight two-qubit weights, COBYLA 150, objective history and parameter shifts | quantum/vqc_clf.py, research/circuits.py | Phase 4 outputs, tests/test_vqc.py | Verified; parameter shifts apply to probabilities with a loss chain rule |
| R08 Linear/RBF SVC, QSVC and VQC across synthetic and real data | classical/svm.py, experiments, research/models.py | Phase 5 comparisons and Phase 6 evaluation | Verified on identical splits |
| R09 30×30 RBF/QSVC/VQC boundaries with overlays and available probability maps | visualization/plots.py, Phase 4/5 runners | Phase 5 figures and Phase 6 evaluation/figures | Verified for 2D synthetic data; Wine plots are projections |
| R10 Four-qubit Wine, global fidelity versus local XYZ expectations and RBF projected kernel | quantum/projected_kernel.py | Phase 5 features, matrices and comparisons | Verified; projection can discard information |
| R11 Aer 1.5% CX depolarizing, 3% readout, 2048 shots, measured self-pairs and diagonal normalization | quantum/noise.py, experiments/phase7.py | Phase 7 v2 arrays and batch databases | Verified for simulated noise; observed diagonals need not match handbook examples |
| R12 Accuracy, geometry, inference timing, Gram matrices, loss plots, ideal/noisy comparisons and KTA | experiments, visualization, research | Phase 3–7 figures and JSON/NPZ | Verified saved outputs; timings depend on host and protocol |
| R13 Python 3.10+, Qiskit 2.x, QML, Aer, sklearn, NumPy, Matplotlib and modular entry points | requirements-app.lock, src, main.py, run_phase*.py | clean install and test results | Verified on macOS ARM64 Python 3.12; other runtimes untested |
| R14 Reproducible local execution and honest reporting, supplemental project requirement | locks, seeded runners, metadata | Phase 6/7 evidence and Phase 10 audit | Verified stored outputs; complete noise replay was not rerun |

The handbook's benchmark percentages are illustrative. Scaling does not guarantee a one-to-one quantum embedding, normalization does not guarantee PSD, and entanglement alone does not establish advantage. COBYLA is derivative-free. These qualifications retain the requested experiments.
