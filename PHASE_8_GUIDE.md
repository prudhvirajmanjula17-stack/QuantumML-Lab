# Phase 8 beginner guide

## How the application works

The browser displays the research workspace. It requests data from a local FastAPI service. The service reads saved results or starts a separate process for a new experiment. This keeps the interface responsive while the scientific engine runs.

## How to defend the comparisons

The models share seeded, stratified data splits. Preprocessing is fitted on training data. Wine is standardized and reduced to four principal components before angle scaling. Held-out values are clipped to the training range.

A linear SVM uses a straight separating surface. An RBF SVM compares distances through a nonlinear kernel. Fidelity QSVC compares quantum states by squared overlap. VQC trains rotation angles using an optimizer. The projected model measures local Pauli expectations and applies a classical RBF kernel.

Phase 6 selected configurations using training-only validation. Its nested folds estimate the selection procedure. Historical holdout scores were previously observed. Fresh synthetic samples share the same generator geometry. Wine has no independent external confirmation.

## Noise and limitations

Aer samples synthetic gate and readout channels. A shot is one simulated sample. The Phase 7 total includes primary and optional benchmarks, excludes pilot and tests, and contains no physical hardware executions. Cached primary measurements were reused after an interrupted invocation. The interrupted wall time is unknown.

Raw noisy kernels can be asymmetric or indefinite. A raw SVM fit reached its iteration limit in one saved run. Normalization and positive-semidefinite projection change the kernel and can help or hurt accuracy. No quantum advantage is established.

## Demonstration

Launch the application, select Moons and a model in the lab, then run and download the result. Compare it with the historical records and explain the protocol. Inspect a circuit and its kernel heatmap. Use the small noise demonstration to show finite-shot variation. See DASHBOARD_USER_GUIDE.md for navigation and startup details.
