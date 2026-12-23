# QuantumML Lab architecture

## Design

Use a small Python package with explicit boundaries. Scientific code accepts arrays and configuration and returns data or fitted model objects. Plotting consumes results. A future API can call the same experiment functions without importing plotting code.

## Components

- `data/` loads scikit-learn datasets and owns deterministic splitting and train-only fitted transformations. Fit standardization and PCA on the wine training partition, then fit the angle scaler on transformed training data. Preserve the fitted pipeline for inference.
- `classical/` provides linear and RBF SVC baselines with shared splits.
- `quantum/` owns feature maps, fidelity kernels, projected kernels, the variational classifier, noise configuration and scientific metrics. Keep primitive construction behind small functions so ideal and noisy execution remain explicit.
- `experiments/` coordinates runs, timing, configuration and result serialization. Keep configuration serializable and pass seeds explicitly.
- `visualization/` creates plots from stored arrays and metadata. No model fitting occurs here.
- `main.py` is the future local CLI entry point. Avoid a web framework until an interface is needed.

## Execution

Use Qiskit SDK 2.x, Qiskit Machine Learning and Aer for circuit execution. Use scikit-learn for baselines and preprocessing, NumPy for arrays, Pandas for tabular reports and Matplotlib for plots. Python 3.12 is selected for available ARM64 scientific wheels. The pinned lock file records the resolved environment.

The ideal fidelity path uses FidelityQuantumKernel with a statevector primitive. The noisy path explicitly evaluates measured compute–uncompute circuits including self-pairs using Aer, with a seeded simulator and transpiler. Record both raw and normalized kernels. A noise model is an approximation and does not represent a specific physical device.

The VQC uses a ZZ feature map and RealAmplitudes ansatz. COBYLA provides derivative-free optimization. A separate tested parameter-shift derivative path supports the gradient requirement. Where the objective is cross-entropy, differentiate probabilities first and apply the chain rule.

## Data and results

A run configuration will record dataset parameters, split seed, circuit settings, optimizer, simulator mode, shots and noise. Store metadata and metrics as JSON, comparison tables as CSV, arrays as NPZ and figures as PNG. Record timing scope and package versions. Keep outputs under `results/<run-id>/`, ignored by Git.

## Scientific safeguards

Fit preprocessing on training data only. Use identical held-out splits for all models. Report raw and normalized noise results, kernel symmetry and eigenvalue diagnostics. If PSD repair is needed, fit a consistent training-only correction and document how cross-kernel values are handled. Compare inference time with the same batch size and separate fitting time. No quantum advantage is assumed.

## Scope

Local simulation only. No authentication, billing, banking features or hosted services. Add an API adapter only when required.

## Phase 7 noise execution

`quantum/noise.py` constructs Aer channels, transpiled circuit templates, batch count caching and training-only kernel repair. `experiments/phase7.py` coordinates frozen model evaluation and writes separate artifacts. The plotting and report scripts consume saved results. Noise simulations use one Aer thread and one parallel experiment.

## Phase 9 extension

The local CSV adapter in `api/custom_data.py` provides bounded validation and train-only preprocessing. `api/custom_engine.py` reuses the research model engines and returns structured results and plot arrays. The application architecture and workload limits are documented in [APPLICATION_ARCHITECTURE.md](APPLICATION_ARCHITECTURE.md) and [PHASE_9_GUIDE.md](PHASE_9_GUIDE.md).
