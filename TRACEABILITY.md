# Requirement traceability

Implementation and verification entries are planned unless marked complete. IDs refer to PROJECT_SPEC.md.

| ID | Planned implementation | Verification |
| --- | --- | --- |
| R01 | `data/data_loader.py` seeded generators and split | Assert shapes, class counts, stratification and repeatability for both datasets |
| R02 | `data/data_loader.py` wine filtering and train-fitted StandardScaler/PCA | Assert classes, four output features and no held-out fit |
| R03 | `data/preprocessing.py` train-fitted scaler | Test training range, transform consistency and held-out extremes |
| R04 | `quantum/feature_maps.py` and `quantum/quantum_kernel_clf.py` | Inspect decomposed gates and compare overlap probabilities with statevector inner products and self-overlap |
| R05 | `quantum/quantum_kernel_clf.py` | Assert 90 × 90 and 30 × 90 shapes, ideal symmetry, unit diagonal and QSVC prediction consistency |
| R06 | `quantum/metrics.py`, `visualization/plots.py` | Check KTA against a small hand-computable matrix and inspect class-sorted heatmap |
| R07 | `quantum/vqc_clf.py` | Check 8 weights, seeded optimization history and finite-difference agreement for parameter-shift derivatives |
| R08 | `classical/svm.py`, `experiments/benchmark_qml.py` | Assert identical splits and compute held-out accuracy for all four models |
| R09 | `visualization/plots.py` | Check 900 grid predictions per model, axes, overlay and output files |
| R10 | `quantum/projected_kernel.py` | Check 12 local expectations per wine sample, RBF Gram shape and held-out comparison |
| R11 | `quantum/noise.py` | Check noise parameters, shots, measured self-pairs and normalization formula |
| R12 | `experiments/benchmark_qml.py` and result writers | Validate JSON/CSV schemas, timing protocol, matrix files and plot generation |
| R13 | `requirements.lock`, `src/quantumml_lab/`, `main.py` | Dependency imports and simulator smoke tests in `tests/test_environment.py` are complete. Verify CLI after implementation |
| R14 | Experiment configuration and metadata in `experiments/` | Repeat seeded runs, audit split boundaries and record versions and assumptions |

## Phase 1 verification

Run `.venv/bin/python -m pytest -q` and `.venv/bin/python -m pip check`. The smoke tests exercise imports and ideal and noisy circuits. Model and benchmark verification remains scheduled in ROADMAP.md.

## Phase 2 status

| ID | Status | Evidence |
| --- | --- | --- |
| R01 | Complete | Seeded moons and circles, stratified splits, `tests/test_data.py` |
| R02 | Complete for data preparation | Binary wine, train-fitted standardization and PCA, `tests/test_data.py` |
| R03 | Complete | Train-only scaling, documented clipping and held-out extreme tests |
| R08 | Partial | Linear and RBF SVCs implemented and evaluated on all datasets. Quantum comparisons remain pending |
| R09 | Partial | Classical synthetic boundaries on a 30 × 30 grid. Quantum panels remain pending |
| R12 | Partial | Classical metrics, timings, figures and CSV/JSON results. Quantum and noisy benchmarks remain pending |
| R13 | Partial | Data and classical modules and local entry point implemented. Quantum modules remain pending |
| R14 | Partial | Seeded data, locked dependencies, saved indices and metadata. Further experiment verification remains pending |

R04–R07 and R10–R11 remain scheduled. Phase 2 tests cover data contracts, leakage, metrics, prediction shapes and result storage.

## Phase 3 status

| ID | Status | Evidence |
| --- | --- | --- |
| R04 | Complete | `quantum/feature_maps.py`, circuit diagrams, overlap verification and feature-map tests |
| R05 | Complete for ideal fidelity | Native QSVC and FidelityQuantumKernel on all three saved splits, cached exact cross-checks and matrix validation |
| R06 | Complete | Training-only uncentered KTA, class-sorted heatmaps and alignment tests |
| R08 | Partial | Linear, RBF and QSVC comparisons complete. VQC remains pending |
| R09 | Partial | QSVC contours on the 30 × 30 grid. VQC panels remain pending |
| R12 | Partial | Native and cached timing, accuracy, matrices and plots. VQC and noise benchmarks remain pending |
| R13 | Partial | Local Phase 3 runner and quantum modules added. Remaining engines pending |
| R14 | Partial | Saved splits, configurations, versions, exact cross-checks and seeded sampling verified |

R07, R10 and R11 remain scheduled. Outputs are under `results/phase3-seed-42/`. Tests cover circuit binding, normalization, entangling gates, fidelity equivalence, kernel properties, QSVC, alignment and snapshot storage.

## Phase 4 status

| ID | Status | Evidence |
| --- | --- | --- |
| R07 | Complete for ideal VQC | `quantum/vqc_clf.py`, native Qiskit VQC, explicit parity, COBYLA objective history and status, parameter-shift and finite-difference checks |
| R08 | Complete for ideal comparisons | Four-model accuracy comparison on all three fixed splits |
| R09 | Complete for decision contours | Three-panel 30 × 30 RBF, QSVC and VQC boundaries with split overlays |
| R12 | Partial | Ideal VQC metrics, timings, loss curves and probability distributions. Noise benchmarking remains pending |
| R13 | Partial | VQC module and local runner added. Projected kernels and noise modules remain pending |
| R14 | Partial | Predeclared initialization seeds, repeat checks, saved weights, predictions, versions and gradients |

R10 and R11 remain scheduled. Phase 4 outputs are under `results/phase4-seed-42/`. Optimization termination is recorded per run, including evaluation-limit exits.

## Phase 5 status

| ID | Status | Evidence |
| --- | --- | --- |
| R10 | Complete | `quantum/projected_kernel.py`, Wine local Pauli features and RBF comparison, saved matrices and diagnostics |
| R08 | Complete for ideal comparisons | Five-model tables in `results/phase5-seed-42/comparison/` |
| R12 | Partial | Projected timings, metrics, plots and training KTA added. Noise benchmarking remains pending |
| R13 | Partial | Projected module and local runner added. Noise benchmark remains pending |
| R14 | Partial | Fixed gamma and C, source indices, versions, diagnostics and VQC initialization audit recorded |

R11 remains pending. `tests/test_projected_kernel.py` verifies Pauli indexing, known states, dimensions, bounds, kernel properties, predictions, split consistency, caching and result writing. Phase 6 optimization is planned in `OPTIMIZATION_PLAN.md` and has not been executed.

## Phase 6 status

| ID | Status | Evidence |
| --- | --- | --- |
| R03 | Complete | Fold-local preprocessing and leakage tests in `tests/test_phase6.py` |
| R04–R07 | Complete for ideal simulation | Independent circuit audit, parameter-shift checks, nested quantum model search |
| R08–R10 | Complete for ideal comparisons | Frozen five-model evaluation and projected-kernel diagnostics |
| R11 | Pending | Full noise benchmark remains scheduled |
| R12 | Partial | Historical, fresh synthetic and nested metrics and timings saved. Noise comparison pending |
| R13 | Partial | Research modules and local CLI added. Full noise benchmark pending |
| R14 | Extended | Search plan, fold IDs, trial database, frozen configurations, model exports and fresh seeds saved |

See `results/phase6-seed-42/` for evidence and `PHASE_6_PROTOCOL.md` for the selection protocol.

## Phase 7 status

| ID | Status | Evidence |
| --- | --- | --- |
| R11 | Complete | Local Aer CX and readout noise, 2048 shots, measured self-overlaps and normalization in `quantum/noise.py` and `experiments/phase7.py` |
| R12 | Complete for specified local benchmarks | Ideal, shot-only, gate-only, readout-only and combined comparisons, VQC and projected features, mitigation, timing and figures |
| R13 | Complete | Modular noise engine, local CLI, bounded execution and resumable SQLite batches |
| R14 | Complete | Phase 6 full replay, frozen exports, three handbook-noise seeds, configurations, circuit metadata and saved predictions |

Phase 7 evidence is under `results/phase7-seed-42-v2/`. The interrupted first attempt is preserved separately. Optional Moons sweeps are under `optional/`.

## Phase 8 application traceability

| Scope | Implementation | Verification |
| --- | --- | --- |
| Historical verification and accounting | `verify_phase8_accounting.py`, `api/phase7_accounting.json` | Read-only SQLite and record consistency assertions |
| Architecture and design | `api/`, `frontend/`, APPLICATION_ARCHITECTURE.md | Production build, TypeScript check, browser navigation |
| Overview and comparison | `overview.tsx`, `explorers.tsx`, /overview, /benchmarks | API schema tests and browser chart checks |
| Experiment lab | `lab.tsx`, `api/jobs.py`, /experiments | Real classical and quantum jobs, cancellation, concurrency and validation tests |
| Circuit explorer | `api/circuits.py`, /circuits | PNG response test and browser zoom controls |
| Kernel explorer | `api/artifacts.py`, /kernels | Matrix contract tests and browser chart checks |
| Optimization laboratory | /optimization and related endpoints | Saved trial and convergence tests, browser page checks |
| Noise laboratory | /noise, /noise/sweeps, bounded noise jobs | Demo simulation, full confirmation validation, mobile browser check |
| Decision boundaries | /boundaries | Saved grid and Wine projection tests, browser chart check |
| Reports and methodology | Allowlisted artifact registry and reports page | Download and traversal tests, browser download check |
| Local startup and documentation | `start_lab.sh`, application guides | Local startup, readiness and shutdown exercised |
| Scientific regression | Existing engine and test suite | See `api/verification.json` and PHASE_8_REPORT.md |

R01–R14 retain their previous scientific implementations and verification evidence. Phase 8 adds a local interface and leaves historical artifacts unchanged. Custom datasets were reserved for Phase 9, documented below.

## Phase 9 status

| Scope | Implementation | Verification |
| --- | --- | --- |
| Local CSV validation and provenance | `api/custom_data.py`, `api/schemas.py` | `tests/test_custom_dataset.py` |
| Train-only scaling, PCA and stratification | `api/custom_data.py` | Held-out outlier, split and four-qubit tests |
| Five models and bounded execution | `api/custom_engine.py`, `api/jobs.py` | Real five-model and workload tests |
| Results and plots | `api/custom_engine.py`, `custom-datasets.tsx` | Browser download and metric agreement tests |
| Local interface and error states | `custom-datasets.tsx`, `globals.css` | Browser upload, invalid CSV and existing responsive tests |
| Documentation and reproducibility | `PHASE_9_GUIDE.md`, `PHASE_9_REPORT.md` | Saved example result and screenshots |
