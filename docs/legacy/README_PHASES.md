# QuantumML Lab

Local scientific workspace for Handbook Project 20. QuantumML Lab includes classical baselines, fidelity QSVC, VQC, projected quantum kernels, noise benchmarks and an interactive research application.

## Launch the research application

From the project directory, with Python 3.12 and Node.js 24 available, run

```sh
./start_lab.sh
```

Open http://127.0.0.1:3000. The API and interactive documentation run at http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. Press Ctrl+C to stop both services.

The script reuses the local environment and installs missing dependencies from `requirements-app.lock` and `frontend/package-lock.json`. Initial installation requires package downloads. Experiments run locally without cloud credentials.

See [the dashboard guide](../../DASHBOARD_USER_GUIDE.md), [application architecture](../../APPLICATION_ARCHITECTURE.md), [API reference](../../API_DOCUMENTATION.md) and [Phase 8 report](../../PHASE_8_REPORT.md).

## Verify the application

```sh
.venv/bin/python -m pytest -q
frontend/node_modules/.bin/tsc -p frontend/tsconfig.json --noEmit
npm --prefix frontend run build
```

With the application running, use `npm --prefix frontend test` for browser verification. The Playwright configuration uses installed Google Chrome on macOS when available.

## Setup

Use Python 3.12.16 on Apple Silicon. From the project directory, create an environment using an installed Python 3.12 interpreter. Install the application lock to run the full test suite.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.lock
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

This workspace already contains an ignored ARM64 interpreter under `.python/` and the prepared `.venv/`. The lock was resolved on macOS ARM64 with Python 3.12. Other platforms may need a separately resolved lock.

## Run the classical experiment

```sh
.venv/bin/python main.py --seed 42 --output results/phase2-seed-42
```

The runner requires an empty or new output directory. Choose a new path when repeating a run. Results contain `metrics.csv`, `metrics.json`, 300-DPI PNG figures, and a `datasets/<name>/` directory with metadata, original row indices and `processed.npz`.

For future comparisons, load `X_train`, `X_test`, `y_train` and `y_test` from the saved NPZ files or use `quantumml_lab.data.data_loader.load_dataset` with the same seed and locked dependencies. The fitted preprocessing pipeline is available on the returned dataset.

## Dependencies

`requirements.in` defines scientific dependency ranges and `requirements.lock` preserves the Phase 1 lock. The application adds `requirements-app.in` and `requirements-app.lock`. To refresh deliberately, use uv with Python 3.12.

```sh
uv pip compile requirements-app.in --python .venv/bin/python --output-file requirements-app.lock
uv pip sync requirements-app.lock --python .venv/bin/python
.venv/bin/python -m pytest -q
```

Review lock changes and rerun the checks before committing. No cloud credentials are needed.

## Project documents

- PROJECT_SPEC.md records the handbook requirements and scientific qualifications.
- TRACEABILITY.md maps requirements to implementation and verification.
- ARCHITECTURE.md describes component boundaries.
- ROADMAP.md defines the remaining phases and acceptance criteria.
- PHASE_2_GUIDE.md explains preprocessing, SVMs, metrics and limitations.

## Phase 3 — ideal quantum fidelity kernels

Run the native QSVC experiment against the approved Phase 2 snapshots.

```sh
.venv/bin/python run_phase3.py --source results/phase2-seed-42 --output results/phase3-seed-42
.venv/bin/python -m pytest -q
```

The output directory must be new or empty. Results include native and cached exact Gram matrices, predictions, metrics, timing breakdowns, alignment, circuit checks and figures. The source snapshots must be present locally. The run uses seed 42 and leaves Phase 2 results unchanged.

The native path uses Qiskit Machine Learning QSVC with FidelityQuantumKernel and exact QMLSampler. A cached statevector implementation and precomputed SVC are checked against it. A separate finite-shot sampler demonstration is included. All execution is local simulation.

[PHASE_3_GUIDE.md](../../PHASE_3_GUIDE.md) explains the circuits, kernels, alignment and computational costs.

## Phase 4 — variational quantum classifier

```sh
.venv/bin/python run_phase4.py --source results/phase2-seed-42 --phase3 results/phase3-seed-42 --output results/phase4-seed-42
.venv/bin/python -m pytest -q
```

Use a new or empty output directory. The runner trains the fixed seed-42 baseline, three predeclared initializations and a seed-42 repeat for each dataset. It also runs a separate training-only gradient demonstration. The saved Phase 2 splits and Phase 3 results are required.

Results include baseline and sensitivity CSV/JSON metrics, per-run NPZ weights, objective histories, probabilities, predictions and split indices, gradient checks, optimizer statuses and a figure manifest.

[PHASE_4_GUIDE.md](../../PHASE_4_GUIDE.md) explains the circuit, loss, optimization, gradient verification and limitations.

## Phase 5 — projected quantum kernels

```sh
.venv/bin/python run_phase5.py --output results/phase5-repeat
.venv/bin/python -m pytest -q
```

The runner uses saved Phase 2–4 outputs and a new output directory. The projected SVM uses exact local Pauli expectations and a fixed RBF gamma of 1 divided by the projected dimension. See [PHASE_5_GUIDE.md](../../PHASE_5_GUIDE.md) for the method and [OPTIMIZATION_PLAN.md](../../OPTIMIZATION_PLAN.md) for the proposed training-only Phase 6 investigation.

## Phase 6 — scientific optimization

[Phase 6 guide](../../PHASE_6_GUIDE.md) explains the separate audit, search and frozen evaluation commands. [Optimization report](../../OPTIMIZATION_REPORT.md) and [implementation audit](../../IMPLEMENTATION_AUDIT.md) record the findings. The search uses nested training-only validation and resumable SQLite trials.

```sh
.venv/bin/python run_phase6.py search --output results/phase6-new
.venv/bin/python run_phase6.py evaluate --output results/phase6-new
```

Use a new output directory. Historical holdout results remain previously observed comparisons. Full noise benchmarking remains pending.

## Phase 7 — noise and robustness

[Phase 7 guide](../../PHASE_7_GUIDE.md), [noise specification](../../NOISE_MODEL_SPEC.md) and [benchmark report](../../NOISE_BENCHMARK_REPORT.md) describe the local Aer experiments.

```sh
.venv/bin/python run_phase7.py estimate --output results/phase7-new
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python run_phase7.py run --output results/phase7-new
```

The benchmark supports batch-level resume. No cloud service or dashboard is required.

## Phase 9 — custom datasets

Open [Custom datasets](http://127.0.0.1:3000/datasets) after running `./start_lab.sh`. Upload a local CSV, validate a stratified split and run the five existing classifiers individually or together. See [PHASE_9_GUIDE.md](../../PHASE_9_GUIDE.md) for the beginner guide and [PHASE_9_REPORT.md](../../PHASE_9_REPORT.md) for verification and limitations. The synthetic example is `tests/fixtures/custom_demo.csv`.

Run `PYTHONPATH=src:. .venv/bin/python -m pytest -q` and, with the app running, `npm --prefix frontend test`. Build with `npm --prefix frontend run build` while the development server is stopped. Uploads and local results remain on this computer.
