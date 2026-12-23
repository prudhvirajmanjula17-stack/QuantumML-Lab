# Phase 9 verification report

## Scope

The local custom CSV workspace adds upload, validation, train-only preprocessing, five-model execution, plots, JSON downloads and saved-run browsing. The existing dark interface and scientific engines are retained. No historical benchmark was rerun or overwritten for this report.

## Actual browser experiment

The browser uploaded `tests/fixtures/custom_demo.csv` and ran all five models on the same 30/10 stratified split with seed 42. Three numeric features were standardized, reduced to two PCA components and scaled to [0, π]. The positive class is group B. The recorded SHA-256 is `7ba174c7099f906c32afebb9965efe8ec4cc428b0db3dce7705b73c87132a7c3`.

| Model | Accuracy | Balanced accuracy | Precision | Recall | F1 | Train (s) | Inference (s) | Per sample (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear SVM | 90.0% | 90.0% | 83.3% | 100.0% | 90.9% | 0.000396 | 0.000060 | 0.000006 |
| RBF SVM | 80.0% | 80.0% | 71.4% | 100.0% | 83.3% | 0.000292 | 0.000046 | 0.000005 |
| Fidelity QSVC | 80.0% | 80.0% | 100.0% | 60.0% | 75.0% | 0.013150 | 0.001381 | 0.000138 |
| VQC | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.028238 | 0.001932 | 0.000193 |
| Projected SVM | 80.0% | 80.0% | 71.4% | 100.0% | 83.3% | 0.008192 | 0.001585 | 0.000158 |

Measured total job time was 0.3921 s. Timings include local simulator work and vary with machine load. Each model has its own cache so training includes its state preparation, engine setup and diagnostics. Inference includes held-out state and kernel construction where applicable. The [saved result](docs/phase9/custom-comparison-result.json) contains configuration, split indices, predictions, metrics, circuit diagnostics and dependency versions.

The example contains only ten held-out samples. The observed VQC score has high sampling uncertainty. It does not establish general superiority or quantum advantage. All quantum computations used ideal local statevector simulation. No hardware was used.

## Verification

- Python scientific and API suite 117 passed, with one Starlette test-client deprecation warning. [JUnit report](docs/phase9/pytest.xml).
- Playwright 9 passed. The custom tests exercised malformed CSV feedback and a real five-model comparison, checked predictions against downloaded metrics, and rendered a kernel heatmap.
- A separate four-qubit test exercised PCA, a real fidelity kernel, projection-only plotting and workload limits.
- Next.js production build and TypeScript checks passed.
- Python pip check reported no broken requirements. npm dependency tree inspection passed.
- Browser screenshots were inspected. [Workspace](docs/screenshots/phase9/dataset-workspace.png), [results](docs/screenshots/phase9/experiment-results.png), [full comparison](docs/screenshots/phase9/custom-comparison.png).

## Decisions and limitations

Generic research baselines are used for custom data. VQC uses one ansatz repetition with a 60-iteration two-qubit or 40-iteration four-qubit budget. These settings were selected for bounded local execution. There is no automatic tuning. The tool supports binary classification and numeric features only. Missing selected values are rejected. Test coordinates outside the fitted range are clipped and clipping counts are reported.

Four-dimensional views show the first two processed coordinates. A decision surface is shown only for two processed dimensions. A single random holdout can be unstable, especially with small or dependent samples. The split assumes independent rows. Grouped and time-ordered data require a different evaluation protocol.

Uploads and results are local. One worker runs at a time and the existing 600-second timeout applies. The app has no authentication and must remain on loopback. No public deployment was made.

## AI assistance and resources

An AI coding assistant helped inspect the existing code, implement the adapter and interface, write tests and documentation, and run verification. The individual submitter should review the implementation, be able to explain the methods and follow the internship’s disclosure rules. Institutional acceptance of AI assistance has not been independently verified.

Technical references consulted for this phase include [scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls), [preprocessing](https://scikit-learn.org/stable/modules/preprocessing), [PCA documentation](https://scikit-learn.org/stable/modules/decomposition) and [IBM Qiskit Statevector documentation](https://qiskit.qotlabs.org/docs/api/qiskit/qiskit.quantum_info.Statevector). Existing project implementations and pinned dependencies were reused.

## Reproduce

Follow [PHASE_9_GUIDE.md](PHASE_9_GUIDE.md). Upload the included fixture, select class as target, select all three measurement columns, choose two qubits and a 25% test fraction with seed 42. Select all five models and confirm the quantum workload. Compare predictions and split indices with the saved result. Timing values will vary.

Run `PYTHONPATH=src:. .venv/bin/python -m pytest -q`, then with the app running run `npm --prefix frontend test`. Run `npm --prefix frontend run build` with the development server stopped. Phase 10 remains unstarted.

## Changed components

- Backend additions `api/custom_data.py` and `api/custom_engine.py`, with request schemas, routes and job dispatch in `api/schemas.py`, `api/main.py` and `api/jobs.py`.
- Frontend additions `frontend/components/custom-datasets.tsx` and `frontend/tests/custom-datasets.spec.ts`. Navigation, route registration, controls, API error handling and history display were updated in the existing frontend files.
- Tests and fixture `tests/test_custom_dataset.py` and `tests/fixtures/custom_demo.csv`. The existing browser test now writes its screenshots to the test output directory, preserving Phase 8 screenshots.
- Documentation `PHASE_9_GUIDE.md`, `PHASE_9_REPORT.md`, README, ROADMAP, TRACEABILITY, ARCHITECTURE and APPLICATION_ARCHITECTURE were updated. The local dataset directory was added to `.gitignore`.
- Verification evidence is in `docs/phase9/` and `docs/screenshots/phase9/`. Browser verification also creates local synthetic uploads and experiment records in the ignored local folders.
