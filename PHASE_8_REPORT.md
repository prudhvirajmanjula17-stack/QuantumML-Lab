# Phase 8 verification report

## Application

QuantumML Lab now has a local Next.js and FastAPI workspace. The API uses the existing Python research engines and reads the Phase 6 and 7 artifacts. New jobs write under `local_runs/`. Historical results and the scientific CLI remain in place.

The nine pages are research overview, experiment lab, model comparison, circuit explorer, kernel explorer, optimization laboratory, noise laboratory, decision boundaries and reports and guides.

## Technologies

Verified on Apple Silicon with Python 3.12.16, Node.js 24.19.0 and npm 11.17.0. The application uses Next.js 15.5.31, React 19.3.1, TypeScript 5.9.3, Tailwind CSS 3.4.19, Lucide React 0.468.0, Plotly.js 3.7.0 and Playwright 1.66.1. FastAPI 0.168.3, Pydantic 2.14.4 and Uvicorn 0.58.0 serve the API. The scientific environment includes Qiskit 2.6.3, Aer 0.18.4, Qiskit Machine Learning 0.9.1, scikit-learn 1.10.0, NumPy 2.5.5, Pandas 3.1.2 and Matplotlib 3.11.2.

The exact resolved Python and JavaScript packages are in `requirements-app.lock` and `frontend/package-lock.json`.

## Implementation

- `api/` contains the typed adapter, allowlisted artifact reader, Qiskit diagrams, bounded process jobs and verification records.
- `frontend/app/`, `frontend/components/` and `frontend/lib/` contain the responsive workspace, charts, controls and API client.
- `frontend/tests/` and `frontend/playwright.config.ts` contain browser tests.
- `tests/test_app_api.py` covers API contracts, validation, downloads, missing files, jobs, cancellation, concurrency and real simulation.
- `start_lab.sh`, `requirements-app.in`, `requirements-app.lock`, `verify_phase8_accounting.py` and `record_phase8_verification.py` support local operation and verification.
- APPLICATION_ARCHITECTURE.md, API_DOCUMENTATION.md, DASHBOARD_USER_GUIDE.md and PHASE_8_GUIDE.md document the application.
- README.md, ROADMAP.md, TRACEABILITY.md and .gitignore were updated. The existing scientific source and historical result files were preserved.

## API

Health, overview, datasets, models, benchmarks, optimization, noise, kernels, circuits, boundaries and artifact endpoints serve saved or derived research data. Job submission, estimation, status, cancellation, history and result downloads use the experiment endpoints. See [API documentation](API_DOCUMENTATION.md) for routes and parameters. OpenAPI is available at the local /docs endpoint.

## Historical integration and accounting

Phase 6 supplies historical holdouts, nested folds, trial records, configurations, model exports, grids and fresh synthetic evaluations. Phase 7 supplies noise modes, seeds, matrices, mitigations and reduced sweeps. Classical RBF matrices are derived from saved training features and recorded settings. No historical benchmark is rerun on page load.

The read-only audit in `api/phase7_accounting.json` records 426,072 primary and 110,640 optional sampled circuit instances. The primary v2 invocation executed 350,262 instances and reused 75,810 cached measurements. Together the databases record 2,402 Aer batch submissions and 1,074,233,856 simulated shots. Fifteen distinct primary compiled-template hashes were recorded. Globally unique bound circuits cannot be recovered from the batch keys.

The completed invocations took 256.35 seconds combined. The interrupted invocation's total wall time was not recorded. Pilot and test work are excluded. No physical hardware executions occurred.

One raw-kernel SVM reached its 10,000-iteration cap on optimized Moons, finite-shot seed 42. Raw kernels can be asymmetric and indefinite. The warning limits interpretation of that raw result. Historical records were left unchanged.

## Application experiment verification

The Chrome workflow submitted a linear SVM and a fidelity QSVC on Moons, original configuration, seed 42. Both completed. The browser compared the displayed accuracy with the downloaded result and the status API.

| Model | Test accuracy | Fit seconds | Inference seconds |
| --- | ---: | ---: | ---: |
| Linear SVM | 93.33% | 0.0004033 | 0.00006283 |
| Fidelity QSVC | 76.67% | 0.01774 | 0.00008592 |

These are local single-run timings. Job IDs and full measured metrics are recorded in `api/browser_verification.json`. Additional API tests executed a bounded finite-shot noisy QSVC demonstration. No full noisy job was launched during browser verification.

## Tests and visual checks

- Python passed 99 tests, including 71 existing scientific tests and 28 API tests.
- Playwright passed 7 Chrome tests. They cover page navigation, charts, mobile controls, workload confirmation, model-specific inputs, error recovery, downloads, alternate views and real experiment execution.
- TypeScript checks, the Next.js production build and pip dependency checks passed.
- The Python test client emitted one Starlette deprecation warning concerning its httpx integration.
- All nine pages were visually inspected. The browser page sweep checked for console errors, page errors and failed API responses.

### Screenshots

[Overview](docs/screenshots/phase8/overview.png) · [Experiment lab](docs/screenshots/phase8/laboratory.png) · [Comparison](docs/screenshots/phase8/comparison.png)

[Circuits](docs/screenshots/phase8/circuits.png) · [Kernels](docs/screenshots/phase8/kernels.png) · [Optimization](docs/screenshots/phase8/optimization.png)

[Noise](docs/screenshots/phase8/noise.png) · [Boundaries](docs/screenshots/phase8/boundaries.png) · [Reports](docs/screenshots/phase8/reports.png)

## Start locally

```sh
./start_lab.sh
```

Open http://127.0.0.1:3000. The API is at http://127.0.0.1:8000 and OpenAPI is at http://127.0.0.1:8000/docs. Ctrl+C stops both services.

## Limits and next phase

The interface uses a dark theme. Jobs run one at a time with a 600-second timeout. The service does not estimate completion percentages. Restarting marks unfinished jobs failed. Full noise workloads require explicit confirmation and can reach the timeout.

The Wine plot shows two scaled PCA coordinates and predictions from all four features. Fresh synthetic samples share generator geometry. Historical holdouts were previously observed. No quantum advantage or hardware speedup is established.

Phase 9 can add validated local CSV datasets with feature selection, train-only preprocessing, provenance and resource limits, subject to approval.
