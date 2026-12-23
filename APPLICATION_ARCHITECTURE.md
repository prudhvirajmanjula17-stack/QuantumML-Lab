# QuantumML Lab application architecture

## Local components

The Next.js application lives in `frontend/`. Its workspace shell provides navigation, accessible controls and responsive layouts. Plotly renders interactive charts from API data. The shared button follows the shadcn/ui composition pattern using Radix Slot. Lucide provides icons and Tailwind supports the design system.

The FastAPI adapter lives in `api/`. Pydantic validates requests and describes responses in OpenAPI. The browser calls the loopback API directly. CORS permits the two documented port 3000 origins. Services bind to 127.0.0.1 by default.

The adapter imports the existing `src/quantumml_lab/` engines. The API owns validation, artifact selection and job lifecycle. It does not implement classifiers. Historical files are read only. New outputs go to `local_runs/<opaque-id>/` with a job record and result JSON. Noise demonstrations also save NumPy arrays.

## Data flow

1. A page requests a typed endpoint. Read-only artifact parsing is cached in the API process.
2. Historical metrics, matrices and grid predictions come from Phase 6 or 7 files. RBF matrices are derived from saved training features and the recorded configuration. Diagnostics use the selected training matrix.
3. An experiment request is validated against model-specific bounds. One spawned process at a time runs the existing engine. The API remains responsive while it polls the process.
4. The worker writes its result in its own directory. The monitor records completion, failure, cancellation or timeout. The client polls actual status. A process is terminated on cancellation or after 600 seconds.
5. Downloads use a fixed artifact registry or a server-issued job identifier. Client input never becomes an unrestricted filesystem path.

## Decisions and limitations

Historical holdouts were previously observed. Nested validation estimates the selection procedure. Fresh synthetic seeds share the generator geometry. Wine has no independent external dataset.

Noise is synthetic Aer noise. Full simulations require explicit confirmation. The demo uses stratified subsets of 12 training and 6 test samples after preprocessing was fitted on the full training partition. These results are not directly comparable with full-split benchmarks.

The job manager is designed for one local API process. Restarting marks unfinished jobs failed. There is no distributed queue, user management or persistent background execution after shutdown. The dark theme is the only theme. A local installation may need internet access to install packages initially. Experiment execution needs no cloud services.

Circuit drawings use the same Qiskit constructors as the engine. The Wine boundary view projects onto the first two scaled PCA components, while predictions use all four. The displayed gates and depths refer to the shown circuit representation.

## Scientific accounting

`verify_phase8_accounting.py` checks the read-only Phase 7 SQLite caches and result records. The primary run records 426,072 sampled circuit instances and the optional sweeps 110,640. The v2 invocation newly executed 350,262 primary instances and reused 75,810 cached measurements. The two databases contain 2,402 recorded Aer batch submissions. Fifteen distinct primary compiled-template hashes were recorded. Globally unique bound circuits cannot be recovered from the stored batch keys.

The total 1,074,233,856 shots are simulated samples. The two completed invocations took 256.35 seconds combined. The interrupted invocation's full wall time was not recorded. Pilot and test work are excluded. One raw-kernel SVM reached its 10,000-iteration cap on optimized Moons, finite-shot seed 42. The original records remain unchanged.

## Phase 9 local CSV workspace

The `/datasets` page uploads bounded CSV bytes to `/custom/datasets`. `api/custom_data.py` validates UTF-8 content, stores files under server-generated identifiers, checks their hashes and fits preprocessing on training rows. The selection and workload are validated again in the worker. No uploaded filename is used as a filesystem path.

`api/custom_engine.py` uses the existing `FoldCache` and `fit_model` engines with generic baseline configurations. Each model shares one split. Held-out data stays outside the fit cache so inference timing includes test feature or kernel construction. Results and visual arrays are saved separately in the job directory. The API exposes only server-issued job identifiers and allowlisted artifact routes.

One process runs at a time with the existing 600-second timeout. Quantum work requires confirmation and stricter row limits. Four-dimensional views are labeled as projections. Local uploads and runs are excluded from Git. Historical artifacts remain read-only. See [PHASE_9_GUIDE.md](PHASE_9_GUIDE.md) for data rules.
