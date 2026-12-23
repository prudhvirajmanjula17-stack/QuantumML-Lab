# Local API

Start with `./start_lab.sh`. Interactive OpenAPI is available at http://127.0.0.1:8000/docs. The API binds to loopback and allows the frontend origins http://127.0.0.1:3000 and http://localhost:3000.

## Read-only endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | Service status |
| GET | /overview | Historical metrics, test verification, accounting and recent jobs |
| GET | /datasets | Saved dataset metadata |
| GET | /models | Model descriptions and original settings |
| GET | /benchmarks | Historical rows, with optional dataset, model and variant filters |
| GET | /optimization | Nested folds, fresh evaluations and selected settings |
| GET | /optimization/trials | Trial records, requires dataset and model |
| GET | /optimization/convergence | VQC objective history, requires dataset |
| GET | /optimization/alignment | Training kernel alignment, requires dataset |
| GET | /noise | Saved noise rows, optional dataset and model filters |
| GET | /noise/settings | Handbook benchmark settings |
| GET | /noise/sweeps | Reduced-scale saved sweep results |
| GET | /kernels | Matrix and diagnostics, requires dataset |
| GET | /circuits | Circuit metadata and image URL, requires dataset |
| GET | /circuits/image | PNG for the selected circuit |
| GET | /boundaries | Saved predictions, requires dataset and model |
| GET | /artifacts | Allowlisted downloadable files |
| GET | /artifacts/{key} | Download one allowlisted file |

Kernel options include `kind=rbf|fidelity|projected|raw|normalized|psd`, `variant=original|optimized`, `mode=shots|gate|readout|combined`, `seed=42|7|19` and `sorted_view=true|false`. Only combined noise has saved seeds 7 and 19. Missing saved matrices return 404.

Circuit options include `kind=feature|fidelity|ansatz|vqc|projection`, `variant=original|optimized` and `basis=X|Y|Z`. Feature maps accept `model=qsvc|vqc|pqk`. The image endpoint accepts `download=true`. Wine boundaries contain a two-component projection and full-model predictions.

## Jobs

POST /experiments/estimate accepts the same JSON as POST /experiments. For example

```json
{"dataset":"moons","model":"qsvc","variant":"optimized","seed":42}
```

Models are `linear`, `rbf`, `qsvc`, `vqc` and `pqk`. Variants are `original`, `optimized` and `custom`. Custom settings start from the original configuration and accept applicable fields in `overrides`. Validation bounds are published in OpenAPI. The request rejects unknown or inapplicable fields.

For finite-shot simulation, add a `noise` object such as

```json
{"dataset":"moons","model":"qsvc","noise":{"mode":"combined","size":"demo","shots":2048,"cx":0.015,"readout":0.03}}
```

Full simulations require `size=full` and `confirmed=true`. The workload estimate counts circuit instances and simulated shots. It excludes exact training and diagnostic overhead.

Submission returns 202 and a job ID. GET /experiments lists jobs. GET /experiments/{id} returns status and results. POST /experiments/{id}/cancel terminates a running worker. GET /experiments/{id}/download returns a completed result JSON. A second concurrent submission returns 409. Invalid inputs return 422 and unknown IDs return 404.

The API is intended for a trusted local workstation. Do not expose it publicly.
