# QuantumML Lab

QuantumML Lab is a local quantum machine learning workspace built for an individual Quantum Computing Virtual Internship project. It compares classical SVMs with simulated quantum classifiers through reproducible experiments and an interactive research interface.

**Author** M Prudhvi Raj

Development was AI-assisted using OpenAI Codex. The author is responsible for reviewing the implementation and complying with internship disclosure rules.

## Problem and objectives

Nonlinear classification provides a useful setting for comparing classical kernels, quantum state embeddings and trainable circuits. The project implements a shared preprocessing and evaluation protocol, measures accuracy and runtime, and examines how simulated noise changes results.

## Features

- Linear and RBF SVM, fidelity QSVC, VQC and projected quantum kernel SVM
- Moons, Circles, binary Wine and local binary CSV datasets
- Seeded splits, train-only preprocessing, PCA and structured results
- Circuit diagrams, kernel heatmaps, decision boundaries and model comparisons
- Nested optimization records, finite-shot noise experiments and downloads
- Local Next.js, TypeScript, Tailwind and Plotly interface with a FastAPI backend

## Architecture and algorithms

```mermaid
flowchart LR
  UI[Next.js workspace] --> API[FastAPI on loopback]
  API --> Worker[Bounded experiment worker]
  Worker --> Engines[Scientific engines]
  API --> Saved[Read-only historical artifacts]
  Worker --> Local[Local results]
```

The frontend calls the local API. A bounded worker runs the scientific engines in `src/quantumml_lab/`. Saved historical artifacts are read separately from new local runs. See [application architecture](APPLICATION_ARCHITECTURE.md) and [scientific architecture](ARCHITECTURE.md).

Linear SVM uses a linear decision function. RBF SVM uses a Gaussian similarity. Fidelity QSVC uses squared quantum state overlaps. VQC optimizes trainable circuit rotations. Projected SVM applies an RBF kernel to local Pauli expectations.

## Install and run

Tested on macOS ARM64 with Python 3.12.16 and Node.js 24.19.0. Other platforms remain unverified.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.lock
.venv/bin/python -m pip check
npm --prefix frontend ci
./start_lab.sh
```

Open [QuantumML Lab](http://127.0.0.1:3000) and [API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C in the startup terminal to stop both services. Initial installation needs internet access for package downloads. Experiments run locally without paid services.

## Usage

Open Experiment lab to run a built-in dataset. Use Model comparison to inspect saved benchmarks. In Custom datasets, upload a CSV, select a binary target and numeric features, validate the split, then run the chosen models. The [custom dataset guide](PHASE_9_GUIDE.md) explains the controls and limits.

![Research overview](docs/screenshots/phase10/overview.png)

![Custom comparison](docs/screenshots/phase10/experiment-results.png)

## Methodology and measured results

Models share a seeded stratified 75/25 split. Preprocessing is fitted on training data. Historical holdout results were previously observed. Nested training-only validation selected configurations. Fresh synthetic seeds provide additional generated samples from the same data-generating process. Wine has no independent external test set.

The table shows original configuration accuracy on the historical holdout.

| Model | Moons | Circles | Wine |
| --- | ---: | ---: | ---: |
| Linear SVM | 93.3% | 53.3% | 93.9% |
| RBF SVM | 100.0% | 100.0% | 97.0% |
| Fidelity QSVC | 76.7% | 80.0% | 84.8% |
| VQC | 66.7% | 80.0% | 81.8% |
| Projected SVM | 53.3% | 63.3% | 66.7% |

[Full original and optimized table](docs/phase10/BENCHMARK_TABLE.md) and [optimization report](OPTIMIZATION_REPORT.md) provide context. Noise results use local Aer simulation. No physical hardware execution or quantum advantage has been demonstrated.

### Noise simulation

The saved noise experiments use Qiskit Aer with two-qubit depolarizing noise on CX gates and symmetric readout errors. The combined setting uses 0.015 gate noise, 0.03 readout error and 2,048 shots. Raw, normalized and optionally repaired kernels are evaluated separately. These are simulated channels, and noise can make kernel matrices asymmetric or indefinite. See the [methodology](docs/phase10/METHODOLOGY.md) and [noise benchmark report](NOISE_BENCHMARK_REPORT.md).

## Verification

The final Python suite contains 139 tests and the browser suite contains 11 tests. The production build passed. The [scientific audit](docs/phase10/scientific-audit.json) recomputes saved metrics and checks exported predictions. This is an independent calculation over stored artifacts, not an independent external dataset evaluation. Historical holdouts were previously observed.

## Reproduce and test

```sh
PYTHONPATH=src:. .venv/bin/python -m pytest -q
npm --prefix frontend run build
PYTHONPATH=src:. .venv/bin/python scripts/verify_science_release.py
```

With the application running, run `npm --prefix frontend test`. See [reproduction instructions](docs/phase10/REPRODUCIBILITY.md) for experiment commands, resource needs and troubleshooting.

## Limitations

Small holdouts have substantial sampling uncertainty. Simulated noise is a simplified channel model. Timing depends on the machine and cache scope. The API is for loopback use and has no authentication. Pillow 13.0.0 has a documented moderate advisory affecting ImageMath. The app uses Pillow indirectly for PNG output and has no identified ImageMath calls. Keep the application local and review the [security assessment](docs/phase10/SECURITY.md) before extending it. See [security review](docs/phase10/SECURITY.md), [compliance matrix](docs/phase10/REQUIREMENTS.md) and [Phase 10 report](PHASE_10_REPORT.md).

## References and acknowledgements

- [Qiskit](https://github.com/Qiskit/qiskit) and [Qiskit Machine Learning](https://github.com/qiskit-community/qiskit-machine-learning)
- [scikit-learn](https://scikit-learn.org/) and [UCI Wine](https://doi.org/10.24432/C5PC7J), CC BY 4.0
- [Project specification](PROJECT_SPEC.md) and [traceability](TRACEABILITY.md)
- [Release preparation and third-party notices](docs/phase10/RELEASE.md)

The project was developed for an individual internship submission with AI-assisted development using OpenAI Codex. No organizational affiliation or endorsement is claimed.
