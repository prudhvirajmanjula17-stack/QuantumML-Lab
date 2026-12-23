# Installation and reproduction

## Tested environment

macOS ARM64, Python 3.12.16, Node.js 24.19.0 and npm 11.17.0. The lockfiles pin Python packages and npm dependencies. Other operating systems and architectures have not been tested. The Python lock was resolved for Apple Silicon.

## Install

From the project root, with Python 3.12 and Node.js 24 installed, run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.lock
.venv/bin/python -m pip check
npm --prefix frontend ci
./start_lab.sh
```

Open [the local application](http://127.0.0.1:3000) and [API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C in the startup terminal to stop both services. Initial installation requires package registry access. Runtime simulation needs no paid APIs.

## Tests

```sh
PYTHONPATH=src:. .venv/bin/python -m pytest -q
npm --prefix frontend run build
```

With the application running in another terminal

```sh
npm --prefix frontend test
```

Playwright uses installed Google Chrome on macOS when available. Otherwise install its supported Chromium browser with `npx --prefix frontend playwright install chromium`.

## Scientific checks

```sh
PYTHONPATH=src:. .venv/bin/python scripts/verify_science_release.py
PYTHONPATH=src:. .venv/bin/python verify_phase6_artifacts.py
PYTHONPATH=src:. .venv/bin/python verify_phase7_fresh.py
PYTHONPATH=src:. .venv/bin/python verify_phase7_results.py
```

The first command writes a new audit JSON under docs/phase10. The other checks read saved results. The fresh-prediction verifier loads trusted project joblib preprocessors. Never load joblib files from untrusted sources.

For a new classical run use `.venv/bin/python main.py --seed 42 --output results/new-phase2`. For subsequent phases use the documented commands in the phase guides and a new output directory. Phase 6 searches can be expensive. Phase 7 uses resumable SQLite batches and can require substantial CPU time. See OPTIMIZATION_REPORT.md and NOISE_BENCHMARK_REPORT.md for recorded scopes. Run the custom example in PHASE_9_GUIDE.md.

## Resources and troubleshooting

The saved results occupy about 104 MiB before Git compression. Python environments and frontend dependencies require several hundred MiB each. Allow additional space for builds, temporary installs and experiments. Statevector and dense kernel memory grow with qubits and samples. Actual runtime depends on the host.

If ports 3000 or 8000 are occupied, stop the conflicting process before restarting. If imports fail, recreate the virtual environment from the application lock. If the frontend fails to start, run npm ci in frontend. If browser tests cannot find Chrome, install the Playwright browser. A timeout can indicate a costly quantum job. Reduce the sample count or run fewer models.

The clean-install check installed the lock in a temporary environment and ran the then-current 117 Python tests. A clean npm installation also succeeded. The final suite was run separately after adding security tests.
