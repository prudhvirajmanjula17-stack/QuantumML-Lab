# Phase 7 guide

Quantum gates transform a state. Noise changes that transformation or changes a measured bit. An ideal statevector gives exact probabilities. A finite-shot experiment estimates probabilities from a limited number of measurements, so even a noiseless circuit has sampling variation.

The fidelity kernel estimates the chance of measuring all zeros after encoding one input and reversing the encoding of another. Noise reduces self-overlap and can make a measured matrix asymmetric or indefinite. Diagonal normalization rescales each entry using measured self-overlaps. It does not guarantee positive semidefiniteness. The PSD repair clips training eigenvalues and projects test rows into the retained training eigenspace.

VQC uses frozen learned weights for inference. The projected kernel estimates local Pauli expectations from separate measurement bases and fits an SVM on training features for each noise condition. The fidelity SVM is also refitted on each measured training kernel. Classical reference models receive no quantum noise.

Run from the project root with a new output path for a new benchmark.

```sh
.venv/bin/python run_phase7.py estimate --output results/phase7-new
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python run_phase7.py run --output results/phase7-new
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

The SQLite cache commits batches of measured counts. Resume with the same code, data, configuration and output directory. Completed result files are skipped. Cached simulation durations are added to component timings and also recorded separately. Invocation wall time reflects actual elapsed time for that invocation.

The supplied results use the versioned `results/phase7-seed-42-v2/` directory. An earlier attempt stalled in an unbounded SVM fit on an indefinite kernel. Its count cache was copied into v2, and a bounded solver was used for all variants. The earlier attempt remains preserved.

See NOISE_MODEL_SPEC.md for the channel and repair mathematics and NOISE_BENCHMARK_REPORT.md for results and limitations.

The supplied v2 run used transpiler seed 42. The current code also forwards a custom transpiler seed to all templates. The exact code used for the supplied run is archived in `results/phase7-seed-42-v2/code_snapshot/`. A changed code hash intentionally prevents resuming that run with different code. Start a new output directory for the current version.

The optional sweeps run with `.venv/bin/python run_phase7_optional.py` after the primary v2 benchmark. They cover Moons at seed 42. Use `summarize_phase7.py`, `phase7_extra_plots.py` and `write_phase7_report.py` to regenerate the supplied summaries. `verify_phase7_results.py` checks saved ideal references and kernel repairs. Phase 6 audit replay can be reproduced with `run_phase6.py search --output /private/tmp/quantumml-phase6-audit-replay` followed by `audit_phase7.py`, using a new replay directory.
