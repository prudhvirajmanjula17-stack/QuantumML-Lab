# Phase 6 guide

The goal is to understand how circuit and classifier settings affect performance. Quantum circuits encode each row into a state. A fidelity kernel compares full states. A projected kernel compares local measurements. A VQC trains rotations to change class probabilities.

## Why bandwidth matters

A bandwidth multiplier changes the angles passed to the feature map. Quantum phases wrap around, so increasing the multiplier can radically change similarities. The best multiplier depends on the data and circuit. Alignment measures how well a training kernel agrees with the labels.

## How validation works

The original held-out results were already visible. Phase 6 uses only original training rows to choose settings. Three outer folds estimate the selection procedure. Three inner folds choose configurations using balanced accuracy. Every fold fits its own scaler and, for Wine, PCA. All models share fold assignments. VQC finalists are compared across three initializations. The final settings are frozen before evaluating the historical holdout.

Fresh Moons and Circles use seeds 101, 202 and 303. They provide new noise realizations of the same synthetic generation process. Wine has no new external dataset in this project.

## Run locally

From the project root, use a new output directory for a new search.

```sh
.venv/bin/python run_phase6.py audit --output results/phase6-repeat
.venv/bin/python run_phase6.py estimate --output results/phase6-repeat
.venv/bin/python run_phase6.py search --output results/phase6-repeat
.venv/bin/python run_phase6.py evaluate --output results/phase6-repeat
.venv/bin/python -m pytest -q
```

An interrupted search can resume with the same command and unchanged code, environment and data. SQLite commits each trial. Completed runs are frozen and cannot be searched again in place. The supplied results were generated with the code archived under search_code_snapshot. The current code fixes plot generation and progress accounting. The archived plotting code needs the pandas column-access correction before plotting.

The saved evaluation contains reusable configurations, preprocessing objects, support states or projected features, SVM coefficients and VQC weights. Run `.venv/bin/python verify_phase6_artifacts.py` to verify the supplied exported models on training rows. Run `.venv/bin/python summarize_phase6.py` to regenerate summaries and supplementary figures from saved results.

## Reading results

Read OPTIMIZATION_REPORT.md for scores and limitations. Outer-fold standard deviations describe variation across three overlapping training folds. Historical holdout scores are descriptive. Fresh synthetic results cover one generator family and three seeds. Local statevector timings cannot establish hardware speedup or quantum advantage.
