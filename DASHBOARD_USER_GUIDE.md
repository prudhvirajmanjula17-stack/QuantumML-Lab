# Dashboard user guide

## Start

From the project directory run

```sh
./start_lab.sh
```

Open http://127.0.0.1:3000. The API is at http://127.0.0.1:8000 and its interactive documentation is at http://127.0.0.1:8000/docs. Press Ctrl+C in the terminal to stop both services.

The script reuses `.venv` and `frontend/node_modules` when present. It installs missing dependencies using the local lock files. Node.js 24 and Python 3.12 were used for verification. Ports 3000 and 8000 must be free.

## Explore

- Research overview compares the saved historical holdout scores. Switch datasets, configurations and noise modes.
- Experiment lab runs a new local experiment. Select a model and configuration, then run. Custom parameters appear only for the selected model. Cancel stops the worker. Completed results can be downloaded.
- Model comparison shows classification metrics, confusion matrices and local timings. Select the combined-noise protocol to inspect saved seed results.
- Circuit explorer displays actual Qiskit diagrams. Select the measurement basis for projected circuits, zoom or download the PNG.
- Kernel explorer shows the selected matrix, spectrum and diagnostics. Class sorting changes the order of both axes.
- Optimization shows nested folds, candidate records, bandwidth sensitivity, selected settings, alignment and fresh synthetic evaluations. Select VQC to inspect convergence and initialization sensitivity.
- Noise laboratory compares synthetic channels, seeds and mitigation. Use the experiment lab for a new bounded demonstration. Estimate and explicitly confirm full workloads.
- Decision boundaries show saved 30 × 30 predictions for Moons and Circles. Wine shows a two-component projection of points and full-model predictions.
- Reports and guides provides downloads of documents, metrics, configurations and figures.

## Interpreting results

Accuracy is the fraction of correct predictions. Balanced accuracy averages the recall of each class. Precision and recall use class 1 as positive. F1 combines precision and recall. Confusion matrix rows are true labels and columns are predictions.

A dash denotes an unavailable or inapplicable metric. Timings are local measurements and depend on the machine. Synthetic noise and simulated shots do not represent physical hardware. The historical holdout was previously observed. Nested validation and fresh synthetic evaluation answer different questions.

If a page fails to load, check the API status, confirm both services are running and use Retry. If a job fails, its local worker log is saved under its job directory in `local_runs/`.
