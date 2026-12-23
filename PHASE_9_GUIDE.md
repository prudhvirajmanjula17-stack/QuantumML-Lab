# Phase 9 custom dataset guide

## Try the workspace

Start the local application with `./start_lab.sh` and open [Custom datasets](http://127.0.0.1:3000/datasets). The [API documentation](http://127.0.0.1:8000/docs) describes the local endpoints.

1. Upload a UTF-8 CSV with a header. The included `tests/fixtures/custom_demo.csv` is a synthetic, reproducible example.
2. Select the target column and numeric feature columns. The target must have exactly two distinct nonempty values. Labels are sorted as text and the second label is the positive class.
3. Choose two or four processed dimensions, a test fraction and a seed. Select at least as many numeric features as dimensions. Validate the split to see class counts and clipping.
4. Select one or more models. Acknowledge the workload warning for quantum models. Run the experiment and watch its status. Cancel if needed.
5. Inspect the metrics, confusion matrix, split plot, circuit diagnostics and applicable kernels. Download the JSON to retain the configuration, split indices, predictions and dependency versions. Saved custom runs can be reopened from the workspace.

## Data rules

Uploads are stored under opaque identifiers in `local_datasets/` on this computer. Results are stored under `local_runs/`. Both folders are ignored by Git. Avoid uploading sensitive data to a shared computer. The application has no authentication and should remain bound to loopback.

Files are limited to 1 MiB, 1,000 rows and 40 columns. Experiments accept up to 200 rows and 32 selected features. Quantum runs accept at most 120 rows with two qubits or 64 with four. At least 12 rows and four per class are required. Selected features must be finite, numeric, nonmissing and nonconstant in the training split. Unselected columns may contain text or missing values. CSV headers must be unique. Up to 50 datasets can be stored. Identical file contents reuse the existing local dataset identifier and name. To remove a local dataset, stop the app and remove its opaque folder after checking its metadata. Retain it if you need to reproduce a run.

## What happens to the data

A seeded stratified split preserves class proportions as closely as possible. StandardScaler is fitted to training rows. If more features than dimensions are selected, PCA learns a lower-dimensional representation from those same rows. A final min-max scaler maps training coordinates to [0, π]. Test rows use the fitted transformations. Out-of-range test coordinates are clipped, which can hide extreme values. The count is reported.

All selected models receive the same processed data. Linear SVM uses a straight boundary in processed space. RBF SVM can fit nonlinear boundaries. Fidelity QSVC uses overlaps of simulated states. Projected SVM uses local Pauli expectations. VQC trains rotation angles. The generic baseline configurations are recorded in each result. VQC uses one ansatz repetition and a 60-iteration budget for two qubits or 40 for four. Optimized settings from historical datasets are never automatically transferred.

Accuracy is the fraction correct. Balanced accuracy averages recall across classes. Precision, recall and F1 use the second sorted label as positive, with undefined ratios set to zero. Confusion matrix rows are actual labels and columns are predictions. Training time includes the scientific engine's setup and diagnostics. Inference times one held-out batch, including quantum state or kernel preparation. Per-sample time divides batch time by the number of test rows. Timings are machine-dependent.

Two-dimensional decision plots use a 30 × 30 grid. Four-dimensional plots show the first two processed coordinates and have no decision surface. They are projections and can obscure separation. Quantum runs use ideal local statevector simulation. These experiments provide no evidence of physical hardware execution or quantum advantage. A single holdout is an estimate and should not be used repeatedly for tuning.
