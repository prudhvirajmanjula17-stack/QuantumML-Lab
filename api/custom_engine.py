"""Custom experiments using the same fold-scoped scientific engines as the lab."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score

from quantumml_lab.classical.svm import classification_metrics
from quantumml_lab.experiments.storage import dependency_versions
from quantumml_lab.research.models import FoldCache, fit_model
from quantumml_lab.research.search_space import baseline
from quantumml_lab.research.validation import jsonable
from .custom_data import prepare


def validate_workload(req):
    A, B, y, yt, details = prepare(req)
    if hasattr(req, "models"):
        quantum = any(m in ("qsvc", "vqc", "pqk") for m in req.models)
        if quantum and not req.confirm_quantum:
            raise ValueError("Confirm the quantum simulation workload before running")
        limit = 64 if req.qubits == 4 else 120
        if quantum and len(y) + len(yt) > limit:
            raise ValueError(f"Quantum runs are limited to {limit} total rows for {req.qubits} qubits")
    return A, B, y, yt, details


def execute_custom(payload, folder):
    from .schemas import CustomExperimentRequest
    req = CustomExperimentRequest.model_validate(payload)
    A, B, y, yt, details = validate_workload(req)
    start = perf_counter()
    # Keep held-out features outside the fit cache. The timed prediction
    # constructs its test kernel or circuit states from the held-out batch.
    rows, plots = [], {}
    for family in req.models:
        # Isolate caches so each model's fit timing includes its own state preparation.
        cache = FoldCache(A, A, ("custom", req.dataset_id, req.seed, tuple(req.features), req.qubits, family))
        cfg = baseline(family)
        if family == "vqc":
            cfg["budget"] = 40 if req.qubits == 4 else 60
            cfg["ansatz_reps"] = 1
        predict, info, _ = fit_model(family, cfg, cache, y, req.seed)
        tick = perf_counter()
        pred = predict(B)
        elapsed = perf_counter() - tick
        train_pred = predict(A)
        metrics = {**classification_metrics(yt, pred),
                   "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
                   "train_accuracy": float(np.mean(train_pred == y)),
                   "training_seconds": info["fit_seconds"], "inference_seconds": elapsed,
                   "inference_seconds_per_sample": elapsed / len(yt)}
        rows.append(dict(model=family, config=cfg, metrics=metrics, diagnostics=info,
                         predictions=pred.tolist()))
        plot = {}
        if req.qubits == 2:
            axis = np.linspace(0, np.pi, 30)
            xx, yy = np.meshgrid(axis, axis)
            grid = np.column_stack((xx.ravel(), yy.ravel()))
            plot["boundary"] = dict(x=axis.tolist(), y=axis.tolist(),
                                    z=predict(grid).reshape(xx.shape).tolist())
        if family in ("qsvc", "pqk"):
            plot["kernel"] = cache.kernel(family, cfg)[0].tolist()
        plots[family] = plot
    result = dict(kind="custom_dataset", request=req.model_dump(), dataset=details,
                  protocol="Local ideal statevector simulation and seeded stratified holdout",
                  parameter_origin="Generic research baselines; VQC budget and depth reduced for local resource limits. No dataset-specific optimization.",
                  rows=rows, labels=yt.tolist(), dependency_versions=dependency_versions(),
                  elapsed_seconds=perf_counter()-start)
    visuals = dict(train=A.tolist(), test=B.tolist(), train_labels=y.tolist(), test_labels=yt.tolist(),
                   projection="First two processed coordinates; four-dimensional views are projections only.",
                   models=plots)
    folder = Path(folder)
    (folder / "visuals.json").write_text(json.dumps(visuals, default=jsonable, allow_nan=False))
    (folder / "result.json").write_text(json.dumps(result, default=jsonable, allow_nan=False, indent=2))
