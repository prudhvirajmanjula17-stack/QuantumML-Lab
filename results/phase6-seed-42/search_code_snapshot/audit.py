"""Training-only implementation audit and cost pilot."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from qiskit.quantum_info import Statevector
from scipy.optimize._numdiff import approx_derivative

from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.data.data_loader import DATASET_NAMES
from quantumml_lab.quantum.feature_maps import make_feature_map, bind_features, overlap_probability
from quantumml_lab.quantum.projected_kernel import ProjectedFeatures
from quantumml_lab.quantum.vqc_clf import circuit_probabilities, make_vqc_circuits
from quantumml_lab.experiments.storage import write_json
from .validation import training_data, folds, scores
from .search_space import baseline, candidates, FAMILIES
from .circuits import encode, fidelity, project, Variational, analytic_zz_state
from .models import FoldCache, fit_model


def audit(source, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in DATASET_NAMES:
        raw, y, ids = training_data(source, name)
        prep = make_preprocessor(name, 42)
        X = prep.fit_transform(raw)
        n = X.shape[1]
        cfg = baseline("vqc")
        states = encode(X, cfg)
        K = fidelity(states, states)
        fmap, ansatz = make_vqc_circuits(n)
        local = ProjectedFeatures(n).transform(X)
        projected = project(states, n, "xyz")
        overlap = overlap_probability(fmap, X[0], X[1])
        w = np.random.default_rng(42).uniform(-np.pi, np.pi, ansatz.num_parameters)
        engine = Variational(states[:4], n, cfg)
        native = circuit_probabilities(fmap, ansatz, X[:4], w)[:, 1]
        p = engine.probabilities(w)[0]
        loss, grad = engine.loss_gradient(w, y[:4])
        def loss_at(v):
            p = engine.probabilities(v)[0]
            return -np.log2(np.maximum(np.where(y[:4] == 1, p, 1-p), 1e-10)).mean()
        finite = approx_derivative(loss_at, w, method="3-point").ravel()
        diag = np.triu_indices(len(y), 1)
        same = (y[:, None] == y)[diag]
        bandwidth = []
        for b in (.1, .25, .5, .75, 1., 1.5, 2.):
            A = encode(X, {**cfg, "bandwidth": b})
            G = fidelity(A, A)
            from quantumml_lab.quantum.metrics import kernel_target_alignment
            bandwidth.append(dict(bandwidth=b, kta=kernel_target_alignment(G, y),
                within=float(G[diag][same].mean()), between=float(G[diag][~same].mean()),
                near_identical_pairs=int(np.sum(G[diag] > 1-1e-8)),
                effective_rank=float(np.exp(-np.sum((v:=np.maximum(np.linalg.eigvalsh(G), 0))[v>0]
                    /v.sum()*np.log(v[v>0]/v.sum()))))))
        means = [projected[y == c].mean(axis=0) for c in (0,1)]
        within = sum(np.sum((projected[y == c]-means[c])**2) for c in (0,1))
        # Closest pairs in input space with high fidelity reveal possible collisions.
        dist = np.linalg.norm(X[diag[0]]-X[diag[1]], axis=1)
        coll = np.argsort(-K[diag])[:5]
        prior = []
        for seed in (42, 7, 19, 73):
            folder = source.parent / "phase4-seed-42" / name / f"init-{seed}"
            with np.load(folder / "run.npz") as f:
                prior.append((f["optimized_weights"].copy(), f["train_probabilities"].copy()))
        # All comparisons below use the original training partition exclusively.
        report[name] = dict(train_rows=len(y), feature_dimensions=list(projected.shape),
            feature_range=[float(projected.min()), float(projected.max())],
            projection_max_error=float(np.max(abs(local-projected))),
            compute_uncompute_error=float(abs(overlap-K[0,1])),
            analytic_zz_infidelity=float(1-abs(np.vdot(analytic_zz_state(X[0], 2), states[0]))**2),
            state_norm_error=float(np.max(abs(np.sum(abs(states)**2, axis=1)-1))),
            native_vqc_probability_error=float(np.max(abs(native-p))),
            gradient_max_error=float(np.max(abs(grad-finite))),
            projected_class_mean_distance=float(np.linalg.norm(means[0]-means[1])),
            projected_within_sum_squares=float(within),
            highest_fidelity_pairs=[dict(fidelity=float(K[diag][i]), input_distance=float(dist[i]),
                same_class=bool(same[i])) for i in coll],
            bandwidth=bandwidth,
            vqc_training_probability_max_differences=[float(np.max(abs(p0-prior[0][1]))) for _,p0 in prior],
            vqc_weight_max_differences=[float(np.max(abs(w0-prior[0][0]))) for w0,_ in prior])
        assert abs(report[name]["analytic_zz_infidelity"]) < 1e-9
        assert report[name]["projection_max_error"] < 1e-9
        assert report[name]["native_vqc_probability_error"] < 1e-9
        assert report[name]["gradient_max_error"] < 1e-5
        assert report[name]["compute_uncompute_error"] < 1e-9
    write_json(output / "training_audit.json", report)


def estimate(source, output):
    """One training-only inner-fold timing per family for cost planning."""
    output.mkdir(parents=True, exist_ok=True)
    times = {}
    for name in DATASET_NAMES:
        X,y,_ = training_data(source, name)
        tr, va = folds(y, 73)[0]
        prep = make_preprocessor(name, 42)
        A, B = prep.fit_transform(X[tr]), prep.transform(X[va])
        times[name] = {}
        for family in FAMILIES:
            start = perf_counter()
            pred, _, _ = fit_model(family, baseline(family), FoldCache(A,B,(name,"pilot")), y[tr])
            pred(B)
            times[name][family] = perf_counter()-start
    counts = {n: {f: len(candidates(f, 4 if n == "wine" else 2)) for f in FAMILIES} for n in DATASET_NAMES}
    estimate_seconds = sum(times[n][f]*(counts[n][f]*12 + 48*(f=="vqc") + 6)
                           for n in DATASET_NAMES for f in FAMILIES)
    write_json(output / "cost_estimate.json", dict(pilot_seconds=times, candidate_counts=counts,
        estimated_seconds=estimate_seconds, note="Linear extrapolation from baseline cold fits; larger VQC budgets and gradient methods may cost more. One process, fold-scoped caches."))
