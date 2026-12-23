"""Fold-scoped model fitting. No access to held-out datasets."""
from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .circuits import (encode, fidelity, project, rbf, Variational, feature_circuit,
                       ansatz_circuit)
from quantumml_lab.quantum.metrics import kernel_target_alignment


class FoldCache:
    """Lifetime is one dataset, split, preprocessing fit and seed."""
    def __init__(self, X, T, identity):
        self.X, self.T, self.identity = X, T, identity
        self.states, self.kernels = {}, {}

    def encoded(self, cfg):
        key = (self.identity, cfg["map"], cfg["feature_reps"], cfg["entanglement"], cfg["bandwidth"])
        if key not in self.states:
            self.states[key] = (encode(self.X, cfg), encode(self.T, cfg))
        return self.states[key]

    def kernel(self, family, cfg):
        key = (self.identity, family, tuple((k, str(cfg[k])) for k in sorted(cfg) if k != "C"))
        if key in self.kernels:
            return self.kernels[key]
        A, B = self.encoded(cfg)
        if family == "qsvc":
            K, L = fidelity(A, A), fidelity(B, A)
        else:
            Z = project(A, self.X.shape[1], cfg["observables"])
            W = project(B, self.X.shape[1], cfg["observables"])
            if cfg["standardize"]:
                scaler = StandardScaler().fit(Z)
                Z, W = scaler.transform(Z), scaler.transform(W)
            distances = np.sum((Z[:, None] - Z[None, :])**2, axis=2)
            positive = distances[np.triu_indices(len(Z), 1)]
            positive = positive[positive > 1e-12]
            median = float(np.median(positive)) if len(positive) else 1.
            gamma = cfg["gamma"] / (Z.shape[1] if cfg["gamma_rule"] == "dimension" else median)
            K, L = rbf(Z, Z, gamma), rbf(W, Z, gamma)
        self.kernels[key] = (K, L)
        return K, L


def fit_model(family, cfg, cache, y, seed=42):
    """Return a prediction callable, diagnostics and reusable numeric parameters."""
    start = perf_counter()
    X = cache.X
    params, info = {}, {}
    if family in ("linear", "rbf"):
        scaler = StandardScaler().fit(X) if cfg["scale"] == "standard" else None
        A = scaler.transform(X) if scaler else X
        scale = 1 / (A.shape[1] * A.var()) if A.var() else 1.
        model = SVC(kernel=family, C=cfg["C"], gamma=cfg["gamma"]*scale, random_state=seed).fit(A, y)
        def predict(T):
            return model.predict(scaler.transform(T) if scaler else T)
        params = dict(support_vectors=model.support_vectors_, dual_coef=model.dual_coef_,
                      intercept=model.intercept_, support=model.support_)
        if scaler:
            params.update(scale_mean=scaler.mean_, scale_std=scaler.scale_)
    elif family in ("qsvc", "pqk"):
        K, _ = cache.kernel(family, cfg)
        model = SVC(kernel="precomputed", C=cfg["C"], random_state=seed).fit(K, y)
        info["kta"] = kernel_target_alignment(K, y)
        ev = np.maximum(np.linalg.eigvalsh(K), 0)
        p = ev[ev > 0] / ev.sum()
        info["effective_rank"] = float(np.exp(-np.sum(p*np.log(p))))
        info["within_mean"] = float(K[np.triu_indices(len(y), 1)][
            (y[:, None] == y)[np.triu_indices(len(y), 1)]].mean())
        info["between_mean"] = float(K[np.triu_indices(len(y), 1)][
            (y[:, None] != y)[np.triu_indices(len(y), 1)]].mean())
        def predict(T):
            if T is cache.T:
                return model.predict(cache.kernel(family, cfg)[1])
            A = cache.encoded(cfg)[0]
            from .circuits import encode
            B = encode(T, cfg)
            if family == "qsvc":
                L = fidelity(B, A)
            else:
                Z, W = project(A, X.shape[1], cfg["observables"]), project(B, X.shape[1], cfg["observables"])
                if cfg["standardize"]:
                    sc = StandardScaler().fit(Z)
                    Z, W = sc.transform(Z), sc.transform(W)
                dist = np.sum((Z[:, None] - Z[None, :])**2, axis=2)[np.triu_indices(len(Z), 1)]
                dist = dist[dist > 1e-12]
                denominator = Z.shape[1] if cfg["gamma_rule"] == "dimension" else (float(np.median(dist)) if len(dist) else 1.)
                L = rbf(W, Z, cfg["gamma"] / denominator)
            return model.predict(L)
        params = dict(support=model.support_, dual_coef=model.dual_coef_, intercept=model.intercept_)
        info["trainable_parameters"] = int(len(model.support_))
    else:
        A, _ = cache.encoded(cfg)
        model = Variational(A, X.shape[1], cfg)
        w, log = model.fit(y, seed)
        info["optimizer"] = log
        probs = model.probabilities(w)[0]
        shifts = np.eye(len(w)) * (np.pi/2)
        jac = ((model.probabilities(w+shifts)-model.probabilities(w-shifts))/2).T
        sv = np.linalg.svd(jac, compute_uv=False)
        info.update(mean_training_confidence=float(np.maximum(probs, 1-probs).mean()),
                    probability_jacobian_rank=int(np.sum(sv > 1e-8)),
                    probability_jacobian_singular_values=sv.tolist())
        def predict(T):
            from .circuits import encode
            states = cache.encoded(cfg)[1] if T is cache.T else encode(T, cfg)
            return Variational(states, X.shape[1], cfg).predict(w)
        params = dict(weights=w)
        circuit = ansatz_circuit(X.shape[1], cfg)
        info.update(circuit_depth=circuit.depth(), gate_counts=dict(circuit.decompose().count_ops()),
                    trainable_parameters=len(w))
    if family in ("qsvc", "pqk", "vqc"):
        fc = feature_circuit(X.shape[1], cfg).decompose()
        info.update(feature_depth=fc.depth(), feature_gates=dict(fc.count_ops()))
    info["fit_seconds"] = perf_counter() - start
    return predict, info, params
