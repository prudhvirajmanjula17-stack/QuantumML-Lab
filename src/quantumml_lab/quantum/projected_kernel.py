"""Local Pauli projections of exact feature-map states and an RBF kernel."""
from functools import lru_cache

import numpy as np
from qiskit.quantum_info import Pauli, Statevector
from sklearn.metrics.pairwise import euclidean_distances

from quantumml_lab.quantum.feature_maps import bind_features, make_feature_map


def local_paulis(n):
    """Order is qubit 0 X,Y,Z, then qubit 1 X,Y,Z, etc.

    Qiskit Pauli strings place qubit 0 at the rightmost position.
    """
    if n < 1:
        raise ValueError("At least one qubit is required")
    return tuple(Pauli("I" * (n - q - 1) + p + "I" * q)
                 for q in range(n) for p in "XYZ")


def expectations(state, observables):
    values = np.asarray([state.expectation_value(p) for p in observables])
    if np.max(np.abs(values.imag)) > 1e-9:
        raise ValueError("Non-real Pauli expectation")
    values = values.real
    if not np.all(np.isfinite(values)) or np.any(np.abs(values) > 1 + 1e-9):
        raise ValueError("Invalid Pauli expectation")
    return values


class ProjectedFeatures:
    """Cache exact state projections by input row, scoped to this extractor."""
    def __init__(self, n):
        self.circuit = make_feature_map(n)
        self.observables = local_paulis(n)
        self.n = n
        self._project = lru_cache(maxsize=8192)(self._project_row)

    def _project_row(self, row):
        state = Statevector.from_instruction(bind_features(self.circuit, np.asarray(row)))
        return expectations(state, self.observables)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n or not np.all(np.isfinite(X)):
            raise ValueError("Expected finite rows matching feature-map dimension")
        if not len(X):
            return np.empty((0, 3 * self.n))
        return np.stack([self._project(tuple(row)) for row in X])


def projected_rbf(Z, W=None, gamma=None):
    Z = np.asarray(Z, dtype=float)
    W = Z if W is None else np.asarray(W, dtype=float)
    if Z.ndim != 2 or W.ndim != 2 or Z.shape[1] != W.shape[1] or not Z.shape[1]:
        raise ValueError("Expected matching nonempty feature dimensions")
    if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(W)):
        raise ValueError("Expected finite features")
    gamma = 1 / Z.shape[1] if gamma is None else float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be positive and finite")
    return np.exp(-gamma * euclidean_distances(Z, W, squared=True))


def kernel_diagnostics(K, y):
    from quantumml_lab.quantum.metrics import kernel_target_alignment
    K = np.asarray(K)
    if not np.allclose(K, K.T, atol=1e-9) or not np.allclose(np.diag(K), 1, atol=1e-9):
        raise ValueError("Kernel must be symmetric with unit diagonal")
    eigenvalues = np.linalg.eigvalsh(K)
    if eigenvalues.min() < -1e-8 or K.min() < -1e-9 or K.max() > 1 + 1e-9:
        raise ValueError("Invalid kernel bounds or PSD")
    i, j = np.triu_indices(len(y), 1)
    same = y[i] == y[j]
    vals = K[i, j]
    positive = np.maximum(eigenvalues, 0)
    probs = positive[positive > 0] / positive.sum()
    def summary(v):
        return dict(mean=float(v.mean()), std=float(v.std()),
                    quantiles=np.quantile(v, [0, .25, .5, .75, 1]).tolist()) if len(v) else None
    return dict(kta=kernel_target_alignment(K, y),
                min_eigenvalue=float(eigenvalues.min()),
                entropy_effective_rank=float(np.exp(-np.sum(probs * np.log(probs)))),
                within=summary(vals[same]), between=summary(vals[~same]),
                all_off_diagonal=summary(vals)), eigenvalues


def feature_diagnostics(Z):
    centered = Z - Z.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    denom = np.outer(norms, norms)
    corr = np.divide(centered.T @ centered, denom, out=np.zeros_like(denom), where=denom > 1e-14)
    mask = np.triu(np.ones_like(corr, dtype=bool), 1)
    return dict(mean=Z.mean(axis=0).tolist(), std=Z.std(axis=0).tolist(),
                correlation=corr.tolist(), max_absolute_off_diagonal_correlation=float(np.abs(corr[mask]).max()))
