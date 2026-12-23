"""Exact local fidelity kernels and Qiskit Machine Learning QSVC."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.primitives import QMLSampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from sklearn.svm import SVC

from .feature_maps import bind_features, make_feature_map


def make_reference_kernel(n_features: int, shots: int | None = None, seed: int = 42):
    """Native compute–uncompute kernel. None selects QMLSampler exact mode."""
    sampler = QMLSampler(shots=shots, seed=seed)
    return FidelityQuantumKernel(
        feature_map=make_feature_map(n_features),
        fidelity=ComputeUncompute(sampler=sampler),
        enforce_psd=False,
        evaluate_duplicates="all",
        max_circuits_per_job=64,
    )


class TimedFidelityQuantumKernel(FidelityQuantumKernel):
    """Record actual native kernel evaluation time inside QSVC calls."""

    def __init__(self, n_features: int):
        reference = make_reference_kernel(n_features)
        super().__init__(
            feature_map=reference.feature_map, fidelity=ComputeUncompute(sampler=QMLSampler()),
            enforce_psd=False, evaluate_duplicates="all", max_circuits_per_job=64,
        )
        self.evaluations = []

    def evaluate(self, x_vec, y_vec=None):
        start = perf_counter()
        matrix = super().evaluate(x_vec, y_vec)
        self.evaluations.append((perf_counter() - start, matrix.copy()))
        return matrix


class ExactStatevectorKernel:
    """Cache actual quantum states and compute exact fidelity in matrix batches."""
    def __init__(self, feature_map: QuantumCircuit, cache_size: int = 4096):
        self.feature_map = feature_map.copy()

        @lru_cache(maxsize=cache_size)
        def state(values: tuple[float, ...]) -> np.ndarray:
            vector = np.asarray(Statevector.from_instruction(
                bind_features(self.feature_map, np.array(values))
            ).data)
            vector.setflags(write=False)
            return vector

        self._state = state

    def states(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.feature_map.num_parameters:
            raise ValueError("Expected a 2D array matching the feature map")
        if not len(X) or not np.all(np.isfinite(X)):
            raise ValueError("Expected nonempty finite inputs")
        return np.stack([self._state(tuple(row)) for row in X])

    def evaluate(self, X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
        left = self.states(X)
        right = left if Y is None else self.states(Y)
        return np.clip(np.abs(left.conj() @ right.T) ** 2, 0.0, 1.0)

    def cache_info(self):
        return self._state.cache_info()


def validate_gram(matrix: np.ndarray, tolerance: float = 1e-9) -> dict:
    """Validate an ideal training Gram matrix without modifying it."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValueError("Expected a nonempty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Gram matrix contains nonfinite values")
    symmetry_error = float(np.max(np.abs(matrix - matrix.T)))
    diagonal_error = float(np.max(np.abs(np.diag(matrix) - 1)))
    min_eigenvalue = float(np.linalg.eigvalsh((matrix + matrix.T) / 2).min())
    low, high = float(matrix.min()), float(matrix.max())
    if (symmetry_error > tolerance or diagonal_error > tolerance or
            min_eigenvalue < -tolerance or low < -tolerance or high > 1 + tolerance):
        raise ValueError("Ideal Gram matrix failed validation")
    return dict(shape=list(matrix.shape), symmetry_error=symmetry_error,
                diagonal_error=diagonal_error, min_eigenvalue=min_eigenvalue,
                min_value=low, max_value=high, tolerance=tolerance)


def train_quantum_svc(X_train, y_train, X_test, seed=42):
    """Fit native QSVC; time kernel evaluation separately within each call."""
    kernel = TimedFidelityQuantumKernel(X_train.shape[1])
    model = QSVC(quantum_kernel=kernel, C=1.0, random_state=seed)
    start = perf_counter()
    model.fit(X_train, y_train)
    training_seconds = perf_counter() - start
    if len(kernel.evaluations) != 1:
        raise RuntimeError("Unexpected QSVC training kernel call count")
    train_kernel_seconds, K_train = kernel.evaluations[0]
    start = perf_counter()
    predictions = model.predict(X_test)
    inference_seconds = perf_counter() - start
    if len(kernel.evaluations) != 2:
        raise RuntimeError("Unexpected QSVC inference kernel call count")
    test_kernel_seconds, K_test = kernel.evaluations[1]
    # Independently check an explicitly precomputed classical SVC on the same matrices.
    precomputed = SVC(kernel="precomputed", C=1.0, random_state=seed).fit(K_train, y_train)
    if not np.array_equal(predictions, precomputed.predict(K_test)):
        raise RuntimeError("Native QSVC and precomputed SVC predictions differ")
    train_predictions = precomputed.predict(K_train)
    timing = {
        "training_seconds": training_seconds,
        "train_kernel_seconds": train_kernel_seconds,
        "classifier_fit_seconds": max(0.0, training_seconds - train_kernel_seconds),
        "inference_seconds": inference_seconds,
        "test_kernel_seconds": test_kernel_seconds,
        "inference_seconds_per_sample": inference_seconds / len(X_test),
    }
    return model, precomputed, K_train, K_test, train_predictions, predictions, timing
