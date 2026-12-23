"""Quantum kernel diagnostics."""

import numpy as np


def kernel_target_alignment(K: np.ndarray, labels: np.ndarray) -> float:
    """Uncentered normalized Frobenius alignment with binary labels encoded ±1."""
    K = np.asarray(K, dtype=float)
    labels = np.asarray(labels)
    if labels.ndim != 1 or K.shape != (len(labels), len(labels)) or not len(labels):
        raise ValueError("Expected a square kernel and matching nonempty labels")
    if not np.all(np.isfinite(K)) or not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("Expected finite kernel values and binary 0/1 labels")
    y = 2 * labels.astype(float) - 1
    target = np.outer(y, y)
    denominator = np.linalg.norm(K, "fro") * np.linalg.norm(target, "fro")
    if denominator == 0:
        raise ValueError("Alignment is undefined for a zero kernel")
    return float(np.sum(K * target) / denominator)
