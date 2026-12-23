import numpy as np
import pytest

from quantumml_lab.quantum.feature_maps import make_feature_map
from quantumml_lab.quantum.metrics import kernel_target_alignment
from quantumml_lab.quantum.quantum_kernel_clf import (
    ExactStatevectorKernel, make_reference_kernel, train_quantum_svc, validate_gram,
)


@pytest.mark.parametrize("n", [2, 4])
def test_reference_and_cached_kernel(n):
    X = np.random.default_rng(42).uniform(0, np.pi, (6, n))
    exact = ExactStatevectorKernel(make_feature_map(n))
    K = exact.evaluate(X)
    reference = make_reference_kernel(n).evaluate(X)
    np.testing.assert_allclose(K, reference, atol=1e-10)
    np.testing.assert_allclose(exact.evaluate(X[:2], X), reference[:2], atol=1e-10)
    assert exact.cache_info().hits >= 6
    assert K.shape == (6, 6)
    assert np.all((K >= 0) & (K <= 1))
    assert validate_gram(K)["min_eigenvalue"] >= -1e-9
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(K), 1, atol=1e-12)


def test_qsvc_precomputed_predictions_and_reproducibility():
    X = np.array([[0.1, 0.2], [0.5, 0.6], [2, 2], [2.3, 2.1]])
    y = np.array([0, 0, 1, 1])
    T = np.array([[0.3, 0.4], [2.1, 2.2]])
    first = train_quantum_svc(X, y, T)
    second = train_quantum_svc(X, y, T)
    np.testing.assert_array_equal(first[5], second[5])
    K_test = ExactStatevectorKernel(make_feature_map(2)).evaluate(T, X)
    np.testing.assert_array_equal(first[5], first[1].predict(K_test))
    assert first[3].shape == (2, 4)
    assert first[-1]["training_seconds"] >= first[-1]["train_kernel_seconds"]
    assert first[-1]["inference_seconds"] >= first[-1]["test_kernel_seconds"]


def test_alignment_and_invalid_inputs():
    y = np.array([0, 1])
    assert kernel_target_alignment(np.array([[1, -1], [-1, 1]]), y) == pytest.approx(1)
    assert kernel_target_alignment(np.eye(2), y) == pytest.approx(1 / np.sqrt(2))
    with pytest.raises(ValueError):
        kernel_target_alignment(np.zeros((2, 2)), y)
    with pytest.raises(ValueError):
        validate_gram(np.array([[1, 2], [2, 1]]))
    with pytest.raises(ValueError):
        ExactStatevectorKernel(make_feature_map(2)).evaluate(np.ones((3, 4)))
