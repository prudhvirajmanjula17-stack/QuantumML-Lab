import numpy as np
import pytest
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.primitives import QMLSampler

from quantumml_lab.quantum.vqc_clf import (
    bit_parity, check_probabilities, circuit_probabilities, cross_entropy, gradient_descent_demo, initial_weights,
    make_vqc_circuits, train_vqc, verify_gradients,
)


@pytest.mark.parametrize("n", [2, 4])
def test_circuit_dimensions_binding_and_native_parity(n):
    feature, ansatz = make_vqc_circuits(n)
    assert feature.num_qubits == ansatz.num_qubits == n
    assert feature.num_parameters == n
    assert ansatz.num_parameters == 4 * n
    x = np.linspace(0.2, 1.1, n)[None, :]
    weights = initial_weights(4 * n, 42)
    native = VQC(feature_map=feature, ansatz=ansatz, sampler=QMLSampler(),
                 interpret=bit_parity, output_shape=2)
    direct = circuit_probabilities(feature, ansatz, x, weights)
    np.testing.assert_allclose(native.neural_network.forward(x, weights), direct, atol=1e-9)
    assert direct.shape == (1, 2)
    np.testing.assert_allclose(direct.sum(axis=1), 1, atol=1e-12)
    with pytest.raises(ValueError):
        circuit_probabilities(feature, ansatz, x, weights[:-1])


def test_parity_and_cross_entropy():
    assert [bit_parity(i) for i in range(8)] == [0, 1, 1, 0, 1, 0, 0, 1]
    p = np.array([[0.75, 0.25], [0.125, 0.875]])
    expected = -(np.log2(0.75) + np.log2(0.875)) / 2
    assert cross_entropy(p, np.array([0, 1])) == pytest.approx(expected)
    assert np.isfinite(cross_entropy(np.array([[1.0, 0.0]]), np.array([1])))
    with pytest.raises(ValueError):
        check_probabilities(np.array([[0.4, 0.4]]))
    with pytest.raises(ValueError):
        check_probabilities(np.array([[np.nan, 1.0]]))


@pytest.mark.parametrize("n", [2, 4])
def test_parameter_shift_and_chain_rule(n):
    X = np.linspace(0.2, 1.4, 2*n).reshape(2, n)
    result = verify_gradients(X, np.array([0, 1]), initial_weights(4*n, 42))
    assert result["probability_max_error"] < 1e-6
    assert result["loss_max_error"] < 1e-5


def test_training_callback_predictions_and_reproducibility():
    X = np.array([[0.1, 0.2], [0.5, 0.7], [2, 2.2], [2.5, 2.8]])
    y = np.array([0, 0, 1, 1])
    a = train_vqc(X, y, X[:2], y[:2], seed=42, maxiter=12)
    b = train_vqc(X, y, X[:2], y[:2], seed=42, maxiter=12)
    assert a.summary["objective_evaluations"] == len(a.history_loss) == a.summary["optimizer"]["nfev"]
    assert a.history_weights.shape == (len(a.history_loss), 8)
    assert a.test_probabilities.shape == (2, 2)
    assert a.test_predictions.shape == (2,)
    assert a.summary["initial_loss"] == a.history_loss[0]
    assert a.summary["final_loss"] == pytest.approx(cross_entropy(a.train_probabilities, y))
    np.testing.assert_allclose(a.optimized, b.optimized, atol=1e-10)
    np.testing.assert_allclose(a.history_loss, b.history_loss, atol=1e-10)


def test_gradient_demo_is_reproducible():
    X = np.array([[0.1, 0.2], [0.5, 0.7], [2, 2.2], [2.5, 2.8]])
    y = np.array([0, 0, 1, 1])
    a = gradient_descent_demo(X, y, steps=2)
    b = gradient_descent_demo(X, y, steps=2)
    assert len(a["loss"]) == 3
    assert len(a["gradient_norms"]) == 2
    np.testing.assert_allclose(a["loss"], b["loss"])
