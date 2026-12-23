"""Ideal variational classification with explicit parity and logged COBYLA."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA, OptimizerResult
from qiskit_machine_learning.primitives import QMLSampler
from scipy.optimize import minimize

from quantumml_lab.classical.svm import classification_metrics
from .feature_maps import make_feature_map

EPSILON = 1e-10


def bit_parity(value: int) -> int:
    """Even Hamming weight maps to 0, odd Hamming weight to 1."""
    return int(value).bit_count() % 2


def make_vqc_circuits(n_features: int) -> tuple[QuantumCircuit, QuantumCircuit]:
    feature_map = make_feature_map(n_features)
    ansatz = real_amplitudes(n_features, reps=3, entanglement="linear")
    return feature_map, ansatz


def initial_weights(n_weights: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, n_weights)


def cross_entropy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Match Qiskit ML's base-2 cross entropy and probability floor."""
    probabilities = check_probabilities(probabilities)
    labels = np.asarray(labels)
    if labels.shape != (len(probabilities),) or not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("Expected one binary label per probability row")
    selected = probabilities[np.arange(len(labels)), labels.astype(int)]
    return float(-np.mean(np.log2(np.maximum(selected, EPSILON))))


def check_probabilities(probabilities: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p):
        raise ValueError("Expected a nonempty (n_samples, 2) probability array")
    if not np.all(np.isfinite(p)) or np.any(p < -tolerance) or np.any(p > 1 + tolerance):
        raise ValueError("Invalid class probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=tolerance, rtol=0):
        raise ValueError("Class probabilities do not sum to one")
    return p


class RecordingCOBYLA(COBYLA):
    """Qiskit COBYLA adapter retaining SciPy's termination information."""
    def __init__(self, maxiter: int = 150):
        super().__init__(maxiter=maxiter, rhobeg=1.0)
        self.maxiter = maxiter
        self.termination = None

    def minimize(self, fun, x0, jac=None, bounds=None):
        if bounds is not None:
            raise ValueError("This experiment uses unconstrained COBYLA")
        raw = minimize(fun, x0, method="COBYLA", options={"maxiter": self.maxiter, "rhobeg": 1.0})
        self.termination = dict(success=bool(raw.success), status=int(raw.status),
                                message=str(raw.message), nfev=int(raw.nfev),
                                nit=int(raw.nit) if raw.get("nit") is not None else None)
        result = OptimizerResult()
        result.x, result.fun, result.nfev = raw.x, float(raw.fun), int(raw.nfev)
        result.nit = self.termination["nit"]
        return result


@dataclass
class VQCRun:
    model: VQC
    summary: dict
    initial: np.ndarray
    optimized: np.ndarray
    history_weights: np.ndarray
    history_loss: np.ndarray
    train_probabilities: np.ndarray
    test_probabilities: np.ndarray
    train_predictions: np.ndarray
    test_predictions: np.ndarray


def train_vqc(X_train, y_train, X_test, y_test, seed: int = 42, maxiter: int = 150) -> VQCRun:
    feature_map, ansatz = make_vqc_circuits(X_train.shape[1])
    initial = initial_weights(ansatz.num_parameters, seed)
    weights_log, loss_log = [], []

    def callback(weights, loss):
        # Qiskit invokes this for objective evaluations with a SciPyOptimizer.
        weights_log.append(np.array(weights, dtype=float, copy=True))
        loss_log.append(float(loss))

    optimizer = RecordingCOBYLA(maxiter)
    model = VQC(feature_map=feature_map, ansatz=ansatz, loss="cross_entropy",
                optimizer=optimizer, initial_point=initial.copy(), callback=callback,
                sampler=QMLSampler(), interpret=bit_parity, output_shape=2)
    start = perf_counter()
    model.fit(X_train, y_train)
    training_seconds = perf_counter() - start
    start = perf_counter()
    test_p = check_probabilities(model.predict_proba(X_test))
    test_pred = np.argmax(test_p, axis=1)
    inference_seconds = perf_counter() - start
    train_p = check_probabilities(model.predict_proba(X_train))
    train_pred = np.argmax(train_p, axis=1)
    optimized = np.array(model.fit_result.x, copy=True)
    final_loss = cross_entropy(train_p, y_train)
    if not loss_log or len(loss_log) != optimizer.termination["nfev"]:
        raise RuntimeError("Objective callback count disagrees with optimizer")
    if not np.allclose(weights_log[0], initial) or not np.isclose(final_loss, model.fit_result.fun):
        raise RuntimeError("Objective logging disagrees with fitted model")
    scores = classification_metrics(y_test, test_pred)
    summary = dict(seed=seed, model="VQC", qubits=X_train.shape[1],
                   trainable_parameters=len(initial), initial_loss=loss_log[0], final_loss=final_loss,
                   train_accuracy=float(np.mean(train_pred == y_train)),
                   test_accuracy=scores.pop("accuracy"), **scores,
                   training_seconds=training_seconds, inference_seconds=inference_seconds,
                   inference_seconds_per_sample=inference_seconds / len(X_test),
                   objective_evaluations=len(loss_log), optimizer=optimizer.termination)
    return VQCRun(model, summary, initial, optimized, np.asarray(weights_log), np.asarray(loss_log),
                  train_p, test_p, train_pred, test_pred)


def circuit_probabilities(feature_map, ansatz, X, weights):
    """Exact parity probabilities from independently bound Qiskit statevectors."""
    X, weights = np.asarray(X, dtype=float), np.asarray(weights, dtype=float)
    if X.ndim != 2 or X.shape[1] != feature_map.num_parameters or weights.shape != (ansatz.num_parameters,):
        raise ValueError("Input or weight dimensions disagree with circuits")
    circuit = feature_map.compose(ansatz)
    inputs, params = tuple(feature_map.parameters), tuple(ansatz.parameters)
    probabilities = []
    for row in X:
        bound = circuit.assign_parameters({**dict(zip(inputs, row)), **dict(zip(params, weights))})
        basis_p = Statevector.from_instruction(bound).probabilities()
        probabilities.append([sum(p for i, p in enumerate(basis_p) if bit_parity(i) == label)
                              for label in (0, 1)])
    return check_probabilities(np.asarray(probabilities))


def verify_gradients(X, labels, weights, step: float = 1e-6) -> dict:
    """Shift probabilities, then apply the cross-entropy chain rule."""
    feature_map, ansatz = make_vqc_circuits(X.shape[1])

    def probabilities(w):
        return circuit_probabilities(feature_map, ansatz, X, w)

    p = probabilities(weights)
    shift_grad, finite_grad = [], []
    for k in range(len(weights)):
        delta = np.zeros_like(weights)
        delta[k] = np.pi / 2
        shift_grad.append((probabilities(weights + delta) - probabilities(weights - delta)) / 2)
        delta[k] = step
        finite_grad.append((probabilities(weights + delta) - probabilities(weights - delta)) / (2 * step))
    shift_grad, finite_grad = np.asarray(shift_grad), np.asarray(finite_grad)
    selected = p[np.arange(len(labels)), labels]
    selected_derivatives = shift_grad[:, np.arange(len(labels)), labels]
    factors = np.where(selected > EPSILON, -1 / (np.maximum(selected, EPSILON) * np.log(2)), 0)
    loss_grad = np.mean(selected_derivatives * factors, axis=1)
    loss_finite = []
    for k in range(len(weights)):
        delta = np.zeros_like(weights)
        delta[k] = step
        loss_finite.append((cross_entropy(probabilities(weights + delta), labels) -
                            cross_entropy(probabilities(weights - delta), labels)) / (2 * step))
    loss_finite = np.asarray(loss_finite)
    return dict(probabilities=p, probability_shift=shift_grad, probability_finite=finite_grad,
                loss_shift=loss_grad, loss_finite=loss_finite,
                probability_max_error=float(np.max(np.abs(shift_grad - finite_grad))),
                loss_max_error=float(np.max(np.abs(loss_grad - loss_finite))), step=step)


def gradient_descent_demo(X, labels, seed=42, steps=5, learning_rate=0.05):
    """Small training-only demonstration using probability shifts and the chain rule."""
    feature, ansatz = make_vqc_circuits(X.shape[1])
    weights = initial_weights(ansatz.num_parameters, seed)
    history, norms = [], []
    for _ in range(steps):
        p = circuit_probabilities(feature, ansatz, X, weights)
        history.append(cross_entropy(p, labels))
        selected = p[np.arange(len(labels)), labels]
        factors = np.where(selected > EPSILON, -1 / (np.maximum(selected, EPSILON) * np.log(2)), 0)
        gradient = np.empty_like(weights)
        for k in range(len(weights)):
            delta = np.zeros_like(weights)
            delta[k] = np.pi / 2
            plus = circuit_probabilities(feature, ansatz, X, weights + delta)
            minus = circuit_probabilities(feature, ansatz, X, weights - delta)
            derivative = (plus - minus) / 2
            gradient[k] = np.mean(derivative[np.arange(len(labels)), labels] * factors)
        norms.append(float(np.linalg.norm(gradient)))
        weights -= learning_rate * gradient
    history.append(cross_entropy(circuit_probabilities(feature, ansatz, X, weights), labels))
    return dict(seed=seed, steps=steps, learning_rate=learning_rate, loss=history,
                gradient_norms=norms, final_weights=weights.tolist())
