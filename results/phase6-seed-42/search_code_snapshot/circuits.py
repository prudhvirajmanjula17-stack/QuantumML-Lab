"""Exact circuit simulation and differentiable variational readout."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import (zz_feature_map, z_feature_map, pauli_feature_map,
                                    real_amplitudes, efficient_su2)
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize
from sklearn.metrics.pairwise import euclidean_distances

from quantumml_lab.quantum.feature_maps import bind_features

FLOOR = 1e-10


def feature_circuit(n, cfg):
    args = dict(feature_dimension=n, reps=cfg["feature_reps"])
    kind = cfg["map"]
    if kind == "z":
        return z_feature_map(**args)
    args["entanglement"] = cfg["entanglement"]
    if kind == "zz":
        return zz_feature_map(**args)
    if kind == "pauli":
        return pauli_feature_map(**args, paulis=["X", "YY"])
    raise ValueError(kind)


def ansatz_circuit(n, cfg):
    args = dict(num_qubits=n, reps=cfg["ansatz_reps"], entanglement="linear")
    if cfg["ansatz"] == "real":
        return real_amplitudes(**args)
    if cfg["ansatz"] == "su2":
        return efficient_su2(**args, su2_gates=["ry", "rz"])
    raise ValueError(cfg["ansatz"])


def encode(X, cfg):
    circuit = feature_circuit(X.shape[1], cfg)
    return np.stack([Statevector.from_instruction(bind_features(circuit, x * cfg["bandwidth"])).data for x in X])


def fidelity(A, B):
    return np.clip(np.abs(A.conj() @ B.T)**2, 0, 1)


def project(states, n, mode):
    # Pauli actions on little-endian computational basis amplitudes.
    indices = np.arange(2**n)
    columns = []
    for q in range(n):
        flipped = indices ^ (1 << q)
        sign = 1 - 2*((indices >> q) & 1)
        x = np.sum(states.conj() * states[:, flipped], axis=1).real
        y = np.sum(states.conj() * states[:, flipped] * (-1j * sign), axis=1).real
        z = np.sum(abs(states)**2 * sign, axis=1)
        columns.extend((x, y, z))
    Z = np.stack(columns, axis=1)
    if mode == "z":
        return Z[:, 2::3]
    if mode == "xz":
        return Z[:, [i for i in range(3*n) if i % 3 != 1]]
    if mode == "xyz_corr":
        for q in range(n-1):
            sign = (1-2*((indices >> q)&1)) * (1-2*((indices >> (q+1))&1))
            Z = np.column_stack((Z, np.sum(abs(states)**2 * sign, axis=1)))
    return Z


def rbf(A, B, gamma):
    return np.exp(-gamma * euclidean_distances(A, B, squared=True))


class Variational:
    """Batch statevector execution of compiled Qiskit RY/RZ/CX ansatz gates.

    Each trainable parameter appears in one rotation, allowing exact shifts.
    """
    def __init__(self, states, n, cfg):
        self.states, self.n, self.cfg = states, n, cfg
        circuit = transpile(ansatz_circuit(n, cfg), basis_gates=["ry", "rz", "cx"], optimization_level=0)
        params = list(circuit.parameters)
        self.count = len(params)
        self.gates = []
        ids = np.arange(2**n)
        self.mask = ((np.array([i.bit_count()%2 for i in range(2**n)])) if cfg["readout"] == "parity"
                     else (ids & 1)).astype(bool)
        used = []
        for item in circuit.data:
            qs = [circuit.find_bit(q).index for q in item.qubits]
            op = item.operation
            if op.name == "cx":
                permutation = ids ^ (((ids >> qs[0]) & 1) << qs[1])
                self.gates.append(("cx", permutation, None))
            else:
                p = op.params[0]
                if p not in params:
                    raise ValueError("Expected a single independent rotation parameter")
                k = params.index(p)
                used.append(k)
                q = qs[0]
                low = ids[(ids & (1 << q)) == 0]
                self.gates.append((op.name, (low, low | (1 << q)), k))
        if sorted(used) != list(range(self.count)):
            raise ValueError("Parameter-shift requires one occurrence per parameter")

    def probabilities(self, weights):
        weights = np.atleast_2d(weights)
        s = np.broadcast_to(self.states, (len(weights), *self.states.shape)).copy()
        for op, indices, k in self.gates:
            if op == "cx":
                s = s[:, :, indices]
            else:
                lo, hi = indices
                a = weights[:, k, None, None] / 2
                if op == "ry":
                    v, w = s[:, :, lo].copy(), s[:, :, hi].copy()
                    s[:, :, lo] = np.cos(a)*v - np.sin(a)*w
                    s[:, :, hi] = np.sin(a)*v + np.cos(a)*w
                elif op == "rz":
                    s[:, :, lo] *= np.exp(-1j*a)
                    s[:, :, hi] *= np.exp(1j*a)
                else:
                    raise ValueError(op)
        return np.clip(np.sum(abs(s[:, :, self.mask])**2, axis=2), 0, 1)

    def loss_gradient(self, weights, y):
        p = self.probabilities(weights)[0]
        shifts = np.eye(self.count) * (np.pi/2)
        plus = self.probabilities(weights + shifts)
        minus = self.probabilities(weights - shifts)
        dp = (plus-minus)/2
        chosen = np.where(y == 1, p, 1-p)
        deriv = dp * np.where(y == 1, 1, -1)
        factors = np.where(chosen > FLOOR, -1/(np.maximum(chosen, FLOOR)*np.log(2)), 0)
        return float(-np.log2(np.maximum(chosen, FLOOR)).mean()), (deriv*factors).mean(axis=1)

    def fit(self, y, seed):
        rng = np.random.default_rng(seed)
        w = (rng.uniform(-np.pi, np.pi, self.count) if self.cfg["initialization"] == "uniform"
             else rng.normal(0, .1, self.count))
        history = []
        grad_calls = 0
        def fun(x):
            p = self.probabilities(x)[0]
            value = float(-np.log2(np.maximum(np.where(y == 1, p, 1-p), FLOOR)).mean())
            history.append(value)
            return value
        def fg(x):
            nonlocal grad_calls
            grad_calls += 1
            loss, grad = self.loss_gradient(x, y)
            history.append(loss)
            return loss, grad
        method = self.cfg["optimizer"]
        options = ({"maxiter": self.cfg["budget"], "rhobeg": 1.0} if method == "COBYLA"
                   else {"maxiter": self.cfg["budget"], "ftol": 1e-9})
        res = minimize(fun if method == "COBYLA" else fg, w, method=method,
                       jac=None if method == "COBYLA" else True, options=options)
        loss, gradient = self.loss_gradient(res.x, y)
        log = dict(initial_loss=history[0], final_loss=loss, objective_calls=int(res.nfev),
                   gradient_calls=grad_calls, iterations=int(res.nit) if res.get("nit") is not None else None,
                   success=bool(res.success), message=str(res.message), gradient_norm=float(np.linalg.norm(gradient)),
                   parameters=self.count, history=history)
        return res.x, log

    def predict(self, weights):
        return (self.probabilities(weights)[0] > .5).astype(int)


def analytic_zz_state(x, reps):
    """Independent linear ZZ construction in the computational basis."""
    n = len(x)
    ids = np.arange(2**n)
    bits = (ids[:, None] >> np.arange(n)) & 1
    phase = 2 * (bits @ x)
    for q in range(n-1):
        phase += 2 * (np.pi-x[q]) * (np.pi-x[q+1]) * (bits[:, q] ^ bits[:, q+1])
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
    hadamards = np.array([[1.]])
    for _ in range(n):
        hadamards = np.kron(hadamards, h)
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1
    for _ in range(reps):
        state = np.exp(1j*phase) * (hadamards @ state)
    return state
