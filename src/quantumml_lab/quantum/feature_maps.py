"""ZZ feature maps and explicit compute–uncompute experiments."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector


def make_feature_map(n_features: int) -> QuantumCircuit:
    if n_features not in (2, 4):
        raise ValueError("This experiment supports 2 or 4 input features")
    return zz_feature_map(n_features, reps=2, entanglement="linear")


def bind_features(feature_map: QuantumCircuit, x: np.ndarray) -> QuantumCircuit:
    x = np.asarray(x, dtype=float)
    if x.shape != (feature_map.num_parameters,) or not np.all(np.isfinite(x)):
        raise ValueError("Expected one finite value per feature-map parameter")
    return feature_map.assign_parameters(dict(zip(feature_map.parameters, x)))


def overlap_circuit(feature_map: QuantumCircuit, x: np.ndarray, z: np.ndarray) -> QuantumCircuit:
    """Prepare U(z)† U(x)|0>, with no measurements."""
    return bind_features(feature_map, x).compose(bind_features(feature_map, z).inverse())


def overlap_probability(feature_map: QuantumCircuit, x: np.ndarray, z: np.ndarray) -> float:
    circuit = overlap_circuit(feature_map, x, z)
    return float(Statevector.from_instruction(circuit).probabilities()[0])


def sample_overlap(feature_map: QuantumCircuit, x: np.ndarray, z: np.ndarray,
                   shots: int = 4096, seed: int = 42) -> float:
    if shots < 1:
        raise ValueError("shots must be positive")
    circuit = overlap_circuit(feature_map, x, z)
    circuit.measure_all()
    counts = StatevectorSampler(seed=seed).run([circuit], shots=shots).result()[0].data.meas.get_counts()
    return counts.get("0" * feature_map.num_qubits, 0) / shots
