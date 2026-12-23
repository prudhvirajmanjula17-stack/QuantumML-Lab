import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Statevector

from quantumml_lab.quantum.feature_maps import (
    bind_features, make_feature_map, overlap_circuit, overlap_probability, sample_overlap,
)
from quantumml_lab.quantum.quantum_kernel_clf import ExactStatevectorKernel


@pytest.mark.parametrize("n", [2, 4])
def test_feature_map_structure_and_binding(n):
    circuit = make_feature_map(n)
    assert circuit.num_qubits == circuit.num_parameters == n
    expanded = transpile(circuit, basis_gates=["h", "p", "cx"], optimization_level=0)
    assert expanded.count_ops()["cx"] == 2 * 2 * (n - 1)
    x = np.linspace(0.2, 1.3, n)
    bound = bind_features(circuit, x)
    assert bound.num_parameters == 0
    assert np.isclose(np.linalg.norm(Statevector.from_instruction(bound).data), 1)
    with pytest.raises(ValueError):
        bind_features(circuit, x[:-1])


@pytest.mark.parametrize("n", [2, 4])
def test_compute_uncompute_matches_inner_product(n):
    circuit = make_feature_map(n)
    x, z = np.linspace(0.2, 1.3, n), np.linspace(0.7, 2.2, n)
    exact = ExactStatevectorKernel(circuit)
    expected = abs(np.vdot(Statevector.from_instruction(bind_features(circuit, z)).data,
                           Statevector.from_instruction(bind_features(circuit, x)).data)) ** 2
    assert overlap_circuit(circuit, x, z).num_parameters == 0
    assert overlap_probability(circuit, x, x) == pytest.approx(1, abs=1e-12)
    assert overlap_probability(circuit, x, z) == pytest.approx(expected, abs=1e-12)
    assert exact.evaluate(x[None, :], z[None, :])[0, 0] == pytest.approx(expected, abs=1e-12)
    assert overlap_probability(circuit, z, x) == pytest.approx(expected, abs=1e-12)
    sampled = sample_overlap(circuit, x, z, shots=8192, seed=42)
    assert abs(sampled - expected) < 0.04
    assert sample_overlap(circuit, x, z, shots=8192, seed=42) == sampled
