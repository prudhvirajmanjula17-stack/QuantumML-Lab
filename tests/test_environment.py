"""Phase 1 checks for the installed local scientific stack."""

import matplotlib
import numpy
import pandas
import pytest
import sklearn
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.kernels import FidelityQuantumKernel


def test_scientific_imports():
    assert all(module is not None for module in (numpy, pandas, sklearn, matplotlib, pytest))
    assert all(cls is not None for cls in (QSVC, VQC, FidelityQuantumKernel))


def test_project_circuit_components():
    feature_map = zz_feature_map(2, reps=2, entanglement="linear")
    ansatz = real_amplitudes(2, reps=3)
    assert feature_map.num_parameters == 2
    assert ansatz.num_parameters == 8
    bound = feature_map.assign_parameters([0.2, 0.7])
    overlap = bound.compose(bound.inverse())
    assert numpy.isclose(Statevector.from_instruction(overlap).probabilities()[0], 1.0)


def test_ideal_and_noisy_simulators():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure_all()
    ideal = StatevectorSampler(seed=42).run([circuit], shots=256).result()[0]
    counts = ideal.data.meas.get_counts()
    assert sum(counts.values()) == 256
    assert set(counts) <= {"00", "11"}

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ["cx"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.97, 0.03], [0.03, 0.97]]))
    simulator = AerSimulator(noise_model=noise)
    compiled = transpile(circuit, simulator, seed_transpiler=42)
    counts = simulator.run(compiled, shots=2048, seed_simulator=42).result().get_counts()
    assert sum(counts.values()) == 2048
    assert counts.get("01", 0) + counts.get("10", 0) > 0
