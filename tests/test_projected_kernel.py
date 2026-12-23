"""Numerical contracts for local Pauli projections and projected kernels."""
import json
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC

from quantumml_lab.quantum.projected_kernel import (
    local_paulis, expectations, ProjectedFeatures, projected_rbf, kernel_diagnostics,
    feature_diagnostics,
)
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import save_results


def test_pauli_order_and_known_states():
    assert [p.to_label() for p in local_paulis(2)] == ["IX", "IY", "IZ", "XI", "YI", "ZI"]
    circuit = QuantumCircuit(2)
    circuit.x(1)
    circuit.h(0)
    circuit.s(0)
    np.testing.assert_allclose(expectations(Statevector.from_instruction(circuit), local_paulis(2)),
                               [0, 1, 0, 0, 0, -1], atol=1e-12)


@pytest.mark.parametrize("n", [2, 4])
def test_projection_dimensions_bounds_and_cache(n):
    extractor = ProjectedFeatures(n)
    X = np.linspace(.1, 2.8, 3*n).reshape(3, n)
    a = extractor.transform(X)
    b = extractor.transform(X)
    assert a.shape == (3, 3*n)
    assert np.max(np.abs(a)) <= 1 + 1e-9
    np.testing.assert_array_equal(a, b)
    assert extractor._project.cache_info().hits == 3
    with pytest.raises(ValueError):
        extractor.transform(np.zeros((2, n+1)))


def test_kernel_correctness_psd_and_prediction():
    z = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    K = projected_rbf(z, gamma=.5)
    assert K[0, 1] == pytest.approx(np.exp(-.5))
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(K), 1, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() >= -1e-10
    y = np.array([0, 1, 0, 1])
    d, e = kernel_diagnostics(K, y)
    assert d["entropy_effective_rank"] > 1 and len(e) == 4
    model = SVC(kernel="precomputed", C=10).fit(K, y)
    np.testing.assert_array_equal(model.predict(projected_rbf(z, z, .5)), y)
    assert feature_diagnostics(z)["max_absolute_off_diagonal_correlation"] == pytest.approx(0)
    with pytest.raises(ValueError):
        projected_rbf(z, gamma=-1)


@pytest.mark.parametrize("name", ["moons", "circles", "wine"])
def test_saved_split_consistency(name):
    data = load_snapshot(Path("results/phase2-seed-42"), name)
    with np.load(Path("results/phase3-seed-42") / name / "kernels_predictions.npz") as f:
        np.testing.assert_array_equal(data["train_indices"], f["train_indices"])
        np.testing.assert_array_equal(data["test_indices"], f["test_indices"])


def test_result_generation(tmp_path):
    save_results(tmp_path, [dict(dataset="test", accuracy=.5, parameters={"gamma": .5})])
    assert (tmp_path / "metrics.csv").is_file()
    assert json.loads((tmp_path / "metrics.json").read_text())["runs"][0]["accuracy"] == .5
