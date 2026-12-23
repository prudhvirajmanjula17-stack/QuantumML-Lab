import json
import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from scipy.optimize._numdiff import approx_derivative

from quantumml_lab.research.circuits import (analytic_zz_state, encode, fidelity, project,
                                               Variational)
from quantumml_lab.research.search_space import baseline, candidates, select
from quantumml_lab.research.models import FoldCache
from quantumml_lab.research.validation import folds, training_data, TrialStore
from quantumml_lab.data.preprocessing import make_preprocessor
from quantumml_lab.quantum.projected_kernel import ProjectedFeatures


@pytest.mark.parametrize("n", [2, 4])
def test_encoding_projection_and_gradient(n):
    X = np.random.default_rng(4).uniform(0, np.pi, (5, n))
    cfg = baseline("vqc")
    states = encode(X, cfg)
    assert abs(np.vdot(analytic_zz_state(X[0], 2), states[0]))**2 == pytest.approx(1)
    np.testing.assert_allclose(project(states, n, "xyz"), ProjectedFeatures(n).transform(X), atol=1e-12)
    model = Variational(states, n, cfg)
    w = np.random.default_rng(42).uniform(-2, 2, model.count)
    y = np.array([0,1,0,1,0])
    _, grad = model.loss_gradient(w, y)
    finite = approx_derivative(lambda a: model.loss_gradient(a, y)[0], w).ravel()
    np.testing.assert_allclose(grad, finite, atol=1e-6)


def test_fold_local_preprocessing_and_cache():
    X,y,ids = training_data(__import__("pathlib").Path("results/phase2-seed-42"), "wine")
    tr, va = folds(y, 73)[0]
    assert not set(ids[tr]) & set(ids[va])
    prep = make_preprocessor("wine").fit(X[tr])
    np.testing.assert_allclose(prep.named_steps["standardize"].mean_, X[tr].mean(axis=0))
    A, B = prep.transform(X[tr]), prep.transform(X[va])
    cache = FoldCache(A, B, ("wine", 0, "fold-local", 42))
    cfg = baseline("qsvc")
    K,L = cache.kernel("qsvc", cfg)
    K2,_ = cache.kernel("qsvc", {**cfg, "C": 10.})
    np.testing.assert_array_equal(K, K2)
    np.testing.assert_allclose(np.diag(K), 1, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-9
    assert L.shape == (len(va),len(tr))


def test_search_selection_and_checkpoint(tmp_path):
    assert candidates("qsvc",4) == candidates("qsvc",4)
    assert all(c["feature_reps"] > 0 for c in candidates("qsvc",4))
    rows = [dict(score=.7, config={"C": 10}, index=0), dict(score=.7, config={"C":1}, index=1)]
    assert select(rows, "qsvc")[0]["index"] == 1
    path = tmp_path/"trials.sqlite"
    store = TrialStore(path)
    store.put("abc", {"score": .5})
    assert TrialStore(path).get("abc") == {"score": .5}


def test_vqc_optimizer_integration():
    X = np.array([[.1,.2],[.3,.4],[2.,2.2],[2.5,2.7]])
    cfg = {**baseline("vqc"), "budget": 12}
    engine = Variational(encode(X, cfg), 2, cfg)
    w, log = engine.fit(np.array([0,0,1,1]), 42)
    assert log["objective_calls"] == len(log["history"])
    assert engine.predict(w).shape == (4,)
    assert np.isfinite(log["gradient_norm"])


@pytest.mark.parametrize("optimizer", ["SLSQP", "L-BFGS-B"])
def test_gradient_optimizer_and_alternative_ansatz(optimizer):
    X = np.array([[.2,.8],[.6,1.2],[1.8,2.2],[2.5,2.8]])
    cfg = {**baseline("vqc"), "ansatz": "su2", "ansatz_reps": 1,
           "optimizer": optimizer, "budget": 3, "readout": "first"}
    model = Variational(encode(X, cfg), 2, cfg)
    w = np.random.default_rng(8).normal(size=model.count)
    y = np.array([0,0,1,1])
    _, g = model.loss_gradient(w,y)
    fd = approx_derivative(lambda v: model.loss_gradient(v,y)[0],w).ravel()
    np.testing.assert_allclose(g,fd,atol=1e-6)
    _, log = model.fit(y,42)
    assert log["gradient_calls"] > 0


@pytest.mark.parametrize("kind", ["zz", "z", "pauli"])
def test_map_variants(kind):
    cfg = {**baseline("qsvc"), "map":kind, "feature_reps": 1}
    X = np.array([[.1,.5,.7,1.2],[1.2,.8,2.,2.5]])
    A = encode(X,cfg)
    K = fidelity(A,A)
    np.testing.assert_allclose(np.diag(K),1,atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-12


def test_training_reader_does_not_load_holdout(tmp_path):
    # Only the training IDs are needed from the saved snapshot.
    import shutil
    from pathlib import Path
    folder = tmp_path/"datasets"/"moons"
    folder.mkdir(parents=True)
    shutil.copy(Path("results/phase2-seed-42/datasets/moons/split_indices.json"), folder)
    X, y, ids = training_data(tmp_path, "moons")
    assert len(X) == len(y) == len(ids) == 90


@pytest.mark.parametrize("n,ansatz,readout", [(2,"su2","first"),(4,"su2","parity"),(4,"real","parity")])
def test_compiled_variational_simulation_matches_qiskit(n, ansatz, readout):
    from quantumml_lab.research.circuits import feature_circuit, ansatz_circuit
    from quantumml_lab.quantum.feature_maps import bind_features
    cfg = {**baseline("vqc"), "ansatz":ansatz, "readout":readout, "ansatz_reps":2}
    X = np.random.default_rng(2).uniform(0,np.pi,(3,n))
    states = encode(X,cfg)
    engine = Variational(states,n,cfg)
    w = np.random.default_rng(5).normal(size=engine.count)
    circuit = ansatz_circuit(n,cfg)
    expected = []
    for x in X:
        c = bind_features(feature_circuit(n,cfg),x).compose(
            circuit.assign_parameters(dict(zip(circuit.parameters,w))))
        probs = Statevector.from_instruction(c).probabilities()
        expected.append(sum(p for i,p in enumerate(probs)
                            if (i.bit_count()%2 if readout=="parity" else i&1)))
    np.testing.assert_allclose(engine.probabilities(w)[0],expected,atol=1e-12)


def test_evaluation_requires_frozen_configurations(tmp_path):
    from quantumml_lab.research.evaluation import evaluate
    with pytest.raises(FileNotFoundError):
        evaluate(tmp_path/"nonexistent",tmp_path)
