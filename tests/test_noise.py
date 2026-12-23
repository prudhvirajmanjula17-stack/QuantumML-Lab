import sqlite3
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quantumml_lab.quantum.noise import (
    NoiseConfig, noise_model, compiled, AerBatches, kernel_template, projection_template,
    normalize_kernel, psd_repair, mitigation_variants, count_probabilities,
)
from quantumml_lab.research.search_space import baseline
from quantumml_lab.research.circuits import encode, project
from quantumml_lab.experiments.phase7 import projected_values, evaluate_vqc


def test_noise_attachment_and_readout():
    model=noise_model(NoiseConfig())
    assert "cx" in model.noise_instructions and "measure" in model.noise_instructions
    q=QuantumCircuit(2);q.x(0);q.cx(0,1);q.measure_all()
    c=compiled(q)
    assert c.count_ops()["cx"]==1
    engine=AerBatches(NoiseConfig(mode="readout",readout=1.,shots=256))
    p=engine.run(c,(),np.empty((1,0)),["readout-test"])[0]
    assert p[0]==1
    with pytest.raises(ValueError):NoiseConfig(shots=0)


def test_measured_self_and_cache_resume(tmp_path):
    cfg=NoiseConfig(shots=256)
    db=sqlite3.connect(tmp_path/"cache.sqlite")
    c,a,b=kernel_template(2,baseline("qsvc"))
    values=np.array([[.3,.7,.3,.7],[.5,1.,1.2,.1]])
    first=AerBatches(cfg,db).run(c,a+b,values,["test"])
    assert 0<first[0,0]<1
    c,a,b=kernel_template(2,baseline("qsvc"))
    engine=AerBatches(cfg,db)
    second=engine.run(c,a+b,values,["test"])
    np.testing.assert_array_equal(first,second)
    assert engine.executed==0 and engine.cached==2
    changed=AerBatches(NoiseConfig(shots=256,seed=7),db)
    changed.run(c,a+b,values,["test"])
    assert changed.executed==2
    db.close()


def test_normalization_and_psd_extension():
    raw=np.array([[.8,.9],[.7,.9]])
    cross=np.array([[.4,.5]])
    d=np.array([.6])
    variants=mitigation_variants(raw,cross,d)
    np.testing.assert_allclose(variants["normalized"][0].diagonal(),1)
    np.testing.assert_allclose(variants["normalized"][1],cross/np.sqrt(d[:,None]*raw.diagonal()[None,:]))
    K,L=psd_repair(np.array([[1,2],[2,1]]),np.array([[.2,.3]]))
    assert np.linalg.eigvalsh(K).min()>-1e-10
    np.testing.assert_allclose(psd_repair(np.array([[1,2],[2,1]]),np.array([[1,2],[2,1]]))[1],K)
    with pytest.raises(ValueError): normalize_kernel(cross,[0],raw.diagonal())


def test_projected_measurement_and_vqc_probabilities():
    X=np.array([[.2,.8],[1.3,2.1],[.9,1.1]])
    cfg=baseline("pqk")
    engine=AerBatches(NoiseConfig(mode="shots",shots=2048))
    A,B,_=projected_values(X[:2],X[2:],cfg,engine,["projection"])
    np.testing.assert_allclose(np.vstack((A,B)),project(encode(X,cfg),2,"xyz"),atol=.09)
    vc=baseline("vqc")
    arrays,_=evaluate_vqc(X[:2],X[1:],np.array([0,1]),np.array([0,1]),vc,np.zeros(8),
                          AerBatches(NoiseConfig()),["vqc"])
    np.testing.assert_allclose(arrays["probabilities"].sum(axis=1),1)
    assert np.all(arrays["probabilities"]>=0)


def test_gate_noise_and_independent_shot_reproducibility():
    q=QuantumCircuit(2);q.h(0);q.cx(0,1);q.measure_all()
    c=compiled(q)
    values=np.empty((1,0))
    ideal=AerBatches(NoiseConfig(mode="shots",shots=4096)).run(c,(),values,["bell"])
    repeat=AerBatches(NoiseConfig(mode="shots",shots=4096)).run(c,(),values,["bell"])
    noisy=AerBatches(NoiseConfig(mode="gate",cx=1.,shots=4096)).run(c,(),values,["bell"])
    np.testing.assert_array_equal(ideal,repeat)
    assert ideal[0,1]+ideal[0,2]==0
    assert .4 < noisy[0,1]+noisy[0,2] < .6


def test_kernel_result_generation():
    from quantumml_lab.experiments.phase7 import evaluate_kernel
    X=np.array([[.1,.3],[.3,.5],[2.,2.2],[2.5,2.7]])
    T=np.array([[.2,.4],[2.2,2.4]])
    arrays,metrics=evaluate_kernel(X,T,np.array([0,0,1,1]),np.array([0,1]),
                                  baseline("qsvc"),AerBatches(NoiseConfig(shots=256)),["test"])
    assert arrays["raw"].shape==(4,4)
    assert arrays["psd_cross"].shape==(2,4)
    np.testing.assert_allclose(np.diag(arrays["normalized_train"]),1)
    assert set(metrics["mitigation"])=={"raw","symmetric","normalized","psd"}


def test_transpiler_seed_is_forwarded(monkeypatch):
    import quantumml_lab.quantum.noise as noise
    seen=[]
    original=noise.compiled
    def record(circuit,seed=42):
        seen.append(seed)
        return original(circuit,seed)
    monkeypatch.setattr(noise,"compiled",record)
    cfg=baseline("qsvc")
    noise.kernel_template(2,cfg,17)
    noise.projection_template(2,cfg,"X",17)
    noise.vqc_template(2,baseline("vqc"),np.zeros(8),17)
    assert seen==[17,17,17]
