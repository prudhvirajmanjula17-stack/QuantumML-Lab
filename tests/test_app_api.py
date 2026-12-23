"""Contract and lifecycle tests for the local application adapter."""
import json
import time
import pytest
from fastapi.testclient import TestClient
from api.main import app
from api.jobs import JobManager
from api.schemas import ExperimentRequest
from api import artifacts

@pytest.fixture
def client(tmp_path):
    with TestClient(app, base_url="http://127.0.0.1") as c:
        app.state.jobs.close()
        app.state.jobs=JobManager(tmp_path/"jobs",timeout=90)
        yield c
        app.state.jobs.close()

def test_read_only_contracts(client):
    assert client.get("/health").json()["status"]=="ok"
    overview=client.get("/overview")
    assert overview.status_code==200
    data=overview.json()
    assert data["datasets"]==len(client.get("/datasets").json())==3
    assert data["models"]==len(client.get("/models").json())==5
    assert len(data["historical"])==30
    assert data["accounting"]["total_shots"]==data["accounting"]["primary"]["shots"]+data["accounting"]["optional"]["shots"]
    assert len(client.get("/benchmarks?dataset=wine&variant=optimized").json())==5
    assert client.get("/optimization?dataset=moons&model=vqc").status_code==200
    assert client.get("/optimization/trials?dataset=moons&model=vqc").json()
    assert client.get("/optimization/convergence?dataset=moons").json()["optimizer"]["history"]
    assert client.get("/noise?dataset=moons&model=qsvc").json()[0]["confusion_matrix"]
    assert client.get("/noise/sweeps").json()
    assert client.get("/noise/settings").json()["shots"]>0

@pytest.mark.parametrize("kind",["rbf","fidelity","projected","raw","normalized","psd"])
def test_saved_kernels(client,kind):
    response=client.get("/kernels",params={"dataset":"moons","kind":kind})
    assert response.status_code==200
    data=response.json()
    assert len(data["matrix"])==len(data["labels"])==len(data["eigenvalues"])
    assert all(len(row)==len(data["labels"]) for row in data["matrix"])
    assert "kta" in data["diagnostics"]
    assert client.get("/kernels",params={"dataset":"moons","kind":kind,"sorted_view":"false"}).status_code==200
    assert client.get("/kernels",params={"dataset":"moons","kind":kind,"seed":"7"}).status_code==200

def test_boundaries_and_circuits(client):
    boundary=client.get("/boundaries?dataset=circles&model=vqc").json()
    assert len(boundary["prediction"])==30
    wine=client.get("/boundaries?dataset=wine&model=vqc").json()
    assert wine["projection"] and len(wine["X"][0])==2 and "prediction" not in wine
    circuit=client.get("/circuits?dataset=moons&kind=feature&model=vqc").json()
    assert circuit["qubits"]==2 and circuit["gates"]
    image=client.get(circuit["image_url"])
    assert image.content.startswith(b"\x89PNG")
    assert client.get("/circuits?dataset=moons&kind=ansatz&model=qsvc").status_code==422

@pytest.mark.parametrize("kind,basis",[("fidelity","X"),("ansatz","X"),("vqc","X"),
                                      ("projection","X"),("projection","Y"),("projection","Z")])
def test_circuit_views(client,kind,basis):
    response=client.get("/circuits",params={"dataset":"moons","variant":"optimized","kind":kind,"basis":basis})
    assert response.status_code==200
    info=response.json()
    assert info["depth"]>0 and info["qubits"]==2 and info["gates"]
    image=client.get(info["image_url"]+"&download=true")
    assert image.status_code==200 and image.headers["content-disposition"].startswith("attachment")

@pytest.mark.parametrize("payload",[
    {"dataset":"missing","model":"linear"},
    {"dataset":"moons","model":"linear","variant":"custom","overrides":{"budget":30}},
    {"dataset":"moons","model":"qsvc","overrides":{"C":2}},
    {"dataset":"moons","model":"vqc","variant":"custom","overrides":{"budget":1000}},
    {"dataset":"moons","model":"linear","noise":{}},
    {"dataset":"moons","model":"qsvc","noise":{"size":"full"}},
    {"dataset":"moons","model":"qsvc","noise":{"shots":1}},
])
def test_validation(client,payload):
    assert client.post("/experiments",json=payload).status_code==422

def test_full_workload_can_be_estimated_before_confirmation(client):
    response=client.post("/experiments/estimate",json={"dataset":"wine","model":"qsvc","noise":{"size":"full"}})
    assert response.status_code==200
    assert response.json()["confirmation_required"]
    assert response.json()["simulated_circuits"]>0

def test_download_allowlist_and_missing(client,monkeypatch):
    files=client.get("/artifacts").json()
    assert files
    assert client.get("/artifacts/"+files[0]["id"]).status_code==200
    for name in ["unknown","..%2FREADME.md","%2Fetc%2Fpasswd"]:
        assert client.get("/artifacts/"+name).status_code==404
    monkeypatch.setattr(artifacts,"P7",artifacts.ROOT/"missing-test-artifact")
    assert client.get("/kernels?dataset=moons&kind=raw").status_code==404

def wait_job(client,ident):
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        job=client.get("/experiments/"+ident).json()
        if job["status"] not in ("queued","running"): return job
        time.sleep(.1)
    pytest.fail("Job did not finish")

@pytest.mark.parametrize("model",["linear","qsvc"])
def test_real_jobs(client,model):
    payload={"dataset":"moons","model":model}
    response=client.post("/experiments",json=payload)
    assert response.status_code==202
    ident=response.json()["id"]
    job=wait_job(client,ident)
    assert job["status"]=="completed",job
    result=job["result"]
    assert len(result["predictions"])==len(result["labels"])
    assert result["metrics"]["accuracy"]==sum(a==b for a,b in zip(result["predictions"],result["labels"]))/len(result["labels"])
    assert client.get("/experiments/"+ident+"/download").json()["metrics"]==result["metrics"]

def test_bounded_noise_demo(client):
    response=client.post("/experiments",json={"dataset":"moons","model":"qsvc",
        "noise":{"size":"demo","shots":128,"mode":"combined"}})
    job=wait_job(client,response.json()["id"])
    assert job["status"]=="completed",job
    assert job["result"]["simulated_circuits"]==12*12+6*12+6
    assert job["result"]["simulated_shots"]==job["result"]["simulated_circuits"]*128

def test_cancellation_and_concurrency(client):
    payload={"dataset":"wine","model":"vqc"}
    job=client.post("/experiments",json=payload).json()
    assert client.post("/experiments",json=payload).status_code==409
    assert client.post("/experiments/"+job["id"]+"/cancel",json={}).json()["status"]=="cancelled"
    assert client.get("/experiments/"+job["id"]+"/download").status_code==409
    assert client.get("/experiments/not-an-id").status_code==404
    assert client.post("/experiments/not-an-id/cancel",json={}).status_code==404

def test_failure_and_restart(tmp_path):
    manager=JobManager(tmp_path)
    req=ExperimentRequest(dataset="moons",model="linear")
    from api.schemas import Job
    j=Job(id="test",status="running",request=req,created_at=time.time())
    (tmp_path/j.id).mkdir()
    (tmp_path/j.id/"job.json").write_text(j.model_dump_json())
    restored=JobManager(tmp_path)
    assert restored.get("test").status=="failed"
    assert restored.get("test").error
