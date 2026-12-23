"""Release smoke coverage for every read-only API route and local security controls."""
import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.mark.parametrize("path", [
    "/health", "/overview", "/datasets", "/models", "/benchmarks?dataset=wine",
    "/optimization?dataset=moons&model=vqc", "/optimization/trials?dataset=moons&model=qsvc",
    "/optimization/convergence?dataset=moons", "/optimization/alignment?dataset=wine",
    "/noise?dataset=moons", "/noise/sweeps", "/noise/settings",
    "/kernels?dataset=moons&kind=fidelity", "/circuits?dataset=moons",
    "/circuits/image?dataset=moons", "/boundaries?dataset=circles&model=rbf",
    "/experiments", "/artifacts", "/custom/datasets", "/openapi.json", "/docs",
])
def test_read_routes(path):
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get(path).status_code == 200


def test_local_host_and_origin_guards():
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/health", headers={"host": "untrusted.example"}).status_code == 400
        assert client.post("/experiments/not-real/cancel", headers={"origin": "https://untrusted.example"}).status_code == 403
        assert client.post("/experiments/not-real/cancel", headers={"origin": "null"}).status_code == 403
        assert client.post("/experiments/not-real/cancel", headers={"origin": "http://127.0.0.1:3000"}).status_code == 404
        assert client.get("/custom/datasets/..%2F..%2Fetc").status_code == 404
