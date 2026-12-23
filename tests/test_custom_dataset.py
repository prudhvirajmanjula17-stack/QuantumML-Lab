"""CSV validation, train-only transforms and real custom model integration."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import StandardScaler

from api import custom_data
from api.custom_engine import execute_custom, validate_workload
from api.main import app
from api.schemas import CustomSelection, CustomExperimentRequest

DEMO = Path(__file__).parent / "fixtures/custom_demo.csv"


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_data, "STORE", tmp_path / "datasets")
    return custom_data.store_dataset(DEMO.read_bytes(), "demo.csv")


def selection(dataset, **changes):
    return CustomSelection(**dict(dataset_id=dataset["id"], target="class",
        features=["measurement_a", "measurement_b", "measurement_c"], **changes))


@pytest.mark.parametrize("raw", [
    b"", b"a,a\n1,2\n", b"a,b\n1\n", b"a,b\n1,\xff\n",
    b"a,b\n1,\x00\n", b"a,b\n", b"a,\n1,2\n",
])
def test_invalid_csv(raw):
    with pytest.raises(ValueError):
        custom_data.parse_csv(raw)


def test_duplicate_upload_reuses_storage(dataset):
    repeated = custom_data.store_dataset(DEMO.read_bytes(), "another-name.csv")
    assert repeated["id"] == dataset["id"]


def test_training_only_preprocessing(dataset):
    req = selection(dataset)
    A, B, y, yt, meta = custom_data.prepare(req)
    assert A.shape == (30, 2) and B.shape == (10, 2)
    assert set(y) == set(yt) == {0, 1}
    assert not set(meta["train_indices"]) & set(meta["test_indices"])
    assert meta["train_class_counts"] == [15, 15]
    _, raw = custom_data.parse_csv(DEMO.read_bytes())
    X = np.array([[float(v) for v in row[:3]] for row in raw])
    expected = StandardScaler().fit(X[meta["train_indices"]])
    np.testing.assert_allclose(meta["preprocessing"]["standard_mean"], expected.mean_)
    assert np.all(A >= -1e-10) and np.all(A <= np.pi + 1e-10)
    assert np.all(B >= 0) and np.all(B <= np.pi)
    np.testing.assert_array_equal(A, custom_data.prepare(req)[0])


def test_held_out_outlier_does_not_change_fit(dataset):
    req = selection(dataset)
    before = custom_data.prepare(req)[-1]
    path = custom_data.dataset_path(dataset["id"])
    header, rows = custom_data.parse_csv((path / "data.csv").read_bytes())
    rows[before["test_indices"][0]][0] = "100000"
    import csv, io, hashlib
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    writer.writerows(rows)
    raw = out.getvalue().encode()
    (path / "data.csv").write_bytes(raw)
    meta = json.loads((path / "metadata.json").read_text())
    meta["sha256"] = hashlib.sha256(raw).hexdigest()
    (path / "metadata.json").write_text(json.dumps(meta))
    after = custom_data.prepare(req)[-1]
    for key in ("standard_mean", "standard_scale", "pca_components", "minmax_min", "minmax_max"):
        np.testing.assert_allclose(before["preprocessing"][key], after["preprocessing"][key])
    assert after["preprocessing"]["test_values_clipped"] > 0


def test_validation_and_integrity(dataset):
    req = selection(dataset)
    with pytest.raises(ValueError):
        CustomSelection(**{**req.model_dump(), "features": ["class", "measurement_a"]})
    with pytest.raises(ValueError, match="do not exist"):
        custom_data.prepare(req.model_copy(update={"target": "unknown"}))
    with pytest.raises(FileNotFoundError):
        custom_data.dataset_path("../../etc")
    path = custom_data.dataset_path(dataset["id"])
    (path / "data.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        custom_data.prepare(req)


@pytest.mark.parametrize("bad", ["missing", "infinite", "multiclass"])
def test_invalid_selected_values(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(custom_data, "STORE", tmp_path / "datasets")
    raw = DEMO.read_text().splitlines()
    cells = raw[1].split(",")
    if bad == "missing":
        cells[0] = ""
    elif bad == "infinite":
        cells[0] = "inf"
    else:
        cells[-1] = "third"
    raw[1] = ",".join(cells)
    ds = custom_data.store_dataset(("\n".join(raw)+"\n").encode(), "invalid.csv")
    with pytest.raises(ValueError):
        custom_data.prepare(selection(ds))


def test_real_all_model_results(dataset, tmp_path):
    req = CustomExperimentRequest(**selection(dataset).model_dump(),
        models=["linear", "rbf", "qsvc", "vqc", "pqk"], confirm_quantum=True)
    execute_custom(req.model_dump(), tmp_path)
    result = json.loads((tmp_path / "result.json").read_text())
    plots = json.loads((tmp_path / "visuals.json").read_text())
    assert len(result["rows"]) == 5
    for row in result["rows"]:
        assert len(row["predictions"]) == len(result["labels"])
        assert 0 <= row["metrics"]["accuracy"] <= 1
        assert sum(map(sum, row["metrics"]["confusion_matrix"])) == len(result["labels"])
        assert "boundary" in plots["models"][row["model"]]
    assert "kernel" in plots["models"]["qsvc"] and "kernel" in plots["models"]["pqk"]


def test_workload_confirmation(dataset):
    req = CustomExperimentRequest(**selection(dataset).model_dump(), models=["qsvc"])
    with pytest.raises(ValueError, match="Confirm"):
        validate_workload(req)


def test_upload_and_validation_api(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_data, "STORE", tmp_path / "datasets")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.post("/custom/datasets", content=b"a,b", headers={"content-type":"application/json"}).status_code == 415
        assert client.post("/custom/datasets", content=b"x" * (custom_data.MAX_BYTES+1), headers={"content-type":"text/csv"}).status_code == 413
        response = client.post("/custom/datasets?name=demo.csv", content=DEMO.read_bytes(), headers={"content-type":"text/csv"})
        assert response.status_code == 201
        ds = response.json()
        assert client.get("/custom/datasets/"+ds["id"]).json()["sha256"] == ds["sha256"]
        assert client.post("/custom/validate", json=selection(ds).model_dump()).status_code == 200
        assert client.get("/custom/datasets/not-an-id").status_code == 404


def test_four_qubit_projection_and_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_data, "STORE", tmp_path / "datasets")
    _, rows = custom_data.parse_csv(DEMO.read_bytes())
    import csv, io
    def make_csv(n):
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["a", "b", "c", "d", "e", "class"])
        for i in range(n):
            r = rows[i % len(rows)]
            writer.writerow([*r[:3], (i * 7) % 13, (i * 11) % 17, r[3]])
        return out.getvalue().encode()
    ds = custom_data.store_dataset(make_csv(40), "four.csv")
    req = CustomExperimentRequest(dataset_id=ds["id"], target="class",
        features=["a", "b", "c", "d", "e"], qubits=4, models=["qsvc"], confirm_quantum=True)
    A, B, _, _, details = validate_workload(req)
    assert A.shape == (30, 4) and B.shape == (10, 4)
    assert len(details["preprocessing"]["pca_components"]) == 4
    folder = tmp_path / "output"
    folder.mkdir()
    execute_custom(req.model_dump(), folder)
    plots = json.loads((folder / "visuals.json").read_text())
    assert "boundary" not in plots["models"]["qsvc"]
    assert "kernel" in plots["models"]["qsvc"]
    large = custom_data.store_dataset(make_csv(80), "large.csv")
    with pytest.raises(ValueError, match="64 total rows"):
        validate_workload(req.model_copy(update={"dataset_id": large["id"]}))
