import csv
import json

import numpy as np

from quantumml_lab.classical.svm import train_svm
from quantumml_lab.data.data_loader import load_dataset
from quantumml_lab.experiments.storage import save_dataset, save_results


def test_result_files(tmp_path):
    dataset = load_dataset("moons")
    save_dataset(tmp_path / "dataset", dataset)
    result = train_svm(dataset, "linear")
    save_results(tmp_path, [result.metrics])
    metadata = json.loads((tmp_path / "dataset/metadata.json").read_text())
    indices = json.loads((tmp_path / "dataset/split_indices.json").read_text())
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    with np.load(tmp_path / "dataset/processed.npz") as saved:
        np.testing.assert_array_equal(saved["X_train"], dataset.X_train)
        np.testing.assert_array_equal(saved["test_indices"], indices["test"])
    assert metadata["dataset"] == "moons"
    assert metrics["runs"][0]["test_accuracy"] == result.metrics["test_accuracy"]
    assert "numpy" in metrics["dependency_versions"]
    with (tmp_path / "metrics.csv").open(newline="") as stream:
        assert next(csv.DictReader(stream))["model"] == "SVC_linear"
