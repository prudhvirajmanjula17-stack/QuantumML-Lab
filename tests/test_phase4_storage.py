import json
import numpy as np

from quantumml_lab.data.data_loader import load_dataset
from quantumml_lab.experiments.phase4 import save_vqc_run
from quantumml_lab.experiments.phase3 import load_snapshot
from quantumml_lab.experiments.storage import save_dataset
from quantumml_lab.quantum.vqc_clf import train_vqc


def test_saved_split_and_vqc_artifacts(tmp_path):
    dataset = load_dataset("moons")
    save_dataset(tmp_path / "source/datasets/moons", dataset)
    data = load_snapshot(tmp_path / "source", "moons")
    run = train_vqc(data["X_train"][:4], data["y_train"][:4],
                    data["X_test"][:2], data["y_test"][:2], maxiter=12)
    save_vqc_run(tmp_path / "output", run, data, "moons")
    summary = json.loads((tmp_path / "output/summary.json").read_text())
    assert summary["split_seed"] == 42
    with np.load(tmp_path / "output/run.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["train_indices"], dataset.train_indices)
        np.testing.assert_array_equal(archive["test_indices"], dataset.test_indices)
        np.testing.assert_allclose(archive["objective_loss"], run.history_loss)
        np.testing.assert_allclose(archive["test_probabilities"], run.test_probabilities)
