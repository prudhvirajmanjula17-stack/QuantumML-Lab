import numpy as np
import pytest

from quantumml_lab.data.data_loader import DATASET_NAMES, load_dataset
from quantumml_lab.experiments.phase3 import load_snapshot, save_kernel_artifact
from quantumml_lab.experiments.storage import save_dataset


@pytest.mark.parametrize("name", DATASET_NAMES)
def test_snapshot_and_artifact_roundtrip(tmp_path, name):
    dataset = load_dataset(name, 42)
    save_dataset(tmp_path / "datasets" / name, dataset)
    snapshot = load_snapshot(tmp_path, name)
    for key in ("X_train", "X_test", "y_train", "y_test", "train_indices", "test_indices"):
        np.testing.assert_array_equal(snapshot[key], getattr(dataset, key))
    K = np.eye(len(dataset.y_train))
    Kt = np.zeros((len(dataset.y_test), len(dataset.y_train)))
    save_kernel_artifact(tmp_path / "output", snapshot, K, Kt, K, Kt, dataset.y_train, dataset.y_test)
    with np.load(tmp_path / "output/kernels_predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["K_train"], K)
        np.testing.assert_array_equal(archive["test_indices"], dataset.test_indices)
