import numpy as np
import pytest
from sklearn.model_selection import train_test_split

import quantumml_lab.data.data_loader as loader


@pytest.mark.parametrize("name,raw_shape,train_shape,test_shape", [
    ("moons", (120, 2), (90, 2), (30, 2)),
    ("circles", (120, 2), (90, 2), (30, 2)),
    ("wine", (130, 13), (97, 4), (33, 4)),
])
def test_dataset_contract(name, raw_shape, train_shape, test_shape):
    raw, labels, ids = loader.load_raw_dataset(name)
    dataset = loader.load_dataset(name)
    assert raw.shape == raw_shape
    assert dataset.X_train.shape == train_shape
    assert dataset.X_test.shape == test_shape
    assert set(dataset.y_train) == set(dataset.y_test) == {0, 1}
    assert not set(dataset.train_indices) & set(dataset.test_indices)
    assert set(dataset.train_indices) | set(dataset.test_indices) == set(ids)
    for y in (dataset.y_train, dataset.y_test):
        assert abs(np.mean(y) - np.mean(labels)) < 0.04
    for X in (dataset.X_train, dataset.X_test):
        assert np.all(X >= 0) and np.all(X <= np.pi)
    assert np.allclose(dataset.X_train.min(axis=0), 0)
    assert np.allclose(dataset.X_train.max(axis=0), np.pi)


@pytest.mark.parametrize("name", loader.DATASET_NAMES)
def test_reproducibility(name):
    first, second = loader.load_dataset(name, 42), loader.load_dataset(name, 42)
    np.testing.assert_array_equal(first.train_indices, second.train_indices)
    np.testing.assert_array_equal(first.test_indices, second.test_indices)
    np.testing.assert_allclose(first.X_train, second.X_train)
    np.testing.assert_allclose(first.X_test, second.X_test)


@pytest.mark.parametrize("name", loader.DATASET_NAMES)
def test_held_out_extremes_do_not_change_fitted_preprocessing(name, monkeypatch):
    raw, labels, ids = loader.load_raw_dataset(name)
    _, test = train_test_split(np.arange(len(labels)), test_size=0.25, random_state=42, stratify=labels)
    original = loader.load_dataset(name)
    altered = raw.copy()
    altered[test] += 100000
    monkeypatch.setattr(loader, "load_raw_dataset", lambda name, seed: (altered, labels, ids))
    changed = loader.load_dataset(name)
    np.testing.assert_allclose(original.X_train, changed.X_train)
    np.testing.assert_array_equal(original.train_indices, changed.train_indices)
    assert changed.metadata["test_values_clipped"] > 0
    assert np.all(changed.X_test >= 0) and np.all(changed.X_test <= np.pi)
    if name == "wine":
        np.testing.assert_allclose(
            original.preprocessor.named_steps["pca"].components_,
            changed.preprocessor.named_steps["pca"].components_,
        )


def test_unknown_dataset():
    with pytest.raises(ValueError):
        loader.load_dataset("unknown")
