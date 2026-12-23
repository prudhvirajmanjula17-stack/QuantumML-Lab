import numpy as np
import pytest

from quantumml_lab.classical.svm import classification_metrics, train_svm
from quantumml_lab.data.data_loader import DATASET_NAMES, load_dataset


@pytest.mark.parametrize("name", DATASET_NAMES)
@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_model_predictions(name, kernel):
    data = load_dataset(name)
    result = train_svm(data, kernel)
    assert result.test_predictions.shape == data.y_test.shape
    assert set(result.test_predictions) <= {0, 1}
    assert result.metrics["test_accuracy"] == np.mean(result.test_predictions == data.y_test)
    assert result.metrics["training_seconds"] >= 0
    assert result.metrics["inference_seconds_per_sample"] == (
        result.metrics["inference_seconds"] / len(data.y_test)
    )


def test_binary_metrics():
    scores = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert scores["accuracy"] == 0.75
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == 1
    assert scores["f1"] == pytest.approx(0.8)
    assert scores["confusion_matrix"] == [[1, 1], [0, 2]]


def test_undefined_precision_and_invalid_kernel():
    scores = classification_metrics(np.array([0, 1]), np.array([0, 0]))
    assert scores["precision"] == scores["recall"] == scores["f1"] == 0
    with pytest.raises(ValueError):
        train_svm(load_dataset("moons"), "poly")
