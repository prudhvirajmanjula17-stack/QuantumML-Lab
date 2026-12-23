"""Classical SVM baselines and binary classification measurements."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.svm import SVC

from quantumml_lab.data.data_loader import PreparedDataset


@dataclass
class BaselineResult:
    model: SVC
    metrics: dict
    test_predictions: np.ndarray


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary metrics use class 1 as positive and return zero for undefined ratios."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def train_svm(dataset: PreparedDataset, kernel: str) -> BaselineResult:
    """Fit fixed SVC settings and time a single held-out batch prediction."""
    if kernel not in {"linear", "rbf"}:
        raise ValueError("kernel must be linear or rbf")
    model = SVC(kernel=kernel, C=1.0, gamma="scale", random_state=dataset.seed)
    start = perf_counter()
    model.fit(dataset.X_train, dataset.y_train)
    training_seconds = perf_counter() - start
    start = perf_counter()
    predictions = model.predict(dataset.X_test)
    inference_seconds = perf_counter() - start
    train_accuracy = accuracy_score(dataset.y_train, model.predict(dataset.X_train))
    metrics = {
        "dataset": dataset.name,
        "seed": dataset.seed,
        "model": f"SVC_{kernel}",
        "hyperparameters": model.get_params(),
        "train_samples": len(dataset.y_train),
        "test_samples": len(dataset.y_test),
        "features": dataset.X_train.shape[1],
        "train_accuracy": float(train_accuracy),
        "test_accuracy": None,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "inference_seconds_per_sample": inference_seconds / len(dataset.y_test),
    }
    scores = classification_metrics(dataset.y_test, predictions)
    metrics["test_accuracy"] = scores.pop("accuracy")
    metrics.update(scores)
    return BaselineResult(model, metrics, predictions)
