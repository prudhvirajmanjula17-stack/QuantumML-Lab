"""Deterministic datasets with shared, train-fitted preprocessing."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.datasets import load_wine, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocessing import count_clipped_values, make_preprocessor

DATASET_NAMES = ("moons", "circles", "wine")
DATASET_PARAMETERS = {
    "moons": {"generator": "make_moons", "n_samples": 120, "noise": 0.15},
    "circles": {"generator": "make_circles", "n_samples": 120, "noise": 0.10, "factor": 0.5},
    "wine": {"loader": "load_wine", "classes": [0, 1], "pca_components": 4},
}


@dataclass
class PreparedDataset:
    name: str
    seed: int
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    preprocessor: Pipeline
    metadata: dict[str, Any]


def load_raw_dataset(name: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return features, labels and original row IDs before splitting."""
    if name == "moons":
        X, y = make_moons(n_samples=120, noise=0.15, random_state=seed)
    elif name == "circles":
        X, y = make_circles(n_samples=120, noise=0.10, factor=0.5, random_state=seed)
    elif name == "wine":
        wine = load_wine()
        indices = np.flatnonzero(np.isin(wine.target, [0, 1]))
        return wine.data[indices], wine.target[indices], indices
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return X, y, np.arange(len(y))


def load_dataset(name: str, seed: int = 42) -> PreparedDataset:
    """Split before fitting any transform. Indices refer to original dataset rows."""
    raw, labels, original_indices = load_raw_dataset(name, seed)
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.25, random_state=seed, stratify=labels
    )
    preprocessor = make_preprocessor(name, seed)
    X_train = preprocessor.fit_transform(raw[train])
    X_test = preprocessor.transform(raw[test])
    y_train, y_test = labels[train], labels[test]
    metadata = {
        "dataset": name,
        "seed": seed,
        "dataset_parameters": DATASET_PARAMETERS[name],
        "raw_shape": list(raw.shape),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "train_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "test_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "feature_range": [0.0, float(np.pi)],
        "test_clipping": True,
        "test_values_clipped": count_clipped_values(preprocessor, raw[test]),
        "split": "stratified 75/25",
        "preprocessing": (
            ["StandardScaler", "PCA(n_components=4, svd_solver=full)", "MinMaxScaler(clip=True)"]
            if name == "wine" else ["MinMaxScaler(clip=True)"]
        ),
    }
    if name == "wine":
        metadata["pca_explained_variance_ratio"] = (
            preprocessor.named_steps["pca"].explained_variance_ratio_.tolist()
        )
    return PreparedDataset(
        name, seed, X_train, X_test, y_train, y_test,
        original_indices[train], original_indices[test], preprocessor, metadata,
    )
