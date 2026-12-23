"""Train-fitted transformations shared by classical and quantum models."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def make_preprocessor(dataset_name: str, seed: int = 42) -> Pipeline:
    """Build an unfitted pipeline. Held-out angle values are clipped to [0, pi]."""
    steps = []
    if dataset_name == "wine":
        steps.extend([
            ("standardize", StandardScaler()),
            ("pca", PCA(n_components=4, svd_solver="full", random_state=seed)),
        ])
    elif dataset_name not in {"moons", "circles"}:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    steps.append(("angles", MinMaxScaler(feature_range=(0, np.pi), clip=True)))
    return Pipeline(steps)


def count_clipped_values(preprocessor: Pipeline, raw: np.ndarray) -> int:
    """Count out-of-training-range values before the final scaler clips them."""
    features = raw
    for _, step in preprocessor.steps[:-1]:
        features = step.transform(features)
    scaler = preprocessor.named_steps["angles"]
    return int(np.count_nonzero((features < scaler.data_min_) | (features > scaler.data_max_)))
