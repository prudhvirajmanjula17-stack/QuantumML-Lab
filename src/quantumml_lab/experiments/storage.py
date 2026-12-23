"""Portable result and dataset artifact writers."""

import csv
import json
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np

from quantumml_lab.data.data_loader import PreparedDataset

PACKAGES = (
    "qiskit", "qiskit-aer", "qiskit-machine-learning", "scikit-learn",
    "numpy", "pandas", "matplotlib", "pytest",
)


def dependency_versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}}


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_dataset(directory: Path, dataset: PreparedDataset) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metadata.json", dataset.metadata)
    write_json(directory / "split_indices.json", {
        "train": dataset.train_indices.tolist(), "test": dataset.test_indices.tolist(),
        "index_basis": "zero-based original dataset row",
    })
    np.savez_compressed(
        directory / "processed.npz", X_train=dataset.X_train, X_test=dataset.X_test,
        y_train=dataset.y_train, y_test=dataset.y_test,
        train_indices=dataset.train_indices, test_indices=dataset.test_indices,
    )


def save_results(directory: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("At least one result is required")
    directory.mkdir(parents=True, exist_ok=True)
    versions = dependency_versions()
    write_json(directory / "metrics.json", {"dependency_versions": versions, "runs": rows})
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], "dependency_versions"])
        writer.writeheader()
        for row in rows:
            flat = {k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()}
            writer.writerow({**flat, "dependency_versions": json.dumps(versions, sort_keys=True)})
