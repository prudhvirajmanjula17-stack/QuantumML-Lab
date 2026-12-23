"""Bounded local CSV storage and train-only preprocessing."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .artifacts import ROOT

STORE = ROOT / "local_datasets"
MAX_BYTES = 1_048_576
MAX_ROWS = 1000
MAX_COLUMNS = 40


def parse_csv(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("CSV must be nonempty and at most 1 MiB")
    try:
        text = raw.decode("utf-8-sig")
        if any(ord(c) < 32 and c not in "\r\n\t" for c in text):
            raise ValueError("CSV contains unsupported control characters")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = [v.strip() for v in next(reader)]
        if not 2 <= len(header) <= MAX_COLUMNS or any(not v or len(v) > 120 for v in header):
            raise ValueError("Use 2–40 nonempty column names of at most 120 characters")
        if len(set(header)) != len(header):
            raise ValueError("Column names must be unique")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Row {len(rows)+2} has an incorrect column count")
            if len(rows) >= MAX_ROWS:
                raise ValueError("CSV exceeds the 1,000 row storage limit")
            if any(len(v) > 1000 for v in row):
                raise ValueError("CSV cells must be at most 1,000 characters")
            rows.append([v.strip() for v in row])
        if not rows:
            raise ValueError("CSV has no data rows")
        return header, rows
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError("Provide a valid UTF-8 CSV with a header") from exc


def number(value):
    try:
        n = float(value)
        return n if np.isfinite(n) else None
    except (ValueError, OverflowError):
        return None


def profile(header, rows):
    columns = []
    for i, name in enumerate(header):
        values = [r[i] for r in rows]
        nums = [number(v) for v in values if v]
        numeric = bool(nums) and all(v is not None for v in nums)
        columns.append(dict(name=name, missing=values.count(""), distinct=len(set(values)-{""}),
                            numeric=numeric, min=min(nums) if numeric else None,
                            max=max(nums) if numeric else None))
    return dict(columns=columns, rows=len(rows), dimensions=[len(rows), len(header)],
                preview=[dict(zip(header, r)) for r in rows[:8]])


def dataset_path(ident):
    if not re.fullmatch(r"[a-f0-9]{32}", ident):
        raise FileNotFoundError("Unknown dataset")
    path = STORE / ident
    if not (path / "data.csv").is_file():
        raise FileNotFoundError("Unknown dataset")
    return path


def store_dataset(raw, name):
    header, rows = parse_csv(raw)
    digest = hashlib.sha256(raw).hexdigest()
    STORE.mkdir(exist_ok=True)
    for existing in list_datasets():
        if existing["sha256"] == digest:
            return existing
    if sum(p.is_dir() for p in STORE.iterdir()) >= 50:
        raise ValueError("Local dataset storage limit reached (50 datasets)")
    ident = uuid4().hex
    path = STORE / ident
    path.mkdir()
    clean_name = re.sub(r"[^\w .()-]", "_", name.replace("\\", "/").split("/")[-1])[:120] or "dataset.csv"
    meta = dict(id=ident, name=clean_name, sha256=digest, **profile(header, rows))
    (path / "data.csv").write_bytes(raw)
    (path / "metadata.json").write_text(json.dumps(meta, allow_nan=False))
    return meta


def metadata(ident):
    return json.loads((dataset_path(ident) / "metadata.json").read_text())


def list_datasets():
    if not STORE.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(STORE.glob("*/metadata.json"))]


def prepare(selection):
    path = dataset_path(selection.dataset_id)
    raw = (path / "data.csv").read_bytes()
    meta = metadata(selection.dataset_id)
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("Dataset integrity check failed")
    header, rows = parse_csv(raw)
    if any(c not in header for c in [selection.target, *selection.features]):
        raise ValueError("Selected columns do not exist")
    if len(rows) > 200:
        raise ValueError("Experiments are limited to 200 rows; upload a smaller CSV")
    target = [r[header.index(selection.target)] for r in rows]
    labels = sorted(set(target))
    if "" in labels or len(labels) != 2:
        raise ValueError("Target must contain exactly two nonmissing classes")
    y = np.array([labels.index(v) for v in target])
    if len(rows) < 12 or np.bincount(y).min() < 4:
        raise ValueError("Use at least 12 rows and four samples per class")
    indices = [header.index(c) for c in selection.features]
    X = np.array([[number(r[i]) if r[i] else None for i in indices] for r in rows], dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Selected features must contain finite numeric values without missing entries")
    train, test = train_test_split(np.arange(len(y)), test_size=selection.test_fraction,
                                   stratify=y, random_state=selection.seed)
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise ValueError("Both splits must contain both classes; use more minority samples")
    if np.any(np.ptp(X[train], axis=0) == 0):
        raise ValueError("A selected feature is constant in the training split")
    standard = StandardScaler().fit(X[train])
    A, B = standard.transform(X[train]), standard.transform(X[test])
    pca = None
    if A.shape[1] > selection.qubits:
        pca = PCA(n_components=selection.qubits, svd_solver="full").fit(A)
        A, B = pca.transform(A), pca.transform(B)
    scale = MinMaxScaler(feature_range=(0, np.pi), clip=True).fit(A)
    clipped = int(np.sum((B < scale.data_min_) | (B > scale.data_max_)))
    A, B = scale.transform(A), scale.transform(B)
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("Selected values exceed supported numeric precision")
    details = dict(dataset_id=selection.dataset_id, sha256=meta["sha256"], name=meta["name"],
                   target=selection.target, features=selection.features, classes=labels,
                   dimensions=[len(y), len(indices)], train_indices=train.tolist(), test_indices=test.tolist(),
                   class_counts=np.bincount(y).tolist(), train_class_counts=np.bincount(y[train]).tolist(),
                   test_class_counts=np.bincount(y[test]).tolist(), qubits=selection.qubits,
                   preprocessing=dict(standard_mean=standard.mean_.tolist(), standard_scale=standard.scale_.tolist(),
                       pca_components=pca.components_.tolist() if pca else None,
                       explained_variance_ratio=pca.explained_variance_ratio_.tolist() if pca else None,
                       minmax_min=scale.data_min_.tolist(), minmax_max=scale.data_max_.tolist(),
                       test_values_clipped=clipped, range=[0, float(np.pi)]))
    return A, B, y[train], y[test], details
