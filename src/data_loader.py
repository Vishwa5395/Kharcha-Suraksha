"""Memory-efficient chunked loader for preprocessed fraud datasets."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def count_csv_rows(file_path: Path | str) -> int:
    """Fast line count minus header without loading CSV into pandas."""
    path = Path(file_path)
    with open(path, "rb") as fh:
        line_count = sum(buf.count(b"\n") for buf in iter(lambda: fh.read(1024 * 1024), b""))
    return max(line_count - 1, 0)


def load_preprocessed_arrays(
    file_path: Path | str,
    target_col: str = "is_fraud",
    chunksize: int = 50000,
    feature_columns: list[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a preprocessed CSV into pre-allocated compact NumPy arrays (float32 / int8).

    Avoids holding a list of pandas DataFrames and calling `pd.concat`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {path}")

    header = pd.read_csv(path, nrows=0).columns.tolist()
    if target_col not in header:
        raise ValueError(f"Target column '{target_col}' missing from {path.name}")

    expected_features = [c for c in header if c != target_col]
    if feature_columns is not None and expected_features != feature_columns:
        raise ValueError(
            f"Feature schema mismatch in {path.name}: expected {len(feature_columns)} "
            f"columns matching training schema, got {len(expected_features)}."
        )

    n_rows = count_csv_rows(path)
    n_features = len(expected_features)

    X = np.empty((n_rows, n_features), dtype=np.float32)
    y = np.empty(n_rows, dtype=np.int8)

    dtype_map = {col: np.float32 for col in expected_features}
    dtype_map[target_col] = np.int8

    offset = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=dtype_map):
        m = len(chunk)
        X[offset : offset + m] = chunk[expected_features].to_numpy(dtype=np.float32, copy=False)
        y[offset : offset + m] = chunk[target_col].to_numpy(dtype=np.int8, copy=False)
        offset += m

    if offset != n_rows:
        X = X[:offset]
        y = y[:offset]

    gc.collect()
    return X, y, expected_features


def load_stratified_sample_from_csv(
    file_path: Path | str,
    target_col: str = "is_fraud",
    max_legit: int = 100_000,
    keep_all_fraud: bool = True,
    chunksize: int = 50000,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    """Stream a CSV and collect a stratified sample (useful for low-RAM checks)."""
    rng = np.random.default_rng(random_seed)
    path = Path(file_path)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    features = [c for c in header if c != target_col]
    dtype_map = {col: np.float32 for col in features}
    dtype_map[target_col] = np.int8

    total_rows = count_csv_rows(path)
    sample_prob = min(1.0, (max_legit * 1.05) / max(total_rows, 1))

    x_parts = []
    y_parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=dtype_map):
        labels = chunk[target_col].to_numpy(dtype=np.int8, copy=False)
        fraud_mask = labels == 1
        legit_mask = ~fraud_mask
        keep_legit = legit_mask & (rng.random(len(chunk)) < sample_prob)
        mask = (fraud_mask if keep_all_fraud else (fraud_mask & (rng.random(len(chunk)) < sample_prob))) | keep_legit
        if mask.any():
            x_parts.append(chunk.loc[mask, features].to_numpy(dtype=np.float32))
            y_parts.append(labels[mask])

    X = np.vstack(x_parts).astype(np.float32, copy=False)
    y = np.concatenate(y_parts).astype(np.int8, copy=False)
    del x_parts, y_parts
    gc.collect()
    return X, y, features
