"""Reusable preprocessing transformer matching Step 2.14 and Step 2.15 contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


class FraudPreprocessor:
    """Applies the exact saved Step 2.14 + Step 2.15 transformation for inference."""

    def __init__(self, schema_path: Path | str, artifacts_path: Path | str):
        self.schema_path = Path(schema_path)
        self.artifacts_path = Path(artifacts_path)

        with open(self.schema_path, "r", encoding="utf-8") as fh:
            self.schema: dict[str, Any] = json.load(fh)

        self.artifacts: dict[str, Any] = joblib.load(self.artifacts_path)

        self.continuous_features: list[str] = list(self.artifacts["continuous_features"])
        self.binary_features: list[str] = list(self.artifacts["binary_features"])
        self.missing_features: list[str] = list(self.artifacts["missing_features"])
        self.feature_columns: list[str] = list(self.artifacts["feature_columns"])
        self.dropped_features: list[str] = list(self.artifacts["dropped_features"])
        self.target_col: str = self.artifacts["target_column"]

        self.continuous_imputer = self.artifacts["continuous_imputer"]
        self.binary_imputer = self.artifacts["binary_imputer"]
        self.robust_scaler = self.artifacts["robust_scaler"]

        self.category_mapping: dict[str, str] = dict(self.schema["category_mapping"])
        self.category_values: set[str] = set(self.schema["category_values"])

        self.output_feature_names: list[str] = (
            self.feature_columns + [f"{col}__was_missing" for col in self.missing_features]
        )

    def _encode_category_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode raw `category` column using training-only mapping."""
        encoded = pd.DataFrame(index=np.arange(len(df)))
        if "category" not in df.columns:
            # If already encoded, copy through expected columns
            for col in [*self.category_mapping.values(), "category__missing", "category__unknown"]:
                if col in df.columns:
                    encoded[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.int8).to_numpy()
                else:
                    encoded[col] = np.zeros(len(df), dtype=np.int8)
            return encoded

        categories = df["category"].astype("string")
        for orig_val, out_col in self.category_mapping.items():
            encoded[out_col] = categories.eq(orig_val).fillna(False).astype(np.int8).to_numpy()

        encoded["category__missing"] = categories.isna().astype(np.int8).to_numpy()
        encoded["category__unknown"] = (
            categories.notna() & ~categories.isin(self.category_values)
        ).astype(np.int8).to_numpy()
        return encoded

    def transform_raw_features(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame of engineered raw features into the 84-col float32 matrix.

        Never touches `is_fraud` if present. Uses positional NumPy arrays to avoid index alignment bugs.
        """
        work = df.reset_index(drop=True)
        n = len(work)

        # Build the 60 pre-imputation feature columns in exact order
        cat_encoded = self._encode_category_columns(work)
        pre_dict: dict[str, np.ndarray] = {}

        for col in self.feature_columns:
            if col in cat_encoded.columns and col not in work.columns:
                pre_dict[col] = cat_encoded[col].to_numpy(dtype=np.float64)
            elif col in work.columns:
                pre_dict[col] = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                pre_dict[col] = np.full(n, np.nan, dtype=np.float64)

        pre_df = pd.DataFrame(pre_dict)

        # 1. Impute & scale continuous features
        out_cols: dict[str, np.ndarray] = {}
        if self.continuous_features:
            cont_imp = self.continuous_imputer.transform(pre_df[self.continuous_features])
            cont_scaled = self.robust_scaler.transform(cont_imp)
            for idx, col in enumerate(self.continuous_features):
                out_cols[col] = cont_scaled[:, idx].astype(np.float32)

        # 2. Impute binary features without scaling
        if self.binary_features:
            bin_imp = self.binary_imputer.transform(pre_df[self.binary_features])
            for idx, col in enumerate(self.binary_features):
                out_cols[col] = bin_imp[:, idx].astype(np.float32)

        # 3. Restore feature ordering + append missingness indicators
        ordered_arrays = [out_cols[col] for col in self.feature_columns]
        for col in self.missing_features:
            ordered_arrays.append(np.isnan(pre_df[col].to_numpy(dtype=np.float64)).astype(np.float32))

        X = np.column_stack(ordered_arrays).astype(np.float32, copy=False)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite values produced during preprocessing transform.")
        return X

    def get_feature_names(self) -> list[str]:
        return list(self.output_feature_names)
