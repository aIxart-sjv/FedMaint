"""Single versioned feature contract for FedMaint (UCI AI4I 2020)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

TRANSFORM_VERSION = "ai4i-fixed-v1"
ID_COLUMN = "UDI"
PRODUCT_ID_COLUMN = "Product ID"
TYPE_COLUMN = "Type"
TARGET_COLUMN = "Machine failure"
FAILURE_FLAG_COLUMNS: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Definition of one ordered model input feature and its fixed scaling constants."""

    csv_column: str
    api_key: str
    unit: str
    center: float
    scale: float

    def to_dict(self) -> dict[str, str | float]:
        return {
            "csv_column": self.csv_column,
            "api_key": self.api_key,
            "unit": self.unit,
            "center": self.center,
            "scale": self.scale,
        }


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        csv_column="Air temperature [K]",
        api_key="air_temperature",
        unit="K",
        center=300.0,
        scale=5.0,
    ),
    FeatureSpec(
        csv_column="Process temperature [K]",
        api_key="process_temperature",
        unit="K",
        center=310.0,
        scale=5.0,
    ),
    FeatureSpec(
        csv_column="Rotational speed [rpm]",
        api_key="rotational_speed",
        unit="rpm",
        center=1500.0,
        scale=500.0,
    ),
    FeatureSpec(
        csv_column="Torque [Nm]",
        api_key="torque",
        unit="Nm",
        center=40.0,
        scale=20.0,
    ),
    FeatureSpec(
        csv_column="Tool wear [min]",
        api_key="tool_wear",
        unit="min",
        center=100.0,
        scale=100.0,
    ),
)

CSV_FEATURE_COLUMNS: tuple[str, ...] = tuple(spec.csv_column for spec in FEATURE_SPECS)
API_FEATURE_KEYS: tuple[str, ...] = tuple(spec.api_key for spec in FEATURE_SPECS)
EXCLUDED_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    PRODUCT_ID_COLUMN,
    TYPE_COLUMN,
    *FAILURE_FLAG_COLUMNS,
)
EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    PRODUCT_ID_COLUMN,
    TYPE_COLUMN,
    *CSV_FEATURE_COLUMNS,
    TARGET_COLUMN,
    *FAILURE_FLAG_COLUMNS,
)


def transform_feature_vector(values: Sequence[float]) -> np.ndarray:
    """Apply the fixed engineering constants to one ordered 5-sensor vector."""
    if len(values) != len(FEATURE_SPECS):
        raise ValueError(
            f"Expected {len(FEATURE_SPECS)} features in order {API_FEATURE_KEYS}, "
            f"got {len(values)}."
        )

    out = np.empty(len(FEATURE_SPECS), dtype=np.float32)
    for idx, (raw, spec) in enumerate(zip(values, FEATURE_SPECS, strict=True)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for {spec.api_key}: {raw!r}")
        out[idx] = np.float32((val - spec.center) / spec.scale)
    return out


def transform_feature_matrix(matrix: np.ndarray) -> np.ndarray:
    """Apply the fixed engineering constants to a 2D array of shape (n_samples, 5)."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(FEATURE_SPECS):
        raise ValueError(
            f"Expected shape (n_samples, {len(FEATURE_SPECS)}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature matrix contains non-finite values.")

    centers = np.array([spec.center for spec in FEATURE_SPECS], dtype=np.float64)
    scales = np.array([spec.scale for spec in FEATURE_SPECS], dtype=np.float64)
    return ((arr - centers) / scales).astype(np.float32)


def feature_contract_summary() -> dict[str, object]:
    """Return a JSON-serializable description of the versioned feature contract."""
    return {
        "transform_version": TRANSFORM_VERSION,
        "target_column": TARGET_COLUMN,
        "id_column": ID_COLUMN,
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "features": [spec.to_dict() for spec in FEATURE_SPECS],
    }
