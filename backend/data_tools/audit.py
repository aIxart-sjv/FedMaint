"""Pre-transform validation and statistical audit of raw UCI AI4I 2020 bytes."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.data_tools.exceptions import DataAuditError, SchemaDriftError
from backend.ml.features import (
    CSV_FEATURE_COLUMNS,
    EXPECTED_RAW_COLUMNS,
    FAILURE_FLAG_COLUMNS,
    FEATURE_SPECS,
    ID_COLUMN,
    PRODUCT_ID_COLUMN,
    TARGET_COLUMN,
    TYPE_COLUMN,
)

EXPECTED_ROW_COUNT = 10_000


@dataclass(frozen=True, slots=True)
class ParsedDataset:
    """Validated raw records sorted deterministically by integer UDI ascending."""

    udis: tuple[int, ...]
    features: tuple[tuple[float, ...], ...]
    targets: tuple[int, ...]
    audit_report: dict[str, Any]


def _parse_strict_int(raw_value: str, column: str, row_number: int) -> int:
    text = raw_value.strip()
    if not text:
        raise DataAuditError(f"Missing value in {column!r} at CSV row {row_number}.")
    try:
        value = int(text)
    except ValueError as exc:
        raise DataAuditError(
            f"Non-integer value {raw_value!r} in {column!r} at CSV row {row_number}."
        ) from exc
    return value


def _parse_strict_float(raw_value: str, column: str, row_number: int) -> float:
    text = raw_value.strip()
    if not text:
        raise DataAuditError(f"Missing value in {column!r} at CSV row {row_number}.")
    try:
        value = float(text)
    except ValueError as exc:
        raise DataAuditError(
            f"Non-numeric value {raw_value!r} in {column!r} at CSV row {row_number}."
        ) from exc
    if not math.isfinite(value):
        raise DataAuditError(
            f"Non-finite value {raw_value!r} in {column!r} at CSV row {row_number}."
        )
    return value


def _validate_header(header: list[str] | None) -> None:
    if header is None:
        raise SchemaDriftError("CSV file is empty or missing a header row.")
    actual = tuple(header)
    if actual != EXPECTED_RAW_COLUMNS:
        raise SchemaDriftError(
            f"CSV schema drift detected. Expected exact columns {EXPECTED_RAW_COLUMNS!r}, "
            f"got {actual!r}."
        )


def _compute_feature_stats(feature_matrix: np.ndarray) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for idx, spec in enumerate(FEATURE_SPECS):
        col = feature_matrix[:, idx]
        q25, q50, q75 = np.percentile(col, [25, 50, 75])
        stats[spec.csv_column] = {
            "api_key": spec.api_key,
            "unit": spec.unit,
            "min": float(np.min(col)),
            "p25": float(q25),
            "median": float(q50),
            "mean": float(np.mean(col)),
            "std": float(np.std(col, ddof=1)) if len(col) > 1 else 0.0,
            "p75": float(q75),
            "max": float(np.max(col)),
        }
    return stats


def _check_domain_warnings(feature_matrix: np.ndarray) -> list[str]:
    warnings: list[str] = []
    if np.any(feature_matrix[:, 0] <= 0.0):
        warnings.append("Non-positive Kelvin value found in Air temperature [K].")
    if np.any(feature_matrix[:, 1] <= 0.0):
        warnings.append("Non-positive Kelvin value found in Process temperature [K].")
    if np.any(feature_matrix[:, 2] <= 0.0):
        warnings.append("Non-positive value found in Rotational speed [rpm].")
    if np.any(feature_matrix[:, 3] < 0.0):
        warnings.append("Negative value found in Torque [Nm].")
    if np.any(feature_matrix[:, 4] < 0.0):
        warnings.append("Negative value found in Tool wear [min].")
    return warnings


def audit_and_parse_csv_bytes(raw_bytes: bytes) -> ParsedDataset:
    """Validate raw CSV bytes before any transformation and return sorted records + audit."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataAuditError(f"Raw CSV bytes are not valid UTF-8: {exc}") from exc

    has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    _validate_header(header)

    col_index = {name: idx for idx, name in enumerate(EXPECTED_RAW_COLUMNS)}
    missing_counts: dict[str, int] = dict.fromkeys(EXPECTED_RAW_COLUMNS, 0)
    exact_row_counter: Counter[tuple[str, ...]] = Counter()
    product_id_counter: Counter[str] = Counter()
    type_counter: Counter[str] = Counter()
    flag_positive_counts: dict[str, int] = dict.fromkeys(FAILURE_FLAG_COLUMNS, 0)
    target_1_no_flags = 0
    target_0_with_flags = 0
    rows_parsed: list[tuple[int, tuple[float, ...], int]] = []
    seen_udis: set[int] = set()
    duplicate_udis = 0
    vector_labels: dict[tuple[float, ...], set[int]] = defaultdict(set)
    vector_counts: Counter[tuple[float, ...]] = Counter()

    for csv_row_num, row in enumerate(reader, start=2):
        if len(row) != len(EXPECTED_RAW_COLUMNS):
            raise SchemaDriftError(
                f"Malformed row length at CSV row {csv_row_num}: "
                f"expected {len(EXPECTED_RAW_COLUMNS)}, got {len(row)}."
            )

        for col_name, cell in zip(EXPECTED_RAW_COLUMNS, row, strict=True):
            if not cell.strip():
                missing_counts[col_name] += 1

        exact_row_counter[tuple(row)] += 1
        udi = _parse_strict_int(row[col_index[ID_COLUMN]], ID_COLUMN, csv_row_num)
        if udi in seen_udis:
            duplicate_udis += 1
            raise DataAuditError(f"Duplicate stable source ID {udi} in {ID_COLUMN!r}.")
        seen_udis.add(udi)

        product_id = row[col_index[PRODUCT_ID_COLUMN]].strip()
        if not product_id:
            raise DataAuditError(f"Missing {PRODUCT_ID_COLUMN!r} at CSV row {csv_row_num}.")
        product_id_counter[product_id] += 1

        prod_type = row[col_index[TYPE_COLUMN]].strip()
        if not prod_type:
            raise DataAuditError(f"Missing {TYPE_COLUMN!r} at CSV row {csv_row_num}.")
        type_counter[prod_type] += 1

        feature_vec = tuple(
            _parse_strict_float(row[col_index[col]], col, csv_row_num)
            for col in CSV_FEATURE_COLUMNS
        )
        target = _parse_strict_int(row[col_index[TARGET_COLUMN]], TARGET_COLUMN, csv_row_num)
        if target not in (0, 1):
            raise DataAuditError(
                f"Non-binary target {target!r} in {TARGET_COLUMN!r} at CSV row {csv_row_num}."
            )

        any_flag = False
        for flag_col in FAILURE_FLAG_COLUMNS:
            flag_val = _parse_strict_int(row[col_index[flag_col]], flag_col, csv_row_num)
            if flag_val not in (0, 1):
                raise DataAuditError(
                    f"Non-binary value {flag_val!r} in excluded column {flag_col!r} "
                    f"at CSV row {csv_row_num}."
                )
            if flag_val == 1:
                flag_positive_counts[flag_col] += 1
                any_flag = True

        if target == 1 and not any_flag:
            target_1_no_flags += 1
        elif target == 0 and any_flag:
            target_0_with_flags += 1

        vector_counts[feature_vec] += 1
        vector_labels[feature_vec].add(target)
        rows_parsed.append((udi, feature_vec, target))

    if not rows_parsed:
        raise DataAuditError("CSV file contains zero data rows.")

    rows_parsed.sort(key=lambda item: item[0])
    udis = tuple(item[0] for item in rows_parsed)
    features = tuple(item[1] for item in rows_parsed)
    targets = tuple(item[2] for item in rows_parsed)

    matrix = np.asarray(features, dtype=np.float64)
    n_rows = len(rows_parsed)
    n_positive = sum(targets)
    n_negative = n_rows - n_positive
    exact_dup_extra_rows = sum(count - 1 for count in exact_row_counter.values() if count > 1)
    product_id_dup_extra = sum(count - 1 for count in product_id_counter.values() if count > 1)
    repeated_vec_groups = sum(1 for count in vector_counts.values() if count > 1)
    repeated_vec_extra_rows = sum(count - 1 for count in vector_counts.values() if count > 1)
    conflicting_label_groups = sum(1 for labels in vector_labels.values() if len(labels) > 1)

    warnings = _check_domain_warnings(matrix)
    if n_rows != EXPECTED_ROW_COUNT:
        warnings.append(
            f"Row count is {n_rows}, which differs from the expected UCI AI4I 2020 "
            f"count of {EXPECTED_ROW_COUNT}."
        )
    if has_utf8_bom:
        warnings.append("Raw CSV bytes begin with a UTF-8 BOM (preserved unmodified on disk).")
    if repeated_vec_extra_rows > 0:
        warnings.append(
            f"Found {repeated_vec_extra_rows} extra rows with repeated 5-feature vectors "
            f"across {repeated_vec_groups} groups "
            f"({conflicting_label_groups} with conflicting labels)."
        )
    if target_1_no_flags > 0 or target_0_with_flags > 0:
        warnings.append(
            "Machine failure does not match OR(TWF, HDF, PWF, OSF, RNF): "
            f"target=1/no-flag={target_1_no_flags}, target=0/with-flag={target_0_with_flags}. "
            "Target uses Machine failure directly and never rebuilds from failure flags."
        )

    audit_report: dict[str, Any] = {
        "row_count": n_rows,
        "expected_row_count": EXPECTED_ROW_COUNT,
        "columns": list(EXPECTED_RAW_COLUMNS),
        "units": {spec.csv_column: spec.unit for spec in FEATURE_SPECS},
        "has_utf8_bom": has_utf8_bom,
        "missing_counts": missing_counts,
        "total_missing": sum(missing_counts.values()),
        "duplicates": {
            "exact_duplicate_extra_rows": exact_dup_extra_rows,
            "duplicate_udi_count": duplicate_udis,
            "duplicate_product_id_extra_rows": product_id_dup_extra,
            "unique_feature_vectors": len(vector_counts),
            "repeated_feature_vector_groups": repeated_vec_groups,
            "repeated_feature_vector_extra_rows": repeated_vec_extra_rows,
            "conflicting_label_feature_vector_groups": conflicting_label_groups,
        },
        "target_distribution": {
            "column": TARGET_COLUMN,
            "negative_count": n_negative,
            "positive_count": n_positive,
            "positive_fraction": n_positive / n_rows,
        },
        "excluded_product_type_counts": dict(sorted(type_counter.items())),
        "excluded_failure_flag_audit": {
            "positive_counts": flag_positive_counts,
            "target_1_with_all_flags_0": target_1_no_flags,
            "target_0_with_any_flag_1": target_0_with_flags,
        },
        "feature_ranges_raw": _compute_feature_stats(matrix),
        "warnings": warnings,
    }
    return ParsedDataset(
        udis=udis,
        features=features,
        targets=targets,
        audit_report=audit_report,
    )
