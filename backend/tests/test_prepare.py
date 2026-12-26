"""Unit and CLI integration tests for Phase 1 dataset audit and splitting."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.data_tools.audit import audit_and_parse_csv_bytes
from backend.data_tools.exceptions import (
    DataAuditError,
    DataPreparationError,
    SchemaDriftError,
)
from backend.data_tools.prepare import prepare_dataset
from backend.data_tools.source import compute_sha256
from backend.ml.features import (
    API_FEATURE_KEYS,
    CSV_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    EXPECTED_RAW_COLUMNS,
    TRANSFORM_VERSION,
    transform_feature_matrix,
    transform_feature_vector,
)


def _make_synthetic_csv(
    rows: list[list[object]],
    *,
    header: tuple[str, ...] = EXPECTED_RAW_COLUMNS,
    bom: bool = False,
) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    encoded = buf.getvalue().encode("utf-8")
    return (b"\xef\xbb\xbf" + encoded) if bom else encoded


def _synthetic_balanced_rows(n_rows: int = 80, n_positives: int = 16) -> list[list[object]]:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx <= n_positives else 0
        # Inject realistic failure-flag disagreement on one row each
        twf = 1 if (label == 1 and idx != 1) else 0
        rnf = 1 if idx == n_rows else 0
        rows.append(
            [
                idx,
                f"M{10000 + idx}",
                "M" if idx % 3 == 0 else "L",
                round(298.0 + (idx % 10) * 0.3, 1),
                round(308.0 + (idx % 10) * 0.2, 1),
                1400 + idx * 5,
                round(30.0 + (idx % 15) * 1.2, 1),
                (idx * 3) % 240,
                label,
                twf,
                0,
                0,
                0,
                rnf,
            ]
        )
    return rows


def test_feature_contract_order_and_transform_parity() -> None:
    assert TRANSFORM_VERSION == "ai4i-fixed-v1"
    assert CSV_FEATURE_COLUMNS == (
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    )
    assert API_FEATURE_KEYS == (
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    )
    for forbidden in ("UDI", "Product ID", "Type", "TWF", "HDF", "PWF", "OSF", "RNF"):
        assert forbidden in EXCLUDED_COLUMNS
        assert forbidden not in CSV_FEATURE_COLUMNS

    center = transform_feature_vector([300.0, 310.0, 1500.0, 40.0, 100.0])
    assert center.dtype == np.float32
    assert np.allclose(center, np.zeros(5, dtype=np.float32), atol=1e-7)

    asymmetric = [305.0, 320.0, 2500.0, 80.0, 300.0]
    transformed = transform_feature_vector(asymmetric)
    assert np.allclose(transformed, np.array([1.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32))
    swapped = transform_feature_vector([320.0, 305.0, 2500.0, 80.0, 300.0])
    assert not np.allclose(transformed, swapped)

    matrix = transform_feature_matrix(np.array([[300.0, 310.0, 1500.0, 40.0, 100.0], asymmetric]))
    assert matrix.shape == (2, 5)
    assert np.allclose(matrix[0], center)
    assert np.allclose(matrix[1], transformed)


def test_audit_rejects_schema_drift_and_stripped_units() -> None:
    rows = _synthetic_balanced_rows(20, 4)
    stripped_header = tuple(col.replace(" [K]", "") for col in EXPECTED_RAW_COLUMNS)
    raw = _make_synthetic_csv(rows, header=stripped_header)
    with pytest.raises(SchemaDriftError, match="schema drift"):
        audit_and_parse_csv_bytes(raw)

    swapped_header = list(EXPECTED_RAW_COLUMNS)
    swapped_header[3], swapped_header[4] = swapped_header[4], swapped_header[3]
    with pytest.raises(SchemaDriftError, match="schema drift"):
        audit_and_parse_csv_bytes(_make_synthetic_csv(rows, header=tuple(swapped_header)))


def test_audit_rejects_missing_nonfinite_nonbinary_and_duplicate_udi() -> None:
    base_rows = _synthetic_balanced_rows(20, 4)

    missing_rows = [list(r) for r in base_rows]
    missing_rows[0][3] = ""
    with pytest.raises(DataAuditError, match="Missing value"):
        audit_and_parse_csv_bytes(_make_synthetic_csv(missing_rows))

    nan_rows = [list(r) for r in base_rows]
    nan_rows[0][6] = "nan"
    with pytest.raises(DataAuditError, match="Non-finite value"):
        audit_and_parse_csv_bytes(_make_synthetic_csv(nan_rows))

    bad_target_rows = [list(r) for r in base_rows]
    bad_target_rows[0][8] = 2
    with pytest.raises(DataAuditError, match="Non-binary target"):
        audit_and_parse_csv_bytes(_make_synthetic_csv(bad_target_rows))

    dup_udi_rows = [list(r) for r in base_rows]
    dup_udi_rows[1][0] = dup_udi_rows[0][0]
    with pytest.raises(DataAuditError, match="Duplicate stable source ID"):
        audit_and_parse_csv_bytes(_make_synthetic_csv(dup_udi_rows))


def test_audit_records_bom_repeated_vectors_and_flag_disagreements() -> None:
    rows = _synthetic_balanced_rows(40, 8)
    # Duplicate 5-feature vector of row 0 into row 1 with conflicting label
    rows[1][3:8] = rows[0][3:8]
    rows[1][8] = 0

    raw = _make_synthetic_csv(rows, bom=True)
    parsed = audit_and_parse_csv_bytes(raw)
    report = parsed.audit_report

    assert report["has_utf8_bom"] is True
    assert report["duplicates"]["repeated_feature_vector_extra_rows"] == 1
    assert report["duplicates"]["conflicting_label_feature_vector_groups"] == 1
    assert report["excluded_failure_flag_audit"]["target_1_with_all_flags_0"] == 1
    # Row 1 (label flipped to 0 while TWF remained 1) plus final row (label 0, RNF=1)
    assert report["excluded_failure_flag_audit"]["target_0_with_any_flag_1"] == 2
    assert parsed.targets[0] == 1  # Uses Machine failure directly despite TWF=0
    assert parsed.targets[-1] == 0  # Uses Machine failure directly despite RNF=1


def test_prepare_deterministic_hashes_disjointness_and_row_order_invariance(
    tmp_path: Path,
) -> None:
    rows = _synthetic_balanced_rows(100, 20)
    csv_a = tmp_path / "ai4i_a.csv"
    raw_a = _make_synthetic_csv(rows)
    csv_a.write_bytes(raw_a)

    runtime_a = tmp_path / "runtime_a"
    result_1 = prepare_dataset(runtime_dir=runtime_a, seed=42, csv_path=csv_a)
    assert result_1.reused_existing_split is False
    assert result_1.raw_csv_path.read_bytes() == raw_a
    assert result_1.manifest["dataset"]["sha256"] == compute_sha256(raw_a)

    membership_1 = json.loads(result_1.membership_path.read_text(encoding="utf-8"))
    train_ids = set(membership_1["train_ids"])
    val_ids = set(membership_1["validation_ids"])
    test_ids = set(membership_1["test_ids"])

    assert len(train_ids) == 70
    assert len(val_ids) == 15
    assert len(test_ids) == 15
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert (train_ids | val_ids | test_ids) == set(range(1, 101))

    # Rerun produces identical hashes and reuses existing split
    result_2 = prepare_dataset(runtime_dir=runtime_a, seed=42)
    assert result_2.reused_existing_split is True
    assert result_2.manifest["split"]["hashes"] == result_1.manifest["split"]["hashes"]

    # Reversed CSV row order produces identical membership hashes
    csv_rev = tmp_path / "ai4i_rev.csv"
    csv_rev.write_bytes(_make_synthetic_csv(list(reversed(rows))))
    runtime_rev = tmp_path / "runtime_rev"
    result_rev = prepare_dataset(runtime_dir=runtime_rev, seed=42, csv_path=csv_rev)
    assert result_rev.manifest["split"]["hashes"]["train"] == membership_1["hashes"]["train"]
    assert (
        result_rev.manifest["split"]["hashes"]["validation"]
        == membership_1["hashes"]["validation"]
    )
    assert result_rev.manifest["split"]["hashes"]["test"] == membership_1["hashes"]["test"]

    # Refuses to overwrite existing split when seed differs
    with pytest.raises(DataPreparationError, match="Refusing to overwrite"):
        prepare_dataset(runtime_dir=runtime_a, seed=99)

    # Refuses to overwrite existing raw CSV with different bytes
    csv_other = tmp_path / "other.csv"
    csv_other.write_bytes(_make_synthetic_csv(_synthetic_balanced_rows(80, 16)))
    with pytest.raises(DataPreparationError, match="Refusing to overwrite"):
        prepare_dataset(runtime_dir=runtime_a, seed=42, csv_path=csv_other)


def test_cli_prepare_subcommand_end_to_end(tmp_path: Path) -> None:
    rows = _synthetic_balanced_rows(80, 16)
    csv_path = tmp_path / "ai4i2020.csv"
    csv_path.write_bytes(_make_synthetic_csv(rows))
    runtime_dir = tmp_path / "rt"

    cmd = [
        sys.executable,
        "-m",
        "backend.cli",
        "prepare",
        "--seed",
        "42",
        "--csv-path",
        str(csv_path),
        "--runtime-dir",
        str(runtime_dir),
    ]
    run1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
    run2 = subprocess.run(cmd, capture_output=True, text=True, check=True)

    assert "created new split" in run1.stdout
    assert "reused existing identical split" in run2.stdout
    assert (runtime_dir / "raw" / "ai4i2020.csv").is_file()
    assert (runtime_dir / "raw" / "source.json").is_file()
    assert (runtime_dir / "splits" / "audit.json").is_file()
    assert (runtime_dir / "splits" / "membership.json").is_file()
    assert (runtime_dir / "splits" / "manifest.json").is_file()
