"""Invariant and CLI tests for Phase 2 factory partitioning."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.data_tools.exceptions import PartitionIntegrityError
from backend.data_tools.partition import (
    FACTORY_IDS,
    SHARD_COLUMNS,
    partition_dataset,
    partition_noniid_ids,
    verify_partition_invariants,
)
from backend.data_tools.prepare import prepare_dataset
from backend.ml.features import EXCLUDED_COLUMNS, EXPECTED_RAW_COLUMNS, ID_COLUMN


def _make_csv_bytes(rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPECTED_RAW_COLUMNS)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _synthetic_rows(
    n_rows: int = 160,
    n_positives: int = 16,
    *,
    high_wear_positives_only: bool = False,
) -> list[list[object]]:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        # Deliberately include ties in tool wear to exercise seed-45 tie-breaking
        wear = float((idx // 3) * 2)
        if high_wear_positives_only:
            label = 1 if idx > n_rows - n_positives else 0
        else:
            label = 1 if idx % (n_rows // n_positives) == 0 else 0
        rows.append(
            [
                idx,
                f"L{20000 + idx}",
                "L",
                round(298.0 + (idx % 12) * 0.25, 1),
                round(308.0 + (idx % 10) * 0.2, 1),
                1400 + (idx % 30) * 10,
                round(32.0 + (idx % 20) * 1.1, 1),
                wear,
                label,
                0,
                0,
                0,
                0,
                0,
            ]
        )
    return rows


def _read_shard_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        return header, list(reader)


def _prepare_fixture(tmp_path: Path, rows: list[list[object]]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_path / "ai4i2020.csv"
    csv_path.write_bytes(_make_csv_bytes(rows))
    runtime_dir = tmp_path / "runtime"
    prepare_dataset(runtime_dir=runtime_dir, seed=42, csv_path=csv_path)
    return runtime_dir


def test_partition_both_invariants_schema_and_privacy(tmp_path: Path) -> None:
    runtime_dir = _prepare_fixture(tmp_path, _synthetic_rows(160, 16))
    membership = json.loads((runtime_dir / "splits" / "membership.json").read_text("utf-8"))
    train_ids = set(membership["train_ids"])
    val_ids = set(membership["validation_ids"])
    test_ids = set(membership["test_ids"])

    results = partition_dataset(runtime_dir=runtime_dir, mode="both")
    assert [r.mode for r in results] == ["iid", "noniid"]

    forbidden_cols = set(EXCLUDED_COLUMNS) - {ID_COLUMN}
    for result in results:
        assert result.reused_existing is False
        seen_ids: set[int] = set()
        factory_pos_counts: list[int] = []
        factory_wear_ranges: list[tuple[float, float]] = []

        for factory_id in FACTORY_IDS:
            header, data_rows = _read_shard_rows(result.shard_paths[factory_id])
            assert tuple(header) == SHARD_COLUMNS
            assert forbidden_cols.isdisjoint(header)

            shard_ids = [int(row[0]) for row in data_rows]
            shard_id_set = set(shard_ids)
            assert len(shard_id_set) == len(shard_ids)
            assert shard_id_set.isdisjoint(val_ids)
            assert shard_id_set.isdisjoint(test_ids)
            assert seen_ids.isdisjoint(shard_id_set)
            seen_ids.update(shard_id_set)

            wears = [float(row[5]) for row in data_rows]
            labels = [int(row[6]) for row in data_rows]
            factory_pos_counts.append(sum(labels))
            factory_wear_ranges.append((min(wears), max(wears)))

        assert seen_ids == train_ids

        if result.mode == "iid":
            assert max(factory_pos_counts) - min(factory_pos_counts) <= 1
        else:
            for prev, curr in zip(factory_wear_ranges, factory_wear_ranges[1:], strict=False):
                assert prev[1] <= curr[0]

        # Dashboard summary must never expose membership lists, UDIs, or raw rows
        summary_text = result.summary_path.read_text("utf-8")
        for forbidden_key in ("train_ids", "validation_ids", "test_ids", "shard_filename", "UDI"):
            assert forbidden_key not in summary_text

    # Rerun reuses identical partitions
    rerun = partition_dataset(runtime_dir=runtime_dir, mode="both")
    assert all(r.reused_existing for r in rerun)
    assert [r.partition_hash for r in rerun] == [r.partition_hash for r in results]


def test_noniid_ignores_target_and_flags_zero_positive_clients(tmp_path: Path) -> None:
    rows = _synthetic_rows(160, 16, high_wear_positives_only=True)
    runtime_dir = _prepare_fixture(tmp_path, rows)
    results = partition_dataset(runtime_dir=runtime_dir, mode="noniid")
    summary = results[0].summary

    assert "F1" in summary["zero_positive_factories"]
    f1 = summary["factories"][0]
    assert f1["id"] == "F1"
    assert f1["failure_count"] == 0
    assert f1["zero_positives"] is True
    assert len(summary["factories"]) == 4

    # Non-IID shard assignment depends only on wear and seed 45, never labels
    wear_by_id = {int(r[0]): float(r[7]) for r in rows}
    train_ids = json.loads((runtime_dir / "splits" / "membership.json").read_text("utf-8"))[
        "train_ids"
    ]
    a = partition_noniid_ids(train_ids, wear_by_id, seed=45)
    b = partition_noniid_ids(list(reversed(train_ids)), wear_by_id, seed=45)
    assert a == b


def test_verify_partition_invariants_rejects_leakage_and_overlap() -> None:
    with pytest.raises(PartitionIntegrityError, match="Validation ID leakage"):
        verify_partition_invariants(
            {"F1": [1, 99], "F2": [2], "F3": [3], "F4": [4]},
            train_ids=[1, 2, 3, 4],
            validation_ids=[99],
            test_ids=[100],
        )
    with pytest.raises(PartitionIntegrityError, match="Test ID leakage"):
        verify_partition_invariants(
            {"F1": [1, 100], "F2": [2], "F3": [3], "F4": [4]},
            train_ids=[1, 2, 3, 4],
            validation_ids=[99],
            test_ids=[100],
        )
    with pytest.raises(PartitionIntegrityError, match="Overlapping IDs"):
        verify_partition_invariants(
            {"F1": [1, 2], "F2": [2], "F3": [3], "F4": [4]},
            train_ids=[1, 2, 3, 4],
            validation_ids=[99],
            test_ids=[100],
        )


def test_partition_rejects_missing_prepare_tampering_and_overwrite(tmp_path: Path) -> None:
    with pytest.raises(PartitionIntegrityError, match="Missing Phase 1 artifact"):
        partition_dataset(runtime_dir=tmp_path / "empty", mode="both")

    runtime_dir = _prepare_fixture(tmp_path, _synthetic_rows(120, 12))
    partition_dataset(runtime_dir=runtime_dir, mode="iid")

    # Different seed refuses to overwrite existing partition
    with pytest.raises(PartitionIntegrityError, match="Refusing to overwrite"):
        partition_dataset(runtime_dir=runtime_dir, mode="iid", iid_seed=99)

    # Tampered shard CSV rejected on rerun
    f1_path = runtime_dir / "partitions" / "iid" / "F1.csv"
    f1_path.write_text(f1_path.read_text("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PartitionIntegrityError, match="checksum mismatch"):
        partition_dataset(runtime_dir=runtime_dir, mode="iid")

    # Tampered membership.json rejected before partitioning
    runtime_bad = _prepare_fixture(tmp_path / "bad", _synthetic_rows(120, 12))
    membership_path = runtime_bad / "splits" / "membership.json"
    membership = json.loads(membership_path.read_text("utf-8"))
    membership["train_ids"][0], membership["validation_ids"][0] = (
        membership["validation_ids"][0],
        membership["train_ids"][0],
    )
    membership_path.write_text(json.dumps(membership), encoding="utf-8")
    with pytest.raises(PartitionIntegrityError, match="hashes failed verification"):
        partition_dataset(runtime_dir=runtime_bad, mode="both")


def test_cli_partition_modes_merge_combined_summary(tmp_path: Path) -> None:
    runtime_dir = _prepare_fixture(tmp_path, _synthetic_rows(160, 16))

    run_iid = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "partition",
            "--mode",
            "iid",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    run_noniid = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "partition",
            "--mode",
            "noniid",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    run_both = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "partition",
            "--mode",
            "both",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "scenario=iid (created)" in run_iid.stdout
    assert "scenario=noniid (created)" in run_noniid.stdout
    assert "reused existing identical partition" in run_both.stdout

    combined = json.loads((runtime_dir / "partitions" / "summary.json").read_text("utf-8"))
    assert set(combined["scenarios"].keys()) == {"iid", "noniid"}
    assert len(combined["scenarios"]["iid"]["factories"]) == 4
    assert len(combined["scenarios"]["noniid"]["factories"]) == 4
