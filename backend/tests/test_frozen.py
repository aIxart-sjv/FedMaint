"""Tests for Phase 9 frozen manifest integrity, checksum refusal, and one-time test evaluation."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from backend.data_tools.partition import partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.ml.compare import run_comparison
from backend.ml.exceptions import CheckpointIntegrityError, ComparisonIntegrityError
from backend.ml.features import EXPECTED_RAW_COLUMNS
from backend.ml.frozen import build_frozen_manifest, evaluate_frozen_manifest


def _prepare_and_partition(tmp_path: Path, n_rows: int = 240, n_pos: int = 24) -> Path:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"M{80000 + idx}",
                "M",
                round(297.5 + (idx % 14) * 0.4 + label * 1.5, 1),
                round(308.0 + (idx % 10) * 0.3 + label * 0.8, 1),
                1380 + (idx % 25) * 15 - label * 80,
                round(30.0 + (idx % 20) * 1.2 + label * 12.0, 1),
                float((idx * 5) % 240 + (20 if label else 0)),
                label,
                0,
                0,
                0,
                0,
                0,
            ]
        )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPECTED_RAW_COLUMNS)
    writer.writerows(rows)
    csv_path = tmp_path / "ai4i2020.csv"
    csv_path.write_bytes(buf.getvalue().encode("utf-8"))
    runtime_dir = tmp_path / "runtime"
    prepare_dataset(runtime_dir=runtime_dir, seed=42, csv_path=csv_path)
    partition_dataset(runtime_dir=runtime_dir, mode="both")
    return runtime_dir


def test_freeze_and_evaluate_refuses_tampered_checksums_and_rerun(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    _, cmp_payload = run_comparison(
        runtime_dir=runtime_dir,
        config_path=Path("configs/smoke.json"),
        split="validation",
    )
    manifest_path = runtime_dir / "frozen.json"
    manifest = build_frozen_manifest(
        runtime_dir=runtime_dir,
        comparison_group_id=cmp_payload["group_id"],
        output_path=manifest_path,
    )
    assert manifest["model_count"] == 11

    # Refuses overwriting existing frozen manifest
    with pytest.raises(ComparisonIntegrityError, match="Refusing to overwrite"):
        build_frozen_manifest(
            runtime_dir=runtime_dir,
            comparison_group_id=cmp_payload["group_id"],
            output_path=manifest_path,
        )

    # First one-time test evaluation succeeds and uses frozen thresholds
    out_dir, test_payload = evaluate_frozen_manifest(
        runtime_dir=runtime_dir,
        manifest_path=manifest_path,
        split="test",
    )
    assert test_payload["evaluation_split"] == "test"
    assert (out_dir / "test_evaluation.json").is_file()
    assert (out_dir / "test_results.csv").is_file()
    assert len(test_payload["plots"]) == 2
    for plot_name in test_payload["plots"]:
        assert (out_dir / plot_name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    frozen_thr_by_model = {
        m["model_id"]: m["selected_threshold"] for m in manifest["models"]
    }
    for row in test_payload["rows"]:
        if row["threshold_policy"] == "selected":
            assert row["threshold"] == frozen_thr_by_model[row["model_id"]]

    # Refuses re-running test evaluation on same frozen manifest
    with pytest.raises(ComparisonIntegrityError, match="strictly one-time"):
        evaluate_frozen_manifest(
            runtime_dir=runtime_dir,
            manifest_path=manifest_path,
            split="test",
        )

    # Tampered model checkpoint refused BEFORE test evaluation
    first_model = manifest["models"][0]
    model_file = runtime_dir / first_model["artifact_path"]
    model_file.write_bytes(model_file.read_bytes() + b"tamper")
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        evaluate_frozen_manifest(
            runtime_dir=runtime_dir,
            manifest_path=manifest_path,
            split="test",
            output_dir=tmp_path / "retry_after_tamper",
        )

    # Tampered manifest hash refused
    bad_manifest = json.loads(manifest_path.read_text("utf-8"))
    bad_manifest["seeds"] = [99]
    bad_path = tmp_path / "bad_frozen.json"
    bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="manifest hash mismatch"):
        evaluate_frozen_manifest(
            runtime_dir=runtime_dir,
            manifest_path=bad_path,
            split="test",
            output_dir=tmp_path / "retry_bad_manifest",
        )
