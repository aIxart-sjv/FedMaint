"""Tests for Phase 6 comparison runner, hash checks, holdout lock, exports, and plots."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from backend.data_tools.partition import partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.ml.compare import (
    compute_paired_summaries,
    load_comparison_config,
    run_comparison,
    validate_runtime_hashes,
    write_comparison_csv,
)
from backend.ml.exceptions import ComparisonIntegrityError, HoldoutAccessError
from backend.ml.features import EXPECTED_RAW_COLUMNS


def _prepare_and_partition(tmp_path: Path, n_rows: int = 240, n_pos: int = 24) -> Path:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"M{60000 + idx}",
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


def test_load_main_and_smoke_configs() -> None:
    main_cfg = load_comparison_config(Path("configs/main.json"))
    assert main_cfg.protocol_id == "main-v1"
    assert main_cfg.seeds == (11, 22, 33)
    assert main_cfg.epochs == 20
    assert main_cfg.rounds == 20
    assert main_cfg.local_epochs == 1
    assert main_cfg.scenarios == ("iid", "noniid")
    assert main_cfg.evaluation_split == "validation"

    smoke_cfg = load_comparison_config(Path("configs/smoke.json"))
    assert smoke_cfg.rounds == 2
    assert smoke_cfg.epochs == 2


def test_compare_rejects_test_split_and_mismatched_hashes(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)

    with pytest.raises(HoldoutAccessError, match="forbidden"):
        run_comparison(runtime_dir, Path("configs/smoke.json"), split="test")

    # Config targeting test split rejected
    bad_cfg = tmp_path / "bad_test.json"
    cfg_data = json.loads(Path("configs/smoke.json").read_text("utf-8"))
    cfg_data["evaluation_split"] = "test"
    bad_cfg.write_text(json.dumps(cfg_data), encoding="utf-8")
    with pytest.raises(HoldoutAccessError, match="held-out test split"):
        load_comparison_config(bad_cfg)

    # Expected split hash mismatch rejected
    bad_hash_cfg = tmp_path / "bad_hash.json"
    cfg_hash = json.loads(Path("configs/smoke.json").read_text("utf-8"))
    cfg_hash["expected_split_hash"] = "0" * 64
    bad_hash_cfg.write_text(json.dumps(cfg_hash), encoding="utf-8")
    with pytest.raises(ComparisonIntegrityError, match="Split hash mismatch"):
        validate_runtime_hashes(runtime_dir, load_comparison_config(bad_hash_cfg))

    # Mismatched partition manifest split_hash rejected
    part_manifest_path = runtime_dir / "partitions" / "noniid" / "manifest.json"
    part_manifest = json.loads(part_manifest_path.read_text("utf-8"))
    part_manifest["split_hash"] = "f" * 64
    part_manifest_path.write_text(json.dumps(part_manifest), encoding="utf-8")
    with pytest.raises(ComparisonIntegrityError, match="Partition noniid split_hash mismatch"):
        validate_runtime_hashes(runtime_dir, load_comparison_config(Path("configs/smoke.json")))

    # CLI rejects --split test cleanly
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "compare",
            "--config",
            "configs/smoke.json",
            "--split",
            "test",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "forbidden" in proc.stderr


def test_paired_differences_sample_std_and_missing_ap_preservation(tmp_path: Path) -> None:
    def _row(seed: int, scenario: str, method: str, factory: str | None, ap: float | None):
        return {
            "group_id": "g1",
            "run_id": "r1",
            "scenario": scenario,
            "method": method,
            "model_id": f"{method}-{factory or 'g'}",
            "factory_id": factory,
            "seed": seed,
            "split": "validation",
            "threshold_policy": "selected",
            "threshold": 0.5,
            "ap": ap,
            "recall": 0.5,
            "precision": 0.5,
            "f1": 0.5,
            "accuracy": 0.9,
            "tp": 1,
            "fp": 1,
            "tn": 8,
            "fn": 1,
            "sample_count": 11,
            "positive_count": 2,
            "optimizer_steps": 10,
            "elapsed_ms": 1.0,
            "undefined_metrics": ["average_precision"] if ap is None else [],
            "checksum": None,
        }

    rows = [
        _row(11, "pooled", "centralized", None, 0.80),
        _row(11, "iid", "fedavg", None, 0.70),
        _row(11, "iid", "local", "F1", 0.50),
        _row(11, "iid", "local", "F2", 0.70),
        _row(11, "noniid", "fedavg", None, 0.50),
        _row(11, "noniid", "local", "F1", None),
        _row(22, "pooled", "centralized", None, 0.90),
        _row(22, "iid", "fedavg", None, 0.80),
        _row(22, "noniid", "fedavg", None, 0.70),
    ]
    paired, summary = compute_paired_summaries(rows, scenarios=("iid", "noniid"), seeds=(11, 22))
    p_s11_iid = next(p for p in paired if p["seed"] == 11 and p["scenario"] == "iid")
    assert p_s11_iid["global_minus_pooled_ap"] == pytest.approx(-0.10)
    assert p_s11_iid["mean_local_ap"] == pytest.approx(0.60)
    assert p_s11_iid["global_minus_mean_local_ap"] == pytest.approx(0.10)

    # Missing AP propagates as None (never coerced to 0.0)
    p_s11_noniid = next(p for p in paired if p["seed"] == 11 and p["scenario"] == "noniid")
    assert p_s11_noniid["mean_local_ap"] is None
    assert p_s11_noniid["global_minus_mean_local_ap"] is None

    # noniid - iid global AP across seeds: [-0.20, -0.10] -> mean=-0.15, sample_std=sqrt(0.005)
    shift = summary["noniid_minus_iid_global_ap"]
    assert shift["n"] == 2
    assert shift["mean"] == pytest.approx(-0.15)
    assert shift["sample_std"] == pytest.approx((0.005) ** 0.5)

    # Single seed sets sample_std to None
    _, summary_one = compute_paired_summaries(rows, scenarios=("iid", "noniid"), seeds=(11,))
    assert summary_one["noniid_minus_iid_global_ap"]["sample_std"] is None

    # CSV keeps None AP as empty cell
    csv_path = tmp_path / "results.csv"
    write_comparison_csv(csv_path, rows)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    missing_row = next(r for r in parsed if r["scenario"] == "noniid" and r["method"] == "local")
    assert missing_row["ap"] == ""


def test_end_to_end_smoke_comparison_exports_json_csv_and_plots(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    out_dir, payload = run_comparison(
        runtime_dir=runtime_dir,
        config_path=Path("configs/smoke.json"),
        split="validation",
    )

    assert (out_dir / "comparison.json").is_file()
    assert (out_dir / "results.csv").is_file()
    assert len(payload["plots"]) == 3
    for plot_name in payload["plots"]:
        plot_path = out_dir / plot_name
        assert plot_path.is_file()
        assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    assert payload["evaluation_split"] == "validation"
    assert len(payload["paired_differences"]) == 2
    assert set(payload["run_ids"]["11"]["local"].keys()) == {"iid", "noniid"}
    assert set(payload["run_ids"]["11"]["fedavg"].keys()) == {"iid", "noniid"}

    # Centralized run is reused once across both scenarios (26 rows:
    # 1 centralized * 2 policies + 2 always_normal + 8 local * 2 + 2 fedavg * 2 = 24)
    assert len(payload["rows"]) == 24
