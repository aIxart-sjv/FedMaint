"""Tests for Phase 4 separate centralized pooled benchmark and always-normal baseline."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from backend.data_tools.partition import partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.ml.centralized import load_pooled_training_dataset, run_centralized_training
from backend.ml.checkpoints import load_checkpoint_bundle, predict_raw_record
from backend.ml.datasets import TabularDataset, load_validation_dataset
from backend.ml.exceptions import TrainingError
from backend.ml.features import EXPECTED_RAW_COLUMNS
from backend.ml.metrics import evaluate_always_normal
from backend.ml.trainer import run_local_training


def _make_csv_bytes(rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPECTED_RAW_COLUMNS)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _prepare_and_partition(tmp_path: Path, n_rows: int = 240, n_pos: int = 24) -> Path:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"M{40000 + idx}",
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
    csv_path = tmp_path / "ai4i2020.csv"
    csv_path.write_bytes(_make_csv_bytes(rows))
    runtime_dir = tmp_path / "runtime"
    prepare_dataset(runtime_dir=runtime_dir, seed=42, csv_path=csv_path)
    partition_dataset(runtime_dir=runtime_dir, mode="both")
    return runtime_dir


def test_always_normal_baseline_misses_every_failure() -> None:
    ds = TabularDataset(
        name="val",
        udis=np.arange(10),
        features=np.zeros((10, 5), dtype=np.float32),
        labels=np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    )
    m = evaluate_always_normal(ds)
    assert (m.tp, m.fp, m.tn, m.fn) == (0, 0, 8, 2)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
    assert m.accuracy == pytest.approx(0.8)
    assert m.average_precision == pytest.approx(0.2)
    assert "precision" in m.undefined_metrics
    assert "f1" in m.undefined_metrics


def test_pooled_loader_matches_four_shards_and_blocks_tampering(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    membership = json.loads((runtime_dir / "splits" / "membership.json").read_text("utf-8"))
    pooled = load_pooled_training_dataset(runtime_dir)

    assert pooled.verified_against_train_ids is True
    assert len(pooled.dataset) == len(membership["train_ids"])
    assert set(pooled.dataset.udis.tolist()) == set(membership["train_ids"])
    assert set(pooled.dataset.udis.tolist()).isdisjoint(set(membership["validation_ids"]))
    assert set(pooled.dataset.udis.tolist()).isdisjoint(set(membership["test_ids"]))
    for mode in ("iid", "noniid"):
        assert sum(pooled.shard_counts_by_mode[mode].values()) == len(pooled.dataset)

    # Tampered shard fails loudly
    f1_path = runtime_dir / "partitions" / "iid" / "F1.csv"
    f1_path.write_text(f1_path.read_text("utf-8") + "\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="checksum mismatch"):
        load_pooled_training_dataset(runtime_dir)


def test_centralized_shares_init_state_and_reloads_repeatably(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    _, local_record = run_local_training(runtime_dir=runtime_dir, mode="iid", epochs=2, seed=11)
    run_dir, cent_record = run_centralized_training(
        runtime_dir=runtime_dir, epochs=2, seed=11
    )

    assert (run_dir / "run.json").is_file()
    assert cent_record["method"] == "centralized"
    assert cent_record["mode"] is None
    assert cent_record["status"] == "succeeded"
    assert cent_record["evaluation_split"] == "validation"
    assert cent_record["init_state_sha256"] == local_record["init_state_sha256"]

    pooled_info = cent_record["pooled_verification"]
    assert pooled_info["pooled_count"] == 168
    assert sum(pooled_info["shard_counts_by_mode"]["iid"].values()) == 168
    assert sum(pooled_info["shard_counts_by_mode"]["noniid"].values()) == 168

    model_entry = cent_record["models"][0]
    assert model_entry["factory_id"] is None
    bundle_dir = (runtime_dir / model_entry["artifact_path"]).parent
    bundle_a = load_checkpoint_bundle(bundle_dir, expected_sha256=model_entry["checksum"])
    bundle_b = load_checkpoint_bundle(bundle_dir, expected_sha256=model_entry["checksum"])
    sample = [300.5, 310.2, 1500.0, 40.0, 120.0]
    p1 = predict_raw_record(bundle_a, sample)
    p2 = predict_raw_record(bundle_b, sample)
    assert abs(p1["failure_score"] - p2["failure_score"]) < 1e-6

    val = load_validation_dataset(runtime_dir)
    baseline = cent_record["always_normal_baseline"]["metrics"]
    assert baseline["tp"] == 0
    assert baseline["fp"] == 0
    assert baseline["fn"] == val.dataset.positive_count
    assert baseline["tn"] == val.dataset.negative_count


def test_cli_centralized_and_mode_guards(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)

    # Centralized must omit --mode
    bad_cent = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "centralized",
            "--mode",
            "iid",
            "--epochs",
            "2",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cent.returncode == 2
    assert "Omit --mode" in bad_cent.stderr

    # Local must require --mode
    bad_local = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "local",
            "--epochs",
            "2",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_local.returncode == 2
    assert "--mode is required" in bad_local.stderr

    # Valid centralized CLI execution in its own process
    ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "centralized",
            "--epochs",
            "2",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Completed centralized pooled benchmark" in ok.stdout
    assert "pooled_count_check[iid]: 168 == 168" in ok.stdout
    assert "pooled_count_check[noniid]: 168 == 168" in ok.stdout
    assert "always_normal baseline" in ok.stdout
