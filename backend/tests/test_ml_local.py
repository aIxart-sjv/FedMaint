"""Tests for Phase 3 shared MLP, training loop, metrics, holdout guards, and checkpoints."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from backend.data_tools.partition import FACTORY_IDS, partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.ml.checkpoints import (
    load_checkpoint_bundle,
    predict_raw_batch,
    predict_raw_record,
    save_checkpoint_bundle,
)
from backend.ml.datasets import TabularDataset, load_split_dataset
from backend.ml.exceptions import CheckpointIntegrityError, HoldoutAccessError, TrainingError
from backend.ml.features import EXPECTED_RAW_COLUMNS
from backend.ml.metrics import (
    compute_metrics_at_threshold,
    score_features,
    select_best_threshold,
)
from backend.ml.model import (
    FedMaintMLP,
    build_initial_state,
    build_model_from_state,
    load_or_create_initial_state,
    state_dict_sha256,
)
from backend.ml.trainer import derive_shuffle_seed, run_local_training, train_model_epochs


def _make_csv_bytes(rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPECTED_RAW_COLUMNS)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _prepare_and_partition(tmp_path: Path, n_rows: int = 200, n_pos: int = 20) -> Path:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"M{30000 + idx}",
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


def test_mlp_architecture_cpu_float32_and_singleton_batch() -> None:
    state = build_initial_state(11)
    model = build_model_from_state(state)

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linear_layers] == [
        (5, 32),
        (32, 16),
        (16, 1),
    ]
    for param in model.parameters():
        assert param.device.type == "cpu"
        assert param.dtype == torch.float32

    single = torch.zeros((1, 5), dtype=torch.float32)
    out_single = model(single)
    assert out_single.shape == (1,)

    batch = torch.zeros((4, 5), dtype=torch.float32)
    assert model(batch).shape == (4,)


def test_initial_state_reproducible_and_persisted_once(tmp_path: Path) -> None:
    s1, h1, p1 = load_or_create_initial_state(tmp_path, seed=11)
    s2, h2, p2 = load_or_create_initial_state(tmp_path, seed=11)
    assert p1 == p2
    assert h1 == h2
    assert state_dict_sha256(s1) == state_dict_sha256(s2)

    s_other = build_initial_state(22)
    assert state_dict_sha256(s_other) != h1

    # Tampered init state rejected
    bad_state = {k: v + 1.0 for k, v in s1.items()}
    torch.save(bad_state, p1)
    with pytest.raises(CheckpointIntegrityError, match="hash mismatch"):
        load_or_create_initial_state(tmp_path, seed=11)


def test_shuffle_seed_derivation_and_singleton_last_batch_training() -> None:
    s_a = derive_shuffle_seed(11, "F1", 1)
    s_a_repeat = derive_shuffle_seed(11, "F1", 1)
    s_b = derive_shuffle_seed(11, "F2", 1)
    s_c = derive_shuffle_seed(11, "F1", 2)
    assert s_a == s_a_repeat
    assert s_a != s_b
    assert s_a != s_c

    rng = np.random.default_rng(7)
    # n=65 with batch_size=64 forces a singleton last batch of size 1
    features = rng.normal(size=(65, 5)).astype(np.float32)
    labels = np.array([1.0 if i % 10 == 0 else 0.0 for i in range(65)], dtype=np.float32)
    ds = TabularDataset(name="singleton-test", udis=np.arange(65), features=features, labels=labels)

    init_state = build_initial_state(11)
    init_hash = state_dict_sha256(init_state)
    fit = train_model_epochs(
        initial_state=init_state,
        dataset=ds,
        client_id="F1",
        model_seed=11,
        epochs=2,
        batch_size=64,
        round_boundary_epochs=1,
    )

    assert len(fit.epoch_history) == 2
    assert fit.epoch_history[0].optimizer_steps == 2
    assert fit.epoch_history[1].optimizer_steps == 2
    assert fit.epoch_history[0].adam_reset is True
    assert fit.epoch_history[1].adam_reset is True
    assert all(np.isfinite(e.train_loss) for e in fit.epoch_history)
    assert fit.state_sha256 != init_hash

    model = build_model_from_state(fit.state_dict)
    scores = score_features(model, features)
    assert scores.shape == (65,)
    assert np.all(np.isfinite(scores))
    assert all(p.grad is None for p in model.parameters())


def test_metrics_oracle_tie_breaking_and_single_class_ap() -> None:
    # Exact oracle from docs/TESTS.md
    labels = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.4, 0.7, 0.1])
    m = compute_metrics_at_threshold(labels, scores, threshold=0.5)
    assert (m.tp, m.fn, m.fp, m.tn) == (1, 1, 1, 1)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1 == pytest.approx(0.5)
    assert m.accuracy == pytest.approx(0.5)
    assert m.average_precision is not None
    assert m.undefined_metrics == []

    # Tie-breaking prefers higher recall then higher threshold
    best = select_best_threshold(
        np.array([1, 0]),
        np.array([0.8, 0.2]),
        grid=(0.3, 0.5, 0.7),
    )
    assert best == 0.7

    # Single-class labels mark AP unavailable and flag undefined metrics
    single = compute_metrics_at_threshold(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]), 0.5)
    assert single.average_precision is None
    assert "average_precision" in single.undefined_metrics
    assert "precision" in single.undefined_metrics
    assert "recall" in single.undefined_metrics
    assert "f1" in single.undefined_metrics


def test_holdout_discipline_blocks_test_split_by_default(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    with pytest.raises(HoldoutAccessError, match="locked"):
        load_split_dataset(runtime_dir, split="test")

    val = load_split_dataset(runtime_dir, split="validation")
    assert len(val.dataset) > 0


def test_checkpoint_reload_parity_and_tamper_rejection(tmp_path: Path) -> None:
    state = build_initial_state(11)
    bundle_dir = tmp_path / "bundle"
    save_checkpoint_bundle(
        bundle_dir=bundle_dir,
        model_id="m1",
        run_id="r1",
        method="local",
        mode="iid",
        factory_id="F1",
        state_dict=state,
        seed=11,
        selected_threshold=0.42,
        dataset_sha256="abc",
        split_hash="def",
        partition_hash="ghi",
        pos_weight=10.0,
    )

    reloaded = load_checkpoint_bundle(bundle_dir)
    sample = [300.5, 310.2, 1500.0, 40.0, 120.0]
    pred_1 = predict_raw_record(reloaded, sample)
    pred_2 = predict_raw_record(load_checkpoint_bundle(bundle_dir), sample)
    assert abs(pred_1["failure_score"] - pred_2["failure_score"]) < 1e-6

    batch_score = predict_raw_batch(reloaded, np.asarray([sample], dtype=np.float64))
    assert abs(float(batch_score[0]) - pred_1["failure_score"]) < 1e-6

    # Verify fresh model matches reloaded weights exactly
    direct_model = FedMaintMLP()
    direct_model.load_state_dict(state)
    direct_score = score_features(
        direct_model,
        np.array([[(300.5 - 300) / 5, (310.2 - 310) / 5, 0.0, 0.0, 0.2]], dtype=np.float32),
    )
    assert abs(float(direct_score[0]) - pred_1["failure_score"]) < 1e-6

    # Tampered model.pt rejected
    model_path = bundle_dir / "model.pt"
    model_path.write_bytes(model_path.read_bytes() + b"corrupt")
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        load_checkpoint_bundle(bundle_dir)

    # Incompatible transform_version rejected
    bad_dir = tmp_path / "bad_meta"
    save_checkpoint_bundle(
        bundle_dir=bad_dir,
        model_id="m2",
        run_id="r2",
        method="local",
        mode="iid",
        factory_id="F1",
        state_dict=state,
        seed=11,
        selected_threshold=0.5,
        dataset_sha256="abc",
        split_hash="def",
        partition_hash="ghi",
        pos_weight=10.0,
    )
    meta_path = bad_dir / "checkpoint.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["transform_version"] = "unknown-v99"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="transform_version"):
        load_checkpoint_bundle(bad_dir)

    # Missing bundle fails explicitly
    with pytest.raises(CheckpointIntegrityError, match="Incomplete checkpoint bundle"):
        load_checkpoint_bundle(tmp_path / "missing")


def test_local_training_and_cli_end_to_end(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path, n_rows=240, n_pos=24)
    run_dir, record = run_local_training(
        runtime_dir=runtime_dir, mode="iid", epochs=2, seed=11
    )

    assert (run_dir / "run.json").is_file()
    assert record["status"] == "succeeded"
    assert record["evaluation_split"] == "validation"
    assert len(record["models"]) == 4

    checksums = [entry["checksum"] for entry in record["models"]]
    state_hashes = [entry["state_dict_sha256"] for entry in record["models"]]
    assert len(set(checksums)) == 4
    assert len(set(state_hashes)) == 4

    for entry, expected_fid in zip(record["models"], FACTORY_IDS, strict=True):
        assert entry["factory_id"] == expected_fid
        assert np.isfinite(entry["final_train_loss"])
        sel = entry["validation_metrics_selected"]
        assert sel["sample_count"] == 36
        assert sel["tp"] + sel["fp"] + sel["tn"] + sel["fn"] == 36
        bundle_dir = (runtime_dir / entry["artifact_path"]).parent
        bundle = load_checkpoint_bundle(bundle_dir, expected_sha256=entry["checksum"])
        p1 = predict_raw_record(bundle, [300.0, 310.0, 1500.0, 40.0, 100.0])
        p2 = predict_raw_record(
            load_checkpoint_bundle(bundle_dir, expected_sha256=entry["checksum"]),
            [300.0, 310.0, 1500.0, 40.0, 100.0],
        )
        assert abs(p1["failure_score"] - p2["failure_score"]) < 1e-6

    # Invalid epochs rejected cleanly
    with pytest.raises(TrainingError, match="epochs must be"):
        run_local_training(runtime_dir=runtime_dir, mode="iid", epochs=0, seed=11)

    # CLI end-to-end
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "local",
            "--mode",
            "iid",
            "--epochs",
            "2",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Completed local training run" in proc.stdout
    for fid in FACTORY_IDS:
        assert f"  {fid} (" in proc.stdout
