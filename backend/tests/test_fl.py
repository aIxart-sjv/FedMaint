"""Tests for Phase 5 Flower FedAvg integration, isolation, oracle, and strict validation."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Error,
    Message,
    MessageType,
    Metadata,
    MetricRecord,
    RecordDict,
)

from backend.data_tools.partition import partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.fl.constants import (
    APPROVED_CLIENT_METRIC_KEYS,
    ARRAY_RECORD_KEY,
    METRICS_RECORD_KEY,
    WEIGHTED_BY_KEY,
)
from backend.fl.exceptions import RoundValidationError
from backend.fl.runner import run_fedavg_training
from backend.fl.strategy import StrictFedAvg
from backend.ml.checkpoints import load_checkpoint_bundle, predict_raw_record
from backend.ml.datasets import load_factory_shard
from backend.ml.features import EXPECTED_RAW_COLUMNS
from backend.ml.model import build_initial_state, state_dict_sha256
from backend.ml.trainer import train_model_epochs


def _make_reply(
    *,
    src_node_id: int,
    partition_id: int,
    num_examples: int | float | bool,
    state_dict: dict[str, torch.Tensor],
    server_round: int = 1,
    train_loss: float = 0.5,
    extra_metrics: dict[str, int | float] | None = None,
    error: Error | None = None,
) -> Message:
    meta = Metadata(
        run_id=1,
        message_id=f"msg-{src_node_id}-{server_round}",
        src_node_id=src_node_id,
        dst_node_id=0,
        reply_to_message_id=f"req-{src_node_id}-{server_round}",
        group_id=str(server_round),
        created_at=0.0,
        ttl=60.0,
        message_type=MessageType.TRAIN,
    )
    if error is not None:
        return Message(metadata=meta, error=error)

    metrics_dict: dict[str, int | float] = {
        "factory-index": partition_id,
        WEIGHTED_BY_KEY: num_examples,  # type: ignore[dict-item]
        "train-loss": train_loss,
        "optimizer-steps": 2,
        "elapsed-ms": 5.0,
        "server-round": server_round,
    }
    if extra_metrics:
        metrics_dict.update(extra_metrics)

    content = RecordDict(
        {
            ARRAY_RECORD_KEY: ArrayRecord.from_torch_state_dict(state_dict),
            METRICS_RECORD_KEY: MetricRecord(metrics_dict),
        }
    )
    return Message(metadata=meta, content=content)


def _prepare_and_partition(tmp_path: Path, n_rows: int = 240, n_pos: int = 24) -> Path:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"H{50000 + idx}",
                "H",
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


def test_strict_fedavg_unequal_count_oracle_yields_five() -> None:
    # Exact oracle from docs/FEDERATION.md #5 & docs/TESTS.md:
    # values [1, 3, 5, 7] with counts [1, 2, 3, 4] -> (1+6+15+28)/10 = 5.0
    strategy = StrictFedAvg(expected_num_clients=4, validate_model_schema=False)
    replies = [
        _make_reply(
            src_node_id=10 + i,
            partition_id=i,
            num_examples=count,
            state_dict={"w": torch.tensor([float(val)], dtype=torch.float32)},
        )
        for i, (val, count) in enumerate(zip((1, 3, 5, 7), (1, 2, 3, 4), strict=True))
    ]
    agg_arrays, _ = strategy.aggregate_train(1, replies)
    assert agg_arrays is not None
    agg_sd = agg_arrays.to_torch_state_dict()
    assert agg_sd["w"].dtype == torch.float32
    assert float(agg_sd["w"].item()) == pytest.approx(5.0, abs=1e-6)


def test_strict_fedavg_rejects_missing_error_duplicate_invalid_nonfinite_and_leak() -> None:
    base_state = build_initial_state(11)
    strategy = StrictFedAvg(expected_num_clients=4, validate_model_schema=True)

    # Missing reply (only 3)
    three_replies = [
        _make_reply(src_node_id=10 + i, partition_id=i, num_examples=10, state_dict=base_state)
        for i in range(3)
    ]
    with pytest.raises(RoundValidationError, match="expected 4 client replies"):
        strategy.aggregate_train(1, three_replies)

    # Error reply fails the round
    err_replies = [
        *three_replies,
        _make_reply(
            src_node_id=13,
            partition_id=3,
            num_examples=10,
            state_dict=base_state,
            error=Error(code=1, reason="client crash"),
        ),
    ]
    with pytest.raises(RoundValidationError, match="client reply error"):
        strategy.aggregate_train(1, err_replies)

    # Duplicate node ID fails the round
    dup_node_replies = [
        *three_replies,
        _make_reply(src_node_id=10, partition_id=3, num_examples=10, state_dict=base_state),
    ]
    with pytest.raises(RoundValidationError, match="duplicate reply from node_id"):
        strategy.aggregate_train(1, dup_node_replies)

    # Duplicate factory index fails the round
    dup_factory_replies = [
        *three_replies,
        _make_reply(src_node_id=13, partition_id=0, num_examples=10, state_dict=base_state),
    ]
    with pytest.raises(RoundValidationError, match="duplicate factory-index"):
        strategy.aggregate_train(1, dup_factory_replies)

    # Zero sample count fails the round
    zero_count_replies = [
        *three_replies,
        _make_reply(src_node_id=13, partition_id=3, num_examples=0, state_dict=base_state),
    ]
    with pytest.raises(RoundValidationError, match="num-examples"):
        strategy.aggregate_train(1, zero_count_replies)

    # Non-finite weight fails the round
    nan_state = {k: v.clone() for k, v in base_state.items()}
    first_key = next(iter(nan_state))
    nan_state[first_key][0, 0] = float("nan")
    nan_replies = [
        *three_replies,
        _make_reply(src_node_id=13, partition_id=3, num_examples=10, state_dict=nan_state),
    ]
    with pytest.raises(RoundValidationError, match="non-finite"):
        strategy.aggregate_train(1, nan_replies)

    # Unauthorized extra metric key (leak prevention) fails the round
    leak_replies = [
        *three_replies,
        _make_reply(
            src_node_id=13,
            partition_id=3,
            num_examples=10,
            state_dict=base_state,
            extra_metrics={"raw_row_count_leak": 123},
        ),
    ]
    with pytest.raises(RoundValidationError, match="unapproved metric keys"):
        strategy.aggregate_train(1, leak_replies)


def test_coordinator_never_reads_csv_or_shard_files(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_open = builtins.open

    def guarded_open(file: object, *args: object, **kwargs: object) -> object:
        name = str(file)
        if name.endswith(".csv"):
            raise AssertionError(f"Coordinator attempted to open CSV file: {name}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    state = build_initial_state(11)
    strategy = StrictFedAvg(expected_num_clients=4, validate_model_schema=True)
    replies = [
        _make_reply(src_node_id=10 + i, partition_id=i, num_examples=10 + i, state_dict=state)
        for i in range(4)
    ]
    agg_arrays, _ = strategy.aggregate_train(1, replies)
    assert agg_arrays is not None


def test_strict_fedavg_rejects_broken_round_continuity(monkeypatch: pytest.MonkeyPatch) -> None:
    from flwr.supercore.task_identity import TaskIdentity

    monkeypatch.setattr(TaskIdentity, "_run_id", 1)
    monkeypatch.setattr(TaskIdentity, "_node_id", 0)
    monkeypatch.setattr(TaskIdentity, "_task_id", 1)

    state_a = build_initial_state(11)
    state_b = build_initial_state(22)
    strategy = StrictFedAvg(expected_num_clients=4, validate_model_schema=True)

    class _DummyGrid:
        def get_node_ids(self) -> list[int]:
            return [1, 2, 3, 4]

    strategy.configure_train(
        1,
        ArrayRecord.from_torch_state_dict(state_a),
        ConfigRecord(),
        _DummyGrid(),  # type: ignore[arg-type]
    )
    replies = [
        _make_reply(src_node_id=i, partition_id=i - 1, num_examples=10, state_dict=state_a)
        for i in range(1, 5)
    ]
    strategy.aggregate_train(1, replies)

    with pytest.raises(RoundValidationError, match="continuity violation"):
        strategy.configure_train(
            2,
            ArrayRecord.from_torch_state_dict(state_b),
            ConfigRecord(),
            _DummyGrid(),  # type: ignore[arg-type]
        )


def test_cli_fedavg_argument_guards(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    missing_mode = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "fedavg",
            "--rounds",
            "2",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_mode.returncode == 2
    assert "--mode" in missing_mode.stderr

    missing_rounds = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "train",
            "--method",
            "fedavg",
            "--mode",
            "iid",
            "--runtime-dir",
            str(runtime_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_rounds.returncode == 2
    assert "--rounds" in missing_rounds.stderr


def test_flower_simulation_two_rounds_arithmetic_and_reload(tmp_path: Path) -> None:
    runtime_dir = _prepare_and_partition(tmp_path)
    run_dir, record = run_fedavg_training(
        runtime_dir=runtime_dir,
        mode="iid",
        rounds=2,
        local_epochs=1,
        seed=11,
        num_cpus=2,
    )

    assert (run_dir / "run.json").is_file()
    assert record["status"] == "succeeded"
    assert record["evaluation_split"] == "validation"
    assert len(record["rounds"]) == 2
    assert record["rounds"][0]["broadcast_state_sha256"] == record["init_state_sha256"]
    assert (
        record["rounds"][1]["broadcast_state_sha256"]
        == record["rounds"][0]["aggregate_state_sha256"]
    )
    assert record["rounds"][1]["matches_previous_aggregate"] is True

    # Independently recompute round-1 weighted average oracle from the 4 shards
    init_state = build_initial_state(11)
    client_states = []
    client_counts = []
    for fid in ("F1", "F2", "F3", "F4"):
        shard = load_factory_shard(runtime_dir, mode="iid", factory_id=fid)
        fit = train_model_epochs(
            initial_state=init_state,
            dataset=shard.dataset,
            client_id=fid,
            model_seed=11,
            epochs=1,
            start_epoch=1,
            batch_size=64,
            learning_rate=0.001,
            pos_weight=10.0,
            round_boundary_epochs=1,
        )
        client_states.append(fit.state_dict)
        client_counts.append(len(shard.dataset))

    total_n = sum(client_counts)
    oracle_r1 = {
        key: sum(
            client_states[i][key] * (client_counts[i] / total_n) for i in range(4)
        )
        for key in init_state
    }
    r1_snap_path = runtime_dir / record["rounds"][0]["snapshot_path"]
    r1_actual = torch.load(r1_snap_path, map_location="cpu", weights_only=True)
    for key in init_state:
        assert torch.allclose(r1_actual[key], oracle_r1[key], atol=1e-6)

    for rnd in record["rounds"]:
        assert len(rnd["clients"]) == 4
        assert len({c["factory_id"] for c in rnd["clients"]}) == 4
        assert len({c["src_node_id"] for c in rnd["clients"]}) == 4
        assert set(APPROVED_CLIENT_METRIC_KEYS) == {
            "factory-index",
            "num-examples",
            "train-loss",
            "optimizer-steps",
            "elapsed-ms",
            "server-round",
        }

    # Final checkpoint reloads repeatably
    model_entry = record["models"][0]
    assert model_entry["state_dict_sha256"] == record["rounds"][1]["aggregate_state_sha256"]
    assert (
        state_dict_sha256(
            torch.load(
                runtime_dir / model_entry["artifact_path"],
                map_location="cpu",
                weights_only=True,
            )
        )
        == model_entry["state_dict_sha256"]
    )
    bundle_dir = (runtime_dir / model_entry["artifact_path"]).parent
    sample = [300.5, 310.2, 1500.0, 40.0, 120.0]
    b1 = load_checkpoint_bundle(bundle_dir, expected_sha256=model_entry["checksum"])
    b2 = load_checkpoint_bundle(bundle_dir, expected_sha256=model_entry["checksum"])
    p1 = predict_raw_record(b1, sample)
    p2 = predict_raw_record(b2, sample)
    assert abs(p1["failure_score"] - p2["failure_score"]) < 1e-6
