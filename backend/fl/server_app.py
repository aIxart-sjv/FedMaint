"""Flower ServerApp coordinating FedAvg rounds with offline validation snapshots."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

from backend.data_tools.source import atomic_write_bytes, atomic_write_json, read_json
from backend.fl.constants import FL_CONFIG_ENV_VAR, NUM_CLIENTS
from backend.fl.exceptions import FederationError
from backend.fl.strategy import StrictFedAvg
from backend.ml.checkpoints import save_checkpoint_bundle
from backend.ml.datasets import load_validation_dataset
from backend.ml.metrics import evaluate_model
from backend.ml.model import (
    build_model_from_state,
    serialize_state_dict,
    state_dict_sha256,
    validate_state_dict,
)

app = ServerApp()


def _metrics_to_record(metrics_dict: dict[str, Any]) -> MetricRecord:
    record_values: dict[str, int | float] = {
        "threshold": float(metrics_dict["threshold"]),
        "precision": float(metrics_dict["precision"]),
        "recall": float(metrics_dict["recall"]),
        "f1": float(metrics_dict["f1"]),
        "accuracy": float(metrics_dict["accuracy"]),
        "tp": int(metrics_dict["tp"]),
        "fp": int(metrics_dict["fp"]),
        "tn": int(metrics_dict["tn"]),
        "fn": int(metrics_dict["fn"]),
    }
    ap = metrics_dict["average_precision"]
    if ap is not None:
        record_values["average-precision"] = float(ap)
    return MetricRecord(record_values)


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Execute StrictFedAvg rounds, snapshot aggregates, evaluate on validation, save final."""
    del context  # Config is passed through immutable fl_config.json referenced by env var.
    config_path_raw = os.environ.get(FL_CONFIG_ENV_VAR)
    if not config_path_raw:
        raise FederationError(f"Missing required environment variable {FL_CONFIG_ENV_VAR}.")
    config_path = Path(config_path_raw)
    cfg = read_json(config_path)

    run_dir = Path(str(cfg["run_dir"]))
    runtime_dir = Path(str(cfg["runtime_dir"]))
    run_id = str(cfg["run_id"])
    mode = str(cfg["mode"])
    num_rounds = int(cfg["rounds"])
    local_epochs = int(cfg["local_epochs"])
    batch_size = int(cfg["batch_size"])
    learning_rate = float(cfg["learning_rate"])
    pos_weight = float(cfg["pos_weight"])
    seed = int(cfg["seed"])
    dataset_sha256 = str(cfg["dataset_sha256"])
    split_hash = str(cfg["split_hash"])
    partition_hash = str(cfg["partition_hash"])
    init_state_path = Path(str(cfg["init_state_path"]))
    expected_init_hash = str(cfg["init_state_sha256"])

    loaded_init = torch.load(init_state_path, map_location="cpu", weights_only=True)
    initial_state = validate_state_dict(loaded_init)
    actual_init_hash = state_dict_sha256(initial_state)
    if actual_init_hash != expected_init_hash:
        raise FederationError(
            f"Initial state hash mismatch: actual={actual_init_hash}, "
            f"expected={expected_init_hash}."
        )

    # Independent offline evaluator reads validation split only (test remains locked).
    validation = load_validation_dataset(runtime_dir)
    if validation.split_hash != split_hash or validation.dataset_sha256 != dataset_sha256:
        raise FederationError("Validation split hash mismatch inside ServerApp.")

    round_history: list[dict[str, Any]] = []
    initial_eval: dict[str, Any] = {}
    strategy = StrictFedAvg(expected_num_clients=NUM_CLIENTS, validate_model_schema=True)

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        state_dict = validate_state_dict(arrays.to_torch_state_dict())
        state_hash = state_dict_sha256(state_dict)
        model = build_model_from_state(state_dict)
        selected_threshold, val_selected, val_fixed = evaluate_model(model, validation.dataset)

        if server_round == 0:
            initial_eval["state_dict_sha256"] = state_hash
            initial_eval["selected_threshold"] = selected_threshold
            initial_eval["validation_metrics_selected"] = val_selected.to_dict()
            initial_eval["validation_metrics_fixed_0_5"] = val_fixed.to_dict()
            atomic_write_json(run_dir / "events" / "round_000.json", initial_eval)
            return _metrics_to_record(val_selected.to_dict())

        round_record = strategy.round_records.get(server_round)
        if round_record is None:
            raise FederationError(f"Missing aggregated round record for round {server_round}.")
        if round_record["aggregate_state_sha256"] != state_hash:
            raise FederationError(
                f"Round {server_round} snapshot hash mismatch between aggregation and evaluation."
            )

        snapshot_path = run_dir / "rounds" / f"round_{server_round:03d}" / "model.pt"
        atomic_write_bytes(snapshot_path, serialize_state_dict(state_dict))

        event_payload = {
            **round_record,
            "snapshot_path": str(snapshot_path.relative_to(runtime_dir)),
            "selected_threshold": selected_threshold,
            "validation_metrics_selected": val_selected.to_dict(),
            "validation_metrics_fixed_0_5": val_fixed.to_dict(),
        }
        atomic_write_json(run_dir / "events" / f"round_{server_round:03d}.json", event_payload)
        round_history.append(event_payload)
        return _metrics_to_record(val_selected.to_dict())

    train_config = ConfigRecord(
        {
            "runtime-dir": str(runtime_dir.resolve()),
            "mode": mode,
            "model-seed": seed,
            "local-epochs": local_epochs,
            "batch-size": batch_size,
            "learning-rate": learning_rate,
            "pos-weight": pos_weight,
        }
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord.from_torch_state_dict(initial_state),
        num_rounds=num_rounds,
        train_config=train_config,
        evaluate_fn=evaluate_fn,
    )

    if len(round_history) != num_rounds:
        raise FederationError(
            f"Expected {num_rounds} completed rounds, got {len(round_history)}."
        )
    if round_history[0]["broadcast_state_sha256"] != expected_init_hash:
        raise FederationError("Round 1 broadcast state did not match canonical initial state.")
    for prev, curr in zip(round_history, round_history[1:], strict=False):
        if curr["broadcast_state_sha256"] != prev["aggregate_state_sha256"]:
            raise FederationError(
                f"Round {curr['round_no']} broadcast hash mismatch against "
                f"round {prev['round_no']} aggregate."
            )

    final_state = validate_state_dict(result.arrays.to_torch_state_dict())
    final_state_hash = state_dict_sha256(final_state)
    final_round = round_history[-1]
    if final_state_hash != final_round["aggregate_state_sha256"]:
        raise FederationError("Final Flower result arrays do not match last round aggregate.")

    final_threshold = float(final_round["selected_threshold"])
    model_id = f"{run_id}-global"
    bundle_dir = run_dir / "models" / model_id
    total_optimizer_steps = sum(
        client["optimizer_steps"] for rnd in round_history for client in rnd["clients"]
    )
    total_train_elapsed_ms = sum(rnd["train_elapsed_ms"] for rnd in round_history)

    model_path, meta_path, file_sha256 = save_checkpoint_bundle(
        bundle_dir=bundle_dir,
        model_id=model_id,
        run_id=run_id,
        method="fedavg",
        mode=mode,
        factory_id=None,
        state_dict=final_state,
        seed=seed,
        selected_threshold=final_threshold,
        dataset_sha256=dataset_sha256,
        split_hash=split_hash,
        partition_hash=partition_hash,
        pos_weight=pos_weight,
        extra_metadata={
            "rounds": num_rounds,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer_steps_total": total_optimizer_steps,
            "elapsed_ms": total_train_elapsed_ms,
            "init_state_sha256": expected_init_hash,
        },
    )

    server_result = {
        "model": {
            "model_id": model_id,
            "factory_id": None,
            "artifact_path": str(model_path.relative_to(runtime_dir)),
            "meta_path": str(meta_path.relative_to(runtime_dir)),
            "checksum": file_sha256,
            "state_dict_sha256": final_state_hash,
            "optimizer_steps_total": total_optimizer_steps,
            "total_client_examples_per_round": final_round["total_client_examples"],
            "elapsed_ms": total_train_elapsed_ms,
            "selected_threshold": final_threshold,
            "validation_metrics_selected": final_round["validation_metrics_selected"],
            "validation_metrics_fixed_0_5": final_round["validation_metrics_fixed_0_5"],
        },
        "initial_evaluation": initial_eval,
        "rounds": round_history,
    }
    atomic_write_json(run_dir / "server_result.json", server_result)
