"""Flower ClientApp executing local shard training for one logical factory (F1-F4)."""

from __future__ import annotations

from pathlib import Path

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from backend.fl.constants import (
    ARRAY_RECORD_KEY,
    CONFIG_RECORD_KEY,
    FACTORY_BY_PARTITION_ID,
    METRICS_RECORD_KEY,
    WEIGHTED_BY_KEY,
)
from backend.fl.exceptions import FederationError
from backend.ml.datasets import load_factory_shard
from backend.ml.model import validate_state_dict
from backend.ml.trainer import train_model_epochs

app = ClientApp()


@app.train()
def train_client(msg: Message, context: Context) -> Message:
    """Load strictly this node's designated factory shard, fit E epochs, return weights+scalars."""
    node_config = context.node_config
    if "partition-id" not in node_config:
        raise FederationError("Client node_config missing required 'partition-id'.")
    partition_id = int(node_config["partition-id"])
    if partition_id < 0 or partition_id >= len(FACTORY_BY_PARTITION_ID):
        raise FederationError(f"Invalid partition-id {partition_id}; expected 0..3.")
    factory_id = FACTORY_BY_PARTITION_ID[partition_id]

    cfg = msg.content.config_records[CONFIG_RECORD_KEY]
    runtime_dir = Path(str(cfg["runtime-dir"]))
    mode = str(cfg["mode"])
    if mode not in ("iid", "noniid"):
        raise FederationError(f"Invalid mode {mode!r} in Flower round config.")

    server_round = int(cfg["server-round"])
    model_seed = int(cfg["model-seed"])
    local_epochs = int(cfg["local-epochs"])
    batch_size = int(cfg["batch-size"])
    learning_rate = float(cfg["learning-rate"])
    pos_weight = float(cfg["pos-weight"])

    incoming_arrays = msg.content.array_records[ARRAY_RECORD_KEY]
    initial_state = validate_state_dict(incoming_arrays.to_torch_state_dict())

    # Each logical client reads strictly its own shard by scenario and immutable factory ID.
    shard = load_factory_shard(runtime_dir, mode=mode, factory_id=factory_id)  # type: ignore[arg-type]
    start_epoch = (server_round - 1) * local_epochs + 1

    fit_result = train_model_epochs(
        initial_state=initial_state,
        dataset=shard.dataset,
        client_id=factory_id,
        model_seed=model_seed,
        epochs=local_epochs,
        start_epoch=start_epoch,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        round_boundary_epochs=local_epochs,
    )

    updated_arrays = ArrayRecord.from_torch_state_dict(fit_result.state_dict)
    metrics = MetricRecord(
        {
            "factory-index": partition_id,
            WEIGHTED_BY_KEY: len(shard.dataset),
            "train-loss": float(fit_result.epoch_history[-1].train_loss),
            "optimizer-steps": int(fit_result.total_optimizer_steps),
            "elapsed-ms": float(fit_result.total_elapsed_ms),
            "server-round": server_round,
        }
    )
    content = RecordDict(
        {
            ARRAY_RECORD_KEY: updated_arrays,
            METRICS_RECORD_KEY: metrics,
        }
    )
    return msg.create_reply(content=content)
