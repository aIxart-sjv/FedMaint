"""Shared CPU PyTorch training loop and Phase 3 independent local training runner."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.data_tools.partition import FACTORY_IDS, PartitionMode
from backend.data_tools.source import atomic_write_json
from backend.ml.checkpoints import save_checkpoint_bundle
from backend.ml.datasets import TabularDataset, load_factory_shard, load_validation_dataset
from backend.ml.exceptions import TrainingError
from backend.ml.metrics import evaluate_model
from backend.ml.model import (
    ARCHITECTURE_SPEC,
    DEFAULT_POS_WEIGHT,
    FedMaintMLP,
    build_model_from_state,
    clone_state_dict,
    load_or_create_initial_state,
    state_dict_sha256,
)

DEFAULT_MODEL_SEED = 11
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_ROUND_BOUNDARY_EPOCHS = 1


@dataclass(frozen=True, slots=True)
class EpochStats:
    """Scalar training loss, optimizer steps, and timing for one epoch."""

    epoch: int
    train_loss: float
    optimizer_steps: int
    sample_count: int
    shuffle_seed: int
    adam_reset: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "optimizer_steps": self.optimizer_steps,
            "sample_count": self.sample_count,
            "shuffle_seed": self.shuffle_seed,
            "adam_reset": self.adam_reset,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True, slots=True)
class FitResult:
    """Updated CPU float32 model state plus diagnostics after local fitting."""

    state_dict: dict[str, torch.Tensor]
    state_sha256: str
    total_optimizer_steps: int
    total_elapsed_ms: float
    epoch_history: list[EpochStats]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def derive_shuffle_seed(model_seed: int, client_id: str, epoch: int) -> int:
    """Derive a deterministic 63-bit shuffle seed from (model_seed, client_id, epoch)."""
    digest = hashlib.sha256(f"{model_seed}:{client_id}:{epoch}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFFFFFFFFFFFFFF


def validate_hyperparameters(
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    pos_weight: float,
    seed: int,
    round_boundary_epochs: int,
) -> None:
    """Validate training hyperparameters before constructing tensors or optimizers."""
    if epochs < 1 or epochs > 100:
        raise TrainingError(f"epochs must be between 1 and 100, got {epochs}.")
    if batch_size < 1 or batch_size > 512:
        raise TrainingError(f"batch_size must be between 1 and 512, got {batch_size}.")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0 or learning_rate > 0.1:
        raise TrainingError(f"learning_rate must be in (0, 0.1], got {learning_rate}.")
    if not np.isfinite(pos_weight) or pos_weight <= 0.0:
        raise TrainingError(f"pos_weight must be positive and finite, got {pos_weight}.")
    if seed < 0:
        raise TrainingError(f"seed must be non-negative, got {seed}.")
    if round_boundary_epochs < 1:
        raise TrainingError(
            f"round_boundary_epochs must be >= 1, got {round_boundary_epochs}."
        )


def train_model_epochs(
    initial_state: dict[str, torch.Tensor],
    dataset: TabularDataset,
    *,
    client_id: str,
    model_seed: int,
    epochs: int,
    start_epoch: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    round_boundary_epochs: int = DEFAULT_ROUND_BOUNDARY_EPOCHS,
) -> FitResult:
    """Fit FedMaintMLP on CPU float32 using BCEWithLogitsLoss and round-boundary Adam resets."""
    if len(dataset) == 0:
        raise TrainingError(f"Cannot train on empty dataset {dataset.name!r}.")
    validate_hyperparameters(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        seed=model_seed,
        round_boundary_epochs=round_boundary_epochs,
    )

    model: FedMaintMLP = build_model_from_state(initial_state)
    model.train()
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32)
    )
    features_t = torch.from_numpy(np.ascontiguousarray(dataset.features, dtype=np.float32))
    labels_t = torch.from_numpy(np.ascontiguousarray(dataset.labels, dtype=np.float32))
    tensor_ds = TensorDataset(features_t, labels_t)

    optimizer: torch.optim.Adam | None = None
    history: list[EpochStats] = []
    total_steps = 0
    total_start = time.perf_counter()

    for offset in range(epochs):
        epoch_no = start_epoch + offset
        reset_adam = optimizer is None or (offset % round_boundary_epochs == 0)
        if reset_adam:
            optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
        assert optimizer is not None

        shuffle_seed = derive_shuffle_seed(model_seed, client_id, epoch_no)
        loader_gen = torch.Generator(device="cpu").manual_seed(shuffle_seed)
        loader = DataLoader(
            tensor_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            generator=loader_gen,
        )

        epoch_start = time.perf_counter()
        loss_sum = 0.0
        sample_count = 0
        epoch_steps = 0

        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if not torch.isfinite(loss):
                raise TrainingError(
                    f"Non-finite training loss at epoch {epoch_no} for {client_id}: {loss.item()}."
                )
            loss.backward()
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            loss_sum += float(loss.item()) * batch_n
            sample_count += batch_n
            epoch_steps += 1

        elapsed_ms = (time.perf_counter() - epoch_start) * 1000.0
        mean_loss = loss_sum / sample_count
        if not np.isfinite(mean_loss):
            raise TrainingError(f"Non-finite mean epoch loss for {client_id} at epoch {epoch_no}.")

        total_steps += epoch_steps
        history.append(
            EpochStats(
                epoch=epoch_no,
                train_loss=float(mean_loss),
                optimizer_steps=epoch_steps,
                sample_count=sample_count,
                shuffle_seed=shuffle_seed,
                adam_reset=reset_adam,
                elapsed_ms=float(elapsed_ms),
            )
        )

    final_state = clone_state_dict(model.state_dict())
    for key, tensor in final_state.items():
        if not torch.isfinite(tensor).all():
            raise TrainingError(
                f"Non-finite weight detected in {key!r} after training {client_id}."
            )

    total_elapsed_ms = (time.perf_counter() - total_start) * 1000.0
    return FitResult(
        state_dict=final_state,
        state_sha256=state_dict_sha256(final_state),
        total_optimizer_steps=total_steps,
        total_elapsed_ms=float(total_elapsed_ms),
        epoch_history=history,
    )


def generate_run_id(method: str, mode: str | None, seed: int, epochs: int) -> str:
    """Create a unique immutable run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    mode_part = f"-{mode}" if mode else ""
    return f"{method}{mode_part}-s{seed}-e{epochs}-{stamp}-{suffix}"


def run_local_training(
    runtime_dir: Path,
    *,
    mode: PartitionMode,
    epochs: int,
    seed: int = DEFAULT_MODEL_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    round_boundary_epochs: int = DEFAULT_ROUND_BOUNDARY_EPOCHS,
    run_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Train four independent local models (F1-F4) from one shared seed initialization."""
    validate_hyperparameters(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        seed=seed,
        round_boundary_epochs=round_boundary_epochs,
    )
    started_at = _utc_now_iso()
    run_id = run_id if run_id is not None else generate_run_id("local", mode, seed, epochs)
    run_dir = runtime_dir / "runs" / run_id
    if run_dir.exists():
        raise TrainingError(f"Refusing to overwrite existing run directory: {run_dir}")

    initial_state, init_state_hash, _ = load_or_create_initial_state(runtime_dir, seed)
    validation = load_validation_dataset(runtime_dir)

    model_records: list[dict[str, Any]] = []
    partition_hash: str | None = None
    dataset_sha256: str | None = None

    for factory_id in FACTORY_IDS:
        shard = load_factory_shard(runtime_dir, mode=mode, factory_id=factory_id)
        if shard.split_hash != validation.split_hash:
            raise TrainingError(
                f"Split hash mismatch between shard {mode}/{factory_id} and validation split."
            )
        if shard.dataset_sha256 != validation.dataset_sha256:
            raise TrainingError(
                f"Dataset hash mismatch between shard {mode}/{factory_id} and validation split."
            )
        partition_hash = shard.partition_hash
        dataset_sha256 = shard.dataset_sha256

        fit_result = train_model_epochs(
            initial_state=clone_state_dict(initial_state),
            dataset=shard.dataset,
            client_id=factory_id,
            model_seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            pos_weight=pos_weight,
            round_boundary_epochs=round_boundary_epochs,
        )

        trained_model = build_model_from_state(fit_result.state_dict)
        selected_threshold, val_selected, val_fixed = evaluate_model(
            trained_model, validation.dataset
        )

        model_id = f"{run_id}-{factory_id.lower()}"
        bundle_dir = run_dir / "models" / model_id
        model_path, meta_path, file_sha256 = save_checkpoint_bundle(
            bundle_dir=bundle_dir,
            model_id=model_id,
            run_id=run_id,
            method="local",
            mode=mode,
            factory_id=factory_id,
            state_dict=fit_result.state_dict,
            seed=seed,
            selected_threshold=selected_threshold,
            dataset_sha256=shard.dataset_sha256,
            split_hash=validation.split_hash,
            partition_hash=shard.partition_hash,
            pos_weight=pos_weight,
            extra_metadata={
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "round_boundary_epochs": round_boundary_epochs,
                "optimizer_steps": fit_result.total_optimizer_steps,
                "train_sample_count": len(shard.dataset),
                "train_positive_count": shard.dataset.positive_count,
                "elapsed_ms": fit_result.total_elapsed_ms,
                "init_state_sha256": init_state_hash,
                "epoch_history": [entry.to_dict() for entry in fit_result.epoch_history],
            },
        )

        model_records.append(
            {
                "model_id": model_id,
                "factory_id": factory_id,
                "artifact_path": str(model_path.relative_to(runtime_dir)),
                "meta_path": str(meta_path.relative_to(runtime_dir)),
                "checksum": file_sha256,
                "state_dict_sha256": fit_result.state_sha256,
                "shard_sha256": shard.shard_sha256,
                "train_sample_count": len(shard.dataset),
                "train_positive_count": shard.dataset.positive_count,
                "optimizer_steps": fit_result.total_optimizer_steps,
                "elapsed_ms": fit_result.total_elapsed_ms,
                "final_train_loss": fit_result.epoch_history[-1].train_loss,
                "epoch_history": [entry.to_dict() for entry in fit_result.epoch_history],
                "selected_threshold": selected_threshold,
                "validation_metrics_selected": val_selected.to_dict(),
                "validation_metrics_fixed_0_5": val_fixed.to_dict(),
            }
        )

    ended_at = _utc_now_iso()
    run_record: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "method": "local",
        "mode": mode,
        "status": "succeeded",
        "evaluation_split": "validation",
        "started_at": started_at,
        "ended_at": ended_at,
        "config": {
            "method": "local",
            "mode": mode,
            "epochs": epochs,
            "seed": seed,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "pos_weight": pos_weight,
            "round_boundary_epochs": round_boundary_epochs,
            "architecture": ARCHITECTURE_SPEC,
            "optimizer_reset_policy": (
                "Adam optimizer recreated at every round_boundary_epochs boundary "
                "to match FedAvg round resets across all methods."
            ),
        },
        "dataset_sha256": dataset_sha256,
        "split_hash": validation.split_hash,
        "partition_hash": partition_hash,
        "init_state_sha256": init_state_hash,
        "models": model_records,
    }
    atomic_write_json(run_dir / "run.json", run_record)
    return run_dir, run_record
