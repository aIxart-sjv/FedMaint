"""Separate pooled centralized benchmark runner (Phase 4).

Only this benchmark module is permitted to combine the four factory training shards.
It must never be imported by or executed inside the Flower coordinator.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.partition import FACTORY_IDS, PartitionMode
from backend.data_tools.source import atomic_write_json, read_json
from backend.ml.checkpoints import save_checkpoint_bundle
from backend.ml.datasets import (
    TabularDataset,
    load_factory_shard,
    load_validation_dataset,
)
from backend.ml.exceptions import TrainingError
from backend.ml.metrics import evaluate_always_normal, evaluate_model
from backend.ml.model import (
    ARCHITECTURE_SPEC,
    DEFAULT_POS_WEIGHT,
    build_model_from_state,
    clone_state_dict,
    load_or_create_initial_state,
)
from backend.ml.trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MODEL_SEED,
    DEFAULT_ROUND_BOUNDARY_EPOCHS,
    generate_run_id,
    train_model_epochs,
    validate_hyperparameters,
)


@dataclass(frozen=True, slots=True)
class PooledTrainingData:
    """Verified pooled training dataset combined strictly from training shards."""

    dataset: TabularDataset
    dataset_sha256: str
    split_hash: str
    shard_counts_by_mode: dict[str, dict[str, int]]
    partition_hashes_by_mode: dict[str, str]
    verified_against_train_ids: bool


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _combine_scenario_shards(
    runtime_dir: Path,
    mode: PartitionMode,
) -> tuple[TabularDataset, dict[str, int], str, str, str]:
    shards = [load_factory_shard(runtime_dir, mode=mode, factory_id=fid) for fid in FACTORY_IDS]
    dataset_sha256 = shards[0].dataset_sha256
    split_hash = shards[0].split_hash
    partition_hash = shards[0].partition_hash
    shard_counts: dict[str, int] = {}

    for shard in shards:
        if shard.dataset_sha256 != dataset_sha256 or shard.split_hash != split_hash:
            raise TrainingError(
                f"Inconsistent dataset/split hashes across {mode} shards."
            )
        shard_counts[shard.factory_id] = len(shard.dataset)

    all_udis = np.concatenate([shard.dataset.udis for shard in shards])
    all_features = np.concatenate([shard.dataset.features for shard in shards], axis=0)
    all_labels = np.concatenate([shard.dataset.labels for shard in shards], axis=0)

    if len(np.unique(all_udis)) != int(all_udis.shape[0]):
        raise TrainingError(f"Duplicate UDI detected while pooling {mode} shards.")

    order = np.argsort(all_udis, kind="mergesort")
    pooled = TabularDataset(
        name="centralized-pooled-train",
        udis=all_udis[order].astype(np.int64),
        features=all_features[order].astype(np.float32),
        labels=all_labels[order].astype(np.float32),
    )
    return pooled, shard_counts, dataset_sha256, split_hash, partition_hash


def load_pooled_training_dataset(runtime_dir: Path) -> PooledTrainingData:
    """Pool training shards only, verifying exact count/ID parity against train_ids."""
    available_modes: list[PartitionMode] = [
        mode
        for mode in ("iid", "noniid")
        if (runtime_dir / "partitions" / mode / "manifest.json").is_file()
    ]
    if not available_modes:
        raise TrainingError(
            "No factory partition manifests found under runtime/partitions/. "
            "Run `python -m backend.cli partition --mode both` first."
        )

    membership_path = runtime_dir / "splits" / "membership.json"
    if not membership_path.is_file():
        raise TrainingError(
            f"Missing split membership at {membership_path}. "
            "Run `python -m backend.cli prepare` first."
        )
    try:
        membership = read_json(membership_path)
    except DataPreparationError as exc:
        raise TrainingError(str(exc)) from exc

    train_id_set = {int(udi) for udi in membership["train_ids"]}
    val_id_set = {int(udi) for udi in membership["validation_ids"]}
    test_id_set = {int(udi) for udi in membership["test_ids"]}
    expected_split_hash = str(membership["hashes"]["split"])
    expected_dataset_sha = str(membership["dataset_sha256"])

    pooled_dataset: TabularDataset | None = None
    shard_counts_by_mode: dict[str, dict[str, int]] = {}
    partition_hashes_by_mode: dict[str, str] = {}

    for mode in available_modes:
        candidate, counts, ds_sha, sp_hash, part_hash = _combine_scenario_shards(
            runtime_dir, mode
        )
        if ds_sha != expected_dataset_sha or sp_hash != expected_split_hash:
            raise TrainingError(
                f"Partition {mode} hashes do not match splits/membership.json."
            )
        candidate_ids = set(candidate.udis.tolist())
        if candidate_ids & val_id_set:
            raise TrainingError(f"Validation ID leakage detected in pooled {mode} shards.")
        if candidate_ids & test_id_set:
            raise TrainingError(f"Test ID leakage detected in pooled {mode} shards.")
        if candidate_ids != train_id_set:
            raise TrainingError(
                f"Pooled {mode} shard IDs ({len(candidate_ids)}) do not match "
                f"train_ids ({len(train_id_set)})."
            )
        if sum(counts.values()) != len(candidate):
            raise TrainingError(
                f"Pooled count ({len(candidate)}) does not equal sum of {mode} shards "
                f"({sum(counts.values())})."
            )
        shard_counts_by_mode[mode] = counts
        partition_hashes_by_mode[mode] = part_hash
        if pooled_dataset is None:
            pooled_dataset = candidate
        else:
            if not np.array_equal(pooled_dataset.udis, candidate.udis):
                raise TrainingError(
                    "Pooled training IDs differ across iid and noniid partitions."
                )
            if not np.array_equal(pooled_dataset.labels, candidate.labels):
                raise TrainingError(
                    "Pooled training labels differ across iid and noniid partitions."
                )

    assert pooled_dataset is not None
    return PooledTrainingData(
        dataset=pooled_dataset,
        dataset_sha256=expected_dataset_sha,
        split_hash=expected_split_hash,
        shard_counts_by_mode=shard_counts_by_mode,
        partition_hashes_by_mode=partition_hashes_by_mode,
        verified_against_train_ids=True,
    )


def run_centralized_training(
    runtime_dir: Path,
    *,
    epochs: int,
    seed: int = DEFAULT_MODEL_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    round_boundary_epochs: int = DEFAULT_ROUND_BOUNDARY_EPOCHS,
    run_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Train the pooled centralized benchmark and compare against always-normal on validation."""
    validate_hyperparameters(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        seed=seed,
        round_boundary_epochs=round_boundary_epochs,
    )
    started_at = _utc_now_iso()
    run_id = (
        run_id if run_id is not None else generate_run_id("centralized", None, seed, epochs)
    )
    run_dir = runtime_dir / "runs" / run_id
    if run_dir.exists():
        raise TrainingError(f"Refusing to overwrite existing run directory: {run_dir}")

    initial_state, init_state_hash, _ = load_or_create_initial_state(runtime_dir, seed)
    pooled = load_pooled_training_dataset(runtime_dir)
    validation = load_validation_dataset(runtime_dir)

    if pooled.split_hash != validation.split_hash:
        raise TrainingError("Split hash mismatch between pooled training data and validation.")
    if pooled.dataset_sha256 != validation.dataset_sha256:
        raise TrainingError("Dataset hash mismatch between pooled training data and validation.")

    fit_result = train_model_epochs(
        initial_state=clone_state_dict(initial_state),
        dataset=pooled.dataset,
        client_id="centralized",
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
    always_normal = evaluate_always_normal(validation.dataset)

    model_id = f"{run_id}-centralized"
    bundle_dir = run_dir / "models" / model_id
    model_path, meta_path, file_sha256 = save_checkpoint_bundle(
        bundle_dir=bundle_dir,
        model_id=model_id,
        run_id=run_id,
        method="centralized",
        mode=None,
        factory_id=None,
        state_dict=fit_result.state_dict,
        seed=seed,
        selected_threshold=selected_threshold,
        dataset_sha256=pooled.dataset_sha256,
        split_hash=validation.split_hash,
        partition_hash=None,
        pos_weight=pos_weight,
        extra_metadata={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "round_boundary_epochs": round_boundary_epochs,
            "optimizer_steps": fit_result.total_optimizer_steps,
            "train_sample_count": len(pooled.dataset),
            "train_positive_count": pooled.dataset.positive_count,
            "elapsed_ms": fit_result.total_elapsed_ms,
            "init_state_sha256": init_state_hash,
            "epoch_history": [entry.to_dict() for entry in fit_result.epoch_history],
        },
    )

    ended_at = _utc_now_iso()
    model_record: dict[str, Any] = {
        "model_id": model_id,
        "factory_id": None,
        "artifact_path": str(model_path.relative_to(runtime_dir)),
        "meta_path": str(meta_path.relative_to(runtime_dir)),
        "checksum": file_sha256,
        "state_dict_sha256": fit_result.state_sha256,
        "train_sample_count": len(pooled.dataset),
        "train_positive_count": pooled.dataset.positive_count,
        "optimizer_steps": fit_result.total_optimizer_steps,
        "elapsed_ms": fit_result.total_elapsed_ms,
        "final_train_loss": fit_result.epoch_history[-1].train_loss,
        "epoch_history": [entry.to_dict() for entry in fit_result.epoch_history],
        "selected_threshold": selected_threshold,
        "validation_metrics_selected": val_selected.to_dict(),
        "validation_metrics_fixed_0_5": val_fixed.to_dict(),
    }

    run_record: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "method": "centralized",
        "mode": None,
        "status": "succeeded",
        "evaluation_split": "validation",
        "started_at": started_at,
        "ended_at": ended_at,
        "config": {
            "method": "centralized",
            "mode": None,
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
        "dataset_sha256": pooled.dataset_sha256,
        "split_hash": validation.split_hash,
        "partition_hash": None,
        "partition_hashes_by_mode": pooled.partition_hashes_by_mode,
        "init_state_sha256": init_state_hash,
        "pooled_verification": {
            "pooled_count": len(pooled.dataset),
            "pooled_positive_count": pooled.dataset.positive_count,
            "shard_counts_by_mode": pooled.shard_counts_by_mode,
            "verified_against_train_ids": pooled.verified_against_train_ids,
        },
        "always_normal_baseline": {
            "method": "always_normal",
            "evaluation_split": "validation",
            "constant_score": 0.0,
            "metrics": always_normal.to_dict(),
        },
        "models": [model_record],
    }
    atomic_write_json(run_dir / "run.json", run_record)
    return run_dir, run_record
