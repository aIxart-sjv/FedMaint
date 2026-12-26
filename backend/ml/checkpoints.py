"""Trusted local checkpoint bundle persistence, checksum verification, and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import (
    atomic_write_bytes,
    atomic_write_json,
    compute_sha256,
    read_json,
)
from backend.ml.exceptions import CheckpointIntegrityError
from backend.ml.features import (
    FEATURE_SPECS,
    TRANSFORM_VERSION,
    transform_feature_matrix,
    transform_feature_vector,
)
from backend.ml.metrics import FIXED_THRESHOLD, score_features
from backend.ml.model import (
    ARCHITECTURE_SPEC,
    FedMaintMLP,
    build_model_from_state,
    serialize_state_dict,
    state_dict_sha256,
    validate_state_dict,
)

MODEL_WEIGHTS_FILENAME = "model.pt"
CHECKPOINT_META_FILENAME = "checkpoint.json"


@dataclass(frozen=True, slots=True)
class CheckpointBundle:
    """Reloaded model and verified metadata for offline or API inference."""

    model: FedMaintMLP
    metadata: dict[str, Any]
    model_path: Path
    meta_path: Path


def save_checkpoint_bundle(
    bundle_dir: Path,
    *,
    model_id: str,
    run_id: str,
    method: str,
    mode: str | None,
    factory_id: str | None,
    state_dict: dict[str, torch.Tensor],
    seed: int,
    selected_threshold: float,
    dataset_sha256: str,
    split_hash: str,
    partition_hash: str | None,
    pos_weight: float,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path, str]:
    """Atomically write pure state_dict (model.pt) plus JSON metadata (checkpoint.json)."""
    validated_state = validate_state_dict(state_dict)
    raw_weights = serialize_state_dict(validated_state)
    file_sha256 = compute_sha256(raw_weights)
    tensor_sha256 = state_dict_sha256(validated_state)

    model_path = bundle_dir / MODEL_WEIGHTS_FILENAME
    meta_path = bundle_dir / CHECKPOINT_META_FILENAME
    if model_path.exists() or meta_path.exists():
        raise CheckpointIntegrityError(
            f"Refusing to overwrite existing checkpoint bundle at {bundle_dir}."
        )

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "model_id": model_id,
        "run_id": run_id,
        "method": method,
        "mode": mode,
        "factory_id": factory_id,
        "architecture": ARCHITECTURE_SPEC,
        "transform_version": TRANSFORM_VERSION,
        "transform_constants": [spec.to_dict() for spec in FEATURE_SPECS],
        "ordered_units": [spec.unit for spec in FEATURE_SPECS],
        "selected_threshold": float(selected_threshold),
        "fixed_threshold": FIXED_THRESHOLD,
        "seed": int(seed),
        "pos_weight": float(pos_weight),
        "dataset_sha256": dataset_sha256,
        "split_hash": split_hash,
        "partition_hash": partition_hash,
        "model_filename": MODEL_WEIGHTS_FILENAME,
        "model_sha256": file_sha256,
        "state_dict_sha256": tensor_sha256,
        "score_calibration_note": (
            "Model trained with BCEWithLogitsLoss pos_weight > 1. "
            "Sigmoid output is a failure score, not a calibrated probability."
        ),
    }
    if extra_metadata:
        metadata["training"] = extra_metadata

    atomic_write_bytes(model_path, raw_weights)
    atomic_write_json(meta_path, metadata)
    return model_path, meta_path, file_sha256


def load_checkpoint_bundle(
    bundle_dir: Path,
    *,
    expected_sha256: str | None = None,
) -> CheckpointBundle:
    """Verify checksums, schema, and transform parity before loading model weights on CPU."""
    meta_path = bundle_dir / CHECKPOINT_META_FILENAME
    model_path = bundle_dir / MODEL_WEIGHTS_FILENAME
    if not meta_path.is_file() or not model_path.is_file():
        raise CheckpointIntegrityError(f"Incomplete checkpoint bundle in {bundle_dir}.")

    try:
        metadata = read_json(meta_path)
    except DataPreparationError as exc:
        raise CheckpointIntegrityError(str(exc)) from exc

    if metadata.get("transform_version") != TRANSFORM_VERSION:
        raise CheckpointIntegrityError(
            f"Incompatible transform_version {metadata.get('transform_version')!r}; "
            f"expected {TRANSFORM_VERSION!r}."
        )
    if metadata.get("architecture") != ARCHITECTURE_SPEC:
        raise CheckpointIntegrityError(
            f"Incompatible architecture spec in {meta_path}."
        )

    raw_bytes = model_path.read_bytes()
    actual_file_sha = compute_sha256(raw_bytes)
    recorded_file_sha = metadata.get("model_sha256")
    if actual_file_sha != recorded_file_sha:
        raise CheckpointIntegrityError(
            f"Checkpoint checksum mismatch for {model_path} "
            f"(actual={actual_file_sha}, recorded={recorded_file_sha})."
        )
    if expected_sha256 is not None and actual_file_sha != expected_sha256:
        raise CheckpointIntegrityError(
            f"Checkpoint checksum mismatch against expected value "
            f"(actual={actual_file_sha}, expected={expected_sha256})."
        )

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    validated_state = validate_state_dict(state_dict)
    actual_state_sha = state_dict_sha256(validated_state)
    recorded_state_sha = metadata.get("state_dict_sha256")
    if recorded_state_sha is not None and actual_state_sha != recorded_state_sha:
        raise CheckpointIntegrityError(
            f"Checkpoint state_dict hash mismatch for {model_path}."
        )

    model = build_model_from_state(validated_state)
    model.eval()
    return CheckpointBundle(
        model=model,
        metadata=metadata,
        model_path=model_path,
        meta_path=meta_path,
    )


def predict_raw_record(
    bundle: CheckpointBundle,
    raw_values: list[float] | tuple[float, ...],
) -> dict[str, Any]:
    """Score one ordered raw sensor record using the bundle's threshold and transform contract."""
    scaled = transform_feature_vector(raw_values).reshape(1, 5)
    score = float(score_features(bundle.model, scaled)[0])
    threshold = float(bundle.metadata["selected_threshold"])
    return {
        "model_id": bundle.metadata["model_id"],
        "run_id": bundle.metadata["run_id"],
        "failure_score": score,
        "threshold": threshold,
        "predicted_failure": bool(score >= threshold),
        "transform_version": bundle.metadata["transform_version"],
        "score_note": "Snapshot failure score (not a calibrated probability or time forecast).",
    }


def predict_raw_batch(
    bundle: CheckpointBundle,
    raw_matrix: np.ndarray,
) -> np.ndarray:
    """Score a batch of ordered raw sensor vectors on CPU with no gradients."""
    scaled = transform_feature_matrix(raw_matrix)
    return score_features(bundle.model, scaled)
