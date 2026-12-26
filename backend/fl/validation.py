"""Strict validation helpers for Flower client replies and coordinator boundaries."""

from __future__ import annotations

import math
from typing import Any

from flwr.app import Message

from backend.fl.constants import (
    APPROVED_CLIENT_METRIC_KEYS,
    ARRAY_RECORD_KEY,
    FACTORY_BY_PARTITION_ID,
    METRICS_RECORD_KEY,
    NUM_CLIENTS,
    WEIGHTED_BY_KEY,
)
from backend.fl.exceptions import RoundValidationError
from backend.ml.exceptions import CheckpointIntegrityError
from backend.ml.model import state_dict_sha256, validate_state_dict


def _require_strict_int(value: Any, key: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RoundValidationError(f"Metric {key!r} must be an int, got {value!r}.")
    if min_value is not None and value < min_value:
        raise RoundValidationError(
            f"Metric {key!r} must be >= {min_value}, got {value}."
        )
    return value


def _require_finite_float(value: Any, key: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RoundValidationError(f"Metric {key!r} must be numeric, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise RoundValidationError(f"Metric {key!r} must be finite, got {value!r}.")
    if min_value is not None and out < min_value:
        raise RoundValidationError(
            f"Metric {key!r} must be >= {min_value}, got {out}."
        )
    return out


def validate_and_extract_client_replies(
    replies: list[Message],
    *,
    expected_round: int,
    expected_num_clients: int = NUM_CLIENTS,
    arrayrecord_key: str = ARRAY_RECORD_KEY,
    metrics_key: str = METRICS_RECORD_KEY,
    weighted_by_key: str = WEIGHTED_BY_KEY,
    validate_model_schema: bool = True,
) -> list[dict[str, Any]]:
    """Reject missing, errored, duplicate, leaked, invalid-count, or non-finite replies."""
    if len(replies) != expected_num_clients:
        raise RoundValidationError(
            f"Round {expected_round}: expected {expected_num_clients} client replies, "
            f"received {len(replies)}."
        )

    seen_node_ids: set[int] = set()
    seen_partition_ids: set[int] = set()
    diagnostics: list[dict[str, Any]] = []

    for msg in replies:
        if msg.has_error():
            reason = msg.error.reason if msg.error is not None else "unknown error"
            raise RoundValidationError(
                f"Round {expected_round}: client reply error from node "
                f"{msg.metadata.src_node_id}: {reason}"
            )

        node_id = int(msg.metadata.src_node_id)
        if node_id in seen_node_ids:
            raise RoundValidationError(
                f"Round {expected_round}: duplicate reply from node_id={node_id}."
            )
        seen_node_ids.add(node_id)

        content = msg.content
        if set(content.array_records.keys()) != {arrayrecord_key}:
            raise RoundValidationError(
                f"Round {expected_round}: unexpected array_records keys "
                f"{sorted(content.array_records.keys())}."
            )
        if set(content.metric_records.keys()) != {metrics_key}:
            raise RoundValidationError(
                f"Round {expected_round}: unexpected metric_records keys "
                f"{sorted(content.metric_records.keys())}."
            )
        if content.config_records:
            raise RoundValidationError(
                f"Round {expected_round}: unexpected config_records in client reply: "
                f"{sorted(content.config_records.keys())}."
            )

        metrics = content.metric_records[metrics_key]
        if set(metrics.keys()) != APPROVED_CLIENT_METRIC_KEYS:
            raise RoundValidationError(
                f"Round {expected_round}: unapproved metric keys "
                f"{sorted(metrics.keys())}; expected {sorted(APPROVED_CLIENT_METRIC_KEYS)}."
            )

        partition_id = _require_strict_int(metrics["factory-index"], "factory-index", min_value=0)
        if partition_id >= expected_num_clients or partition_id >= len(FACTORY_BY_PARTITION_ID):
            raise RoundValidationError(
                f"Round {expected_round}: invalid factory-index {partition_id}."
            )
        if partition_id in seen_partition_ids:
            raise RoundValidationError(
                f"Round {expected_round}: duplicate factory-index {partition_id}."
            )
        seen_partition_ids.add(partition_id)

        reported_round = _require_strict_int(metrics["server-round"], "server-round", min_value=1)
        if reported_round != expected_round:
            raise RoundValidationError(
                f"Round {expected_round}: stale reply claiming server-round={reported_round}."
            )

        num_examples = _require_strict_int(
            metrics[weighted_by_key], weighted_by_key, min_value=1
        )
        train_loss = _require_finite_float(metrics["train-loss"], "train-loss", min_value=0.0)
        optimizer_steps = _require_strict_int(
            metrics["optimizer-steps"], "optimizer-steps", min_value=1
        )
        elapsed_ms = _require_finite_float(metrics["elapsed-ms"], "elapsed-ms", min_value=0.0)

        array_record = content.array_records[arrayrecord_key]
        state_dict = array_record.to_torch_state_dict()
        if validate_model_schema:
            try:
                validated_state = validate_state_dict(state_dict)
            except CheckpointIntegrityError as exc:
                raise RoundValidationError(
                    f"Round {expected_round}: invalid model update from "
                    f"{FACTORY_BY_PARTITION_ID[partition_id]}: {exc}"
                ) from exc
            tensor_hash = state_dict_sha256(validated_state)
        else:
            for key, tensor in state_dict.items():
                if not tensor.isfinite().all():
                    raise RoundValidationError(
                        f"Round {expected_round}: non-finite tensor {key!r} from "
                        f"{FACTORY_BY_PARTITION_ID[partition_id]}."
                    )
            tensor_hash = state_dict_sha256(state_dict)

        diagnostics.append(
            {
                "factory_id": FACTORY_BY_PARTITION_ID[partition_id],
                "partition_id": partition_id,
                "src_node_id": node_id,
                "num_examples": num_examples,
                "train_loss": train_loss,
                "optimizer_steps": optimizer_steps,
                "elapsed_ms": elapsed_ms,
                "state_dict_sha256": tensor_hash,
            }
        )

    expected_partitions = set(range(expected_num_clients))
    if seen_partition_ids != expected_partitions:
        raise RoundValidationError(
            f"Round {expected_round}: missing factories; got partition IDs "
            f"{sorted(seen_partition_ids)}, expected {sorted(expected_partitions)}."
        )

    diagnostics.sort(key=lambda item: item["partition_id"])
    return diagnostics
