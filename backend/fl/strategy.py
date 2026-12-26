"""Strict Flower FedAvg strategy enforcing quorum, finiteness, and round continuity."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg

from backend.fl.constants import (
    ARRAY_RECORD_KEY,
    CONFIG_RECORD_KEY,
    METRICS_RECORD_KEY,
    NUM_CLIENTS,
    WEIGHTED_BY_KEY,
)
from backend.fl.exceptions import RoundValidationError
from backend.fl.validation import validate_and_extract_client_replies
from backend.ml.exceptions import CheckpointIntegrityError
from backend.ml.model import state_dict_sha256, validate_state_dict

RoundHook = Callable[[dict[str, Any]], None]


class StrictFedAvg(FedAvg):
    """Flower FedAvg wrapper adding strict quorum, schema, finiteness, and continuity checks.

    Aggregation itself is always delegated directly to Flower's `super().aggregate_train`.
    """

    def __init__(
        self,
        *,
        expected_num_clients: int = NUM_CLIENTS,
        validate_model_schema: bool = True,
        on_round_aggregated: RoundHook | None = None,
        weighted_by_key: str = WEIGHTED_BY_KEY,
        arrayrecord_key: str = ARRAY_RECORD_KEY,
        configrecord_key: str = CONFIG_RECORD_KEY,
    ) -> None:
        super().__init__(
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=expected_num_clients,
            min_evaluate_nodes=0,
            min_available_nodes=expected_num_clients,
            weighted_by_key=weighted_by_key,
            arrayrecord_key=arrayrecord_key,
            configrecord_key=configrecord_key,
        )
        self.expected_num_clients = expected_num_clients
        self.validate_model_schema = validate_model_schema
        self.on_round_aggregated = on_round_aggregated
        self.broadcast_hashes: dict[int, str] = {}
        self.aggregate_hashes: dict[int, str] = {}
        self.round_records: dict[int, dict[str, Any]] = {}
        self._round_start_times: dict[int, float] = {}

    def _compute_checked_hash(self, arrays: ArrayRecord, label: str) -> str:
        state_dict = arrays.to_torch_state_dict()
        if self.validate_model_schema:
            try:
                validated = validate_state_dict(state_dict)
            except CheckpointIntegrityError as exc:
                raise RoundValidationError(f"{label}: invalid model state: {exc}") from exc
            return state_dict_sha256(validated)
        for key, tensor in state_dict.items():
            if not tensor.isfinite().all():
                raise RoundValidationError(f"{label}: non-finite tensor {key!r}.")
        return state_dict_sha256(state_dict)

    def configure_train(
        self,
        server_round: int,
        arrays: ArrayRecord,
        config: ConfigRecord,
        grid: Grid,
    ) -> Iterable[Message]:
        broadcast_hash = self._compute_checked_hash(
            arrays, label=f"round {server_round} broadcast"
        )
        if server_round > 1:
            prev_agg_hash = self.aggregate_hashes.get(server_round - 1)
            if prev_agg_hash is None or broadcast_hash != prev_agg_hash:
                raise RoundValidationError(
                    f"Round {server_round} continuity violation: broadcast hash {broadcast_hash} "
                    f"does not match round {server_round - 1} aggregate hash {prev_agg_hash}."
                )

        self.broadcast_hashes[server_round] = broadcast_hash
        self._round_start_times[server_round] = time.perf_counter()

        # Pass a fresh ConfigRecord copy so per-round keys never mutate caller state.
        round_config = ConfigRecord(dict(config))
        messages = list(super().configure_train(server_round, arrays, round_config, grid))
        if len(messages) != self.expected_num_clients:
            raise RoundValidationError(
                f"Round {server_round}: configured {len(messages)} clients, "
                f"expected {self.expected_num_clients}."
            )
        return messages

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        reply_list = list(replies)
        client_diagnostics = validate_and_extract_client_replies(
            reply_list,
            expected_round=server_round,
            expected_num_clients=self.expected_num_clients,
            arrayrecord_key=self.arrayrecord_key,
            metrics_key=METRICS_RECORD_KEY,
            weighted_by_key=self.weighted_by_key,
            validate_model_schema=self.validate_model_schema,
        )

        # Delegate actual weighted averaging strictly to Flower's FedAvg.
        agg_arrays, agg_metrics = super().aggregate_train(server_round, reply_list)
        if agg_arrays is None:
            raise RoundValidationError(
                f"Round {server_round}: Flower FedAvg returned no aggregated arrays."
            )

        agg_hash = self._compute_checked_hash(
            agg_arrays, label=f"round {server_round} aggregate"
        )
        self.aggregate_hashes[server_round] = agg_hash

        start_ts = self._round_start_times.get(server_round)
        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0 if start_ts is not None else 0.0
        broadcast_hash = self.broadcast_hashes.get(server_round)
        prev_agg_hash = self.aggregate_hashes.get(server_round - 1) if server_round > 1 else None

        round_record: dict[str, Any] = {
            "round_no": server_round,
            "broadcast_state_sha256": broadcast_hash,
            "previous_aggregate_sha256": prev_agg_hash,
            "matches_previous_aggregate": (
                None if server_round == 1 else broadcast_hash == prev_agg_hash
            ),
            "aggregate_state_sha256": agg_hash,
            "train_elapsed_ms": float(elapsed_ms),
            "total_client_examples": sum(c["num_examples"] for c in client_diagnostics),
            "clients": client_diagnostics,
            "flower_aggregated_metrics": (
                {k: float(v) if isinstance(v, (int, float)) else v for k, v in agg_metrics.items()}
                if agg_metrics is not None
                else {}
            ),
        }
        self.round_records[server_round] = round_record
        if self.on_round_aggregated is not None:
            self.on_round_aggregated(round_record)
        return agg_arrays, agg_metrics
