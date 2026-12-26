"""Shared immutable constants for the Flower federated training layer."""

from __future__ import annotations

from backend.data_tools.partition import FACTORY_IDS

FACTORY_BY_PARTITION_ID: tuple[str, ...] = FACTORY_IDS
NUM_CLIENTS = len(FACTORY_BY_PARTITION_ID)

ARRAY_RECORD_KEY = "arrays"
CONFIG_RECORD_KEY = "config"
METRICS_RECORD_KEY = "metrics"
WEIGHTED_BY_KEY = "num-examples"

APPROVED_CLIENT_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "factory-index",
        "num-examples",
        "train-loss",
        "optimizer-steps",
        "elapsed-ms",
        "server-round",
    }
)

FL_CONFIG_ENV_VAR = "FEDMAINT_FL_RUN_CONFIG"
