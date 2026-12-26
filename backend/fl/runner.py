"""Runner launching Flower FedAvg simulation and persisting run outcomes atomically."""

from __future__ import annotations

import os
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import flwr
from flwr.simulation import run_simulation

from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.partition import PartitionMode
from backend.data_tools.source import atomic_write_bytes, atomic_write_json, read_json
from backend.fl.client_app import app as client_app
from backend.fl.constants import FL_CONFIG_ENV_VAR, NUM_CLIENTS
from backend.fl.exceptions import FederationError
from backend.fl.server_app import app as server_app
from backend.ml.exceptions import TrainingError
from backend.ml.model import ARCHITECTURE_SPEC, DEFAULT_POS_WEIGHT, load_or_create_initial_state
from backend.ml.trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MODEL_SEED,
    generate_run_id,
    validate_hyperparameters,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def run_fedavg_training(
    runtime_dir: Path,
    *,
    mode: PartitionMode,
    rounds: int,
    local_epochs: int = 1,
    seed: int = DEFAULT_MODEL_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    num_cpus: int = 2,
    run_id: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run Flower FedAvg simulation for 4 logical factories and persist immutable results."""
    if mode not in ("iid", "noniid"):
        raise FederationError(f"Unsupported partition mode: {mode!r}.")
    if rounds < 1 or rounds > 100:
        raise FederationError(f"rounds must be between 1 and 100, got {rounds}.")
    if local_epochs < 1 or local_epochs > 10:
        raise FederationError(f"local_epochs must be between 1 and 10, got {local_epochs}.")
    if num_cpus < 1:
        raise FederationError(f"num_cpus must be >= 1, got {num_cpus}.")
    validate_hyperparameters(
        epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        seed=seed,
        round_boundary_epochs=local_epochs,
    )

    runtime_resolved = runtime_dir.expanduser().resolve()
    split_manifest_path = runtime_resolved / "splits" / "manifest.json"
    part_manifest_path = runtime_resolved / "partitions" / mode / "manifest.json"
    for required in (split_manifest_path, part_manifest_path):
        if not required.is_file():
            raise FederationError(f"Missing required artifact {required}.")

    try:
        split_manifest = read_json(split_manifest_path)
        part_manifest = read_json(part_manifest_path)
    except DataPreparationError as exc:
        raise FederationError(str(exc)) from exc

    dataset_sha256 = str(split_manifest["dataset"]["sha256"])
    split_hash = str(split_manifest["split"]["hashes"]["split"])
    partition_hash = str(part_manifest["partition_hash"])
    if (
        str(part_manifest["dataset_sha256"]) != dataset_sha256
        or str(part_manifest["split_hash"]) != split_hash
    ):
        raise FederationError(
            f"Partition {mode} dataset/split hashes do not match splits/manifest.json."
        )

    _, init_state_hash, init_state_path = load_or_create_initial_state(runtime_resolved, seed)
    started_at = _utc_now_iso()
    run_id = run_id if run_id is not None else generate_run_id("fedavg", mode, seed, rounds)
    run_dir = runtime_resolved / "runs" / run_id
    if run_dir.exists():
        raise FederationError(f"Refusing to overwrite existing run directory: {run_dir}")

    fl_config = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "runtime_dir": str(runtime_resolved),
        "mode": mode,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pos_weight": pos_weight,
        "seed": seed,
        "dataset_sha256": dataset_sha256,
        "split_hash": split_hash,
        "partition_hash": partition_hash,
        "init_state_path": str(init_state_path),
        "init_state_sha256": init_state_hash,
    }
    config_path = run_dir / "fl_config.json"
    atomic_write_json(config_path, fl_config)

    config_snapshot = {
        "method": "fedavg",
        "mode": mode,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "seed": seed,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pos_weight": pos_weight,
        "num_clients": NUM_CLIENTS,
        "flower_version": flwr.__version__,
        "architecture": ARCHITECTURE_SPEC,
        "optimizer_reset_policy": (
            "Adam optimizer recreated at every round boundary (matches local and centralized)."
        ),
    }

    prev_env = os.environ.get(FL_CONFIG_ENV_VAR)
    os.environ[FL_CONFIG_ENV_VAR] = str(config_path)
    try:
        run_simulation(
            server_app=server_app,
            client_app=client_app,
            num_supernodes=NUM_CLIENTS,
            backend_name="ray",
            backend_config={
                "init_args": {"num_cpus": num_cpus, "include_dashboard": False},
                "client_resources": {"num_cpus": 1, "num_gpus": 0.0},
            },
            enable_tf_gpu_growth=False,
        )
        server_result_path = run_dir / "server_result.json"
        if not server_result_path.is_file():
            raise FederationError("Flower simulation finished without writing server_result.json.")
        server_result = read_json(server_result_path)
    except Exception as exc:
        ended_at = _utc_now_iso()
        tb = traceback.format_exc()
        atomic_write_bytes(run_dir / "error.log", tb.encode("utf-8"))
        failed_record: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_id,
            "method": "fedavg",
            "mode": mode,
            "status": "failed",
            "evaluation_split": "validation",
            "started_at": started_at,
            "ended_at": ended_at,
            "error": str(exc),
            "config": config_snapshot,
            "dataset_sha256": dataset_sha256,
            "split_hash": split_hash,
            "partition_hash": partition_hash,
            "init_state_sha256": init_state_hash,
            "models": [],
            "rounds": [],
        }
        atomic_write_json(run_dir / "run.json", failed_record)
        raise FederationError(f"Flower FedAvg run {run_id} failed: {exc}") from exc
    finally:
        if prev_env is None:
            os.environ.pop(FL_CONFIG_ENV_VAR, None)
        else:
            os.environ[FL_CONFIG_ENV_VAR] = prev_env

    ended_at = _utc_now_iso()
    run_record: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "method": "fedavg",
        "mode": mode,
        "status": "succeeded",
        "evaluation_split": "validation",
        "started_at": started_at,
        "ended_at": ended_at,
        "config": config_snapshot,
        "dataset_sha256": dataset_sha256,
        "split_hash": split_hash,
        "partition_hash": partition_hash,
        "init_state_sha256": init_state_hash,
        "initial_evaluation": server_result["initial_evaluation"],
        "rounds": server_result["rounds"],
        "models": [server_result["model"]],
    }
    atomic_write_json(run_dir / "run.json", run_record)
    return run_dir, run_record


def validate_fedavg_args(
    *,
    mode: str | None,
    epochs: int | None,
    rounds: int | None,
    local_epochs: int | None,
) -> tuple[PartitionMode, int, int]:
    """Validate CLI flag combinations for --method fedavg."""
    if mode not in ("iid", "noniid"):
        raise TrainingError("--mode (iid or noniid) is required when --method fedavg.")
    if epochs is not None:
        raise TrainingError("Use --rounds and --local-epochs (not --epochs) for --method fedavg.")
    if rounds is None:
        raise TrainingError("--rounds is required when --method fedavg.")
    eff_local_epochs = 1 if local_epochs is None else local_epochs
    return mode, rounds, eff_local_epochs  # type: ignore[return-value]
