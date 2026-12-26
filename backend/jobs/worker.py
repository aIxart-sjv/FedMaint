"""Background training worker subprocess reusing CLI services with live round persistence."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from backend.app.db import apply_migrations
from backend.app.repository import FedMaintRepository
from backend.app.schemas import REGISTERED_PROTOCOLS
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import read_json
from backend.fl.runner import run_fedavg_training
from backend.ml.centralized import run_centralized_training
from backend.ml.compare import run_comparison
from backend.ml.trainer import run_local_training


def _tail_run_events(
    repo: FedMaintRepository,
    run_dir: Path,
    run_id: str,
    stop_event: threading.Event,
) -> None:
    events_dir = run_dir / "events"
    seen_files: set[Path] = set()
    while not stop_event.is_set():
        if events_dir.is_dir():
            for event_file in sorted(events_dir.glob("round_*.json")):
                if event_file in seen_files or event_file.name == "round_000.json":
                    seen_files.add(event_file)
                    continue
                try:
                    event = read_json(event_file)
                except DataPreparationError:
                    continue
                if "round_no" in event and "clients" in event:
                    repo.record_round_event(run_id, event)
                    seen_files.add(event_file)
        stop_event.wait(0.2)


def execute_worker_job(
    *,
    run_id: str,
    db_path: Path,
    runtime_dir: Path,
    repo_root: Path,
) -> int:
    """Execute one queued job from SQLite, persist live rounds, and finalize durably."""
    apply_migrations(db_path)
    repo = FedMaintRepository(db_path=db_path, runtime_dir=runtime_dir)
    run_detail = repo.get_run_detail(run_id)
    config: dict[str, Any] = run_detail["config"]
    method = str(run_detail["method"])
    mode = run_detail["mode"]

    repo.mark_run_running(run_id, os.getpid())
    try:
        if method == "local":
            out_dir, record = run_local_training(
                runtime_dir=runtime_dir,
                mode=str(mode),  # type: ignore[arg-type]
                epochs=int(config["epochs"]),
                seed=int(config["seed"]),
                batch_size=int(config["batch_size"]),
                learning_rate=float(config["learning_rate"]),
                run_id=run_id,
            )
            repo.finalize_run_from_record(run_id, record, out_dir)
            return 0

        if method == "centralized":
            out_dir, record = run_centralized_training(
                runtime_dir=runtime_dir,
                epochs=int(config["epochs"]),
                seed=int(config["seed"]),
                batch_size=int(config["batch_size"]),
                learning_rate=float(config["learning_rate"]),
                run_id=run_id,
            )
            repo.finalize_run_from_record(run_id, record, out_dir)
            return 0

        if method == "fedavg":
            expected_run_dir = runtime_dir / "runs" / run_id
            stop_event = threading.Event()
            tailer = threading.Thread(
                target=_tail_run_events,
                args=(repo, expected_run_dir, run_id, stop_event),
                daemon=True,
            )
            tailer.start()
            try:
                out_dir, record = run_fedavg_training(
                    runtime_dir=runtime_dir,
                    mode=str(mode),  # type: ignore[arg-type]
                    rounds=int(config["rounds"]),
                    local_epochs=int(config["local_epochs"]),
                    seed=int(config["seed"]),
                    batch_size=int(config["batch_size"]),
                    learning_rate=float(config["learning_rate"]),
                    run_id=run_id,
                )
            finally:
                stop_event.set()
                tailer.join(timeout=5.0)
            repo.finalize_run_from_record(run_id, record, out_dir)
            return 0

        if method == "compare":
            protocol_id = str(config["protocol_id"])
            if protocol_id not in REGISTERED_PROTOCOLS:
                raise ValueError(f"Unregistered protocol_id: {protocol_id!r}")
            config_path = repo_root / REGISTERED_PROTOCOLS[protocol_id]
            out_dir, payload = run_comparison(
                runtime_dir=runtime_dir,
                config_path=config_path,
                split="validation",
                seed_override=(int(config["seed"]),),
            )
            repo.sync_runtime()
            repo.finalize_run_from_record(
                run_id,
                {
                    "method": "compare",
                    "mode": None,
                    "evaluation_split": "validation",
                    "status": "succeeded",
                    "split_hash": payload["split_hash"],
                    "config": config,
                    "started_at": run_detail.get("started_at"),
                    "ended_at": payload["generated_at_utc"],
                    "rounds": [],
                    "models": [],
                    "error": None,
                },
                out_dir,
                group_id=str(payload["group_id"]),
            )
            repo.register_comparison(payload)
            return 0

        raise ValueError(f"Unsupported worker method: {method!r}")
    except Exception as exc:
        tb = traceback.format_exc()
        err_msg = f"{type(exc).__name__}: {exc}"
        err_dir = runtime_dir / "runs" / run_id
        err_dir.mkdir(parents=True, exist_ok=True)
        (err_dir / "worker_error.log").write_text(tb, encoding="utf-8")
        repo.mark_run_failed(run_id, err_msg)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="FedMaint background training worker.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--db-path", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    return execute_worker_job(
        run_id=args.run_id,
        db_path=args.db_path,
        runtime_dir=args.runtime_dir,
        repo_root=args.repo_root.resolve(),
    )


if __name__ == "__main__":
    sys.exit(main())
