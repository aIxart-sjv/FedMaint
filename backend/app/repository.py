"""SQLite repository shared by FastAPI routes, CLI runs, and the background worker."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from backend.app.db import db_session, json_dumps, pid_is_alive, utc_now_iso
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import read_json
from backend.ml.features import TRANSFORM_VERSION


class RepositoryError(RuntimeError):
    """Base error for repository operations."""


class NotFoundError(RepositoryError):
    """Raised when a requested factory, run, model, or comparison does not exist."""


class ConflictError(RepositoryError):
    """Raised on active-worker contention or incomplete model states."""


class FedMaintRepository:
    """Transactional persistence layer over SQLite with no global mutable state."""

    def __init__(self, db_path: Path, runtime_dir: Path) -> None:
        self.db_path = db_path.expanduser().resolve()
        self.runtime_dir = runtime_dir.expanduser().resolve()

    def reconcile_orphaned_jobs(self) -> list[str]:
        """Mark queued/running jobs whose worker PID is dead/missing as failed on restart."""
        reconciled: list[str] = []
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute(
                    "SELECT id, status, worker_pid FROM runs WHERE status IN ('queued', 'running');"
                ).fetchall()
                now = utc_now_iso()
                for row in rows:
                    if not pid_is_alive(row["worker_pid"]):
                        conn.execute(
                            """
                            UPDATE runs
                            SET status = 'failed',
                                ended_at = ?,
                                error = COALESCE(
                                    error,
                                    'Orphaned worker reconciled after API restart.'
                                )
                            WHERE id = ? AND status IN ('queued', 'running');
                            """,
                            (now, row["id"]),
                        )
                        reconciled.append(str(row["id"]))
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return reconciled

    def reserve_job(
        self,
        *,
        run_id: str,
        method: str,
        mode: str | None,
        config: dict[str, Any],
        split_hash: str | None,
        requested_rounds: int | None,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically reserve the single local worker slot and insert a queued run."""
        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                active = conn.execute(
                    "SELECT id, status FROM runs WHERE status IN ('queued', 'running') LIMIT 1;"
                ).fetchone()
                if active is not None:
                    raise ConflictError(
                        f"Another job is already active: {active['id']} ({active['status']})."
                    )
                conn.execute(
                    """
                    INSERT INTO runs (
                        id, group_id, method, mode, evaluation_split, config_json,
                        split_hash, status, requested_rounds, created_at
                    ) VALUES (?, ?, ?, ?, 'validation', ?, ?, 'queued', ?, ?);
                    """,
                    (
                        run_id,
                        group_id,
                        method,
                        mode,
                        json_dumps(config),
                        split_hash,
                        requested_rounds,
                        now,
                    ),
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return {"run_id": run_id, "status": "queued", "method": method, "mode": mode}

    def attach_worker_pid(self, run_id: str, pid: int) -> None:
        with db_session(self.db_path) as conn:
            conn.execute(
                "UPDATE runs SET worker_pid = ? WHERE id = ? AND status IN ('queued', 'running');",
                (int(pid), run_id),
            )
            conn.commit()

    def mark_run_running(self, run_id: str, pid: int) -> None:
        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute(
                    """
                    UPDATE runs
                    SET status = 'running', started_at = COALESCE(started_at, ?), worker_pid = ?
                    WHERE id = ? AND status = 'queued';
                    """,
                    (now, int(pid), run_id),
                )
                if cur.rowcount == 0:
                    existing = conn.execute(
                        "SELECT status FROM runs WHERE id = ?;", (run_id,)
                    ).fetchone()
                    if existing is None:
                        raise NotFoundError(f"Run {run_id!r} not found.")
                    if existing["status"] in ("succeeded", "failed"):
                        raise ConflictError(
                            f"Run {run_id!r} is already terminal ({existing['status']})."
                        )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def mark_run_failed(self, run_id: str, error_summary: str) -> None:
        sanitized = error_summary.strip()[:500] or "Training worker failed."
        now = utc_now_iso()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = 'failed', ended_at = ?, error = ?
                WHERE id = ? AND status IN ('queued', 'running');
                """,
                (now, sanitized, run_id),
            )
            conn.commit()

    def record_round_event(self, run_id: str, event: dict[str, Any]) -> None:
        """Persist one completed federated round and its scalar client diagnostics idempotently."""
        round_no = int(event["round_no"])
        elapsed_ms = float(event.get("train_elapsed_ms", 0.0))
        metrics_payload = {
            "round_no": round_no,
            "broadcast_state_sha256": event.get("broadcast_state_sha256"),
            "previous_aggregate_sha256": event.get("previous_aggregate_sha256"),
            "matches_previous_aggregate": event.get("matches_previous_aggregate"),
            "aggregate_state_sha256": event.get("aggregate_state_sha256"),
            "selected_threshold": event.get("selected_threshold"),
            "validation_metrics_selected": event.get("validation_metrics_selected"),
            "validation_metrics_fixed_0_5": event.get("validation_metrics_fixed_0_5"),
        }
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO rounds (run_id, round_no, metrics_json, elapsed_ms)
                    VALUES (?, ?, ?, ?);
                    """,
                    (run_id, round_no, json_dumps(metrics_payload), elapsed_ms),
                )
                for client in event.get("clients", []):
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO client_events (
                            run_id, round_no, factory_id, count, loss, optimizer_steps, elapsed_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            run_id,
                            round_no,
                            str(client["factory_id"]),
                            int(client["num_examples"]),
                            float(client["train_loss"]),
                            int(client["optimizer_steps"]),
                            float(client["elapsed_ms"]),
                        ),
                    )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def finalize_run_from_record(
        self,
        run_id: str,
        run_record: dict[str, Any],
        run_dir: Path,
        *,
        group_id: str | None = None,
    ) -> None:
        """Persist completed run metadata, rounds, models, and evaluations immutably."""
        rel_run_dir = str(run_dir.resolve().relative_to(self.runtime_dir))
        split_name = str(run_record.get("evaluation_split", "validation"))
        with db_session(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT status FROM runs WHERE id = ?;", (run_id,)
                ).fetchone()
                if existing is not None and existing["status"] == "succeeded":
                    conn.commit()
                    return

                requested_rounds = run_record.get("config", {}).get("rounds")
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO runs (
                            id, group_id, method, mode, evaluation_split, config_json,
                            split_hash, status, requested_rounds, run_dir,
                            created_at, started_at, ended_at, error
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            run_id,
                            group_id,
                            str(run_record["method"]),
                            run_record.get("mode"),
                            split_name,
                            json_dumps(run_record["config"]),
                            run_record.get("split_hash"),
                            str(run_record["status"]),
                            requested_rounds,
                            rel_run_dir,
                            str(run_record.get("started_at") or utc_now_iso()),
                            run_record.get("started_at"),
                            run_record.get("ended_at"),
                            run_record.get("error"),
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE runs
                        SET group_id = COALESCE(?, group_id),
                            split_hash = COALESCE(?, split_hash),
                            status = ?,
                            requested_rounds = COALESCE(?, requested_rounds),
                            run_dir = ?,
                            ended_at = ?,
                            error = ?
                        WHERE id = ? AND status IN ('queued', 'running');
                        """,
                        (
                            group_id,
                            run_record.get("split_hash"),
                            str(run_record["status"]),
                            requested_rounds,
                            rel_run_dir,
                            run_record.get("ended_at") or utc_now_iso(),
                            run_record.get("error"),
                            run_id,
                        ),
                    )

                for event in run_record.get("rounds", []):
                    round_no = int(event["round_no"])
                    elapsed_ms = float(event.get("train_elapsed_ms", 0.0))
                    metrics_payload = {
                        "round_no": round_no,
                        "broadcast_state_sha256": event.get("broadcast_state_sha256"),
                        "previous_aggregate_sha256": event.get("previous_aggregate_sha256"),
                        "matches_previous_aggregate": event.get("matches_previous_aggregate"),
                        "aggregate_state_sha256": event.get("aggregate_state_sha256"),
                        "selected_threshold": event.get("selected_threshold"),
                        "validation_metrics_selected": event.get("validation_metrics_selected"),
                        "validation_metrics_fixed_0_5": event.get("validation_metrics_fixed_0_5"),
                    }
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO rounds (run_id, round_no, metrics_json, elapsed_ms)
                        VALUES (?, ?, ?, ?);
                        """,
                        (run_id, round_no, json_dumps(metrics_payload), elapsed_ms),
                    )
                    for client in event.get("clients", []):
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO client_events (
                                run_id, round_no, factory_id, count, loss,
                                optimizer_steps, elapsed_ms
                            ) VALUES (?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                run_id,
                                round_no,
                                str(client["factory_id"]),
                                int(client["num_examples"]),
                                float(client["train_loss"]),
                                int(client["optimizer_steps"]),
                                float(client["elapsed_ms"]),
                            ),
                        )

                for model_entry in run_record.get("models", []):
                    model_id = str(model_entry["model_id"])
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO models (
                            id, run_id, factory_id, artifact_path, checksum,
                            threshold, transform_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            model_id,
                            run_id,
                            model_entry.get("factory_id"),
                            str(model_entry["artifact_path"]),
                            str(model_entry["checksum"]),
                            float(model_entry["selected_threshold"]),
                            TRANSFORM_VERSION,
                        ),
                    )
                    for policy, key in (
                        ("selected", "validation_metrics_selected"),
                        ("fixed_0_5", "validation_metrics_fixed_0_5"),
                    ):
                        metrics_obj = model_entry.get(key)
                        if isinstance(metrics_obj, dict):
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO evaluations (
                                    model_id, split, threshold_policy, metrics_json
                                ) VALUES (?, ?, ?, ?);
                                """,
                                (model_id, split_name, policy, json_dumps(metrics_obj)),
                            )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def register_partitions_from_runtime(self) -> None:
        """Import dashboard-safe partition summaries (no membership IDs or raw rows)."""
        with db_session(self.db_path) as conn:
            for mode in ("iid", "noniid"):
                summary_path = self.runtime_dir / "partitions" / mode / "summary.json"
                if not summary_path.is_file():
                    continue
                try:
                    summary = read_json(summary_path)
                except DataPreparationError:
                    continue
                part_hash = str(summary["partition_hash"])
                split_hash = str(summary["split_hash"])
                for factory in summary.get("factories", []):
                    fid = str(factory["id"])
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO partitions (
                            hash, factory_id, mode, split_hash, summary_json
                        ) VALUES (?, ?, ?, ?, ?);
                        """,
                        (part_hash, fid, mode, split_hash, json_dumps(factory)),
                    )
            conn.commit()

    def register_comparison(self, payload: dict[str, Any]) -> None:
        """Register a completed comparison JSON payload and link any existing child runs."""
        group_id = str(payload["group_id"])
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO comparisons (
                    group_id, protocol_id, evaluation_split, split_hash,
                    dataset_sha256, seeds_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    group_id,
                    str(payload["protocol_id"]),
                    str(payload["evaluation_split"]),
                    str(payload["split_hash"]),
                    str(payload["dataset_sha256"]),
                    json_dumps(payload["seeds"]),
                    json_dumps(payload),
                    str(payload.get("generated_at_utc") or utc_now_iso()),
                ),
            )
            child_ids: list[str] = []
            for seed_entry in payload.get("run_ids", {}).values():
                if not isinstance(seed_entry, dict):
                    continue
                cent_id = seed_entry.get("centralized")
                if isinstance(cent_id, str):
                    child_ids.append(cent_id)
                for mapping_key in ("local", "fedavg"):
                    mapping = seed_entry.get(mapping_key, {})
                    if isinstance(mapping, dict):
                        child_ids.extend(v for v in mapping.values() if isinstance(v, str))
            for child_id in child_ids:
                conn.execute(
                    "UPDATE runs SET group_id = COALESCE(group_id, ?) WHERE id = ?;",
                    (group_id, child_id),
                )
            conn.commit()

    def sync_runtime(self) -> None:
        """Register existing CLI-created partitions, runs, and comparisons into SQLite."""
        self.register_partitions_from_runtime()
        runs_dir = self.runtime_dir / "runs"
        if runs_dir.is_dir():
            for run_json in sorted(runs_dir.glob("*/run.json")):
                try:
                    record = read_json(run_json)
                except DataPreparationError:
                    continue
                run_id = record.get("run_id")
                if not isinstance(run_id, str) or record.get("status") not in (
                    "succeeded",
                    "failed",
                ):
                    continue
                self.finalize_run_from_record(run_id, record, run_json.parent)

        cmp_dir = self.runtime_dir / "comparisons"
        if cmp_dir.is_dir():
            for cmp_json in sorted(cmp_dir.glob("*/comparison.json")):
                try:
                    payload = read_json(cmp_json)
                except DataPreparationError:
                    continue
                if "group_id" in payload:
                    self.register_comparison(payload)

    def get_factories(self, mode: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            latest = conn.execute(
                """
                SELECT hash, split_hash
                FROM partitions
                WHERE mode = ?
                ORDER BY rowid DESC
                LIMIT 1;
                """,
                (mode,),
            ).fetchone()
            if latest is None:
                raise NotFoundError(f"No partition summary registered for mode={mode!r}.")

            part_hash = str(latest["hash"])
            split_hash = str(latest["split_hash"])
            rows = conn.execute(
                """
                SELECT f.id, f.display_name, p.summary_json
                FROM partitions p
                JOIN factories f ON f.id = p.factory_id
                WHERE p.hash = ? AND p.mode = ?
                ORDER BY f.id ASC;
                """,
                (part_hash, mode),
            ).fetchall()

        factories: list[dict[str, Any]] = []
        zero_positive: list[str] = []
        for row in rows:
            summary = json.loads(row["summary_json"])
            summary["id"] = str(row["id"])
            summary["display_name"] = str(row["display_name"])
            if summary.get("zero_positives"):
                zero_positive.append(str(row["id"]))
            factories.append(summary)

        return {
            "mode": mode,
            "partition_hash": part_hash,
            "split_hash": split_hash,
            "transform_version": TRANSFORM_VERSION,
            "zero_positive_factories": zero_positive,
            "factories": factories,
        }

    def update_factory_display_name(self, factory_id: str, display_name: str) -> dict[str, str]:
        with db_session(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE factories SET display_name = ? WHERE id = ?;",
                (display_name, factory_id),
            )
            if cur.rowcount == 0:
                raise NotFoundError(f"Factory {factory_id!r} not found.")
            conn.commit()
        return {"id": factory_id, "display_name": display_name}

    def list_runs(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        method: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []
        if method is not None:
            clauses.append("method = ?")
            params.append(method)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(self.db_path) as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM runs {where_sql};", params
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                f"""
                SELECT r.*,
                       (SELECT COUNT(*) FROM rounds rnd WHERE rnd.run_id = r.id)
                       AS completed_rounds
                FROM runs r
                {where_sql}
                ORDER BY r.created_at DESC, r.id DESC
                LIMIT ? OFFSET ?;
                """,
                [*params, limit, offset],
            ).fetchall()

        items = [self._serialize_run_summary(row) for row in rows]
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT r.*,
                       (SELECT COUNT(*) FROM rounds rnd WHERE rnd.run_id = r.id)
                       AS completed_rounds
                FROM runs r
                WHERE r.id = ?;
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Run {run_id!r} not found.")

            model_rows = conn.execute(
                "SELECT * FROM models WHERE run_id = ? ORDER BY id ASC;", (run_id,)
            ).fetchall()
            models: list[dict[str, Any]] = []
            for m_row in model_rows:
                eval_rows = conn.execute(
                    """
                    SELECT split, threshold_policy, metrics_json
                    FROM evaluations
                    WHERE model_id = ?
                    ORDER BY split ASC, threshold_policy ASC;
                    """,
                    (m_row["id"],),
                ).fetchall()
                evaluations = [
                    {
                        "split": str(e["split"]),
                        "threshold_policy": str(e["threshold_policy"]),
                        "metrics": json.loads(e["metrics_json"]),
                    }
                    for e in eval_rows
                ]
                models.append(
                    {
                        "model_id": str(m_row["id"]),
                        "run_id": str(m_row["run_id"]),
                        "factory_id": m_row["factory_id"],
                        "checksum": str(m_row["checksum"]),
                        "threshold": float(m_row["threshold"]),
                        "transform_version": str(m_row["transform_version"]),
                        "evaluations": evaluations,
                    }
                )

        detail = self._serialize_run_summary(row)
        detail["models"] = models
        return detail

    def get_run_rounds(self, run_id: str, *, after: int = 0) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            exists = conn.execute("SELECT id FROM runs WHERE id = ?;", (run_id,)).fetchone()
            if exists is None:
                raise NotFoundError(f"Run {run_id!r} not found.")

            round_rows = conn.execute(
                """
                SELECT round_no, metrics_json, elapsed_ms
                FROM rounds
                WHERE run_id = ? AND round_no > ?
                ORDER BY round_no ASC;
                """,
                (run_id, after),
            ).fetchall()

            rounds_out: list[dict[str, Any]] = []
            for rnd in round_rows:
                round_no = int(rnd["round_no"])
                client_rows = conn.execute(
                    """
                    SELECT factory_id, count, loss, optimizer_steps, elapsed_ms
                    FROM client_events
                    WHERE run_id = ? AND round_no = ?
                    ORDER BY factory_id ASC;
                    """,
                    (run_id, round_no),
                ).fetchall()
                rounds_out.append(
                    {
                        "round_no": round_no,
                        "metrics": json.loads(rnd["metrics_json"]),
                        "elapsed_ms": float(rnd["elapsed_ms"]),
                        "clients": [
                            {
                                "factory_id": str(c["factory_id"]),
                                "count": int(c["count"]),
                                "loss": float(c["loss"]),
                                "optimizer_steps": int(c["optimizer_steps"]),
                                "elapsed_ms": float(c["elapsed_ms"]),
                            }
                            for c in client_rows
                        ],
                    }
                )

        return {"run_id": run_id, "after": after, "rounds": rounds_out}

    def get_comparison(self, group_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM comparisons WHERE group_id = ?;", (group_id,)
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Comparison group {group_id!r} not found.")
        payload: dict[str, Any] = json.loads(row["payload_json"])
        return payload

    def get_model_for_inference(self, model_id: str) -> dict[str, Any]:
        with db_session(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT m.id, m.run_id, m.factory_id, m.artifact_path, m.checksum,
                       m.threshold, m.transform_version, r.status AS run_status
                FROM models m
                JOIN runs r ON r.id = m.run_id
                WHERE m.id = ?;
                """,
                (model_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError(f"Model {model_id!r} not found.")
        if row["run_status"] != "succeeded":
            raise ConflictError(
                f"Model {model_id!r} belongs to incomplete run {row['run_id']} "
                f"(status={row['run_status']})."
            )
        return dict(row)

    @staticmethod
    def _serialize_run_summary(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": str(row["id"]),
            "group_id": row["group_id"],
            "method": str(row["method"]),
            "mode": row["mode"],
            "evaluation_split": str(row["evaluation_split"]),
            "status": str(row["status"]),
            "config": json.loads(row["config_json"]),
            "split_hash": row["split_hash"],
            "progress": {
                "completed_rounds": int(row["completed_rounds"]),
                "requested_rounds": row["requested_rounds"],
            },
            "created_at": str(row["created_at"]),
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "error": row["error"],
        }
