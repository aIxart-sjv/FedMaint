"""SQLite connection management, versioned schema migrations, and runtime sync."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.data_tools.partition import DEFAULT_DISPLAY_NAMES, FACTORY_IDS

SCHEMA_VERSION = 1

MIGRATION_1_SQL = """
CREATE TABLE IF NOT EXISTS factories (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS partitions (
    hash TEXT NOT NULL,
    factory_id TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('iid', 'noniid')),
    split_hash TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    UNIQUE (hash, factory_id),
    FOREIGN KEY (factory_id) REFERENCES factories(id)
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    group_id TEXT,
    method TEXT NOT NULL,
    mode TEXT,
    evaluation_split TEXT NOT NULL DEFAULT 'validation',
    config_json TEXT NOT NULL,
    split_hash TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    requested_rounds INTEGER,
    worker_pid INTEGER,
    run_dir TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS rounds (
    run_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    elapsed_ms REAL NOT NULL,
    UNIQUE (run_id, round_no),
    PRIMARY KEY (run_id, round_no),
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS client_events (
    run_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    factory_id TEXT NOT NULL,
    count INTEGER NOT NULL,
    loss REAL NOT NULL,
    optimizer_steps INTEGER NOT NULL,
    elapsed_ms REAL NOT NULL,
    UNIQUE (run_id, round_no, factory_id),
    FOREIGN KEY (run_id, round_no) REFERENCES rounds(run_id, round_no) ON DELETE CASCADE,
    FOREIGN KEY (factory_id) REFERENCES factories(id)
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    factory_id TEXT,
    artifact_path TEXT NOT NULL,
    checksum TEXT NOT NULL,
    threshold REAL NOT NULL,
    transform_version TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
    FOREIGN KEY (factory_id) REFERENCES factories(id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    model_id TEXT NOT NULL,
    split TEXT NOT NULL,
    threshold_policy TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    UNIQUE (model_id, split, threshold_policy),
    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS comparisons (
    group_id TEXT PRIMARY KEY,
    protocol_id TEXT NOT NULL,
    evaluation_split TEXT NOT NULL,
    split_hash TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    seeds_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_group ON runs(group_id);
CREATE INDEX IF NOT EXISTS idx_models_run ON models(run_id);
"""

MIGRATIONS: tuple[tuple[int, str], ...] = ((1, MIGRATION_1_SQL),)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def connect_sqlite(db_path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and busy timeout enabled."""
    resolved = db_path.expanduser().resolve()
    if readonly:
        conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=5.0)
    else:
        conn = sqlite3.connect(str(resolved), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    if not readonly:
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a properly configured SQLite connection."""
    conn = connect_sqlite(db_path)
    try:
        yield conn
    finally:
        conn.close()


def apply_migrations(db_path: Path) -> int:
    """Create parent directory if needed, apply versioned migrations, seed F1-F4 defaults."""
    resolved = db_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with db_session(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            """
        )
        applied = {
            int(row["version"])
            for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
        }
        for version, sql in MIGRATIONS:
            if version in applied:
                continue
            conn.executescript(sql)
            # executescript commits implicitly; re-enable foreign_keys and record version.
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                (version, utc_now_iso()),
            )
            conn.commit()
        for factory_id in FACTORY_IDS:
            conn.execute(
                "INSERT OR IGNORE INTO factories (id, display_name) VALUES (?, ?);",
                (factory_id, DEFAULT_DISPLAY_NAMES[factory_id]),
            )
        conn.commit()
        row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
        return int(row["v"]) if row and row["v"] is not None else 0


def check_database_readiness(db_path: str | None) -> tuple[bool, str, str | None]:
    """Verify SQLite readiness for GET /api/health without creating missing files."""
    if db_path == "":
        target = ":memory:"
        mode = "in-memory-probe"
        uri = False
    else:
        if not db_path:
            return False, "file", "Database path is not configured."
        resolved = Path(db_path).expanduser().resolve()
        if not resolved.exists():
            return False, "file", f"Database file not found: {resolved.name}"
        target = f"file:{resolved}?mode=ro"
        mode = "file"
        uri = True

    try:
        conn = sqlite3.connect(target, uri=uri, timeout=2.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            row = conn.execute("SELECT 1;").fetchone()
            if row != (1,):
                return False, mode, "Unexpected SQLite health probe result"
            if mode == "file":
                ver_row = conn.execute(
                    "SELECT MAX(version) FROM schema_migrations;"
                ).fetchone()
                if not ver_row or ver_row[0] is None:
                    return False, mode, "Database schema is not initialized."
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        return False, mode, str(exc)

    return True, mode, None


def pid_is_alive(pid: int | None) -> bool:
    """Best-effort POSIX check whether a worker process still exists."""
    if pid is None or pid <= 0:
        return False
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def json_dumps(payload: Any) -> str:
    import json

    return json.dumps(payload, sort_keys=True, separators=(",", ":"))
