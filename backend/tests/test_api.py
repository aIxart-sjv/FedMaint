"""Integration tests for Phase 7 SQLite persistence, worker lifecycle, and HTTP API."""

from __future__ import annotations

import csv
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.db import apply_migrations
from backend.app.main import create_app
from backend.app.repository import FedMaintRepository
from backend.data_tools.partition import partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.ml.checkpoints import load_checkpoint_bundle, predict_raw_record
from backend.ml.features import EXPECTED_RAW_COLUMNS
from backend.ml.trainer import run_local_training


def _prepare_runtime(tmp_path: Path, n_rows: int = 240, n_pos: int = 24) -> tuple[Path, Path]:
    rows: list[list[object]] = []
    for idx in range(1, n_rows + 1):
        label = 1 if idx % (n_rows // n_pos) == 0 else 0
        rows.append(
            [
                idx,
                f"M{70000 + idx}",
                "M",
                round(297.5 + (idx % 14) * 0.4 + label * 1.5, 1),
                round(308.0 + (idx % 10) * 0.3 + label * 0.8, 1),
                1380 + (idx % 25) * 15 - label * 80,
                round(30.0 + (idx % 20) * 1.2 + label * 12.0, 1),
                float((idx * 5) % 240 + (20 if label else 0)),
                label,
                0,
                0,
                0,
                0,
                0,
            ]
        )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(EXPECTED_RAW_COLUMNS)
    writer.writerows(rows)
    csv_path = tmp_path / "ai4i2020.csv"
    csv_path.write_bytes(buf.getvalue().encode("utf-8"))
    runtime_dir = tmp_path / "runtime"
    prepare_dataset(runtime_dir=runtime_dir, seed=42, csv_path=csv_path)
    partition_dataset(runtime_dir=runtime_dir, mode="both")
    db_path = runtime_dir / "fedmaint.sqlite3"
    apply_migrations(db_path)
    return runtime_dir, db_path


def test_factories_list_rename_and_privacy(tmp_path: Path) -> None:
    runtime_dir, db_path = _prepare_runtime(tmp_path)
    app = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=False)

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["database"] == "ready"
        assert h.json()["database_mode"] == "file"

        res = client.get("/api/factories?mode=iid")
        assert res.status_code == 200
        body = res.json()
        assert body["mode"] == "iid"
        assert len(body["factories"]) == 4
        orig_hash = body["partition_hash"]
        text = json.dumps(body)
        for forbidden in ("train_ids", "validation_ids", "test_ids", "UDI", "shard_filename"):
            assert forbidden not in text

        # Rename display name only (trimmed)
        patch = client.patch("/api/factories/F1", json={"display_name": "  Plant Alpha  "})
        assert patch.status_code == 200
        assert patch.json() == {"id": "F1", "display_name": "Plant Alpha"}

        after = client.get("/api/factories?mode=iid").json()
        assert after["partition_hash"] == orig_hash
        f1 = next(f for f in after["factories"] if f["id"] == "F1")
        assert f1["display_name"] == "Plant Alpha"

        # Invalid names -> 422; unknown ID -> 404
        assert client.patch("/api/factories/F1", json={"display_name": "   "}).status_code == 422
        assert (
            client.patch("/api/factories/F1", json={"display_name": "x" * 41}).status_code == 422
        )
        assert (
            client.patch("/api/factories/F99", json={"display_name": "Ghost"}).status_code == 404
        )
        assert (
            client.patch(
                "/api/factories/F1", json={"display_name": "Ok", "extra": 1}
            ).status_code
            == 422
        )


def test_run_validation_422_and_duplicate_409(tmp_path: Path) -> None:
    runtime_dir, db_path = _prepare_runtime(tmp_path)
    app = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=False)

    with TestClient(app) as client:
        # Invalid requests -> 422
        assert client.post("/api/runs", json={"method": "fedavg", "rounds": 2}).status_code == 422
        assert (
            client.post(
                "/api/runs",
                json={"method": "fedavg", "mode": "iid", "rounds": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={"method": "fedavg", "mode": "iid", "rounds": 2, "batch_size": 4},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={"method": "fedavg", "mode": "iid", "rounds": 2, "learning_rate": 0.5},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={"method": "centralized", "mode": "iid", "epochs": 2},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={"method": "local", "epochs": 2},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={"method": "compare", "protocol_id": "/etc/passwd", "seed": 11},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs",
                json={
                    "method": "fedavg",
                    "mode": "iid",
                    "rounds": 2,
                    "split": "test",
                },
            ).status_code
            == 422
        )
        assert client.get("/api/runs/does-not-exist").status_code == 404
        assert client.get("/api/runs/does-not-exist/rounds").status_code == 404
        assert client.get("/api/comparisons/missing-group").status_code == 404

        # First start succeeds with 202; duplicate start while queued returns 409
        ok = client.post(
            "/api/runs",
            json={
                "method": "fedavg",
                "mode": "iid",
                "rounds": 2,
                "local_epochs": 1,
                "batch_size": 64,
                "learning_rate": 0.001,
                "seed": 11,
            },
        )
        assert ok.status_code == 202
        assert ok.json()["status"] == "queued"

        dup = client.post(
            "/api/runs",
            json={"method": "local", "mode": "iid", "epochs": 2, "seed": 11},
        )
        assert dup.status_code == 409


def test_predict_parity_warnings_errors_and_no_fallback(tmp_path: Path) -> None:
    runtime_dir, db_path = _prepare_runtime(tmp_path)
    _, local_record = run_local_training(runtime_dir=runtime_dir, mode="iid", epochs=2, seed=11)
    model_entry = local_record["models"][0]
    model_id = model_entry["model_id"]

    repo = FedMaintRepository(db_path=db_path, runtime_dir=runtime_dir)
    repo.reserve_job(
        run_id="incomplete-run-1",
        method="local",
        mode="iid",
        config={"method": "local", "mode": "iid", "epochs": 2, "seed": 11},
        split_hash=local_record["split_hash"],
        requested_rounds=None,
    )
    app = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=False)

    with TestClient(app) as client:
        # Offline score for exact parity check
        bundle_dir = (runtime_dir / model_entry["artifact_path"]).parent
        sample = [300.5, 310.2, 1500.0, 40.0, 120.0]
        offline = predict_raw_record(
            load_checkpoint_bundle(bundle_dir, expected_sha256=model_entry["checksum"]),
            sample,
        )

        # Valid prediction matches offline within 1e-6
        resp = client.post(
            "/api/predict",
            json={
                "model_id": model_id,
                "air_temperature": sample[0],
                "process_temperature": sample[1],
                "rotational_speed": sample[2],
                "torque": sample[3],
                "tool_wear": sample[4],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_id"] == model_id
        assert body["run_id"] == local_record["run_id"]
        assert abs(body["failure_score"] - offline["failure_score"]) < 1e-6
        assert body["transform_version"] == "ai4i-fixed-v1"
        assert body["predicted_failure"] == (body["failure_score"] >= body["threshold"])
        assert "Snapshot classifier" in body["warnings"][-1]

        # Out-of-envelope value emits explicit warning
        warn_resp = client.post(
            "/api/predict",
            json={
                "model_id": model_id,
                "air_temperature": 450.0,
                "process_temperature": 310.2,
                "rotational_speed": 1500.0,
                "torque": 40.0,
                "tool_wear": 120.0,
            },
        )
        assert warn_resp.status_code == 200
        assert any("air_temperature" in w for w in warn_resp.json()["warnings"])

        # Invalid sensor values -> 422
        for bad_payload in (
            {"air_temperature": 0.0, "process_temperature": 310.0, "rotational_speed": 1500.0, "torque": 40.0, "tool_wear": 10.0},  # noqa: E501
            {"air_temperature": 300.0, "process_temperature": -5.0, "rotational_speed": 1500.0, "torque": 40.0, "tool_wear": 10.0},  # noqa: E501
            {"air_temperature": 300.0, "process_temperature": 310.0, "rotational_speed": 0.0, "torque": 40.0, "tool_wear": 10.0},  # noqa: E501
            {"air_temperature": 300.0, "process_temperature": 310.0, "rotational_speed": 1500.0, "torque": -1.0, "tool_wear": 10.0},  # noqa: E501
            {"air_temperature": 300.0, "process_temperature": 310.0, "rotational_speed": 1500.0, "torque": 40.0, "tool_wear": -2.0},  # noqa: E501
        ):
            assert client.post("/api/predict", json={"model_id": model_id, **bad_payload}).status_code == 422  # noqa: E501

        # Unknown model -> 404
        assert (
            client.post(
                "/api/predict",
                json={
                    "model_id": "unknown-model",
                    "air_temperature": 300.0,
                    "process_temperature": 310.0,
                    "rotational_speed": 1500.0,
                    "torque": 40.0,
                    "tool_wear": 100.0,
                },
            ).status_code
            == 404
        )

        # Missing artifact never falls back to another model -> 409
        (runtime_dir / model_entry["artifact_path"]).unlink()
        missing_art = client.post(
            "/api/predict",
            json={
                "model_id": model_id,
                "air_temperature": 300.0,
                "process_temperature": 310.0,
                "rotational_speed": 1500.0,
                "torque": 40.0,
                "tool_wear": 100.0,
            },
        )
        assert missing_art.status_code == 409


def test_http_fedavg_job_health_during_training_and_restart_persistence(tmp_path: Path) -> None:
    runtime_dir, db_path = _prepare_runtime(tmp_path)
    app = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=True)

    with TestClient(app) as client:
        start = client.post(
            "/api/runs",
            json={
                "method": "fedavg",
                "mode": "iid",
                "rounds": 2,
                "local_epochs": 1,
                "batch_size": 64,
                "learning_rate": 0.001,
                "seed": 11,
            },
        )
        assert start.status_code == 202
        run_id = start.json()["run_id"]

        # Poll status and confirm /api/health stays 200 during training
        deadline = time.monotonic() + 60.0
        saw_health_ok = False
        final_detail = None
        while time.monotonic() < deadline:
            health = client.get("/api/health")
            assert health.status_code == 200
            saw_health_ok = True
            detail = client.get(f"/api/runs/{run_id}").json()
            if detail["status"] in ("succeeded", "failed"):
                final_detail = detail
                break
            time.sleep(0.25)

        assert saw_health_ok
        assert final_detail is not None
        assert final_detail["status"] == "succeeded", final_detail.get("error")
        assert final_detail["progress"] == {"completed_rounds": 2, "requested_rounds": 2}
        assert len(final_detail["models"]) == 1

        rounds_resp = client.get(f"/api/runs/{run_id}/rounds?after=0")
        assert rounds_resp.status_code == 200
        rounds_data = rounds_resp.json()["rounds"]
        assert [r["round_no"] for r in rounds_data] == [1, 2]
        assert len(rounds_data[0]["clients"]) == 4

        # Incremental polling with after=1 returns only round 2
        after_1 = client.get(f"/api/runs/{run_id}/rounds?after=1").json()["rounds"]
        assert [r["round_no"] for r in after_1] == [2]

    # Restart app and confirm history persists without duplicates
    app_restarted = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=False)
    with TestClient(app_restarted) as client:
        listed = client.get("/api/runs").json()
        matching = [item for item in listed["items"] if item["run_id"] == run_id]
        assert len(matching) == 1
        assert matching[0]["status"] == "succeeded"


def test_killed_worker_reconciled_on_restart_preserving_history(tmp_path: Path) -> None:
    runtime_dir, db_path = _prepare_runtime(tmp_path)
    _, completed_record = run_local_training(
        runtime_dir=runtime_dir, mode="iid", epochs=1, seed=11
    )
    repo = FedMaintRepository(db_path=db_path, runtime_dir=runtime_dir)
    repo.sync_runtime()

    # Spawn a dummy long-running worker process, mark it running, then SIGKILL it
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    repo.reserve_job(
        run_id="orphaned-test-run",
        method="fedavg",
        mode="iid",
        config={"method": "fedavg", "mode": "iid", "rounds": 2, "seed": 11},
        split_hash=completed_record["split_hash"],
        requested_rounds=2,
    )
    repo.mark_run_running("orphaned-test-run", sleeper.pid)
    os.kill(sleeper.pid, signal.SIGKILL)
    sleeper.wait(timeout=5)

    # Restarting app reconciles orphaned job to failed while keeping completed run intact
    app = create_app(db_path=str(db_path), runtime_dir=runtime_dir, spawn_worker=False)
    with TestClient(app) as client:
        orphan = client.get("/api/runs/orphaned-test-run").json()
        assert orphan["status"] == "failed"
        assert "Orphaned worker" in orphan["error"]

        kept = client.get(f"/api/runs/{completed_record['run_id']}").json()
        assert kept["status"] == "succeeded"
