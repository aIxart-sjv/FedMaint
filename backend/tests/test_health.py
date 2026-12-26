"""Tests for the Phase 0 FastAPI health endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_health_ok_with_bootstrap_sqlite_probe() -> None:
    app = create_app(db_path="")
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "ready",
        "database_mode": "in-memory-probe",
        "detail": None,
    }


def test_health_returns_503_when_configured_db_missing(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.sqlite"
    app = create_app(db_path=str(missing_db))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["database"] == "unavailable"
    assert body["database_mode"] == "file"
    assert body["detail"]


def test_health_returns_503_when_configured_db_corrupt(tmp_path: Path) -> None:
    corrupt_db = tmp_path / "corrupt.sqlite"
    corrupt_db.write_bytes(b"not a valid sqlite database")
    app = create_app(db_path=str(corrupt_db))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["database"] == "unavailable"
    assert body["database_mode"] == "file"


def test_health_cors_allows_vite_dev_origin() -> None:
    app = create_app(db_path="")
    with TestClient(app) as client:
        response = client.get(
            "/api/health",
            headers={"Origin": "http://localhost:5173"},
        )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
