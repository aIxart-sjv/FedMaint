"""FastAPI application entry point for FedMaint (Phase 7 contract routes)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.db import apply_migrations, check_database_readiness
from backend.app.inference import predict_for_model
from backend.app.repository import ConflictError, FedMaintRepository, NotFoundError
from backend.app.schemas import (
    FactoryUpdateRequest,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    RunAcceptedResponse,
    RunStartRequest,
)
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import read_json
from backend.ml.trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    generate_run_id,
)

DEV_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_split_hash(runtime_dir: Path) -> str | None:
    manifest_path = runtime_dir / "splits" / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = read_json(manifest_path)
    except DataPreparationError:
        return None
    split_hash = manifest.get("split", {}).get("hashes", {}).get("split")
    return str(split_hash) if split_hash is not None else None


def _build_run_config(req: RunStartRequest) -> tuple[dict[str, Any], int | None]:
    if req.method == "fedavg":
        rounds = int(req.rounds or 0)
        return (
            {
                "method": "fedavg",
                "mode": req.mode,
                "rounds": rounds,
                "local_epochs": int(req.local_epochs or 1),
                "batch_size": int(req.batch_size or DEFAULT_BATCH_SIZE),
                "learning_rate": float(req.learning_rate or DEFAULT_LEARNING_RATE),
                "seed": int(req.seed),
            },
            rounds,
        )
    if req.method == "local":
        return (
            {
                "method": "local",
                "mode": req.mode,
                "epochs": int(req.epochs or 0),
                "batch_size": int(req.batch_size or DEFAULT_BATCH_SIZE),
                "learning_rate": float(req.learning_rate or DEFAULT_LEARNING_RATE),
                "seed": int(req.seed),
            },
            None,
        )
    if req.method == "centralized":
        return (
            {
                "method": "centralized",
                "mode": None,
                "epochs": int(req.epochs or 0),
                "batch_size": int(req.batch_size or DEFAULT_BATCH_SIZE),
                "learning_rate": float(req.learning_rate or DEFAULT_LEARNING_RATE),
                "seed": int(req.seed),
            },
            None,
        )
    return (
        {
            "method": "compare",
            "mode": None,
            "protocol_id": req.protocol_id,
            "seed": int(req.seed),
        },
        None,
    )


def _spawn_worker(run_id: str, db_path: Path, runtime_dir: Path) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "backend.jobs.worker",
        "--run-id",
        run_id,
        "--db-path",
        str(db_path),
        "--runtime-dir",
        str(runtime_dir),
        "--repo-root",
        str(REPO_ROOT),
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def create_app(
    db_path: str | None = None,
    runtime_dir: str | Path | None = None,
    *,
    spawn_worker: bool = True,
) -> FastAPI:
    """Create and configure the FedMaint FastAPI application."""
    env_runtime = os.getenv("FEDMAINT_RUNTIME_DIR")
    resolved_runtime = (
        Path(runtime_dir).expanduser().resolve()
        if runtime_dir is not None
        else Path(env_runtime).expanduser().resolve()
        if env_runtime
        else (REPO_ROOT / "runtime").resolve()
    )

    if db_path is not None:
        configured_db_path = db_path
        explicit_db = True
    else:
        env_db = os.getenv("FEDMAINT_DB_PATH")
        if env_db is not None:
            configured_db_path = env_db
            explicit_db = True
        else:
            configured_db_path = str(resolved_runtime / "fedmaint.sqlite3")
            explicit_db = False

    def _get_repo() -> FedMaintRepository:
        if not configured_db_path:
            raise HTTPException(
                status_code=503,
                detail="Persistent SQLite database is not configured.",
            )
        return FedMaintRepository(
            db_path=Path(configured_db_path),
            runtime_dir=resolved_runtime,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if configured_db_path:
            target = Path(configured_db_path).expanduser().resolve()
            should_init = (not explicit_db) or (target.exists() and target.stat().st_size == 0)
            if not explicit_db or should_init:
                try:
                    apply_migrations(target)
                except OSError:
                    pass
            elif target.is_file():
                try:
                    apply_migrations(target)
                except Exception:
                    # Leave corrupt file untouched so /api/health reports 503 honestly.
                    pass
            if target.is_file():
                ready, _, _ = check_database_readiness(str(target))
                if ready:
                    repo = FedMaintRepository(db_path=target, runtime_dir=resolved_runtime)
                    repo.reconcile_orphaned_jobs()
                    repo.sync_runtime()
        yield

    app = FastAPI(
        title="FedMaint API",
        version="0.2.0",
        description="Local API for federated predictive maintenance experiments.",
        lifespan=lifespan,
    )
    app.state.db_path = configured_db_path
    app.state.runtime_dir = resolved_runtime
    app.state.spawn_worker = spawn_worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(DEV_CORS_ORIGINS),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def get_health() -> JSONResponse:
        ready, mode, detail = check_database_readiness(app.state.db_path)
        payload = HealthResponse(
            status="ok" if ready else "unavailable",
            database="ready" if ready else "unavailable",
            database_mode=mode,
            detail=detail,
        )
        status_code = 200 if ready else 503
        return JSONResponse(status_code=status_code, content=payload.model_dump())

    @app.get("/api/factories")
    def get_factories(
        mode: Literal["iid", "noniid"] = Query(..., description="Partition scenario."),
    ) -> dict[str, Any]:
        repo = _get_repo()
        try:
            return repo.get_factories(mode)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/factories/{factory_id}")
    def patch_factory(
        factory_id: str,
        body: FactoryUpdateRequest,
    ) -> dict[str, str]:
        repo = _get_repo()
        try:
            return repo.update_factory_display_name(factory_id, body.display_name)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post(
        "/api/runs",
        response_model=RunAcceptedResponse,
        status_code=202,
    )
    def start_run(body: RunStartRequest) -> RunAcceptedResponse:
        repo = _get_repo()
        config, requested_rounds = _build_run_config(body)
        budget = body.rounds if body.method == "fedavg" else (body.epochs or 0)
        run_id = generate_run_id(body.method, body.mode, body.seed, int(budget))
        split_hash = _resolve_split_hash(resolved_runtime)
        try:
            accepted = repo.reserve_job(
                run_id=run_id,
                method=body.method,
                mode=body.mode,
                config=config,
                split_hash=split_hash,
                requested_rounds=requested_rounds,
            )
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if app.state.spawn_worker:
            try:
                proc = _spawn_worker(
                    run_id=run_id,
                    db_path=Path(configured_db_path).expanduser().resolve(),
                    runtime_dir=resolved_runtime,
                )
                repo.attach_worker_pid(run_id, proc.pid)
            except OSError as exc:
                repo.mark_run_failed(run_id, f"Failed to launch worker subprocess: {exc}")
                raise HTTPException(
                    status_code=500, detail=f"Failed to launch training worker: {exc}"
                ) from exc

        return RunAcceptedResponse(**accepted)

    @app.get("/api/runs")
    def list_runs(
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        method: Literal["fedavg", "local", "centralized", "compare"] | None = Query(
            default=None
        ),
        status: Literal["queued", "running", "succeeded", "failed"] | None = Query(
            default=None
        ),
    ) -> dict[str, Any]:
        repo = _get_repo()
        return repo.list_runs(limit=limit, offset=offset, method=method, status=status)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        repo = _get_repo()
        try:
            return repo.get_run_detail(run_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/rounds")
    def get_run_rounds(
        run_id: str,
        after: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        repo = _get_repo()
        try:
            return repo.get_run_rounds(run_id, after=after)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/comparisons/{group_id}")
    def get_comparison(group_id: str) -> dict[str, Any]:
        repo = _get_repo()
        try:
            return repo.get_comparison(group_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(body: PredictionRequest) -> PredictionResponse:
        repo = _get_repo()
        try:
            return predict_for_model(repo, body)
        except NotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app


app = create_app()
