"""API inference service reusing trusted offline checkpoint bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.app.repository import ConflictError, FedMaintRepository
from backend.app.schemas import PredictionRequest, PredictionResponse
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import read_json
from backend.ml.checkpoints import load_checkpoint_bundle, predict_raw_record
from backend.ml.exceptions import CheckpointIntegrityError
from backend.ml.features import FEATURE_SPECS


def _envelope_warnings(runtime_dir: Path, values: list[float]) -> list[str]:
    audit_path = runtime_dir / "splits" / "audit.json"
    if not audit_path.is_file():
        return []
    try:
        audit = read_json(audit_path)
    except DataPreparationError:
        return []

    ranges: dict[str, Any] = audit.get("feature_ranges_raw", {})
    warnings: list[str] = []
    for spec, value in zip(FEATURE_SPECS, values, strict=True):
        stat = ranges.get(spec.csv_column)
        if not isinstance(stat, dict):
            continue
        low = float(stat["min"])
        high = float(stat["max"])
        if value < low or value > high:
            warnings.append(
                f"{spec.api_key}={value} {spec.unit} exceeds documented AI4I 2020 envelope "
                f"[{low}, {high}] {spec.unit}."
            )
    return warnings


def predict_for_model(
    repo: FedMaintRepository,
    request: PredictionRequest,
) -> PredictionResponse:
    """Score one record using an explicit completed model ID (never falls back)."""
    model_row = repo.get_model_for_inference(request.model_id)
    artifact_path = (repo.runtime_dir / str(model_row["artifact_path"])).resolve()
    try:
        artifact_path.relative_to(repo.runtime_dir)
    except ValueError as exc:
        raise ConflictError("Model artifact path escapes runtime directory.") from exc

    bundle_dir = artifact_path.parent
    try:
        bundle = load_checkpoint_bundle(
            bundle_dir,
            expected_sha256=str(model_row["checksum"]),
        )
    except CheckpointIntegrityError as exc:
        raise ConflictError(f"Model artifact unavailable or invalid: {exc}") from exc

    values = [
        request.air_temperature,
        request.process_temperature,
        request.rotational_speed,
        request.torque,
        request.tool_wear,
    ]
    result = predict_raw_record(bundle, values)
    warnings = _envelope_warnings(repo.runtime_dir, values)
    warnings.append(
        "Snapshot classifier only: scores a single sensor reading against the current failure "
        "label (uncalibrated due to pos_weight=10.0) and cannot forecast future failures."
    )
    return PredictionResponse(
        model_id=str(result["model_id"]),
        run_id=str(result["run_id"]),
        failure_score=float(result["failure_score"]),
        threshold=float(result["threshold"]),
        predicted_failure=bool(result["predicted_failure"]),
        warnings=warnings,
        transform_version=str(result["transform_version"]),
        score_note=str(result["score_note"]),
    )
