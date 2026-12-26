"""Orchestrator for Phase 1 offline dataset preparation (`prepare`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.data_tools.audit import audit_and_parse_csv_bytes
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import (
    UCI_ZIP_URL,
    acquire_raw_dataset,
    atomic_write_json,
    read_json,
)
from backend.data_tools.split import (
    HOLDOUT_FRACTION,
    TEST_WITHIN_HOLDOUT_FRACTION,
    create_stratified_split,
)
from backend.ml.features import feature_contract_summary


@dataclass(frozen=True, slots=True)
class PrepareResult:
    """Paths and summary produced by running `prepare`."""

    raw_csv_path: Path
    source_path: Path
    audit_path: Path
    membership_path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    audit_report: dict[str, Any]
    reused_existing_split: bool


def _build_manifest(
    source_meta: dict[str, Any],
    split_hash_info: dict[str, Any],
    split_counts: dict[str, dict[str, int | float]],
    cross_split_overlaps: dict[str, int],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": {
            "origin": source_meta["origin"],
            "source_url": source_meta["source_url"],
            "repository_url": source_meta["repository_url"],
            "doi": source_meta["doi"],
            "citation": source_meta["citation"],
            "license": source_meta["license"],
            "csv_filename": source_meta["csv_filename"],
            "original_filename": source_meta["original_filename"],
            "byte_length": source_meta["byte_length"],
            "sha256": source_meta["sha256"],
            "retrieved_at_utc": source_meta["retrieved_at_utc"],
        },
        "feature_contract": feature_contract_summary(),
        "split": {
            "split_version": split_hash_info["split_version"],
            "algorithm": split_hash_info["algorithm"],
            "holdout_fraction": HOLDOUT_FRACTION,
            "test_within_holdout_fraction": TEST_WITHIN_HOLDOUT_FRACTION,
            "seeds": split_hash_info["seeds"],
            "hashes": split_hash_info["hashes"],
            "counts": split_counts,
            "cross_split_duplicate_feature_vectors": cross_split_overlaps,
            "generalization_note": (
                "Record-level stratified split. Measures record-level generalization only; "
                "cannot establish future-machine forecasting performance."
            ),
            "test_access_policy": (
                "Held-out test IDs stay strictly inside private runtime/splits/membership.json "
                "and must not be read during development or exposed over HTTP."
            ),
        },
    }


def prepare_dataset(
    runtime_dir: Path,
    seed: int = 42,
    csv_path: Path | None = None,
    url: str = UCI_ZIP_URL,
) -> PrepareResult:
    """Fetch/read raw CSV, audit before transforming, split deterministically, and persist."""
    raw_bytes, source_meta, raw_csv_path = acquire_raw_dataset(
        runtime_dir=runtime_dir,
        csv_path=csv_path,
        url=url,
    )
    dataset = audit_and_parse_csv_bytes(raw_bytes)
    split = create_stratified_split(
        dataset=dataset,
        dataset_sha256=source_meta.sha256,
        seed=seed,
    )

    audit_report = dict(dataset.audit_report)
    audit_report["cross_split_duplicate_feature_vectors"] = (
        split.cross_split_duplicate_feature_vectors
    )
    audit_report["dataset_sha256"] = source_meta.sha256

    splits_dir = runtime_dir / "splits"
    source_path = runtime_dir / "raw" / "source.json"
    audit_path = splits_dir / "audit.json"
    membership_path = splits_dir / "membership.json"
    manifest_path = splits_dir / "manifest.json"

    membership_payload = split.membership_payload()
    manifest = _build_manifest(
        source_meta=source_meta.to_dict(),
        split_hash_info={
            "split_version": split.split_version,
            "algorithm": split.algorithm,
            "seeds": membership_payload["seeds"],
            "hashes": membership_payload["hashes"],
        },
        split_counts=split.split_counts,
        cross_split_overlaps=split.cross_split_duplicate_feature_vectors,
    )

    reused_existing = False
    if membership_path.exists():
        existing_membership = read_json(membership_path)
        existing_split_hash = existing_membership.get("hashes", {}).get("split")
        if existing_split_hash != split.split_hash:
            raise DataPreparationError(
                f"Existing split membership at {membership_path} has split_hash "
                f"{existing_split_hash}, which differs from requested split_hash "
                f"{split.split_hash}. Refusing to overwrite; use a separate --runtime-dir."
            )
        reused_existing = True
        if not manifest_path.exists():
            atomic_write_json(manifest_path, manifest)
        if not audit_path.exists():
            atomic_write_json(audit_path, audit_report)
    else:
        atomic_write_json(audit_path, audit_report)
        atomic_write_json(membership_path, membership_payload)
        atomic_write_json(manifest_path, manifest)

    return PrepareResult(
        raw_csv_path=raw_csv_path,
        source_path=source_path,
        audit_path=audit_path,
        membership_path=membership_path,
        manifest_path=manifest_path,
        manifest=manifest,
        audit_report=audit_report,
        reused_existing_split=reused_existing,
    )
