"""Dataset and factory shard loaders with strict holdout and schema isolation."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from backend.data_tools.audit import audit_and_parse_csv_bytes
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.partition import FACTORY_IDS, SHARD_COLUMNS, PartitionMode
from backend.data_tools.source import DEFAULT_CSV_FILENAME, compute_sha256, read_json
from backend.ml.exceptions import HoldoutAccessError, TrainingError
from backend.ml.features import transform_feature_matrix

SplitName = Literal["validation", "test"]


@dataclass(frozen=True, slots=True)
class TabularDataset:
    """In-memory scaled float32 features, binary float32 labels, and integer source IDs."""

    name: str
    udis: np.ndarray
    features: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    @property
    def positive_count(self) -> int:
        return int(np.sum(self.labels == 1.0))

    @property
    def negative_count(self) -> int:
        return int(np.sum(self.labels == 0.0))


@dataclass(frozen=True, slots=True)
class LoadedShard:
    """Validated factory shard plus provenance hashes from its scenario manifest."""

    dataset: TabularDataset
    mode: PartitionMode
    factory_id: str
    dataset_sha256: str
    split_hash: str
    partition_hash: str
    shard_sha256: str


@dataclass(frozen=True, slots=True)
class LoadedSplit:
    """Validated evaluation split plus provenance hashes."""

    dataset: TabularDataset
    split_name: SplitName
    dataset_sha256: str
    split_hash: str


def _parse_shard_csv_bytes(raw_bytes: bytes, shard_label: str) -> TabularDataset:
    text = raw_bytes.decode("utf-8")
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if header is None or tuple(header) != SHARD_COLUMNS:
        raise TrainingError(
            f"Shard {shard_label} schema mismatch: expected {SHARD_COLUMNS!r}, got {header!r}."
        )

    udis: list[int] = []
    raw_features: list[list[float]] = []
    labels: list[float] = []
    seen_udis: set[int] = set()

    for row_num, row in enumerate(reader, start=2):
        if len(row) != len(SHARD_COLUMNS):
            raise TrainingError(
                f"Shard {shard_label} row {row_num} has {len(row)} columns, "
                f"expected {len(SHARD_COLUMNS)}."
            )
        udi = int(row[0])
        if udi in seen_udis:
            raise TrainingError(f"Duplicate UDI {udi} inside shard {shard_label}.")
        seen_udis.add(udi)

        vec = [float(value) for value in row[1:6]]
        label = int(row[6])
        if label not in (0, 1):
            raise TrainingError(f"Non-binary label {label!r} in shard {shard_label} row {row_num}.")

        udis.append(udi)
        raw_features.append(vec)
        labels.append(float(label))

    if not udis:
        raise TrainingError(f"Shard {shard_label} contains zero rows.")

    raw_matrix = np.asarray(raw_features, dtype=np.float64)
    scaled = transform_feature_matrix(raw_matrix)
    return TabularDataset(
        name=shard_label,
        udis=np.asarray(udis, dtype=np.int64),
        features=scaled,
        labels=np.asarray(labels, dtype=np.float32),
    )


def load_factory_shard(
    runtime_dir: Path,
    mode: PartitionMode,
    factory_id: str,
) -> LoadedShard:
    """Load strictly one factory shard CSV and verify its SHA-256 against the scenario manifest."""
    if mode not in ("iid", "noniid"):
        raise TrainingError(f"Unsupported partition mode: {mode!r}.")
    if factory_id not in FACTORY_IDS:
        raise TrainingError(f"Unknown factory ID {factory_id!r}; expected one of {FACTORY_IDS}.")

    scenario_dir = runtime_dir / "partitions" / mode
    manifest_path = scenario_dir / "manifest.json"
    shard_path = scenario_dir / f"{factory_id}.csv"
    if not manifest_path.is_file() or not shard_path.is_file():
        raise TrainingError(
            f"Missing partition artifact for {mode}/{factory_id}. "
            "Run `python -m backend.cli partition --mode both` first."
        )

    try:
        manifest = read_json(manifest_path)
    except DataPreparationError as exc:
        raise TrainingError(str(exc)) from exc

    entry = manifest.get("factories", {}).get(factory_id)
    if not isinstance(entry, dict):
        raise TrainingError(f"Manifest {manifest_path} is missing entry for {factory_id}.")

    raw_bytes = shard_path.read_bytes()
    actual_sha = compute_sha256(raw_bytes)
    expected_sha = entry.get("shard_sha256")
    if actual_sha != expected_sha:
        raise TrainingError(
            f"Shard checksum mismatch for {mode}/{factory_id} "
            f"(actual={actual_sha}, expected={expected_sha})."
        )

    dataset = _parse_shard_csv_bytes(raw_bytes, shard_label=f"{mode}/{factory_id}")
    return LoadedShard(
        dataset=dataset,
        mode=mode,
        factory_id=factory_id,
        dataset_sha256=str(manifest["dataset_sha256"]),
        split_hash=str(manifest["split_hash"]),
        partition_hash=str(manifest["partition_hash"]),
        shard_sha256=actual_sha,
    )


def load_split_dataset(
    runtime_dir: Path,
    split: SplitName,
    *,
    allow_test_access: bool = False,
) -> LoadedSplit:
    """Load validation (or locked test when explicitly authorized in Phase 9) records."""
    if split == "test" and not allow_test_access:
        raise HoldoutAccessError(
            "Held-out test split is locked during development. "
            "Only final frozen evaluation (Phase 9) may access test records."
        )
    if split not in ("validation", "test"):
        raise TrainingError(f"Unsupported evaluation split: {split!r}.")

    raw_csv_path = runtime_dir / "raw" / DEFAULT_CSV_FILENAME
    manifest_path = runtime_dir / "splits" / "manifest.json"
    membership_path = runtime_dir / "splits" / "membership.json"
    for required in (raw_csv_path, manifest_path, membership_path):
        if not required.is_file():
            raise TrainingError(
                f"Missing Phase 1 artifact {required}. Run `python -m backend.cli prepare` first."
            )

    raw_bytes = raw_csv_path.read_bytes()
    actual_dataset_sha = compute_sha256(raw_bytes)
    try:
        manifest = read_json(manifest_path)
        membership = read_json(membership_path)
    except DataPreparationError as exc:
        raise TrainingError(str(exc)) from exc

    if (
        manifest.get("dataset", {}).get("sha256") != actual_dataset_sha
        or membership.get("dataset_sha256") != actual_dataset_sha
    ):
        raise TrainingError("Raw dataset SHA-256 mismatch while loading evaluation split.")

    id_key = "validation_ids" if split == "validation" else "test_ids"
    target_ids = membership.get(id_key)
    if not isinstance(target_ids, list) or not target_ids:
        raise TrainingError(f"Membership file missing non-empty {id_key!r}.")
    id_set = {int(udi) for udi in target_ids}

    parsed = audit_and_parse_csv_bytes(raw_bytes)
    row_by_id = {
        udi: (feat, label)
        for udi, feat, label in zip(parsed.udis, parsed.features, parsed.targets, strict=True)
    }

    sorted_ids = sorted(id_set)
    raw_matrix = np.asarray([row_by_id[udi][0] for udi in sorted_ids], dtype=np.float64)
    scaled = transform_feature_matrix(raw_matrix)
    labels = np.asarray([float(row_by_id[udi][1]) for udi in sorted_ids], dtype=np.float32)

    split_hash = str(membership["hashes"]["split"])
    return LoadedSplit(
        dataset=TabularDataset(
            name=split,
            udis=np.asarray(sorted_ids, dtype=np.int64),
            features=scaled,
            labels=labels,
        ),
        split_name=split,
        dataset_sha256=actual_dataset_sha,
        split_hash=split_hash,
    )


def load_validation_dataset(runtime_dir: Path) -> LoadedSplit:
    """Convenience loader restricted to the validation split only."""
    return load_split_dataset(runtime_dir, split="validation", allow_test_access=False)
