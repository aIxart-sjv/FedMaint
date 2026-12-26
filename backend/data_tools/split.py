"""Deterministic stratified train/validation/test splitting and integrity checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.model_selection import train_test_split

from backend.data_tools.audit import ParsedDataset
from backend.data_tools.exceptions import SplitIntegrityError
from backend.data_tools.source import canonical_json_bytes, compute_sha256

SPLIT_ALGORITHM = "sklearn-stratified-two-stage"
SPLIT_VERSION = "stratified-record-v1"
HOLDOUT_FRACTION = 0.30
TEST_WITHIN_HOLDOUT_FRACTION = 0.50


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Private ID membership lists and deterministic hashes for one dataset split."""

    split_version: str
    algorithm: str
    dataset_sha256: str
    train_holdout_seed: int
    validation_test_seed: int
    train_ids: list[int]
    validation_ids: list[int]
    test_ids: list[int]
    train_hash: str
    validation_hash: str
    test_hash: str
    split_hash: str
    split_counts: dict[str, dict[str, int | float]]
    cross_split_duplicate_feature_vectors: dict[str, int]

    def membership_payload(self) -> dict[str, Any]:
        """Return the private membership JSON payload (never expose via HTTP)."""
        return {
            "split_version": self.split_version,
            "algorithm": self.algorithm,
            "dataset_sha256": self.dataset_sha256,
            "seeds": {
                "train_holdout": self.train_holdout_seed,
                "validation_test": self.validation_test_seed,
            },
            "hashes": {
                "train": self.train_hash,
                "validation": self.validation_hash,
                "test": self.test_hash,
                "split": self.split_hash,
            },
            "train_ids": self.train_ids,
            "validation_ids": self.validation_ids,
            "test_ids": self.test_ids,
        }


def _hash_id_list(ids: list[int]) -> str:
    return compute_sha256(canonical_json_bytes(ids))


def _summarize_split(ids: list[int], label_by_id: dict[int, int]) -> dict[str, int | float]:
    count = len(ids)
    positives = sum(label_by_id[udi] for udi in ids)
    return {
        "count": count,
        "negative_count": count - positives,
        "positive_count": positives,
        "positive_fraction": positives / count if count > 0 else 0.0,
    }


def _verify_disjoint_coverage(
    all_ids: tuple[int, ...],
    train_ids: list[int],
    validation_ids: list[int],
    test_ids: list[int],
) -> None:
    expected = set(all_ids)
    train_set = set(train_ids)
    val_set = set(validation_ids)
    test_set = set(test_ids)

    if len(train_set) != len(train_ids):
        raise SplitIntegrityError("Duplicate IDs found inside train split.")
    if len(val_set) != len(validation_ids):
        raise SplitIntegrityError("Duplicate IDs found inside validation split.")
    if len(test_set) != len(test_ids):
        raise SplitIntegrityError("Duplicate IDs found inside test split.")
    if train_set & val_set:
        raise SplitIntegrityError("train and validation splits overlap.")
    if train_set & test_set:
        raise SplitIntegrityError("train and test splits overlap.")
    if val_set & test_set:
        raise SplitIntegrityError("validation and test splits overlap.")
    if (train_set | val_set | test_set) != expected:
        raise SplitIntegrityError("Split union does not cover all source IDs exactly once.")


def _count_cross_split_vector_overlaps(
    train_ids: list[int],
    validation_ids: list[int],
    test_ids: list[int],
    vector_by_id: dict[int, tuple[float, ...]],
) -> dict[str, int]:
    train_vecs = {vector_by_id[udi] for udi in train_ids}
    val_vecs = {vector_by_id[udi] for udi in validation_ids}
    test_vecs = {vector_by_id[udi] for udi in test_ids}

    return {
        "train_validation_unique_overlap": len(train_vecs & val_vecs),
        "train_test_unique_overlap": len(train_vecs & test_vecs),
        "validation_test_unique_overlap": len(val_vecs & test_vecs),
        "validation_rows_matching_train_vector": sum(
            1 for udi in validation_ids if vector_by_id[udi] in train_vecs
        ),
        "test_rows_matching_train_vector": sum(
            1 for udi in test_ids if vector_by_id[udi] in train_vecs
        ),
        "test_rows_matching_validation_vector": sum(
            1 for udi in test_ids if vector_by_id[udi] in val_vecs
        ),
    }


def create_stratified_split(
    dataset: ParsedDataset,
    dataset_sha256: str,
    seed: int = 42,
) -> SplitResult:
    """Split sorted dataset IDs into stratified 70% train / 15% validation / 15% test."""
    if seed < 0:
        raise SplitIntegrityError(f"Split seed must be non-negative, got {seed}.")

    udis = list(dataset.udis)
    targets = list(dataset.targets)
    val_test_seed = seed + 1

    try:
        train_ids_raw, holdout_ids_raw, _, holdout_targets = train_test_split(
            udis,
            targets,
            test_size=HOLDOUT_FRACTION,
            stratify=targets,
            random_state=seed,
        )
        validation_ids_raw, test_ids_raw = train_test_split(
            holdout_ids_raw,
            test_size=TEST_WITHIN_HOLDOUT_FRACTION,
            stratify=holdout_targets,
            random_state=val_test_seed,
        )
    except ValueError as exc:
        raise SplitIntegrityError(f"Stratified splitting failed: {exc}") from exc

    train_ids = sorted(int(udi) for udi in train_ids_raw)
    validation_ids = sorted(int(udi) for udi in validation_ids_raw)
    test_ids = sorted(int(udi) for udi in test_ids_raw)
    _verify_disjoint_coverage(dataset.udis, train_ids, validation_ids, test_ids)

    label_by_id = dict(zip(dataset.udis, dataset.targets, strict=True))
    vector_by_id = dict(zip(dataset.udis, dataset.features, strict=True))

    train_hash = _hash_id_list(train_ids)
    validation_hash = _hash_id_list(validation_ids)
    test_hash = _hash_id_list(test_ids)
    split_hash = compute_sha256(
        canonical_json_bytes(
            {
                "split_version": SPLIT_VERSION,
                "algorithm": SPLIT_ALGORITHM,
                "dataset_sha256": dataset_sha256,
                "train_holdout_seed": seed,
                "validation_test_seed": val_test_seed,
                "train_hash": train_hash,
                "validation_hash": validation_hash,
                "test_hash": test_hash,
            }
        )
    )

    split_counts = {
        "train": _summarize_split(train_ids, label_by_id),
        "validation": _summarize_split(validation_ids, label_by_id),
        "test": _summarize_split(test_ids, label_by_id),
    }
    overlaps = _count_cross_split_vector_overlaps(
        train_ids, validation_ids, test_ids, vector_by_id
    )

    return SplitResult(
        split_version=SPLIT_VERSION,
        algorithm=SPLIT_ALGORITHM,
        dataset_sha256=dataset_sha256,
        train_holdout_seed=seed,
        validation_test_seed=val_test_seed,
        train_ids=train_ids,
        validation_ids=validation_ids,
        test_ids=test_ids,
        train_hash=train_hash,
        validation_hash=validation_hash,
        test_hash=test_hash,
        split_hash=split_hash,
        split_counts=split_counts,
        cross_split_duplicate_feature_vectors=overlaps,
    )
