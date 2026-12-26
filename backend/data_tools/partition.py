"""Offline factory partitioning (Phase 2: IID and tool-wear non-IID shards)."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from backend.data_tools.audit import ParsedDataset, audit_and_parse_csv_bytes
from backend.data_tools.exceptions import PartitionIntegrityError
from backend.data_tools.source import (
    DEFAULT_CSV_FILENAME,
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    compute_sha256,
    read_json,
)
from backend.data_tools.split import SPLIT_ALGORITHM, SPLIT_VERSION
from backend.ml.features import (
    CSV_FEATURE_COLUMNS,
    EXCLUDED_COLUMNS,
    FEATURE_SPECS,
    ID_COLUMN,
    TARGET_COLUMN,
    TRANSFORM_VERSION,
    feature_contract_summary,
)

PartitionMode = Literal["iid", "noniid"]
PartitionModeArg = Literal["iid", "noniid", "both"]

FACTORY_IDS: tuple[str, ...] = ("F1", "F2", "F3", "F4")
DEFAULT_DISPLAY_NAMES: dict[str, str] = {
    "F1": "Factory 1",
    "F2": "Factory 2",
    "F3": "Factory 3",
    "F4": "Factory 4",
}
NUM_FACTORIES = len(FACTORY_IDS)
IID_SEED = 44
NONIID_SEED = 45
PARTITION_VERSION = "ai4i-factories-v1"
TOOL_WEAR_INDEX = next(
    idx for idx, spec in enumerate(FEATURE_SPECS) if spec.api_key == "tool_wear"
)
SHARD_COLUMNS: tuple[str, ...] = (ID_COLUMN, *CSV_FEATURE_COLUMNS, TARGET_COLUMN)


@dataclass(frozen=True, slots=True)
class PreparedInputs:
    """Verified raw dataset and split membership loaded from runtime/."""

    dataset: ParsedDataset
    dataset_sha256: str
    split_version: str
    split_hash: str
    train_hash: str
    train_ids: list[int]
    validation_ids: list[int]
    test_ids: list[int]


@dataclass(frozen=True, slots=True)
class ScenarioPartitionResult:
    """Generated or reused partition outputs for one scenario (iid or noniid)."""

    mode: PartitionMode
    partition_hash: str
    manifest_path: Path
    summary_path: Path
    shard_paths: dict[str, Path]
    manifest: dict[str, Any]
    summary: dict[str, Any]
    reused_existing: bool


def _hash_id_sequence(ids: list[int]) -> str:
    return compute_sha256(canonical_json_bytes(ids))


def _compute_split_hash(
    split_version: str,
    algorithm: str,
    dataset_sha256: str,
    train_holdout_seed: int,
    validation_test_seed: int,
    train_hash: str,
    validation_hash: str,
    test_hash: str,
) -> str:
    return compute_sha256(
        canonical_json_bytes(
            {
                "split_version": split_version,
                "algorithm": algorithm,
                "dataset_sha256": dataset_sha256,
                "train_holdout_seed": train_holdout_seed,
                "validation_test_seed": validation_test_seed,
                "train_hash": train_hash,
                "validation_hash": validation_hash,
                "test_hash": test_hash,
            }
        )
    )


def _validate_id_list(raw: Any, name: str) -> list[int]:
    if not isinstance(raw, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in raw
    ):
        raise PartitionIntegrityError(f"Malformed {name!r} in membership.json.")
    if len(set(raw)) != len(raw):
        raise PartitionIntegrityError(f"Duplicate IDs found in {name!r} of membership.json.")
    return [int(v) for v in raw]


def load_and_verify_prepared_inputs(runtime_dir: Path) -> PreparedInputs:
    """Load raw CSV + Phase 1 split files and verify all recorded hashes before partitioning."""
    raw_csv_path = runtime_dir / "raw" / DEFAULT_CSV_FILENAME
    source_path = runtime_dir / "raw" / "source.json"
    manifest_path = runtime_dir / "splits" / "manifest.json"
    membership_path = runtime_dir / "splits" / "membership.json"

    for required in (raw_csv_path, source_path, manifest_path, membership_path):
        if not required.is_file():
            raise PartitionIntegrityError(
                f"Missing Phase 1 artifact {required}. Run `python -m backend.cli prepare` first."
            )

    raw_bytes = raw_csv_path.read_bytes()
    actual_dataset_sha = compute_sha256(raw_bytes)
    source_meta = read_json(source_path)
    split_manifest = read_json(manifest_path)
    membership = read_json(membership_path)

    if source_meta.get("sha256") != actual_dataset_sha:
        raise PartitionIntegrityError("Raw CSV SHA-256 does not match source.json.")
    if split_manifest.get("dataset", {}).get("sha256") != actual_dataset_sha:
        raise PartitionIntegrityError("Raw CSV SHA-256 does not match splits/manifest.json.")
    if membership.get("dataset_sha256") != actual_dataset_sha:
        raise PartitionIntegrityError("Raw CSV SHA-256 does not match splits/membership.json.")

    train_ids = _validate_id_list(membership.get("train_ids"), "train_ids")
    validation_ids = _validate_id_list(membership.get("validation_ids"), "validation_ids")
    test_ids = _validate_id_list(membership.get("test_ids"), "test_ids")

    split_version = str(membership.get("split_version", ""))
    algorithm = str(membership.get("algorithm", ""))
    seeds = membership.get("seeds", {})
    hashes = membership.get("hashes", {})
    if split_version != SPLIT_VERSION or algorithm != SPLIT_ALGORITHM:
        raise PartitionIntegrityError(
            f"Unsupported split version/algorithm: {split_version!r} / {algorithm!r}."
        )

    train_hash = _hash_id_sequence(sorted(train_ids))
    validation_hash = _hash_id_sequence(sorted(validation_ids))
    test_hash = _hash_id_sequence(sorted(test_ids))
    recomputed_split_hash = _compute_split_hash(
        split_version=split_version,
        algorithm=algorithm,
        dataset_sha256=actual_dataset_sha,
        train_holdout_seed=int(seeds["train_holdout"]),
        validation_test_seed=int(seeds["validation_test"]),
        train_hash=train_hash,
        validation_hash=validation_hash,
        test_hash=test_hash,
    )

    if (
        hashes.get("train") != train_hash
        or hashes.get("validation") != validation_hash
        or hashes.get("test") != test_hash
        or hashes.get("split") != recomputed_split_hash
    ):
        raise PartitionIntegrityError("Split membership hashes failed verification.")

    if split_manifest.get("split", {}).get("hashes", {}).get("split") != recomputed_split_hash:
        raise PartitionIntegrityError("splits/manifest.json split_hash mismatches membership.json.")

    dataset = audit_and_parse_csv_bytes(raw_bytes)
    all_ids = set(dataset.udis)
    tr_set, va_set, te_set = set(train_ids), set(validation_ids), set(test_ids)
    if tr_set & va_set or tr_set & te_set or va_set & te_set:
        raise PartitionIntegrityError("Split membership sets are not pairwise disjoint.")
    if (tr_set | va_set | te_set) != all_ids:
        raise PartitionIntegrityError("Split membership does not cover all raw dataset IDs.")

    return PreparedInputs(
        dataset=dataset,
        dataset_sha256=actual_dataset_sha,
        split_version=split_version,
        split_hash=recomputed_split_hash,
        train_hash=train_hash,
        train_ids=sorted(train_ids),
        validation_ids=sorted(validation_ids),
        test_ids=sorted(test_ids),
    )


def partition_iid_ids(
    train_ids: list[int],
    label_by_id: dict[int, int],
    seed: int = IID_SEED,
) -> dict[str, list[int]]:
    """Partition training IDs into four IID shards by shuffling separately per label."""
    if len(train_ids) < NUM_FACTORIES:
        raise PartitionIntegrityError(
            f"Need at least {NUM_FACTORIES} training rows to create {NUM_FACTORIES} factories."
        )
    rng = np.random.default_rng(seed)
    sorted_ids = sorted(train_ids)
    neg_ids = np.array([udi for udi in sorted_ids if label_by_id[udi] == 0], dtype=np.int64)
    pos_ids = np.array([udi for udi in sorted_ids if label_by_id[udi] == 1], dtype=np.int64)

    rng.shuffle(neg_ids)
    rng.shuffle(pos_ids)
    neg_chunks = np.array_split(neg_ids, NUM_FACTORIES)
    pos_chunks = np.array_split(pos_ids, NUM_FACTORIES)

    shards: dict[str, list[int]] = {}
    for factory_id, neg_chunk, pos_chunk in zip(
        FACTORY_IDS, neg_chunks, pos_chunks, strict=True
    ):
        combined = np.concatenate([neg_chunk, pos_chunk]).astype(np.int64)
        rng.shuffle(combined)
        shards[factory_id] = [int(udi) for udi in combined.tolist()]
    return shards


def partition_noniid_ids(
    train_ids: list[int],
    wear_by_id: dict[int, float],
    seed: int = NONIID_SEED,
) -> dict[str, list[int]]:
    """Partition training IDs into four wear-ordered shards with seeded tie-breaking."""
    if len(train_ids) < NUM_FACTORIES:
        raise PartitionIntegrityError(
            f"Need at least {NUM_FACTORIES} training rows to create {NUM_FACTORIES} factories."
        )
    rng = np.random.default_rng(seed)
    sorted_ids = sorted(train_ids)
    tie_breakers = rng.random(len(sorted_ids))
    wear_values = np.array([wear_by_id[udi] for udi in sorted_ids], dtype=np.float64)
    # lexsort sorts by the last key first: primary=tool_wear, tie-breaker=seeded uniform random
    order = np.lexsort((tie_breakers, wear_values))
    ordered_ids = np.array(sorted_ids, dtype=np.int64)[order]

    chunks = np.array_split(ordered_ids, NUM_FACTORIES)
    shards: dict[str, list[int]] = {}
    for factory_id, chunk in zip(FACTORY_IDS, chunks, strict=True):
        local = chunk.copy()
        rng.shuffle(local)
        shards[factory_id] = [int(udi) for udi in local.tolist()]
    return shards


def verify_partition_invariants(
    shards: dict[str, list[int]],
    train_ids: list[int],
    validation_ids: list[int],
    test_ids: list[int],
) -> None:
    """Assert exact coverage, pairwise disjointness, and zero validation/test leakage."""
    if tuple(shards.keys()) != FACTORY_IDS:
        raise PartitionIntegrityError(
            f"Expected factory IDs {FACTORY_IDS}, got {tuple(shards.keys())}."
        )
    expected_train = set(train_ids)
    val_set = set(validation_ids)
    test_set = set(test_ids)
    seen: set[int] = set()

    for factory_id in FACTORY_IDS:
        ids = shards[factory_id]
        if not ids:
            raise PartitionIntegrityError(f"Factory shard {factory_id} is empty.")
        shard_set = set(ids)
        if len(shard_set) != len(ids):
            raise PartitionIntegrityError(f"Duplicate IDs found inside shard {factory_id}.")
        if shard_set & val_set:
            raise PartitionIntegrityError(f"Validation ID leakage detected in shard {factory_id}.")
        if shard_set & test_set:
            raise PartitionIntegrityError(f"Test ID leakage detected in shard {factory_id}.")
        if seen & shard_set:
            raise PartitionIntegrityError(f"Overlapping IDs detected in shard {factory_id}.")
        seen.update(shard_set)

    if seen != expected_train:
        raise PartitionIntegrityError("Union of F1..F4 shards does not equal train_ids exactly.")


def summarize_factory_shard(
    factory_id: str,
    mode: PartitionMode,
    ids: list[int],
    wear_by_id: dict[int, float],
    label_by_id: dict[int, int],
) -> dict[str, Any]:
    """Compute dashboard-safe aggregate statistics for one factory shard (no row IDs)."""
    count = len(ids)
    failure_count = sum(label_by_id[udi] for udi in ids)
    wear_arr = np.array([wear_by_id[udi] for udi in ids], dtype=np.float64)
    p25, p50, p75 = np.percentile(wear_arr, [25, 50, 75])

    return {
        "id": factory_id,
        "display_name": DEFAULT_DISPLAY_NAMES[factory_id],
        "scenario": mode,
        "count": count,
        "failure_count": failure_count,
        "failure_rate": failure_count / count if count > 0 else 0.0,
        "zero_positives": failure_count == 0,
        "wear_summary": {
            "unit": "min",
            "min": float(np.min(wear_arr)),
            "p25": float(p25),
            "median": float(p50),
            "p75": float(p75),
            "max": float(np.max(wear_arr)),
            "mean": float(np.mean(wear_arr)),
        },
    }


def render_shard_csv(
    ids: list[int],
    features_by_id: dict[int, tuple[float, ...]],
    label_by_id: dict[int, int],
) -> bytes:
    """Serialize one local shard with UDI, exact ordered raw sensors, and Machine failure."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(SHARD_COLUMNS)
    for udi in ids:
        writer.writerow([udi, *features_by_id[udi], label_by_id[udi]])
    return buf.getvalue().encode("utf-8")


def _build_scenario_artifacts(
    inputs: PreparedInputs,
    mode: PartitionMode,
    seed: int,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
    label_by_id = dict(zip(inputs.dataset.udis, inputs.dataset.targets, strict=True))
    features_by_id = dict(zip(inputs.dataset.udis, inputs.dataset.features, strict=True))
    wear_by_id = {
        udi: features_by_id[udi][TOOL_WEAR_INDEX] for udi in inputs.dataset.udis
    }

    if mode == "iid":
        algorithm = "label-stratified-array-split"
        shards = partition_iid_ids(inputs.train_ids, label_by_id, seed=seed)
    else:
        algorithm = "tool-wear-ordered-tie-broken"
        shards = partition_noniid_ids(inputs.train_ids, wear_by_id, seed=seed)

    verify_partition_invariants(
        shards=shards,
        train_ids=inputs.train_ids,
        validation_ids=inputs.validation_ids,
        test_ids=inputs.test_ids,
    )

    shard_bytes: dict[str, bytes] = {}
    factory_manifest_entries: dict[str, dict[str, Any]] = {}
    factory_summaries: list[dict[str, Any]] = []
    membership_hashes: dict[str, str] = {}
    order_hashes: dict[str, str] = {}

    for factory_id in FACTORY_IDS:
        ids = shards[factory_id]
        csv_bytes = render_shard_csv(ids, features_by_id, label_by_id)
        shard_bytes[factory_id] = csv_bytes
        summary = summarize_factory_shard(
            factory_id=factory_id,
            mode=mode,
            ids=ids,
            wear_by_id=wear_by_id,
            label_by_id=label_by_id,
        )
        membership_hash = _hash_id_sequence(sorted(ids))
        order_hash = _hash_id_sequence(ids)
        membership_hashes[factory_id] = membership_hash
        order_hashes[factory_id] = order_hash
        factory_summaries.append(summary)
        factory_manifest_entries[factory_id] = {
            "shard_filename": f"{factory_id}.csv",
            "shard_sha256": compute_sha256(csv_bytes),
            "membership_hash": membership_hash,
            "order_hash": order_hash,
            "summary": summary,
        }

    partition_hash = compute_sha256(
        canonical_json_bytes(
            {
                "partition_version": PARTITION_VERSION,
                "mode": mode,
                "algorithm": algorithm,
                "seed": seed,
                "dataset_sha256": inputs.dataset_sha256,
                "split_hash": inputs.split_hash,
                "membership_hashes": membership_hashes,
                "order_hashes": order_hashes,
            }
        )
    )

    total_count = sum(item["count"] for item in factory_summaries)
    total_positives = sum(item["failure_count"] for item in factory_summaries)
    zero_positive_factories = [
        item["id"] for item in factory_summaries if item["zero_positives"]
    ]

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "partition_version": PARTITION_VERSION,
        "mode": mode,
        "algorithm": algorithm,
        "seed": seed,
        "dataset_sha256": inputs.dataset_sha256,
        "split_version": inputs.split_version,
        "split_hash": inputs.split_hash,
        "train_hash": inputs.train_hash,
        "partition_hash": partition_hash,
        "feature_contract": feature_contract_summary(),
        "shard_columns": list(SHARD_COLUMNS),
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "total_count": total_count,
        "total_positives": total_positives,
        "zero_positive_factories": zero_positive_factories,
        "factories": factory_manifest_entries,
        "privacy_note": (
            "Shard CSVs remain private under runtime/partitions/. "
            "Do not expose row membership lists or raw shard rows through HTTP."
        ),
    }
    dashboard_summary: dict[str, Any] = {
        "schema_version": 1,
        "partition_version": PARTITION_VERSION,
        "mode": mode,
        "algorithm": algorithm,
        "seed": seed,
        "dataset_sha256": inputs.dataset_sha256,
        "split_hash": inputs.split_hash,
        "transform_version": TRANSFORM_VERSION,
        "partition_hash": partition_hash,
        "total_count": total_count,
        "total_positives": total_positives,
        "zero_positive_factories": zero_positive_factories,
        "factories": factory_summaries,
    }
    return shard_bytes, manifest, dashboard_summary


def _persist_scenario(
    scenario_dir: Path,
    shard_bytes: dict[str, bytes],
    manifest: dict[str, Any],
    dashboard_summary: dict[str, Any],
) -> ScenarioPartitionResult:
    manifest_path = scenario_dir / "manifest.json"
    summary_path = scenario_dir / "summary.json"
    shard_paths = {fid: scenario_dir / f"{fid}.csv" for fid in FACTORY_IDS}
    expected_hash = manifest["partition_hash"]
    mode: PartitionMode = manifest["mode"]

    if manifest_path.exists():
        existing = read_json(manifest_path)
        existing_hash = existing.get("partition_hash")
        if existing_hash != expected_hash:
            raise PartitionIntegrityError(
                f"Existing {mode} partition at {scenario_dir} has partition_hash "
                f"{existing_hash}, which differs from {expected_hash}. "
                "Refusing to overwrite; use a separate --runtime-dir."
            )
        for factory_id, path in shard_paths.items():
            if not path.is_file():
                raise PartitionIntegrityError(
                    f"Existing {mode} partition is missing shard file {path}."
                )
            actual_sha = compute_sha256(path.read_bytes())
            recorded_sha = existing.get("factories", {}).get(factory_id, {}).get("shard_sha256")
            if actual_sha != recorded_sha:
                raise PartitionIntegrityError(
                    f"Existing shard {path} checksum mismatch "
                    f"(actual={actual_sha}, expected={recorded_sha})."
                )
        if not summary_path.exists():
            atomic_write_json(summary_path, dashboard_summary)
        return ScenarioPartitionResult(
            mode=mode,
            partition_hash=expected_hash,
            manifest_path=manifest_path,
            summary_path=summary_path,
            shard_paths=shard_paths,
            manifest=existing,
            summary=read_json(summary_path),
            reused_existing=True,
        )

    for factory_id in FACTORY_IDS:
        atomic_write_bytes(shard_paths[factory_id], shard_bytes[factory_id])
    atomic_write_json(summary_path, dashboard_summary)
    atomic_write_json(manifest_path, manifest)

    return ScenarioPartitionResult(
        mode=mode,
        partition_hash=expected_hash,
        manifest_path=manifest_path,
        summary_path=summary_path,
        shard_paths=shard_paths,
        manifest=manifest,
        summary=dashboard_summary,
        reused_existing=False,
    )


def _update_combined_summary(
    partitions_dir: Path,
    results: list[ScenarioPartitionResult],
    inputs: PreparedInputs,
) -> None:
    combined_path = partitions_dir / "summary.json"
    scenarios: dict[str, Any] = {}
    if combined_path.exists():
        existing = read_json(combined_path)
        if (
            existing.get("dataset_sha256") != inputs.dataset_sha256
            or existing.get("split_hash") != inputs.split_hash
        ):
            raise PartitionIntegrityError(
                f"Existing {combined_path} belongs to a different dataset/split hash. "
                "Refusing to mix incompatible scenarios."
            )
        existing_scenarios = existing.get("scenarios", {})
        if isinstance(existing_scenarios, dict):
            scenarios.update(existing_scenarios)

    for result in results:
        scenarios[result.mode] = result.summary

    payload = {
        "schema_version": 1,
        "partition_version": PARTITION_VERSION,
        "dataset_sha256": inputs.dataset_sha256,
        "split_hash": inputs.split_hash,
        "transform_version": TRANSFORM_VERSION,
        "scenarios": scenarios,
    }
    atomic_write_json(combined_path, payload)


def partition_dataset(
    runtime_dir: Path,
    mode: PartitionModeArg = "both",
    iid_seed: int = IID_SEED,
    noniid_seed: int = NONIID_SEED,
) -> list[ScenarioPartitionResult]:
    """Create and verify four factory shards per requested scenario under runtime/partitions/."""
    if mode == "both":
        modes: list[PartitionMode] = ["iid", "noniid"]
    elif mode in ("iid", "noniid"):
        modes = [mode]
    else:
        raise PartitionIntegrityError(f"Unsupported partition mode: {mode!r}.")

    inputs = load_and_verify_prepared_inputs(runtime_dir)
    partitions_dir = runtime_dir / "partitions"
    results: list[ScenarioPartitionResult] = []

    for scenario in modes:
        seed = iid_seed if scenario == "iid" else noniid_seed
        shard_bytes, manifest, summary = _build_scenario_artifacts(inputs, scenario, seed=seed)
        result = _persist_scenario(
            scenario_dir=partitions_dir / scenario,
            shard_bytes=shard_bytes,
            manifest=manifest,
            dashboard_summary=summary,
        )
        results.append(result)

    _update_combined_summary(partitions_dir, results, inputs)
    return results
