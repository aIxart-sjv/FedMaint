"""Automated paired comparison runner exporting JSON, CSV, and labeled plots (Phase 6)."""

from __future__ import annotations

import csv
import math
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.partition import PartitionMode
from backend.data_tools.source import atomic_write_bytes, atomic_write_json, read_json
from backend.fl.runner import run_fedavg_training
from backend.ml.centralized import run_centralized_training
from backend.ml.exceptions import ComparisonIntegrityError, HoldoutAccessError
from backend.ml.features import TRANSFORM_VERSION
from backend.ml.trainer import run_local_training, validate_hyperparameters

ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "protocol_id",
        "description",
        "evaluation_split",
        "scenarios",
        "seeds",
        "epochs",
        "rounds",
        "local_epochs",
        "round_boundary_epochs",
        "batch_size",
        "learning_rate",
        "pos_weight",
        "num_cpus",
        "expected_split_version",
        "expected_transform_version",
        "expected_split_hash",
    }
)

CSV_COLUMNS: tuple[str, ...] = (
    "group_id",
    "run_id",
    "scenario",
    "method",
    "model_id",
    "factory_id",
    "seed",
    "split",
    "threshold_policy",
    "threshold",
    "ap",
    "recall",
    "precision",
    "f1",
    "accuracy",
    "tp",
    "fp",
    "tn",
    "fn",
    "sample_count",
    "positive_count",
    "optimizer_steps",
    "elapsed_ms",
    "undefined_metrics",
    "checksum",
)


@dataclass(frozen=True, slots=True)
class ComparisonConfig:
    """Validated experiment protocol loaded from configs/*.json."""

    protocol_id: str
    description: str
    evaluation_split: str
    scenarios: tuple[PartitionMode, ...]
    seeds: tuple[int, ...]
    epochs: int
    rounds: int
    local_epochs: int
    round_boundary_epochs: int
    batch_size: int
    learning_rate: float
    pos_weight: float
    num_cpus: int
    expected_split_version: str
    expected_transform_version: str
    expected_split_hash: str | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["scenarios"] = list(self.scenarios)
        payload["seeds"] = list(self.seeds)
        return payload


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _git_short_revision() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def load_comparison_config(config_path: Path) -> ComparisonConfig:
    """Parse and strictly validate a comparison protocol JSON file."""
    if not config_path.is_file():
        raise ComparisonIntegrityError(f"Comparison config not found: {config_path}")
    try:
        raw = read_json(config_path)
    except DataPreparationError as exc:
        raise ComparisonIntegrityError(str(exc)) from exc

    unknown = sorted(set(raw.keys()) - ALLOWED_CONFIG_KEYS)
    missing = sorted(ALLOWED_CONFIG_KEYS - set(raw.keys()))
    if unknown:
        raise ComparisonIntegrityError(f"Unknown keys in {config_path}: {unknown}")
    if missing:
        raise ComparisonIntegrityError(f"Missing keys in {config_path}: {missing}")

    eval_split = str(raw["evaluation_split"])
    if eval_split == "test":
        raise HoldoutAccessError(
            "Comparison config cannot target held-out test split. "
            "Use Phase 9 frozen evaluation for one-time test scoring."
        )
    if eval_split != "validation":
        raise ComparisonIntegrityError(
            f"Unsupported evaluation_split {eval_split!r}; expected 'validation'."
        )

    scenarios_raw = raw["scenarios"]
    if (
        not isinstance(scenarios_raw, list)
        or not scenarios_raw
        or any(s not in ("iid", "noniid") for s in scenarios_raw)
        or len(set(scenarios_raw)) != len(scenarios_raw)
    ):
        raise ComparisonIntegrityError(
            f"Invalid scenarios {scenarios_raw!r}; expected unique subset of ['iid', 'noniid']."
        )

    seeds_raw = raw["seeds"]
    if (
        not isinstance(seeds_raw, list)
        or not seeds_raw
        or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds_raw)
        or len(set(seeds_raw)) != len(seeds_raw)
    ):
        raise ComparisonIntegrityError(
            f"Invalid seeds {seeds_raw!r}; expected unique non-negative integers."
        )

    rounds = int(raw["rounds"])
    local_epochs = int(raw["local_epochs"])
    epochs = int(raw["epochs"])
    round_boundary_epochs = int(raw["round_boundary_epochs"])
    batch_size = int(raw["batch_size"])
    learning_rate = float(raw["learning_rate"])
    pos_weight = float(raw["pos_weight"])
    num_cpus = int(raw["num_cpus"])

    if rounds < 1 or rounds > 100:
        raise ComparisonIntegrityError(f"rounds must be in 1..100, got {rounds}.")
    if local_epochs < 1 or local_epochs > 10:
        raise ComparisonIntegrityError(f"local_epochs must be in 1..10, got {local_epochs}.")
    if num_cpus < 1:
        raise ComparisonIntegrityError(f"num_cpus must be >= 1, got {num_cpus}.")

    validate_hyperparameters(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        seed=seeds_raw[0],
        round_boundary_epochs=round_boundary_epochs,
    )

    transform_version = str(raw["expected_transform_version"])
    if transform_version != TRANSFORM_VERSION:
        raise ComparisonIntegrityError(
            f"Config transform_version {transform_version!r} mismatches {TRANSFORM_VERSION!r}."
        )

    exp_split_hash = raw["expected_split_hash"]
    if exp_split_hash is not None and not isinstance(exp_split_hash, str):
        raise ComparisonIntegrityError("expected_split_hash must be a string or null.")

    return ComparisonConfig(
        protocol_id=str(raw["protocol_id"]),
        description=str(raw["description"]),
        evaluation_split=eval_split,
        scenarios=tuple(scenarios_raw),  # type: ignore[arg-type]
        seeds=tuple(int(s) for s in seeds_raw),
        epochs=epochs,
        rounds=rounds,
        local_epochs=local_epochs,
        round_boundary_epochs=round_boundary_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        pos_weight=pos_weight,
        num_cpus=num_cpus,
        expected_split_version=str(raw["expected_split_version"]),
        expected_transform_version=transform_version,
        expected_split_hash=exp_split_hash,
    )


def validate_runtime_hashes(
    runtime_dir: Path,
    config: ComparisonConfig,
) -> tuple[str, str, dict[str, str]]:
    """Verify split and all requested partition manifests share identical dataset/split hashes."""
    split_manifest_path = runtime_dir / "splits" / "manifest.json"
    membership_path = runtime_dir / "splits" / "membership.json"
    for required in (split_manifest_path, membership_path):
        if not required.is_file():
            raise ComparisonIntegrityError(f"Missing Phase 1 artifact {required}.")

    try:
        split_manifest = read_json(split_manifest_path)
        membership = read_json(membership_path)
    except DataPreparationError as exc:
        raise ComparisonIntegrityError(str(exc)) from exc

    dataset_sha256 = str(split_manifest["dataset"]["sha256"])
    split_version = str(split_manifest["split"]["split_version"])
    split_hash = str(split_manifest["split"]["hashes"]["split"])

    if split_version != config.expected_split_version:
        raise ComparisonIntegrityError(
            f"Split version mismatch: runtime has {split_version!r}, "
            f"config expects {config.expected_split_version!r}."
        )
    if str(membership["hashes"]["split"]) != split_hash:
        raise ComparisonIntegrityError(
            "splits/membership.json split_hash mismatches splits/manifest.json."
        )
    if str(membership["dataset_sha256"]) != dataset_sha256:
        raise ComparisonIntegrityError(
            "splits/membership.json dataset_sha256 mismatches splits/manifest.json."
        )
    if config.expected_split_hash is not None and split_hash != config.expected_split_hash:
        raise ComparisonIntegrityError(
            f"Split hash mismatch: runtime has {split_hash}, "
            f"config expects {config.expected_split_hash}."
        )

    partition_hashes: dict[str, str] = {}
    for scenario in config.scenarios:
        part_manifest_path = runtime_dir / "partitions" / scenario / "manifest.json"
        if not part_manifest_path.is_file():
            raise ComparisonIntegrityError(
                f"Missing partition manifest {part_manifest_path}."
            )
        try:
            part_manifest = read_json(part_manifest_path)
        except DataPreparationError as exc:
            raise ComparisonIntegrityError(str(exc)) from exc

        if str(part_manifest.get("split_hash")) != split_hash:
            raise ComparisonIntegrityError(
                f"Partition {scenario} split_hash mismatch: "
                f"{part_manifest.get('split_hash')} != {split_hash}."
            )
        if str(part_manifest.get("dataset_sha256")) != dataset_sha256:
            raise ComparisonIntegrityError(
                f"Partition {scenario} dataset_sha256 mismatch: "
                f"{part_manifest.get('dataset_sha256')} != {dataset_sha256}."
            )
        if str(part_manifest.get("feature_contract", {}).get("transform_version")) != (
            config.expected_transform_version
        ):
            raise ComparisonIntegrityError(
                f"Partition {scenario} transform_version mismatch."
            )
        partition_hashes[scenario] = str(part_manifest["partition_hash"])

    return dataset_sha256, split_hash, partition_hashes


def _row_from_metrics(
    *,
    group_id: str,
    run_id: str,
    scenario: str,
    method: str,
    model_id: str,
    factory_id: str | None,
    seed: int,
    split: str,
    threshold_policy: str,
    metrics: dict[str, Any],
    optimizer_steps: int,
    elapsed_ms: float,
    checksum: str | None,
) -> dict[str, Any]:
    return {
        "group_id": group_id,
        "run_id": run_id,
        "scenario": scenario,
        "method": method,
        "model_id": model_id,
        "factory_id": factory_id,
        "seed": seed,
        "split": split,
        "threshold_policy": threshold_policy,
        "threshold": float(metrics["threshold"]),
        "ap": (
            None
            if metrics["average_precision"] is None
            else float(metrics["average_precision"])
        ),
        "recall": float(metrics["recall"]),
        "precision": float(metrics["precision"]),
        "f1": float(metrics["f1"]),
        "accuracy": float(metrics["accuracy"]),
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "tn": int(metrics["tn"]),
        "fn": int(metrics["fn"]),
        "sample_count": int(metrics["sample_count"]),
        "positive_count": int(metrics["positive_count"]),
        "optimizer_steps": int(optimizer_steps),
        "elapsed_ms": float(elapsed_ms),
        "undefined_metrics": list(metrics.get("undefined_metrics", [])),
        "checksum": checksum,
    }


def _verify_run_compatibility(
    record: dict[str, Any],
    *,
    expected_split_hash: str,
    expected_dataset_sha: str,
    expected_init_hash: str,
) -> None:
    if record.get("status") != "succeeded":
        raise ComparisonIntegrityError(
            f"Run {record.get('run_id')} did not succeed (status={record.get('status')})."
        )
    if record.get("split_hash") != expected_split_hash:
        raise ComparisonIntegrityError(
            f"Run {record.get('run_id')} split_hash mismatch."
        )
    if record.get("dataset_sha256") != expected_dataset_sha:
        raise ComparisonIntegrityError(
            f"Run {record.get('run_id')} dataset_sha256 mismatch."
        )
    if record.get("init_state_sha256") != expected_init_hash:
        raise ComparisonIntegrityError(
            f"Run {record.get('run_id')} init_state_sha256 mismatch."
        )


def _mean_or_none(values: list[float | None]) -> float | None:
    if not values or any(v is None for v in values):
        return None
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean))


def _diff_or_none(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a - b)


def _stats_across_seeds(values: list[float | None]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": None, "sample_std": None}
    mean = float(np.mean(clean))
    sample_std = float(np.std(clean, ddof=1)) if n >= 2 else None
    return {"n": n, "mean": mean, "sample_std": sample_std}


def compute_paired_summaries(
    rows: list[dict[str, Any]],
    *,
    scenarios: tuple[PartitionMode, ...],
    seeds: tuple[int, ...],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute paired AP differences per (seed, scenario) before summarizing across seeds."""
    selected = [r for r in rows if r["threshold_policy"] == "selected"]
    paired: list[dict[str, Any]] = []
    global_by_seed_scenario: dict[tuple[int, str], float | None] = {}

    for seed in seeds:
        cent_rows = [
            r for r in selected if r["seed"] == seed and r["method"] == "centralized"
        ]
        pooled_ap = cent_rows[0]["ap"] if cent_rows else None
        for scenario in scenarios:
            local_rows = [
                r
                for r in selected
                if r["seed"] == seed and r["scenario"] == scenario and r["method"] == "local"
            ]
            fed_rows = [
                r
                for r in selected
                if r["seed"] == seed and r["scenario"] == scenario and r["method"] == "fedavg"
            ]
            local_aps = [r["ap"] for r in local_rows]
            mean_local_ap = _mean_or_none(local_aps)
            global_ap = fed_rows[0]["ap"] if fed_rows else None
            global_by_seed_scenario[(seed, scenario)] = global_ap

            paired.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "pooled_ap": pooled_ap,
                    "global_ap": global_ap,
                    "local_aps": {r["factory_id"]: r["ap"] for r in local_rows},
                    "mean_local_ap": mean_local_ap,
                    "global_minus_pooled_ap": _diff_or_none(global_ap, pooled_ap),
                    "global_minus_mean_local_ap": _diff_or_none(global_ap, mean_local_ap),
                }
            )

    scenario_shift_by_seed: list[dict[str, Any]] = []
    if "iid" in scenarios and "noniid" in scenarios:
        for seed in seeds:
            iid_ap = global_by_seed_scenario.get((seed, "iid"))
            noniid_ap = global_by_seed_scenario.get((seed, "noniid"))
            scenario_shift_by_seed.append(
                {
                    "seed": seed,
                    "iid_global_ap": iid_ap,
                    "noniid_global_ap": noniid_ap,
                    "noniid_minus_iid_global_ap": _diff_or_none(noniid_ap, iid_ap),
                }
            )

    summary_by_scenario: dict[str, Any] = {}
    for scenario in scenarios:
        subset = [p for p in paired if p["scenario"] == scenario]
        summary_by_scenario[scenario] = {
            "pooled_ap": _stats_across_seeds([p["pooled_ap"] for p in subset]),
            "global_ap": _stats_across_seeds([p["global_ap"] for p in subset]),
            "mean_local_ap": _stats_across_seeds([p["mean_local_ap"] for p in subset]),
            "global_minus_pooled_ap": _stats_across_seeds(
                [p["global_minus_pooled_ap"] for p in subset]
            ),
            "global_minus_mean_local_ap": _stats_across_seeds(
                [p["global_minus_mean_local_ap"] for p in subset]
            ),
        }

    note = (
        "Single seed completed; sample_std is unavailable (null) for n < 2."
        if len(seeds) < 2
        else "Three seeds (or n >= 2) describe training variability only."
    )
    summary = {
        "seed_count": len(seeds),
        "variability_note": note,
        "by_scenario": summary_by_scenario,
        "noniid_minus_iid_global_ap_by_seed": scenario_shift_by_seed,
        "noniid_minus_iid_global_ap": _stats_across_seeds(
            [item["noniid_minus_iid_global_ap"] for item in scenario_shift_by_seed]
        ),
    }
    return paired, summary


def write_comparison_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Export all comparison rows to CSV, keeping unavailable metrics as empty cells."""
    lines: list[str] = []
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        formatted: dict[str, object] = {}
        for col in CSV_COLUMNS:
            val = row.get(col)
            if val is None:
                formatted[col] = ""
            elif isinstance(val, list):
                formatted[col] = ";".join(str(x) for x in val)
            else:
                formatted[col] = val
        writer.writerow(formatted)
    lines.append(buf.getvalue())
    atomic_write_bytes(csv_path, "".join(lines).encode("utf-8"))


def _save_fig_atomic(fig: plt.Figure, out_path: Path) -> None:
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    atomic_write_bytes(out_path, buf.getvalue())


def generate_comparison_plots(
    out_dir: Path,
    comparison_json_path: Path,
    runtime_dir: Path,
) -> list[str]:
    """Generate labeled PNG charts strictly from persisted comparison.json and run.json files."""
    payload = read_json(comparison_json_path)
    group_id = str(payload["group_id"])
    split = str(payload["evaluation_split"])
    seeds = list(payload["seeds"])
    scenarios = list(payload["config"]["scenarios"])
    rows = list(payload["rows"])
    selected_rows = [r for r in rows if r["threshold_policy"] == "selected"]
    always_rows = [r for r in rows if r["method"] == "always_normal"]
    run_ids = payload["run_ids"]

    plot_names: list[str] = []

    # 1. AP comparison chart (Always normal, Centralized, Mean local, FedAvg, plus F1-F4 dots)
    labels = ["Always normal", "Centralized", "Mean local\n(F1–F4)", "FedAvg\n(global)"]
    x = np.arange(len(labels))
    width = 0.34 if len(scenarios) == 2 else 0.5
    colors = {"iid": "#2563eb", "noniid": "#d97706"}

    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for s_idx, scenario in enumerate(scenarios):
        offset = (s_idx - (len(scenarios) - 1) / 2.0) * width
        an_ap = _mean_or_none([r["ap"] for r in always_rows if r["scenario"] == scenario])
        cent_ap = _mean_or_none([r["ap"] for r in selected_rows if r["method"] == "centralized"])
        loc_aps = [
            r["ap"]
            for r in selected_rows
            if r["method"] == "local" and r["scenario"] == scenario
        ]
        loc_mean = _mean_or_none(loc_aps)
        fed_ap = _mean_or_none(
            [
                r["ap"]
                for r in selected_rows
                if r["method"] == "fedavg" and r["scenario"] == scenario
            ]
        )
        heights = [np.nan if v is None else v for v in (an_ap, cent_ap, loc_mean, fed_ap)]
        bars = ax.bar(
            x + offset,
            heights,
            width,
            label=scenario.upper(),
            color=colors.get(scenario, "#475569"),
            alpha=0.88,
        )
        # Overlay individual local factory APs as markers
        valid_loc = [float(v) for v in loc_aps if v is not None]
        if valid_loc:
            jitter = np.linspace(-width * 0.28, width * 0.28, len(valid_loc))
            ax.scatter(
                np.full(len(valid_loc), x[2] + offset) + jitter,
                valid_loc,
                color="#0f172a",
                s=22,
                zorder=4,
                label=f"{scenario.upper()} locals (F1–F4)",
            )
        for idx, (bar, val) in enumerate(zip(bars, heights, strict=True)):
            if np.isfinite(val):
                top_y = float(val)
                if idx == 2 and valid_loc:
                    top_y = max(top_y, max(valid_loc))
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top_y + 0.018,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Average Precision (AP)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(
        f"FedMaint Average Precision ({split} split) · group={group_id} · seeds={seeds}",
        fontsize=10,
        pad=10,
    )
    fig.text(
        0.5,
        -0.02,
        f"Split: {split} | Protocol: {payload['protocol_id']} | "
        f"split_hash: {payload['split_hash'][:12]}…",
        ha="center",
        fontsize=7.5,
        color="#475569",
    )
    ap_plot = "ap_comparison.png"
    _save_fig_atomic(fig, out_dir / ap_plot)
    plot_names.append(ap_plot)

    # 2. Recall and missed-failure (FN) comparison chart (selected threshold + always-normal)
    fig, (ax_rec, ax_fn) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    short_labels = ["Always\nnormal", "Centralized", "Mean local", "FedAvg"]
    x2 = np.arange(len(short_labels))
    for s_idx, scenario in enumerate(scenarios):
        offset = (s_idx - (len(scenarios) - 1) / 2.0) * width
        an_sub = [r for r in always_rows if r["scenario"] == scenario]
        ce_sub = [r for r in selected_rows if r["method"] == "centralized"]
        lo_sub = [
            r for r in selected_rows if r["method"] == "local" and r["scenario"] == scenario
        ]
        fe_sub = [
            r for r in selected_rows if r["method"] == "fedavg" and r["scenario"] == scenario
        ]
        rec_vals = [
            np.nan if v is None else v
            for v in (
                _mean_or_none([r["recall"] for r in an_sub]),
                _mean_or_none([r["recall"] for r in ce_sub]),
                _mean_or_none([r["recall"] for r in lo_sub]),
                _mean_or_none([r["recall"] for r in fe_sub]),
            )
        ]
        fn_vals = [
            np.nan if v is None else v
            for v in (
                _mean_or_none([float(r["fn"]) for r in an_sub]),
                _mean_or_none([float(r["fn"]) for r in ce_sub]),
                _mean_or_none([float(r["fn"]) for r in lo_sub]),
                _mean_or_none([float(r["fn"]) for r in fe_sub]),
            )
        ]
        ax_rec.bar(
            x2 + offset,
            rec_vals,
            width,
            label=scenario.upper(),
            color=colors.get(scenario, "#475569"),
            alpha=0.88,
        )
        fn_bars = ax_fn.bar(
            x2 + offset,
            fn_vals,
            width,
            label=scenario.upper(),
            color=colors.get(scenario, "#475569"),
            alpha=0.88,
        )
        for bar, val in zip(fn_bars, fn_vals, strict=True):
            if np.isfinite(val):
                ax_fn.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 0.8,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax_rec.set_xticks(x2)
    ax_rec.set_xticklabels(short_labels, fontsize=8.5)
    ax_rec.set_ylabel("Failure Recall (selected thr)")
    ax_rec.set_ylim(0.0, 1.05)
    ax_rec.grid(axis="y", linestyle="--", alpha=0.35)
    ax_rec.legend(fontsize=8)

    ax_fn.set_xticks(x2)
    ax_fn.set_xticklabels(short_labels, fontsize=8.5)
    ax_fn.set_ylabel("Missed Failures (FN count)")
    ax_fn.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"Recall & Missed Failures ({split} split) · group={group_id} · seeds={seeds}",
        fontsize=10,
    )
    recall_plot = "recall_and_fn.png"
    _save_fig_atomic(fig, out_dir / recall_plot)
    plot_names.append(recall_plot)

    # 3. FedAvg validation AP convergence per round (persisted run.json files)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for seed_str, entry in run_ids.items():
        cent_id = entry["centralized"]
        cent_rec = read_json(runtime_dir / "runs" / cent_id / "run.json")
        cent_ap = cent_rec["models"][0]["validation_metrics_selected"]["average_precision"]
        if cent_ap is not None:
            ax.axhline(
                float(cent_ap),
                linestyle="--",
                linewidth=1.2,
                color="#0f172a",
                alpha=0.7,
                label=f"Centralized s{seed_str} ({cent_id[-8:]}) AP={cent_ap:.3f}",
            )
        for scenario in scenarios:
            fed_id = entry["fedavg"][scenario]
            fed_rec = read_json(runtime_dir / "runs" / fed_id / "run.json")
            rounds_x = [int(rnd["round_no"]) for rnd in fed_rec["rounds"]]
            aps_y = [
                np.nan
                if rnd["validation_metrics_selected"]["average_precision"] is None
                else float(rnd["validation_metrics_selected"]["average_precision"])
                for rnd in fed_rec["rounds"]
            ]
            ax.plot(
                rounds_x,
                aps_y,
                marker="o",
                markersize=3.5,
                linewidth=1.6,
                color=colors.get(scenario, "#475569"),
                label=f"FedAvg {scenario.upper()} s{seed_str} ({fed_id[-8:]})",
            )

    ax.set_xlabel("Flower Round")
    ax.set_ylabel("Validation Average Precision (AP)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")
    ax.set_title(
        f"FedAvg Convergence ({split} split) · group={group_id} · seeds={seeds}",
        fontsize=10,
        pad=10,
    )
    conv_plot = "fedavg_convergence.png"
    _save_fig_atomic(fig, out_dir / conv_plot)
    plot_names.append(conv_plot)

    return plot_names


def _generate_group_id(protocol_id: str, seeds: tuple[int, ...]) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    seed_tag = "-".join(str(s) for s in seeds)
    suffix = uuid.uuid4().hex[:6]
    return f"cmp-{protocol_id}-s{seed_tag}-{stamp}-{suffix}"


def run_comparison(
    runtime_dir: Path,
    config_path: Path,
    *,
    split: str = "validation",
    seed_override: tuple[int, ...] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run paired comparisons on validation only and export JSON, CSV, and labeled plots."""
    if split == "test":
        raise HoldoutAccessError(
            "compare --split test is forbidden during development. "
            "Use Phase 9 frozen evaluation once the protocol is frozen."
        )
    if split != "validation":
        raise ComparisonIntegrityError(
            f"Unsupported --split {split!r}; expected 'validation'."
        )

    config = load_comparison_config(config_path)
    seeds = seed_override if seed_override is not None else config.seeds
    if not seeds or any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ComparisonIntegrityError(f"Invalid seed override: {seeds!r}.")

    dataset_sha256, split_hash, partition_hashes = validate_runtime_hashes(runtime_dir, config)
    group_id = _generate_group_id(config.protocol_id, seeds)
    out_dir = runtime_dir / "comparisons" / group_id
    if out_dir.exists():
        raise ComparisonIntegrityError(f"Refusing to overwrite comparison dir {out_dir}.")

    rows: list[dict[str, Any]] = []
    run_ids: dict[str, dict[str, Any]] = {}
    init_hashes_by_seed: dict[str, str] = {}

    for seed in seeds:
        _, cent_record = run_centralized_training(
            runtime_dir=runtime_dir,
            epochs=config.epochs,
            seed=seed,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            pos_weight=config.pos_weight,
            round_boundary_epochs=config.round_boundary_epochs,
        )
        init_hash = str(cent_record["init_state_sha256"])
        init_hashes_by_seed[str(seed)] = init_hash
        _verify_run_compatibility(
            cent_record,
            expected_split_hash=split_hash,
            expected_dataset_sha=dataset_sha256,
            expected_init_hash=init_hash,
        )

        cent_model = cent_record["models"][0]
        always_metrics = cent_record["always_normal_baseline"]["metrics"]
        for policy, key in (
            ("selected", "validation_metrics_selected"),
            ("fixed_0_5", "validation_metrics_fixed_0_5"),
        ):
            rows.append(
                _row_from_metrics(
                    group_id=group_id,
                    run_id=cent_record["run_id"],
                    scenario="pooled",
                    method="centralized",
                    model_id=cent_model["model_id"],
                    factory_id=None,
                    seed=seed,
                    split="validation",
                    threshold_policy=policy,
                    metrics=cent_model[key],
                    optimizer_steps=cent_model["optimizer_steps"],
                    elapsed_ms=cent_model["elapsed_ms"],
                    checksum=cent_model["checksum"],
                )
            )

        local_ids: dict[str, str] = {}
        fedavg_ids: dict[str, str] = {}

        for scenario in config.scenarios:
            rows.append(
                _row_from_metrics(
                    group_id=group_id,
                    run_id=cent_record["run_id"],
                    scenario=scenario,
                    method="always_normal",
                    model_id="always-normal",
                    factory_id=None,
                    seed=seed,
                    split="validation",
                    threshold_policy="always_normal",
                    metrics=always_metrics,
                    optimizer_steps=0,
                    elapsed_ms=0.0,
                    checksum=None,
                )
            )

            _, local_record = run_local_training(
                runtime_dir=runtime_dir,
                mode=scenario,
                epochs=config.epochs,
                seed=seed,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                pos_weight=config.pos_weight,
                round_boundary_epochs=config.round_boundary_epochs,
            )
            _verify_run_compatibility(
                local_record,
                expected_split_hash=split_hash,
                expected_dataset_sha=dataset_sha256,
                expected_init_hash=init_hash,
            )
            local_ids[scenario] = local_record["run_id"]
            for m in local_record["models"]:
                for policy, key in (
                    ("selected", "validation_metrics_selected"),
                    ("fixed_0_5", "validation_metrics_fixed_0_5"),
                ):
                    rows.append(
                        _row_from_metrics(
                            group_id=group_id,
                            run_id=local_record["run_id"],
                            scenario=scenario,
                            method="local",
                            model_id=m["model_id"],
                            factory_id=m["factory_id"],
                            seed=seed,
                            split="validation",
                            threshold_policy=policy,
                            metrics=m[key],
                            optimizer_steps=m["optimizer_steps"],
                            elapsed_ms=m["elapsed_ms"],
                            checksum=m["checksum"],
                        )
                    )

            _, fed_record = run_fedavg_training(
                runtime_dir=runtime_dir,
                mode=scenario,
                rounds=config.rounds,
                local_epochs=config.local_epochs,
                seed=seed,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                pos_weight=config.pos_weight,
                num_cpus=config.num_cpus,
            )
            _verify_run_compatibility(
                fed_record,
                expected_split_hash=split_hash,
                expected_dataset_sha=dataset_sha256,
                expected_init_hash=init_hash,
            )
            fedavg_ids[scenario] = fed_record["run_id"]
            fm = fed_record["models"][0]
            for policy, key in (
                ("selected", "validation_metrics_selected"),
                ("fixed_0_5", "validation_metrics_fixed_0_5"),
            ):
                rows.append(
                    _row_from_metrics(
                        group_id=group_id,
                        run_id=fed_record["run_id"],
                        scenario=scenario,
                        method="fedavg",
                        model_id=fm["model_id"],
                        factory_id=None,
                        seed=seed,
                        split="validation",
                        threshold_policy=policy,
                        metrics=fm[key],
                        optimizer_steps=fm["optimizer_steps_total"],
                        elapsed_ms=fm["elapsed_ms"],
                        checksum=fm["checksum"],
                    )
                )

        run_ids[str(seed)] = {
            "centralized": cent_record["run_id"],
            "local": local_ids,
            "fedavg": fedavg_ids,
        }

    paired_differences, summary_across_seeds = compute_paired_summaries(
        rows, scenarios=config.scenarios, seeds=seeds
    )

    comparison_json_path = out_dir / "comparison.json"
    csv_path = out_dir / "results.csv"

    payload: dict[str, Any] = {
        "schema_version": 1,
        "group_id": group_id,
        "protocol_id": config.protocol_id,
        "evaluation_split": "validation",
        "generated_at_utc": _utc_now_iso(),
        "code_revision": _git_short_revision(),
        "config": config.to_dict(),
        "seeds": list(seeds),
        "dataset_sha256": dataset_sha256,
        "split_hash": split_hash,
        "partition_hashes": partition_hashes,
        "init_state_hashes_by_seed": init_hashes_by_seed,
        "run_ids": run_ids,
        "rows": rows,
        "paired_differences": paired_differences,
        "summary_across_seeds": summary_across_seeds,
        "csv_filename": csv_path.name,
        "plots": [],
    }
    atomic_write_json(comparison_json_path, payload)
    write_comparison_csv(csv_path, rows)

    plot_names = generate_comparison_plots(out_dir, comparison_json_path, runtime_dir)
    payload["plots"] = plot_names
    atomic_write_json(comparison_json_path, payload)
    return out_dir, payload
