"""Frozen manifest builder and one-time held-out test evaluator (Phase 9)."""

from __future__ import annotations

import io
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import flwr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ray
import sklearn
import torch

from backend.app.db import apply_migrations, db_session, json_dumps
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.source import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    compute_sha256,
    read_json,
)
from backend.ml.checkpoints import load_checkpoint_bundle
from backend.ml.compare import (
    _row_from_metrics,
    compute_paired_summaries,
    write_comparison_csv,
)
from backend.ml.datasets import load_split_dataset
from backend.ml.exceptions import CheckpointIntegrityError, ComparisonIntegrityError
from backend.ml.features import TRANSFORM_VERSION
from backend.ml.metrics import (
    FIXED_THRESHOLD,
    evaluate_always_normal,
    evaluate_model,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _git_revision_info() -> tuple[str | None, bool]:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, True
    short_sha = rev.stdout.strip() if rev.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else True
    return short_sha or None, dirty


def _environment_snapshot() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "flwr": flwr.__version__,
        "ray": ray.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _compute_manifest_hash(manifest_without_hash: dict[str, Any]) -> str:
    return compute_sha256(canonical_json_bytes(manifest_without_hash))


def _save_fig_atomic(fig: plt.Figure, out_path: Path) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    atomic_write_bytes(out_path, buf.getvalue())


def build_frozen_manifest(
    runtime_dir: Path,
    *,
    comparison_group_id: str,
    output_path: Path,
) -> dict[str, Any]:
    """Freeze a completed validation comparison into an immutable checksum-verified manifest."""
    if output_path.exists():
        raise ComparisonIntegrityError(
            f"Refusing to overwrite existing frozen manifest at {output_path}."
        )

    cmp_path = runtime_dir / "comparisons" / comparison_group_id / "comparison.json"
    if not cmp_path.is_file():
        raise ComparisonIntegrityError(f"Comparison artifact not found: {cmp_path}")

    try:
        cmp_data = read_json(cmp_path)
    except DataPreparationError as exc:
        raise ComparisonIntegrityError(str(exc)) from exc

    if cmp_data.get("evaluation_split") != "validation":
        raise ComparisonIntegrityError(
            f"Only validation comparisons can be frozen; got {cmp_data.get('evaluation_split')!r}."
        )

    dataset_sha256 = str(cmp_data["dataset_sha256"])
    split_hash = str(cmp_data["split_hash"])
    partition_hashes = dict(cmp_data["partition_hashes"])
    seeds = [int(s) for s in cmp_data["seeds"]]
    selected_rows = [
        r
        for r in cmp_data["rows"]
        if r["threshold_policy"] == "selected" and r["method"] != "always_normal"
    ]

    frozen_models: list[dict[str, Any]] = []
    seen_model_ids: set[str] = set()
    for row in selected_rows:
        model_id = str(row["model_id"])
        run_id = str(row["run_id"])
        if model_id in seen_model_ids:
            continue
        seen_model_ids.add(model_id)

        run_json_path = runtime_dir / "runs" / run_id / "run.json"
        if not run_json_path.is_file():
            raise ComparisonIntegrityError(f"Missing run record {run_json_path}.")
        run_record = read_json(run_json_path)
        if run_record.get("status") != "succeeded":
            raise ComparisonIntegrityError(f"Run {run_id} is not succeeded.")
        if run_record.get("split_hash") != split_hash:
            raise ComparisonIntegrityError(f"Run {run_id} split_hash mismatch.")
        if run_record.get("dataset_sha256") != dataset_sha256:
            raise ComparisonIntegrityError(f"Run {run_id} dataset_sha256 mismatch.")

        model_entry = next(
            (m for m in run_record["models"] if m["model_id"] == model_id), None
        )
        if model_entry is None:
            raise ComparisonIntegrityError(f"Model {model_id} missing from {run_json_path}.")

        artifact_rel = str(model_entry["artifact_path"])
        meta_rel = str(model_entry["meta_path"])
        model_path = runtime_dir / artifact_rel
        expected_checksum = str(row["checksum"])
        if model_entry["checksum"] != expected_checksum:
            raise ComparisonIntegrityError(f"Checksum mismatch for {model_id} vs run.json.")

        # Verify bundle checksum, schema, and transform parity before freezing.
        bundle = load_checkpoint_bundle(model_path.parent, expected_sha256=expected_checksum)
        if bundle.metadata.get("transform_version") != TRANSFORM_VERSION:
            raise ComparisonIntegrityError(f"Transform version mismatch for {model_id}.")

        frozen_models.append(
            {
                "model_id": model_id,
                "run_id": run_id,
                "scenario": str(row["scenario"]),
                "method": str(row["method"]),
                "factory_id": row["factory_id"],
                "seed": int(row["seed"]),
                "artifact_path": artifact_rel,
                "meta_path": meta_rel,
                "checksum": expected_checksum,
                "state_dict_sha256": str(model_entry["state_dict_sha256"]),
                "selected_threshold": float(row["threshold"]),
                "fixed_threshold": FIXED_THRESHOLD,
                "transform_version": TRANSFORM_VERSION,
                "validation_ap": row["ap"],
                "optimizer_steps": int(row["optimizer_steps"]),
                "elapsed_ms": float(row["elapsed_ms"]),
            }
        )

    code_rev, dirty = _git_revision_info()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": str(cmp_data["protocol_id"]),
        "comparison_group_id": comparison_group_id,
        "frozen_at_utc": _utc_now_iso(),
        "code_revision": code_rev,
        "working_tree_dirty": dirty,
        "environment": _environment_snapshot(),
        "config": cmp_data["config"],
        "seeds": seeds,
        "dataset_sha256": dataset_sha256,
        "split_hash": split_hash,
        "partition_hashes": partition_hashes,
        "transform_version": TRANSFORM_VERSION,
        "init_state_hashes_by_seed": cmp_data["init_state_hashes_by_seed"],
        "model_count": len(frozen_models),
        "models": frozen_models,
        "test_evaluation_policy": (
            "Evaluate all frozen checkpoints once on the held-out test split using their "
            "frozen validation-selected thresholds (never re-tuned on test)."
        ),
    }
    manifest["manifest_hash"] = _compute_manifest_hash(manifest)
    atomic_write_json(output_path, manifest)
    return manifest


def _verify_frozen_manifest(manifest_path: Path, runtime_dir: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise ComparisonIntegrityError(f"Frozen manifest not found: {manifest_path}")
    try:
        manifest = read_json(manifest_path)
    except DataPreparationError as exc:
        raise ComparisonIntegrityError(str(exc)) from exc

    recorded_hash = manifest.get("manifest_hash")
    without_hash = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    actual_hash = _compute_manifest_hash(without_hash)
    if recorded_hash != actual_hash:
        raise CheckpointIntegrityError(
            f"Frozen manifest hash mismatch (actual={actual_hash}, recorded={recorded_hash})."
        )

    split_manifest = read_json(runtime_dir / "splits" / "manifest.json")
    if str(split_manifest["dataset"]["sha256"]) != str(manifest["dataset_sha256"]):
        raise CheckpointIntegrityError("Dataset SHA-256 differs from frozen manifest.")
    if str(split_manifest["split"]["hashes"]["split"]) != str(manifest["split_hash"]):
        raise CheckpointIntegrityError("Split hash differs from frozen manifest.")

    return manifest


def _generate_test_plots(
    out_dir: Path,
    payload: dict[str, Any],
) -> list[str]:
    split = str(payload["evaluation_split"])
    seeds = list(payload["seeds"])
    scenarios = list(payload["config"]["scenarios"])
    rows = list(payload["rows"])
    selected_rows = [r for r in rows if r["threshold_policy"] == "selected"]
    always_rows = [r for r in rows if r["method"] == "always_normal"]
    manifest_hash = str(payload["manifest_hash"])
    protocol_id = str(payload["protocol_id"])

    colors = {"iid": "#2563eb", "noniid": "#d97706"}
    width = 0.34 if len(scenarios) == 2 else 0.5
    plot_names: list[str] = []

    def _mean_std(vals: list[float | None]) -> tuple[float, float]:
        clean = [float(v) for v in vals if v is not None]
        if not clean:
            return float("nan"), 0.0
        mean = float(np.mean(clean))
        std = float(np.std(clean, ddof=1)) if len(clean) >= 2 else 0.0
        return mean, std

    # 1. Test AP comparison (mean ± sample std across seeds)
    labels = ["Always normal", "Centralized", "Mean local\n(F1–F4)", "FedAvg\n(global)"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    for s_idx, scenario in enumerate(scenarios):
        offset = (s_idx - (len(scenarios) - 1) / 2.0) * width
        an_vals = [r["ap"] for r in always_rows if r["scenario"] == scenario]
        ce_vals = [r["ap"] for r in selected_rows if r["method"] == "centralized"]
        # Per-seed mean local AP before summarizing across seeds
        lo_seed_means = []
        for seed in seeds:
            sl = [
                float(r["ap"])
                for r in selected_rows
                if r["method"] == "local"
                and r["scenario"] == scenario
                and r["seed"] == seed
                and r["ap"] is not None
            ]
            if len(sl) == 4:
                lo_seed_means.append(float(np.mean(sl)))
        fe_vals = [
            r["ap"]
            for r in selected_rows
            if r["method"] == "fedavg" and r["scenario"] == scenario
        ]
        stats = [
            _mean_std(an_vals),
            _mean_std(ce_vals),
            _mean_std(lo_seed_means),
            _mean_std(fe_vals),
        ]
        heights = [m for m, _ in stats]
        errs = [s for _, s in stats]
        bars = ax.bar(
            x + offset,
            heights,
            width,
            yerr=errs if len(seeds) >= 2 else None,
            capsize=4,
            label=scenario.upper(),
            color=colors.get(scenario, "#475569"),
            alpha=0.88,
        )
        for bar, (m, s) in zip(bars, stats, strict=True):
            if np.isfinite(m):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    m + s + 0.018,
                    f"{m:.3f}",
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
        f"Frozen Evaluation AP ({split.upper()} split) · protocol={protocol_id} · seeds={seeds}",
        fontsize=10,
        pad=10,
    )
    fig.text(
        0.5,
        -0.02,
        f"Split: {split.upper()} (one-time frozen) | Error bars: sample std (n={len(seeds)}) | "
        f"manifest_hash: {manifest_hash[:12]}…",
        ha="center",
        fontsize=7.5,
        color="#475569",
    )
    ap_name = f"{split}_ap_comparison.png"
    _save_fig_atomic(fig, out_dir / ap_name)
    plot_names.append(ap_name)

    # 2. Paired AP differences per seed (global - pooled, global - mean_local, noniid - iid)
    paired = list(payload["paired_differences"])
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x_s = np.arange(len(seeds))
    def _paired_series(scenario: str, key: str) -> list[float | None]:
        return [
            next(
                (p[key] for p in paired if p["seed"] == s and p["scenario"] == scenario),
                None,
            )
            for s in seeds
        ]

    diffs_series = [
        ("IID: Global − Pooled", _paired_series("iid", "global_minus_pooled_ap"), "#2563eb"),
        (
            "Non-IID: Global − Pooled",
            _paired_series("noniid", "global_minus_pooled_ap"),
            "#d97706",
        ),
        (
            "IID: Global − Mean Local",
            _paired_series("iid", "global_minus_mean_local_ap"),
            "#0d9488",
        ),
        (
            "Non-IID: Global − Mean Local",
            _paired_series("noniid", "global_minus_mean_local_ap"),
            "#7c3aed",
        ),
    ]
    w2 = 0.18
    for idx, (label, vals, color) in enumerate(diffs_series):
        ys = [np.nan if v is None else float(v) for v in vals]
        offset = (idx - 1.5) * w2
        ax.bar(x_s + offset, ys, w2, label=label, color=color, alpha=0.88)

    ax.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    ax.set_ylabel("Paired AP Difference")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.5, loc="best")
    ax.set_title(
        f"Paired AP Differences ({split.upper()} split) · protocol={protocol_id} · seeds={seeds}",
        fontsize=10,
        pad=10,
    )
    fig.text(
        0.5,
        -0.02,
        f"Split: {split.upper()} | manifest_hash: {manifest_hash[:12]}…",
        ha="center",
        fontsize=7.5,
        color="#475569",
    )
    diff_name = f"{split}_paired_diffs.png"
    _save_fig_atomic(fig, out_dir / diff_name)
    plot_names.append(diff_name)

    return plot_names


def _persist_test_evaluations_in_db(
    db_path: Path,
    split: str,
    rows: list[dict[str, Any]],
) -> None:
    if not db_path.is_file():
        return
    apply_migrations(db_path)
    with db_session(db_path) as conn:
        for row in rows:
            if row["method"] == "always_normal":
                continue
            metrics_obj = {
                "sample_count": row["sample_count"],
                "positive_count": row["positive_count"],
                "negative_count": row["sample_count"] - row["positive_count"],
                "threshold": row["threshold"],
                "tp": row["tp"],
                "fp": row["fp"],
                "tn": row["tn"],
                "fn": row["fn"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "accuracy": row["accuracy"],
                "average_precision": row["ap"],
                "undefined_metrics": row["undefined_metrics"],
            }
            conn.execute(
                """
                INSERT OR IGNORE INTO evaluations (model_id, split, threshold_policy, metrics_json)
                VALUES (?, ?, ?, ?);
                """,
                (row["model_id"], split, row["threshold_policy"], json_dumps(metrics_obj)),
            )
        conn.commit()


def evaluate_frozen_manifest(
    runtime_dir: Path,
    *,
    manifest_path: Path,
    split: str = "test",
    output_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Verify every checksum in frozen manifest and evaluate once on test (or validation)."""
    if split not in ("test", "validation"):
        raise ComparisonIntegrityError(f"Unsupported split {split!r}; expected test or validation.")

    manifest = _verify_frozen_manifest(manifest_path, runtime_dir)
    manifest_hash = str(manifest["manifest_hash"])
    out_dir = (
        output_dir
        if output_dir is not None
        else runtime_dir / "frozen_eval" / f"{manifest['protocol_id']}-{split}-{manifest_hash[:12]}"
    )
    if (out_dir / f"{split}_evaluation.json").exists():
        raise ComparisonIntegrityError(
            f"Refusing to re-run {split} evaluation: archive already exists at {out_dir}. "
            "Held-out test evaluation is strictly one-time."
        )

    # Verify ALL checkpoint checksums BEFORE reading any held-out test records.
    verified_bundles: list[tuple[dict[str, Any], Any]] = []
    for entry in manifest["models"]:
        model_path = runtime_dir / str(entry["artifact_path"])
        bundle = load_checkpoint_bundle(
            model_path.parent,
            expected_sha256=str(entry["checksum"]),
        )
        if bundle.metadata.get("transform_version") != str(entry["transform_version"]):
            raise CheckpointIntegrityError(
                f"Transform mismatch on {entry['model_id']}."
            )
        verified_bundles.append((entry, bundle))

    eval_split = load_split_dataset(
        runtime_dir,
        split=split,  # type: ignore[arg-type]
        allow_test_access=(split == "test"),
    )
    if eval_split.split_hash != str(manifest["split_hash"]):
        raise CheckpointIntegrityError("Loaded split hash does not match frozen manifest.")

    always_metrics = evaluate_always_normal(eval_split.dataset).to_dict()
    group_id = str(manifest["comparison_group_id"])
    seeds = tuple(int(s) for s in manifest["seeds"])
    scenarios = tuple(manifest["config"]["scenarios"])  # type: ignore[arg-type]

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for scenario in scenarios:
            rows.append(
                _row_from_metrics(
                    group_id=group_id,
                    run_id="frozen-baseline",
                    scenario=scenario,
                    method="always_normal",
                    model_id="always-normal",
                    factory_id=None,
                    seed=seed,
                    split=split,
                    threshold_policy="always_normal",
                    metrics=always_metrics,
                    optimizer_steps=0,
                    elapsed_ms=0.0,
                    checksum=None,
                )
            )

    for entry, bundle in verified_bundles:
        frozen_thr = float(entry["selected_threshold"])
        _, at_selected, at_fixed = evaluate_model(
            bundle.model,
            eval_split.dataset,
            selected_threshold=frozen_thr,
        )
        for policy, metrics_obj in (
            ("selected", at_selected.to_dict()),
            ("fixed_0_5", at_fixed.to_dict()),
        ):
            rows.append(
                _row_from_metrics(
                    group_id=group_id,
                    run_id=str(entry["run_id"]),
                    scenario=str(entry["scenario"]),
                    method=str(entry["method"]),
                    model_id=str(entry["model_id"]),
                    factory_id=entry["factory_id"],
                    seed=int(entry["seed"]),
                    split=split,
                    threshold_policy=policy,
                    metrics=metrics_obj,
                    optimizer_steps=int(entry["optimizer_steps"]),
                    elapsed_ms=float(entry["elapsed_ms"]),
                    checksum=str(entry["checksum"]),
                )
            )

    paired_differences, summary_across_seeds = compute_paired_summaries(
        rows, scenarios=scenarios, seeds=seeds
    )

    eval_json_path = out_dir / f"{split}_evaluation.json"
    csv_path = out_dir / f"{split}_results.csv"

    payload: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": manifest["protocol_id"],
        "comparison_group_id": group_id,
        "manifest_hash": manifest_hash,
        "evaluated_at_utc": _utc_now_iso(),
        "evaluation_split": split,
        "test_sample_count": len(eval_split.dataset),
        "test_positive_count": eval_split.dataset.positive_count,
        "config": manifest["config"],
        "seeds": list(seeds),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_hash": manifest["split_hash"],
        "partition_hashes": manifest["partition_hashes"],
        "environment": manifest["environment"],
        "code_revision": manifest["code_revision"],
        "working_tree_dirty": manifest["working_tree_dirty"],
        "rows": rows,
        "paired_differences": paired_differences,
        "summary_across_seeds": summary_across_seeds,
        "csv_filename": csv_path.name,
        "plots": [],
    }
    atomic_write_json(eval_json_path, payload)
    write_comparison_csv(csv_path, rows)
    plot_names = _generate_test_plots(out_dir, payload)
    payload["plots"] = plot_names
    atomic_write_json(eval_json_path, payload)

    _persist_test_evaluations_in_db(runtime_dir / "fedmaint.sqlite3", split, rows)
    return out_dir, payload
