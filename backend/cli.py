"""Command-line entry point for FedMaint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from backend.app.db import apply_migrations
from backend.app.repository import FedMaintRepository
from backend.data_tools.exceptions import DataPreparationError
from backend.data_tools.partition import ScenarioPartitionResult, partition_dataset
from backend.data_tools.prepare import prepare_dataset
from backend.data_tools.source import UCI_ZIP_URL
from backend.fl.exceptions import FederationError
from backend.fl.runner import run_fedavg_training, validate_fedavg_args
from backend.ml.centralized import run_centralized_training
from backend.ml.compare import run_comparison
from backend.ml.exceptions import MLError
from backend.ml.frozen import build_frozen_manifest, evaluate_frozen_manifest
from backend.ml.trainer import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MODEL_SEED,
    run_local_training,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.cli",
        description="FedMaint command-line interface.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Download/read UCI AI4I 2020 CSV, audit before transforming, and create splits.",
    )
    prepare_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for train/holdout split (validation/test uses seed + 1). Default: 42.",
    )
    prepare_parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional path to an explicit local ai4i2020.csv file.",
    )
    prepare_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime output directory (gitignored). Default: runtime.",
    )
    prepare_parser.add_argument(
        "--url",
        type=str,
        default=UCI_ZIP_URL,
        help="UCI archive ZIP URL to fetch when no local cache or --csv-path exists.",
    )

    partition_parser = subparsers.add_parser(
        "partition",
        help="Create four local factory shards (F1-F4) for iid, noniid, or both scenarios.",
    )
    partition_parser.add_argument(
        "--mode",
        choices=("iid", "noniid", "both"),
        default="both",
        help="Partition scenario to generate. Default: both.",
    )
    partition_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime directory containing Phase 1 artifacts. Default: runtime.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train predictive maintenance models (local, centralized, fedavg).",
    )
    train_parser.add_argument(
        "--method",
        choices=("local", "centralized", "fedavg"),
        required=True,
        help="Training method (local, centralized, or fedavg).",
    )
    train_parser.add_argument(
        "--mode",
        choices=("iid", "noniid"),
        default=None,
        help="Factory partition scenario (required for local/fedavg; omit for centralized).",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (for local and centralized).",
    )
    train_parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Number of Flower federation rounds (required for fedavg).",
    )
    train_parser.add_argument(
        "--local-epochs",
        type=int,
        default=None,
        help="Number of local epochs per round (for fedavg; default: 1).",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_MODEL_SEED,
        help=f"Model initialization and shuffle seed. Default: {DEFAULT_MODEL_SEED}.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Mini-batch size. Default: {DEFAULT_BATCH_SIZE}.",
    )
    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"Adam learning rate. Default: {DEFAULT_LEARNING_RATE}.",
    )
    train_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime directory containing Phase 1/2 artifacts. Default: runtime.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Run paired comparison across methods/scenarios and export JSON, CSV, and plots.",
    )
    compare_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment config JSON (e.g., configs/main.json).",
    )
    compare_parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Evaluation split (only validation is permitted before Phase 9).",
    )
    compare_parser.add_argument(
        "--seed",
        type=int,
        action="append",
        default=None,
        help="Optional seed override (repeat flag for multiple seeds).",
    )
    compare_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime directory containing Phase 1/2 artifacts. Default: runtime.",
    )

    freeze_parser = subparsers.add_parser(
        "freeze",
        help="Freeze a completed validation comparison into an immutable manifest (Phase 9).",
    )
    freeze_parser.add_argument(
        "--group-id",
        required=True,
        help="Completed comparison group_id to freeze.",
    )
    freeze_parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/frozen.json"),
        help="Output frozen manifest path. Default: runtime/frozen.json.",
    )
    freeze_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime directory containing completed runs. Default: runtime.",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a frozen manifest once on the held-out test split (Phase 9).",
    )
    evaluate_parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to frozen manifest JSON (e.g., runtime/frozen.json).",
    )
    evaluate_parser.add_argument(
        "--split",
        choices=("test", "validation"),
        required=True,
        help="Evaluation split (test evaluation is strictly one-time per manifest).",
    )
    evaluate_parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime"),
        help="Runtime directory containing splits and checkpoints. Default: runtime.",
    )
    return parser


def _print_prepare_summary(
    runtime_dir: Path,
    manifest: dict[str, object],
    audit_report: dict[str, object],
    reused: bool,
) -> None:
    dataset = manifest["dataset"]
    contract = manifest["feature_contract"]
    split = manifest["split"]
    assert isinstance(dataset, dict)
    assert isinstance(contract, dict)
    assert isinstance(split, dict)
    hashes = split["hashes"]
    counts = split["counts"]
    seeds = split["seeds"]
    overlaps = split["cross_split_duplicate_feature_vectors"]
    features = contract["features"]
    assert isinstance(hashes, dict)
    assert isinstance(counts, dict)
    assert isinstance(seeds, dict)
    assert isinstance(overlaps, dict)
    assert isinstance(features, list)

    status_label = "reused existing identical split" if reused else "created new split"
    print(f"Prepared dataset ({status_label}) in {runtime_dir}")
    print(f"  csv_filename: {dataset['csv_filename']}")
    print(f"  dataset_sha256: {dataset['sha256']}")
    print(f"  origin: {dataset['origin']}")
    print(f"  license: {dataset['license']}")
    print(f"  rows: {audit_report['row_count']}")
    print(f"  total_missing: {audit_report['total_missing']}")
    print(f"  transform_version: {contract['transform_version']}")
    print(
        "  feature_order: "
        + ", ".join(f"{item['csv_column']} ({item['api_key']})" for item in features)
    )
    print(f"  target_column: {contract['target_column']}")
    print(f"  excluded_columns: {', '.join(contract['excluded_columns'])}")
    print(
        f"  seeds: train_holdout={seeds['train_holdout']}, "
        f"validation_test={seeds['validation_test']}"
    )
    for split_name in ("train", "validation", "test"):
        info = counts[split_name]
        print(
            f"  split[{split_name}]: count={info['count']}, "
            f"positives={info['positive_count']} "
            f"({info['positive_fraction']:.4f}), hash={hashes[split_name]}"
        )
    print(f"  split_hash: {hashes['split']}")
    print(
        "  cross_split_vector_overlaps: "
        f"train/val={overlaps['train_validation_unique_overlap']}, "
        f"train/test={overlaps['train_test_unique_overlap']}, "
        f"val/test={overlaps['validation_test_unique_overlap']}"
    )
    warnings = audit_report.get("warnings", [])
    if warnings:
        print("  audit_warnings:")
        for warning in warnings:
            print(f"    - {warning}")


def _print_partition_summary(
    runtime_dir: Path, results: list[ScenarioPartitionResult]
) -> None:
    print(f"Partitioned factory shards in {runtime_dir / 'partitions'}")
    for result in results:
        status_label = (
            "reused existing identical partition" if result.reused_existing else "created"
        )
        summary = result.summary
        print(
            f"  scenario={result.mode} ({status_label}), "
            f"algorithm={summary['algorithm']}, seed={summary['seed']}, "
            f"total={summary['total_count']}, positives={summary['total_positives']}, "
            f"partition_hash={result.partition_hash}"
        )
        zero_flags = summary.get("zero_positive_factories", [])
        if zero_flags:
            print(f"    WARNING: zero-positive factories: {', '.join(zero_flags)}")
        for factory in summary["factories"]:
            wear = factory["wear_summary"]
            flag = " [ZERO-POS]" if factory["zero_positives"] else ""
            print(
                f"    {factory['id']}: n={factory['count']}, "
                f"failures={factory['failure_count']} ({factory['failure_rate']:.4f}){flag}, "
                f"wear_min={wear['min']:.1f}, p25={wear['p25']:.1f}, "
                f"med={wear['median']:.1f}, p75={wear['p75']:.1f}, max={wear['max']:.1f} min"
            )


def _print_local_train_summary(run_dir: Path, run_record: dict[str, object]) -> None:
    cfg = run_record["config"]
    models = run_record["models"]
    assert isinstance(cfg, dict)
    assert isinstance(models, list)
    print(f"Completed local training run {run_record['run_id']} -> {run_dir}")
    print(
        f"  mode={run_record['mode']}, epochs={cfg['epochs']}, seed={cfg['seed']}, "
        f"batch_size={cfg['batch_size']}, lr={cfg['learning_rate']}, "
        f"pos_weight={cfg['pos_weight']}, split={run_record['evaluation_split']}"
    )
    print(f"  init_state_sha256: {run_record['init_state_sha256']}")
    print(f"  split_hash: {run_record['split_hash']}")
    print(f"  partition_hash: {run_record['partition_hash']}")
    for entry in models:
        sel = entry["validation_metrics_selected"]
        fix = entry["validation_metrics_fixed_0_5"]
        ap = sel["average_precision"]
        ap_str = f"{ap:.4f}" if ap is not None else "unavailable"
        print(
            f"  {entry['factory_id']} ({entry['model_id']}): "
            f"n={entry['train_sample_count']}, pos={entry['train_positive_count']}, "
            f"steps={entry['optimizer_steps']}, loss={entry['final_train_loss']:.4f}, "
            f"elapsed={entry['elapsed_ms']:.1f}ms, sha256={entry['checksum'][:12]}…"
        )
        print(
            f"    val[selected thr={sel['threshold']:.2f}]: AP={ap_str}, "
            f"P={sel['precision']:.4f}, R={sel['recall']:.4f}, F1={sel['f1']:.4f}, "
            f"Acc={sel['accuracy']:.4f}, TP={sel['tp']} FP={sel['fp']} "
            f"TN={sel['tn']} FN={sel['fn']}"
        )
        print(
            f"    val[fixed    thr=0.50]: AP={ap_str}, "
            f"P={fix['precision']:.4f}, R={fix['recall']:.4f}, F1={fix['f1']:.4f}, "
            f"Acc={fix['accuracy']:.4f}, TP={fix['tp']} FP={fix['fp']} "
            f"TN={fix['tn']} FN={fix['fn']}"
        )


def _print_centralized_train_summary(run_dir: Path, run_record: dict[str, object]) -> None:
    cfg = run_record["config"]
    models = run_record["models"]
    pooled = run_record["pooled_verification"]
    baseline = run_record["always_normal_baseline"]
    assert isinstance(cfg, dict)
    assert isinstance(models, list)
    assert isinstance(pooled, dict)
    assert isinstance(baseline, dict)
    entry = models[0]
    sel = entry["validation_metrics_selected"]
    fix = entry["validation_metrics_fixed_0_5"]
    norm = baseline["metrics"]
    ap = sel["average_precision"]
    ap_str = f"{ap:.4f}" if ap is not None else "unavailable"
    norm_ap = norm["average_precision"]
    norm_ap_str = f"{norm_ap:.4f}" if norm_ap is not None else "unavailable"

    print(f"Completed centralized pooled benchmark {run_record['run_id']} -> {run_dir}")
    print(
        f"  epochs={cfg['epochs']}, seed={cfg['seed']}, "
        f"batch_size={cfg['batch_size']}, lr={cfg['learning_rate']}, "
        f"pos_weight={cfg['pos_weight']}, split={run_record['evaluation_split']}"
    )
    print(f"  init_state_sha256: {run_record['init_state_sha256']}")
    print(f"  split_hash: {run_record['split_hash']}")
    for mode_name, counts in pooled["shard_counts_by_mode"].items():
        shard_expr = " + ".join(f"{fid}={cnt}" for fid, cnt in counts.items())
        print(
            f"  pooled_count_check[{mode_name}]: "
            f"{pooled['pooled_count']} == {sum(counts.values())} ({shard_expr})"
        )
    print(
        f"  centralized ({entry['model_id']}): "
        f"n={entry['train_sample_count']}, pos={entry['train_positive_count']}, "
        f"steps={entry['optimizer_steps']}, loss={entry['final_train_loss']:.4f}, "
        f"elapsed={entry['elapsed_ms']:.1f}ms, sha256={entry['checksum'][:12]}…"
    )
    print(
        f"    val[selected thr={sel['threshold']:.2f}]: AP={ap_str}, "
        f"P={sel['precision']:.4f}, R={sel['recall']:.4f}, F1={sel['f1']:.4f}, "
        f"Acc={sel['accuracy']:.4f}, TP={sel['tp']} FP={sel['fp']} "
        f"TN={sel['tn']} FN={sel['fn']}"
    )
    print(
        f"    val[fixed    thr=0.50]: AP={ap_str}, "
        f"P={fix['precision']:.4f}, R={fix['recall']:.4f}, F1={fix['f1']:.4f}, "
        f"Acc={fix['accuracy']:.4f}, TP={fix['tp']} FP={fix['fp']} "
        f"TN={fix['tn']} FN={fix['fn']}"
    )
    print(
        f"  always_normal baseline (constant score 0.0, thr={norm['threshold']:.2f}): "
        f"AP={norm_ap_str}, P={norm['precision']:.4f}, R={norm['recall']:.4f}, "
        f"F1={norm['f1']:.4f}, Acc={norm['accuracy']:.4f}, "
        f"TP={norm['tp']} FP={norm['fp']} TN={norm['tn']} FN={norm['fn']} "
        f"undefined={norm['undefined_metrics']}"
    )


def _print_fedavg_train_summary(run_dir: Path, run_record: dict[str, object]) -> None:
    cfg = run_record["config"]
    rounds = run_record["rounds"]
    models = run_record["models"]
    assert isinstance(cfg, dict)
    assert isinstance(rounds, list)
    assert isinstance(models, list)
    model_entry = models[0]
    print(f"Completed Flower FedAvg run {run_record['run_id']} -> {run_dir}")
    print(
        f"  flower={cfg['flower_version']}, mode={run_record['mode']}, "
        f"rounds={cfg['rounds']}, local_epochs={cfg['local_epochs']}, "
        f"seed={cfg['seed']}, batch_size={cfg['batch_size']}, "
        f"lr={cfg['learning_rate']}, pos_weight={cfg['pos_weight']}, "
        f"split={run_record['evaluation_split']}"
    )
    print(f"  init_state_sha256: {run_record['init_state_sha256']}")
    print(f"  split_hash: {run_record['split_hash']}")
    print(f"  partition_hash: {run_record['partition_hash']}")
    for rnd in rounds:
        sel = rnd["validation_metrics_selected"]
        fix = rnd["validation_metrics_fixed_0_5"]
        ap = sel["average_precision"]
        ap_str = f"{ap:.4f}" if ap is not None else "unavailable"
        cont = rnd["matches_previous_aggregate"]
        cont_str = "init" if cont is None else str(cont)
        clients_str = ", ".join(
            f"{c['factory_id']}(n={c['num_examples']},loss={c['train_loss']:.4f},"
            f"steps={c['optimizer_steps']})"
            for c in rnd["clients"]
        )
        print(
            f"  round {rnd['round_no']}: replies={len(rnd['clients'])}, "
            f"cont={cont_str}, bcast={rnd['broadcast_state_sha256'][:12]}…, "
            f"agg={rnd['aggregate_state_sha256'][:12]}…, "
            f"elapsed={rnd['train_elapsed_ms']:.1f}ms"
        )
        print(f"    clients: {clients_str}")
        print(
            f"    val[selected thr={sel['threshold']:.2f}]: AP={ap_str}, "
            f"P={sel['precision']:.4f}, R={sel['recall']:.4f}, F1={sel['f1']:.4f}, "
            f"Acc={sel['accuracy']:.4f}, TP={sel['tp']} FP={sel['fp']} "
            f"TN={sel['tn']} FN={sel['fn']}"
        )
        print(
            f"    val[fixed    thr=0.50]: AP={ap_str}, "
            f"P={fix['precision']:.4f}, R={fix['recall']:.4f}, F1={fix['f1']:.4f}, "
            f"Acc={fix['accuracy']:.4f}, TP={fix['tp']} FP={fix['fp']} "
            f"TN={fix['tn']} FN={fix['fn']}"
        )
    print(
        f"  final global ({model_entry['model_id']}): "
        f"steps_total={model_entry['optimizer_steps_total']}, "
        f"sha256={model_entry['checksum'][:12]}…, "
        f"state_sha256={model_entry['state_dict_sha256'][:12]}…"
    )


def _print_compare_summary(out_dir: Path, payload: dict[str, object]) -> None:
    paired = payload["paired_differences"]
    summary = payload["summary_across_seeds"]
    plots = payload["plots"]
    assert isinstance(paired, list)
    assert isinstance(summary, dict)
    assert isinstance(plots, list)

    print(f"Completed comparison {payload['group_id']} -> {out_dir}")
    print(
        f"  protocol={payload['protocol_id']}, split={payload['evaluation_split']}, "
        f"seeds={payload['seeds']}, split_hash={payload['split_hash']}"
    )
    for item in paired:
        p_ap = item["pooled_ap"]
        g_ap = item["global_ap"]
        l_ap = item["mean_local_ap"]
        gp = item["global_minus_pooled_ap"]
        gl = item["global_minus_mean_local_ap"]
        fmt = lambda v: "unavailable" if v is None else f"{v:.4f}"  # noqa: E731
        print(
            f"  seed={item['seed']} scenario={item['scenario']}: "
            f"pooled_AP={fmt(p_ap)}, mean_local_AP={fmt(l_ap)}, global_AP={fmt(g_ap)}, "
            f"global-pooled={fmt(gp)}, global-mean_local={fmt(gl)}"
        )
    shift = summary["noniid_minus_iid_global_ap"]
    if shift["n"] > 0 and shift["mean"] is not None:
        std_str = "n/a (n<2)" if shift["sample_std"] is None else f"{shift['sample_std']:.4f}"
        print(
            f"  noniid - iid global AP: mean={shift['mean']:.4f}, "
            f"sample_std={std_str} (n={shift['n']})"
        )
    print(f"  variability_note: {summary['variability_note']}")
    print(f"  exports: comparison.json, {payload['csv_filename']}, {', '.join(plots)}")


def _register_runtime_in_db(runtime_dir: Path) -> None:
    """Register CLI outputs into the shared SQLite repository when runtime dir is writable."""
    db_path = runtime_dir / "fedmaint.sqlite3"
    apply_migrations(db_path)
    repo = FedMaintRepository(db_path=db_path, runtime_dir=runtime_dir)
    repo.sync_runtime()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "prepare":
        try:
            result = prepare_dataset(
                runtime_dir=args.runtime_dir,
                seed=args.seed,
                csv_path=args.csv_path,
                url=args.url,
            )
        except DataPreparationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        _print_prepare_summary(
            runtime_dir=args.runtime_dir,
            manifest=result.manifest,
            audit_report=result.audit_report,
            reused=result.reused_existing_split,
        )
        return 0

    if args.command == "partition":
        try:
            results = partition_dataset(
                runtime_dir=args.runtime_dir,
                mode=args.mode,
            )
        except DataPreparationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        _print_partition_summary(runtime_dir=args.runtime_dir, results=results)
        _register_runtime_in_db(args.runtime_dir)
        return 0

    if args.command == "train":
        if args.method == "local":
            if args.mode is None:
                parser.error("--mode is required when --method local.")
            if args.epochs is None:
                parser.error("--epochs is required when --method local.")
            if args.rounds is not None or args.local_epochs is not None:
                parser.error("Omit --rounds and --local-epochs when --method local.")
            try:
                run_dir, run_record = run_local_training(
                    runtime_dir=args.runtime_dir,
                    mode=args.mode,
                    epochs=args.epochs,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                )
            except (MLError, DataPreparationError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            _print_local_train_summary(run_dir=run_dir, run_record=run_record)
            _register_runtime_in_db(args.runtime_dir)
            return 0

        if args.method == "centralized":
            if args.mode is not None:
                parser.error("Omit --mode when --method centralized.")
            if args.epochs is None:
                parser.error("--epochs is required when --method centralized.")
            if args.rounds is not None or args.local_epochs is not None:
                parser.error("Omit --rounds and --local-epochs when --method centralized.")
            try:
                run_dir, run_record = run_centralized_training(
                    runtime_dir=args.runtime_dir,
                    epochs=args.epochs,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                )
            except (MLError, DataPreparationError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            _print_centralized_train_summary(run_dir=run_dir, run_record=run_record)
            _register_runtime_in_db(args.runtime_dir)
            return 0

        if args.method == "fedavg":
            try:
                mode, rounds, local_epochs = validate_fedavg_args(
                    mode=args.mode,
                    epochs=args.epochs,
                    rounds=args.rounds,
                    local_epochs=args.local_epochs,
                )
            except MLError as exc:
                parser.error(str(exc))
            try:
                run_dir, run_record = run_fedavg_training(
                    runtime_dir=args.runtime_dir,
                    mode=mode,
                    rounds=rounds,
                    local_epochs=local_epochs,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                )
            except (FederationError, MLError, DataPreparationError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            _print_fedavg_train_summary(run_dir=run_dir, run_record=run_record)
            _register_runtime_in_db(args.runtime_dir)
            return 0

    if args.command == "compare":
        seed_override = tuple(args.seed) if args.seed is not None else None
        try:
            out_dir, payload = run_comparison(
                runtime_dir=args.runtime_dir,
                config_path=args.config,
                split=args.split,
                seed_override=seed_override,
            )
        except (FederationError, MLError, DataPreparationError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        _print_compare_summary(out_dir=out_dir, payload=payload)
        _register_runtime_in_db(args.runtime_dir)
        return 0

    if args.command == "freeze":
        try:
            manifest = build_frozen_manifest(
                runtime_dir=args.runtime_dir,
                comparison_group_id=args.group_id,
                output_path=args.output,
            )
        except (MLError, DataPreparationError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Froze {manifest['model_count']} checkpoints from {args.group_id} -> {args.output}"
        )
        print(f"  manifest_hash: {manifest['manifest_hash']}")
        print(f"  seeds: {manifest['seeds']}, split_hash: {manifest['split_hash']}")
        return 0

    if args.command == "evaluate":
        try:
            out_dir, payload = evaluate_frozen_manifest(
                runtime_dir=args.runtime_dir,
                manifest_path=args.manifest,
                split=args.split,
            )
        except (MLError, DataPreparationError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"Completed frozen {payload['evaluation_split']} evaluation -> {out_dir}"
        )
        print(
            f"  manifest_hash={payload['manifest_hash']}, "
            f"samples={payload['test_sample_count']}, "
            f"positives={payload['test_positive_count']}"
        )
        for scenario, stats in payload["summary_across_seeds"]["by_scenario"].items():
            gp = stats["global_minus_pooled_ap"]
            gl = stats["global_minus_mean_local_ap"]
            g = stats["global_ap"]
            p = stats["pooled_ap"]
            ml = stats["mean_local_ap"]
            print(
                f"  [{scenario}] pooled_AP={p['mean']:.4f}±{p['sample_std'] or 0:.4f}, "
                f"mean_local_AP={ml['mean']:.4f}±{ml['sample_std'] or 0:.4f}, "
                f"global_AP={g['mean']:.4f}±{g['sample_std'] or 0:.4f}, "
                f"global-pooled={gp['mean']:.4f}±{gp['sample_std'] or 0:.4f}, "
                f"global-mean_local={gl['mean']:.4f}±{gl['sample_std'] or 0:.4f}"
            )
        shift = payload["summary_across_seeds"]["noniid_minus_iid_global_ap"]
        print(
            f"  [noniid - iid global AP] mean={shift['mean']:.4f}, "
            f"sample_std={shift['sample_std']} (n={shift['n']})"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
