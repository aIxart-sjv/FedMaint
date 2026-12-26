"""Offline integrity and inference check for a local FedMaint demo bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ml.checkpoints import load_checkpoint_bundle, predict_raw_record  # noqa: E402
from backend.ml.features import API_FEATURE_KEYS, TRANSFORM_VERSION  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(bundle_dir: Path) -> int:
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: Missing {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        print("ERROR: bundle_manifest.json contains no file checksums.", file=sys.stderr)
        return 1

    for rel_name, expected_sha in sorted(files.items()):
        target = bundle_dir / rel_name
        if not target.is_file():
            print(f"ERROR: Missing bundled file {target}", file=sys.stderr)
            return 1
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            print(
                f"ERROR: Checksum mismatch for {rel_name}: "
                f"actual={actual_sha}, expected={expected_sha}",
                file=sys.stderr,
            )
            return 1

    contract = json.loads((bundle_dir / "transform_contract.json").read_text(encoding="utf-8"))
    if contract.get("transform_version") != TRANSFORM_VERSION:
        print(
            f"ERROR: Transform version mismatch: {contract.get('transform_version')} "
            f"!= {TRANSFORM_VERSION}",
            file=sys.stderr,
        )
        return 1
    feature_keys = tuple(item["api_key"] for item in contract.get("features", []))
    if feature_keys != API_FEATURE_KEYS:
        print(
            f"ERROR: Feature order mismatch: {feature_keys} != {API_FEATURE_KEYS}",
            file=sys.stderr,
        )
        return 1

    history = json.loads((bundle_dir / "run_history.json").read_text(encoding="utf-8"))
    bundle = load_checkpoint_bundle(bundle_dir, expected_sha256=files["model.pt"])

    neutral = [300.0, 310.0, 1500.0, 40.0, 100.0]
    high_wear = [303.0, 312.5, 1380.0, 56.0, 220.0]
    res_neutral = predict_raw_record(bundle, neutral)
    res_neutral_repeat = predict_raw_record(bundle, neutral)
    res_high = predict_raw_record(bundle, high_wear)

    if res_neutral["failure_score"] != res_neutral_repeat["failure_score"]:
        print("ERROR: Non-deterministic offline inference score.", file=sys.stderr)
        return 1

    print(f"Verified offline demo bundle: {bundle_dir}")
    print(f"  model_id: {res_neutral['model_id']}")
    print(f"  run_id: {res_neutral['run_id']}")
    print(f"  transform_version: {res_neutral['transform_version']}")
    print(f"  model_sha256: {files['model.pt']}")
    print(f"  saved_rounds: {len(history.get('rounds', []))}")
    print(f"  threshold (validation-selected): {res_neutral['threshold']:.2f}")
    print(
        f"  probe[neutral   300K,310K,1500rpm,40Nm,100min]: "
        f"score={res_neutral['failure_score']:.6f}, "
        f"predicted_failure={res_neutral['predicted_failure']}"
    )
    print(
        f"  probe[high-wear 303K,312.5K,1380rpm,56Nm,220min]: "
        f"score={res_high['failure_score']:.6f}, "
        f"predicted_failure={res_high['predicted_failure']}"
    )
    print("  note: Snapshot failure score (uncalibrated due to pos_weight=10.0), not a forecast.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a local FedMaint offline demo bundle.")
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("runtime/demo_bundle"),
        help="Path to local demo bundle directory. Default: runtime/demo_bundle.",
    )
    args = parser.parse_args()
    return verify_bundle(args.bundle_dir)


if __name__ == "__main__":
    raise SystemExit(main())
