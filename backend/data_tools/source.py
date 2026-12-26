"""Dataset retrieval, SHA-256 verification, and atomic file persistence."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.data_tools.exceptions import DataPreparationError

UCI_DATASET_PAGE_URL = (
    "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
)
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DEFAULT_CSV_FILENAME = "ai4i2020.csv"
UCI_DOI = "10.24432/C5HS5C"
UCI_LICENSE = "CC BY 4.0 (Creative Commons Attribution 4.0 International)"
UCI_CITATION = (
    "AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C. "
    'Introductory paper: Matzka, S. (2020). "Explainable Artificial Intelligence '
    'for Predictive Maintenance Applications." IEEE AI4I 2020. '
    "https://doi.org/10.1109/AI4I49448.2020.00023."
)


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    """Provenance record for the unmodified raw dataset bytes."""

    origin: str
    source_url: str | None
    repository_url: str
    doi: str
    citation: str
    license: str
    csv_filename: str
    original_filename: str
    byte_length: int
    sha256: str
    retrieved_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_sha256(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize JSON canonically with sorted keys for deterministic hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to path using a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write formatted UTF-8 JSON with trailing newline."""
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(path, encoded)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk, raising DataPreparationError on malformed input."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataPreparationError(f"Failed to read JSON file {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DataPreparationError(f"Expected JSON object in {path}.")
    return parsed


def extract_csv_from_zip(zip_bytes: bytes, expected_name: str = DEFAULT_CSV_FILENAME) -> bytes:
    """Extract the expected raw CSV entry unmodified from a ZIP archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            names = archive.namelist()
            if expected_name not in names:
                raise DataPreparationError(
                    f"Archive does not contain {expected_name!r}; found {names!r}."
                )
            return archive.read(expected_name)
    except zipfile.BadZipFile as exc:
        raise DataPreparationError(f"Downloaded archive is not a valid ZIP: {exc}") from exc


def download_uci_csv_bytes(url: str = UCI_ZIP_URL, timeout_seconds: float = 30.0) -> bytes:
    """Download the UCI AI4I 2020 archive and return raw ai4i2020.csv bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": "FedMaint/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            archive_bytes = response.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise DataPreparationError(
            f"Failed to download UCI AI4I 2020 dataset from {url}: {exc}. "
            "Pass --csv-path PATH to use a local CSV copy instead."
        ) from exc
    return extract_csv_from_zip(archive_bytes)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _load_existing_source(
    raw_csv_path: Path, source_json_path: Path
) -> tuple[bytes, SourceMetadata]:
    raw_bytes = raw_csv_path.read_bytes()
    actual_sha = compute_sha256(raw_bytes)
    if source_json_path.exists():
        meta_dict = read_json(source_json_path)
        expected_sha = meta_dict.get("sha256")
        if expected_sha != actual_sha:
            raise DataPreparationError(
                f"Existing raw CSV checksum mismatch: {raw_csv_path.name} has sha256 "
                f"{actual_sha}, but {source_json_path.name} records {expected_sha}."
            )
        try:
            meta = SourceMetadata(**meta_dict)
        except TypeError as exc:
            raise DataPreparationError(
                f"Malformed source metadata in {source_json_path}: {exc}"
            ) from exc
        return raw_bytes, meta

    meta = SourceMetadata(
        origin="existing_raw_cache",
        source_url=None,
        repository_url=UCI_DATASET_PAGE_URL,
        doi=UCI_DOI,
        citation=UCI_CITATION,
        license=UCI_LICENSE,
        csv_filename=raw_csv_path.name,
        original_filename=raw_csv_path.name,
        byte_length=len(raw_bytes),
        sha256=actual_sha,
        retrieved_at_utc=_utc_now_iso(),
    )
    atomic_write_json(source_json_path, meta.to_dict())
    return raw_bytes, meta


def acquire_raw_dataset(
    runtime_dir: Path,
    csv_path: Path | None = None,
    url: str = UCI_ZIP_URL,
) -> tuple[bytes, SourceMetadata, Path]:
    """Load or download raw CSV bytes and preserve them immutably under runtime/raw/."""
    raw_dir = runtime_dir / "raw"
    raw_csv_path = raw_dir / DEFAULT_CSV_FILENAME
    source_json_path = raw_dir / "source.json"

    if csv_path is not None:
        resolved = csv_path.expanduser().resolve()
        if not resolved.is_file():
            raise DataPreparationError(f"Local CSV path does not exist: {resolved}")
        raw_bytes = resolved.read_bytes()
        sha256 = compute_sha256(raw_bytes)
        if raw_csv_path.exists():
            existing_sha = compute_sha256(raw_csv_path.read_bytes())
            if existing_sha != sha256:
                raise DataPreparationError(
                    f"Refusing to overwrite {raw_csv_path} with different bytes "
                    f"(existing sha256={existing_sha}, new sha256={sha256}). "
                    "Use a separate --runtime-dir."
                )
            _, existing_meta = _load_existing_source(raw_csv_path, source_json_path)
            return raw_bytes, existing_meta, raw_csv_path

        meta = SourceMetadata(
            origin="local_csv",
            source_url=None,
            repository_url=UCI_DATASET_PAGE_URL,
            doi=UCI_DOI,
            citation=UCI_CITATION,
            license=UCI_LICENSE,
            csv_filename=DEFAULT_CSV_FILENAME,
            original_filename=resolved.name,
            byte_length=len(raw_bytes),
            sha256=sha256,
            retrieved_at_utc=_utc_now_iso(),
        )
        atomic_write_bytes(raw_csv_path, raw_bytes)
        atomic_write_json(source_json_path, meta.to_dict())
        return raw_bytes, meta, raw_csv_path

    if raw_csv_path.exists():
        raw_bytes, existing_meta = _load_existing_source(raw_csv_path, source_json_path)
        return raw_bytes, existing_meta, raw_csv_path

    raw_bytes = download_uci_csv_bytes(url=url)
    meta = SourceMetadata(
        origin="uci_download",
        source_url=url,
        repository_url=UCI_DATASET_PAGE_URL,
        doi=UCI_DOI,
        citation=UCI_CITATION,
        license=UCI_LICENSE,
        csv_filename=DEFAULT_CSV_FILENAME,
        original_filename=DEFAULT_CSV_FILENAME,
        byte_length=len(raw_bytes),
        sha256=compute_sha256(raw_bytes),
        retrieved_at_utc=_utc_now_iso(),
    )
    atomic_write_bytes(raw_csv_path, raw_bytes)
    atomic_write_json(source_json_path, meta.to_dict())
    return raw_bytes, meta, raw_csv_path
