"""Explicit exceptions for offline data preparation."""

from __future__ import annotations


class DataPreparationError(RuntimeError):
    """Base error for dataset acquisition, audit, splitting, or persistence failures."""


class SchemaDriftError(DataPreparationError):
    """Raised when raw CSV columns deviate from the expected AI4I 2020 schema."""


class DataAuditError(DataPreparationError):
    """Raised when audit checks detect missing, non-finite, duplicate ID, or bad target values."""


class SplitIntegrityError(DataPreparationError):
    """Raised when train/validation/test split invariants fail."""


class PartitionIntegrityError(DataPreparationError):
    """Raised when factory partition invariants, checksums, or immutability checks fail."""
