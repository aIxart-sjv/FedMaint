"""Explicit exceptions for ML loading, training, evaluation, and checkpointing."""

from __future__ import annotations


class MLError(RuntimeError):
    """Base exception for machine learning pipeline errors."""


class HoldoutAccessError(MLError):
    """Raised when development code attempts to read held-out test records."""


class CheckpointIntegrityError(MLError):
    """Raised when a checkpoint artifact is missing, tampered, or incompatible."""


class TrainingError(MLError):
    """Raised when training encounters invalid inputs, empty shards, or non-finite values."""


class ComparisonIntegrityError(MLError):
    """Raised when comparison configs, split hashes, or run artifacts are incompatible."""
