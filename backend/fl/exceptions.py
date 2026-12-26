"""Explicit exceptions for Flower federated training and round validation."""

from __future__ import annotations


class FederationError(RuntimeError):
    """Base exception for Flower simulation, strategy, or client errors."""


class RoundValidationError(FederationError):
    """Raised when a federated round violates quorum, uniqueness, schema, or finiteness rules."""
