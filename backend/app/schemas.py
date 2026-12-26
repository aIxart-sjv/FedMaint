"""Strict Pydantic v2 request and response schemas for the FedMaint HTTP API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REGISTERED_PROTOCOLS: dict[str, str] = {
    "main-v1": "configs/main.json",
    "smoke-2r-v1": "configs/smoke.json",
}


class HealthResponse(BaseModel):
    status: str
    database: str
    database_mode: str
    detail: str | None = None


class FactoryUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str

    @field_validator("display_name")
    @classmethod
    def validate_trimmed_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not (1 <= len(trimmed) <= 40):
            raise ValueError("display_name must be 1 to 40 non-whitespace characters.")
        return trimmed


class RunStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["fedavg", "local", "centralized", "compare"]
    mode: Literal["iid", "noniid"] | None = None
    rounds: int | None = Field(default=None, ge=1, le=100)
    epochs: int | None = Field(default=None, ge=1, le=100)
    local_epochs: int | None = Field(default=None, ge=1, le=10)
    batch_size: int | None = Field(default=None, ge=8, le=512)
    learning_rate: float | None = Field(default=None, gt=0.0, le=0.1)
    seed: int = Field(default=11, ge=0)
    protocol_id: str | None = None

    @field_validator("learning_rate")
    @classmethod
    def validate_finite_lr(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("learning_rate must be finite.")
        return value

    @model_validator(mode="after")
    def validate_method_specific_fields(self) -> RunStartRequest:
        if self.method == "fedavg":
            if self.mode is None:
                raise ValueError("mode ('iid' or 'noniid') is required for method='fedavg'.")
            if self.rounds is None:
                raise ValueError("rounds (1-100) is required for method='fedavg'.")
            if self.epochs is not None or self.protocol_id is not None:
                raise ValueError("Omit epochs and protocol_id for method='fedavg'.")
        elif self.method == "local":
            if self.mode is None:
                raise ValueError("mode ('iid' or 'noniid') is required for method='local'.")
            if self.epochs is None:
                raise ValueError("epochs (1-100) is required for method='local'.")
            if (
                self.rounds is not None
                or self.local_epochs is not None
                or self.protocol_id is not None
            ):
                raise ValueError("Omit rounds, local_epochs, and protocol_id for method='local'.")
        elif self.method == "centralized":
            if self.mode is not None:
                raise ValueError("Omit mode for method='centralized'.")
            if self.epochs is None:
                raise ValueError("epochs (1-100) is required for method='centralized'.")
            if (
                self.rounds is not None
                or self.local_epochs is not None
                or self.protocol_id is not None
            ):
                raise ValueError(
                    "Omit rounds, local_epochs, and protocol_id for method='centralized'."
                )
        elif self.method == "compare":
            if self.protocol_id is None or self.protocol_id not in REGISTERED_PROTOCOLS:
                raise ValueError(
                    f"protocol_id must be one of {sorted(REGISTERED_PROTOCOLS.keys())}."
                )
            if (
                self.mode is not None
                or self.epochs is not None
                or self.rounds is not None
                or self.local_epochs is not None
                or self.batch_size is not None
                or self.learning_rate is not None
            ):
                raise ValueError(
                    "For method='compare', specify only protocol_id and seed."
                )
        return self


class RunAcceptedResponse(BaseModel):
    run_id: str
    status: str
    method: str
    mode: str | None = None


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=200)
    air_temperature: float
    process_temperature: float
    rotational_speed: float
    torque: float
    tool_wear: float

    @field_validator(
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Sensor values must be finite numbers.")
        return value

    @field_validator("air_temperature", "process_temperature", "rotational_speed")
    @classmethod
    def check_strictly_positive(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("Temperatures (K) and rotational_speed (rpm) must be > 0.")
        return value

    @field_validator("torque", "tool_wear")
    @classmethod
    def check_non_negative(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("torque (Nm) and tool_wear (min) must be >= 0.")
        return value


class PredictionResponse(BaseModel):
    model_id: str
    run_id: str
    failure_score: float
    threshold: float
    predicted_failure: bool
    warnings: list[str]
    transform_version: str
    score_note: str
