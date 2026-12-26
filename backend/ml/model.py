"""Shared PyTorch MLP architecture and deterministic initial-state management."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from backend.data_tools.source import atomic_write_bytes, compute_sha256
from backend.ml.exceptions import CheckpointIntegrityError

INPUT_DIM = 5
HIDDEN_DIM_1 = 32
HIDDEN_DIM_2 = 16
OUTPUT_DIM = 1
DEFAULT_POS_WEIGHT = 10.0

ARCHITECTURE_SPEC: dict[str, Any] = {
    "type": "mlp",
    "input_dim": INPUT_DIM,
    "hidden_dims": [HIDDEN_DIM_1, HIDDEN_DIM_2],
    "output_dim": OUTPUT_DIM,
    "activation": "relu",
    "dtype": "float32",
    "device": "cpu",
}


class FedMaintMLP(nn.Module):
    """Feed-forward classifier mapping 5 scaled sensors to a single failure logit."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM_1),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM_1, HIDDEN_DIM_2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM_2, OUTPUT_DIM),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.net(features)
        # Keep batch dimension even when batch size is 1: [1, 1] -> [1].
        return logits.squeeze(-1)


def clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return an isolated CPU float32 copy of a model state_dict."""
    return {
        key: tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        for key, tensor in state_dict.items()
    }


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest over ordered tensor keys, shapes, and bytes."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        arr = tensor.numpy()
        hasher.update(key.encode("utf-8"))
        hasher.update(str(tuple(arr.shape)).encode("utf-8"))
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(np.ascontiguousarray(arr).tobytes())
    return hasher.hexdigest()


def validate_state_dict(
    state_dict: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Verify state_dict keys, shapes, float32 dtype, and finite tensor values."""
    ref = reference if reference is not None else FedMaintMLP().state_dict()
    expected_keys = list(ref.keys())
    if set(state_dict.keys()) != set(expected_keys):
        raise CheckpointIntegrityError(
            f"State dict key mismatch: expected {expected_keys}, got {sorted(state_dict.keys())}."
        )
    validated: dict[str, torch.Tensor] = {}
    for key in expected_keys:
        tensor = state_dict[key]
        if not isinstance(tensor, torch.Tensor):
            raise CheckpointIntegrityError(f"State dict entry {key!r} is not a torch.Tensor.")
        cpu_tensor = tensor.detach().to(device="cpu")
        if cpu_tensor.dtype != torch.float32:
            raise CheckpointIntegrityError(
                f"Tensor {key!r} has dtype {cpu_tensor.dtype}, expected torch.float32."
            )
        if cpu_tensor.shape != ref[key].shape:
            raise CheckpointIntegrityError(
                f"Tensor {key!r} has shape {tuple(cpu_tensor.shape)}, "
                f"expected {tuple(ref[key].shape)}."
            )
        if not torch.isfinite(cpu_tensor).all():
            raise CheckpointIntegrityError(f"Tensor {key!r} contains non-finite values.")
        validated[key] = cpu_tensor.clone()
    return validated


def build_initial_state(seed: int) -> dict[str, torch.Tensor]:
    """Build deterministic initial weights for a given model seed without mutating global RNG."""
    if seed < 0:
        raise ValueError(f"Model seed must be non-negative, got {seed}.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = FedMaintMLP().to(device="cpu", dtype=torch.float32)
    return clone_state_dict(model.state_dict())


def serialize_state_dict(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Serialize a validated CPU float32 state_dict to bytes."""
    validated = validate_state_dict(state_dict)
    buf = io.BytesIO()
    torch.save(validated, buf)
    return buf.getvalue()


def load_or_create_initial_state(
    runtime_dir: Path, seed: int
) -> tuple[dict[str, torch.Tensor], str, Path]:
    """Persist one canonical initial state per seed so all methods start from identical weights."""
    init_dir = runtime_dir / "init_states"
    state_path = init_dir / f"seed_{seed}.pt"
    expected_state = build_initial_state(seed)
    expected_hash = state_dict_sha256(expected_state)

    if state_path.is_file():
        loaded = torch.load(state_path, map_location="cpu", weights_only=True)
        validated = validate_state_dict(loaded)
        actual_hash = state_dict_sha256(validated)
        if actual_hash != expected_hash:
            raise CheckpointIntegrityError(
                f"Saved initial state {state_path} hash mismatch "
                f"(actual={actual_hash}, expected={expected_hash})."
            )
        return validated, actual_hash, state_path

    raw_bytes = serialize_state_dict(expected_state)
    atomic_write_bytes(state_path, raw_bytes)
    _ = compute_sha256(raw_bytes)
    return expected_state, expected_hash, state_path


def build_model_from_state(state_dict: dict[str, torch.Tensor]) -> FedMaintMLP:
    """Instantiate FedMaintMLP on CPU float32 and load a validated state_dict clone."""
    model = FedMaintMLP().to(device="cpu", dtype=torch.float32)
    model.load_state_dict(validate_state_dict(state_dict, model.state_dict()), strict=True)
    return model
