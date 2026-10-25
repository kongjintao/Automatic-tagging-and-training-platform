from __future__ import annotations

from collections.abc import Callable

import torch


class TrainingStopped(RuntimeError):
    """Raised when a user requests training cancellation."""


StopCallback = Callable[[], bool]


def raise_if_stopped(stop_requested: StopCallback | None) -> None:
    if stop_requested and stop_requested():
        raise TrainingStopped("Training stopped by user")


def normalize_torch_device(device_name: str) -> torch.device:
    normalized = str(device_name or "cpu").strip().lower()
    if normalized in {"gpu", "cuda", "cuda:0"}:
        normalized = "0"
    if normalized != "cpu" and torch.cuda.is_available():
        return torch.device(f"cuda:{normalized}" if normalized.isdigit() else normalized)
    return torch.device("cpu")


def normalize_train_device_arg(device_name: object) -> str:
    normalized = str(device_name or "cpu").strip().lower()
    if normalized in {"gpu", "cuda", "cuda:0"}:
        return "0"
    return normalized
