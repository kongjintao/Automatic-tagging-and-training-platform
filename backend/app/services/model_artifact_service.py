from __future__ import annotations

from pathlib import Path

from app.db.models import ModelVersion


def resolve_inference_path(model_version: ModelVersion) -> Path | None:
    path = Path(model_version.model_path)
    return path if path.exists() else None


def resolve_resume_path(model_version: ModelVersion) -> Path | None:
    if model_version.resume_path:
        resume_path = Path(model_version.resume_path)
        if resume_path.exists():
            return resume_path

    fallback = Path(model_version.model_path).with_name("last.pt")
    return fallback if fallback.exists() else None
