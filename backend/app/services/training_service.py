from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import DatasetVersion, ModelVersion, TrainingJob, TrainingMetric
from app.schemas import TrainingJobCreate
from app.training.control import normalize_train_device_arg
from app.training.model_catalog import build_model_catalog


ADAPTERS = build_model_catalog()


def get_model_specs() -> list[dict]:
    return [adapter.spec for adapter in ADAPTERS.values()]


def _normalize_device_config(config: dict) -> dict:
    normalized = dict(config)
    if "device" in normalized:
        normalized["device"] = normalize_train_device_arg(normalized["device"])
    return normalized


def _filter_config_for_adapter(config: dict, adapter) -> dict:
    supported_params = set(adapter.param_specs)
    return {key: value for key, value in dict(config or {}).items() if key in supported_params}


def create_training_job(db: Session, payload: TrainingJobCreate, user_id: int) -> TrainingJob:
    version = db.get(DatasetVersion, payload.dataset_version_id)
    if version is None:
        raise ValueError("Dataset version not found")
    if not version.export_path:
        raise ValueError("Dataset version has not been exported")
    if not (Path(version.export_path) / "dataset.yaml").exists():
        raise ValueError("Dataset version export is missing dataset.yaml")

    adapter = ADAPTERS.get((payload.task_type, payload.model_name))
    if adapter is None:
        raise ValueError(f"Unsupported model: {payload.task_type}/{payload.model_name}")
    if payload.task_type != version.task_type:
        raise ValueError(f"Dataset version task type is {version.task_type}, not {payload.task_type}")
    if version.export_format not in adapter.export_formats:
        expected = ", ".join(sorted(adapter.export_formats))
        raise ValueError(f"{payload.model_name} requires dataset export format: {expected}")

    request_config = _normalize_device_config(_filter_config_for_adapter(payload.config, adapter))
    normalized = adapter.validate(request_config, payload.selected_metrics)
    resolved = adapter.build_train_args(normalized)
    job = TrainingJob(
        dataset_version_id=payload.dataset_version_id,
        created_by=user_id,
        task_type=payload.task_type,
        model_name=payload.model_name,
        config_json=request_config,
        normalized_config_json=normalized,
        resolved_args_json=resolved,
        selected_metrics_json=payload.selected_metrics,
        status="pending",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job_work_dir(job_id: int) -> Path:
    settings = get_settings()
    return settings.resolved_storage_root / "runs" / f"job_{job_id}"


def _ensure_child_path(path: Path, parent: Path) -> None:
    resolved_path = path.resolve()
    resolved_parent = parent.resolve()
    if resolved_path != resolved_parent and resolved_parent not in resolved_path.parents:
        raise ValueError(f"Unsafe training artifact path: {resolved_path}")


def delete_training_job(db: Session, job: TrainingJob) -> dict:
    if job.status in {"queued", "running", "stopping"}:
        raise ValueError(f"Job cannot be deleted while it is {job.status}")

    settings = get_settings()
    runs_root = settings.resolved_storage_root / "runs"
    work_dir = Path(job.work_dir) if job.work_dir else get_job_work_dir(job.id)
    deleted_path = None
    if work_dir.exists():
        _ensure_child_path(work_dir, runs_root)
        if work_dir.is_dir():
            shutil.rmtree(work_dir)
        else:
            work_dir.unlink()
        deleted_path = str(work_dir.resolve())

    job_id = job.id
    db.query(TrainingMetric).filter(TrainingMetric.training_job_id == job_id).delete(synchronize_session=False)
    db.query(ModelVersion).filter(ModelVersion.training_job_id == job_id).delete(synchronize_session=False)
    db.delete(job)
    db.commit()
    return {"id": job_id, "deleted": True, "deleted_path": deleted_path}
