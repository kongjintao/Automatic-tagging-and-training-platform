from __future__ import annotations

import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy.orm import Session

from app.api.deps import assert_dataset_version_access, get_current_user, require_training_job_access
from app.core.config import get_settings
from app.db.models import Dataset, DatasetVersion, ModelVersion, Project, TrainingJob, TrainingMetric, User
from app.db.session import SessionLocal, get_db
from app.schemas import TrainingJobCreate
from app.services.model_artifact_service import resolve_inference_path, resolve_resume_path
from app.services.training_service import create_training_job, delete_training_job, get_model_specs
from app.workers.training_tasks import run_training_job, train_detection_job


router = APIRouter(prefix="/training", tags=["training"])

INITIAL_LOG_TAIL_BYTES = 40 * 1024
MAX_LOG_CHUNK_BYTES = 100 * 1024


def _start_local_training_thread(job_id: int) -> None:
    thread = threading.Thread(
        target=run_training_job,
        args=(job_id,),
        name=f"local-training-job-{job_id}",
        daemon=True,
    )
    thread.start()


def _broker_is_available() -> bool:
    settings = get_settings()
    client = Redis.from_url(
        settings.celery_broker_url,
        socket_connect_timeout=1,
        socket_timeout=1,
    )
    try:
        return bool(client.ping())
    except (RedisError, OSError):
        return False
    finally:
        client.close()


def _dispatch_celery_or_fallback(job_id: int) -> None:
    try:
        train_detection_job.apply_async(args=(job_id,), retry=False)
    except Exception:
        with SessionLocal() as db:
            job = db.get(TrainingJob, job_id)
            if job is None or job.status != "queued":
                return
        _start_local_training_thread(job_id)


def _start_celery_dispatch_thread(job_id: int) -> None:
    thread = threading.Thread(
        target=_dispatch_celery_or_fallback,
        args=(job_id,),
        name=f"celery-dispatch-job-{job_id}",
        daemon=True,
    )
    thread.start()


def _display_progress(job: TrainingJob) -> float:
    if job.status == "completed":
        return 100.0
    return min(100.0, max(0.0, float(job.progress or 0.0)))


def _is_child_path(path: Path, parent: Path) -> bool:
    resolved_path = path.resolve()
    resolved_parent = parent.resolve()
    return resolved_path == resolved_parent or resolved_parent in resolved_path.parents


def _resolve_job_log_path(job: TrainingJob) -> Path | None:
    settings = get_settings()
    runs_root = settings.resolved_storage_root / "runs"
    candidates: list[Path] = []
    if job.log_path:
        candidates.append(Path(job.log_path))
    if job.work_dir:
        candidates.append(Path(job.work_dir) / "log.txt")
    candidates.append(runs_root / f"job_{job.id}" / "log.txt")

    for candidate in candidates:
        if not _is_child_path(candidate, runs_root):
            continue
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@router.get("/model-specs")
def model_specs(_: User = Depends(get_current_user)) -> list[dict]:
    return get_model_specs()


@router.get("/model-specs/{model_name}")
def model_spec(model_name: str, _: User = Depends(get_current_user)) -> dict:
    for spec in get_model_specs():
        if spec["model_name"] == model_name:
            return spec
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model spec not found")


@router.get("/metric-specs")
def metric_specs(_: User = Depends(get_current_user)) -> dict:
    return {"models": get_model_specs()}


@router.post("/jobs")
def create_job(payload: TrainingJobCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    assert_dataset_version_access(db, payload.dataset_version_id, user)
    try:
        job = create_training_job(db, payload, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"id": job.id, "status": job.status, "resolved_args": job.resolved_args_json}


@router.get("/jobs")
def list_jobs(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict]:
    query = db.query(TrainingJob)
    if user.permission != "admin":
        query = (
            query.join(DatasetVersion, TrainingJob.dataset_version_id == DatasetVersion.id)
            .join(Dataset, DatasetVersion.dataset_id == Dataset.id)
            .join(Project, Dataset.project_id == Project.id)
            .filter((TrainingJob.created_by == user.id) | (Dataset.created_by == user.id) | (Project.owner_id == user.id))
        )
    jobs = query.order_by(TrainingJob.id.desc()).limit(100)
    return [
        {
            "id": job.id,
            "dataset_version_id": job.dataset_version_id,
            "task_type": job.task_type,
            "model_name": job.model_name,
            "status": job.status,
            "progress": _display_progress(job),
            "error_message": job.error_message,
        }
        for job in jobs
    ]


@router.get("/jobs/{job_id}")
def get_job(job: TrainingJob = Depends(require_training_job_access), db: Session = Depends(get_db)) -> dict:
    version = db.get(DatasetVersion, job.dataset_version_id)
    model_version = db.query(ModelVersion).filter(ModelVersion.training_job_id == job.id).one_or_none()
    return {
        "id": job.id,
        "status": job.status,
        "progress": _display_progress(job),
        "dataset_version_id": job.dataset_version_id,
        "dataset_version": {
            "id": version.id,
            "train_ratio": version.train_ratio,
            "val_ratio": version.val_ratio,
            "test_ratio": version.test_ratio,
            "has_test_split": version.test_ratio > 0,
        }
        if version is not None
        else None,
        "task_type": job.task_type,
        "model_name": job.model_name,
        "config": job.normalized_config_json or job.config_json or {},
        "raw_config": job.config_json or {},
        "resolved_args": job.resolved_args_json or {},
        "selected_metrics": job.selected_metrics_json,
        "error_message": job.error_message,
        "model_version": {
            "id": model_version.id,
            "status": model_version.status,
            "inference_available": resolve_inference_path(model_version) is not None,
            "resume_available": resolve_resume_path(model_version) is not None,
        }
        if model_version is not None
        else None,
    }


@router.post("/jobs/{job_id}/start")
def start_job(job: TrainingJob = Depends(require_training_job_access), db: Session = Depends(get_db)) -> dict:
    if job.status not in {"pending", "failed", "stopped"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Job cannot start from {job.status}")
    previous_status = job.status
    previous_progress = float(job.progress or 0.0)
    resume_checkpoint = None
    resolved_args = dict(job.resolved_args_json or {})
    resolved_args.pop("resume_checkpoint", None)
    if previous_status == "stopped":
        model_version = db.query(ModelVersion).filter(ModelVersion.training_job_id == job.id).one_or_none()
        if model_version is not None:
            resume_path = resolve_resume_path(model_version)
            if resume_path is not None:
                resume_checkpoint = str(resume_path.resolve())
                resolved_args["resume_checkpoint"] = resume_checkpoint
    job.resolved_args_json = resolved_args
    job.status = "queued"
    job.progress = previous_progress if resume_checkpoint is not None else 0.0
    job.error_message = None
    job.started_at = None
    job.finished_at = None
    db.commit()

    if not _broker_is_available():
        _start_local_training_thread(job.id)
        return {
            "id": job.id,
            "status": job.status,
            "execution_backend": "local-thread",
            "resumed": resume_checkpoint is not None,
            "queue_warning": "Redis/Celery 不可用，已立即切换为本地后台训练。",
        }

    _start_celery_dispatch_thread(job.id)
    return {
        "id": job.id,
        "status": job.status,
        "execution_backend": "celery-dispatch",
        "resumed": resume_checkpoint is not None,
    }


@router.post("/jobs/{job_id}/stop")
def stop_job(job: TrainingJob = Depends(require_training_job_access), db: Session = Depends(get_db)) -> dict:
    if job.status not in {"queued", "running"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Job cannot stop from {job.status}")
    job.status = "stopping"
    job.error_message = None
    db.commit()
    return {"id": job.id, "status": job.status}


@router.delete("/jobs/{job_id}")
def delete_job(job: TrainingJob = Depends(require_training_job_access), db: Session = Depends(get_db)) -> dict:
    try:
        return delete_training_job(db, job)
    except ValueError as exc:
        status_code = status.HTTP_409_CONFLICT if "while it is" in str(exc) else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/metrics")
def get_metrics(job: TrainingJob = Depends(require_training_job_access), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.query(TrainingMetric).filter(TrainingMetric.training_job_id == job.id).order_by(TrainingMetric.id)
    return [
        {
            "epoch": row.epoch,
            "step": row.step,
            "split": row.split,
            "metric_key": row.metric_key,
            "metric_value": row.metric_value,
            "metric_unit": row.metric_unit,
        }
        for row in rows
    ]


@router.get("/jobs/{job_id}/logs")
def get_logs(
    job: TrainingJob = Depends(require_training_job_access),
    offset: int | None = Query(default=None, ge=0),
) -> dict:
    log_path = _resolve_job_log_path(job)
    if log_path is None:
        return {
            "available": False,
            "text": "",
            "next_offset": offset or 0,
            "file_size": 0,
            "truncated": False,
            "reset": False,
        }

    file_size = log_path.stat().st_size
    reset = False
    truncated = False
    if offset is None:
        start = max(0, file_size - INITIAL_LOG_TAIL_BYTES)
        end = file_size
        truncated = start > 0
    elif offset > file_size:
        reset = True
        start = max(0, file_size - INITIAL_LOG_TAIL_BYTES)
        end = file_size
        truncated = start > 0
    else:
        start = offset
        end = min(file_size, start + MAX_LOG_CHUNK_BYTES)
        truncated = end < file_size

    with log_path.open("rb") as handle:
        handle.seek(start)
        text = handle.read(max(0, end - start)).decode("utf-8", errors="replace")

    return {
        "available": True,
        "text": text,
        "next_offset": end,
        "file_size": file_size,
        "truncated": truncated,
        "reset": reset,
    }
