from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_model_access
from app.db.models import Dataset, DatasetVersion, ModelVersion, Project, TrainingJob, User
from app.db.session import get_db
from app.services.model_artifact_service import resolve_inference_path, resolve_resume_path


router = APIRouter(prefix="/models", tags=["models"])


@router.get("")
def list_models(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict]:
    query = db.query(ModelVersion, TrainingJob.task_type).join(TrainingJob, ModelVersion.training_job_id == TrainingJob.id)
    if user.permission != "admin":
        query = (
            query.join(DatasetVersion, TrainingJob.dataset_version_id == DatasetVersion.id)
            .join(Dataset, DatasetVersion.dataset_id == Dataset.id)
            .join(Project, Dataset.project_id == Project.id)
            .filter((TrainingJob.created_by == user.id) | (Dataset.created_by == user.id) | (Project.owner_id == user.id))
        )
    rows = query.order_by(ModelVersion.id.desc()).limit(100).all()
    return [
        {
            "id": model.id,
            "name": model.name,
            "model_name": model.model_name,
            "task_type": task_type,
            "training_job_id": model.training_job_id,
            "status": model.status,
            "inference_available": resolve_inference_path(model) is not None,
            "resume_available": resolve_resume_path(model) is not None,
            "metrics": model.metrics_json,
        }
        for model, task_type in rows
    ]


@router.get("/{model_id}")
def get_model(row: ModelVersion = Depends(require_model_access), db: Session = Depends(get_db)) -> dict:
    job = db.get(TrainingJob, row.training_job_id)
    return {
        "id": row.id,
        "name": row.name,
        "model_name": row.model_name,
        "task_type": job.task_type if job is not None else None,
        "status": row.status,
        "model_path": row.model_path,
        "resume_path": row.resume_path,
        "onnx_path": row.onnx_path,
        "inference_available": resolve_inference_path(row) is not None,
        "resume_available": resolve_resume_path(row) is not None,
        "metrics": row.metrics_json,
    }


@router.get("/{model_id}/download")
def download_model(row: ModelVersion = Depends(require_model_access)) -> FileResponse:
    model_path = resolve_inference_path(row)
    if model_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model file is missing")
    return FileResponse(model_path, filename=f"{row.name}-{model_path.name}")


@router.get("/{model_id}/download-resume")
def download_resume_checkpoint(row: ModelVersion = Depends(require_model_access)) -> FileResponse:
    resume_path = resolve_resume_path(row)
    if resume_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume checkpoint is missing")
    return FileResponse(resume_path, filename=f"{row.name}-{resume_path.name}")
