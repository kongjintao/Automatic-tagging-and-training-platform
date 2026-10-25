from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_model_access
from app.core.config import get_settings
from app.db.models import DatasetVersion, ModelVersion, TrainingJob, User
from app.db.session import get_db
from app.services.inference_service import (
    InferenceError,
    MAX_INFERENCE_IMAGE_BYTES,
    is_supported_image_name,
    run_inference,
    verify_image_file,
)


router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/models/{model_id}/predict")
async def predict_with_model(
    model: ModelVersion = Depends(require_model_access),
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    image_size: int = Form(640),
    device: str = Form("auto"),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if not is_supported_image_name(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only jpg, jpeg, png, bmp, tif and tiff images are supported",
        )
    if confidence < 0.0 or confidence > 1.0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="confidence must be between 0 and 1")
    if image_size < 32 or image_size > 4096:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="image_size must be between 32 and 4096")
    if device not in {"auto", "cpu"} and not device.isdigit():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="device must be auto, cpu, or a CUDA index")

    training_job = db.get(TrainingJob, model.training_job_id)
    if training_job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training job not found")
    dataset_version = db.get(DatasetVersion, training_job.dataset_version_id)

    input_path = await _save_upload(file)
    verify_image_file(input_path)
    try:
        return run_inference(
            model_version=model,
            training_job=training_job,
            dataset_version=dataset_version,
            image_path=input_path,
            confidence=confidence,
            image_size=image_size,
            device=device,
        )
    except InferenceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Inference failed: {exc}") from exc


async def _save_upload(file: UploadFile) -> Path:
    settings = get_settings()
    upload_dir = settings.resolved_storage_root / "inference" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "").suffix.lower()
    output_path = upload_dir / f"{uuid4().hex}{suffix}"

    size = 0
    with output_path.open("wb") as handle:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_INFERENCE_IMAGE_BYTES:
                handle.close()
                output_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Inference image must be smaller than 50MB",
                )
            handle.write(chunk)

    if size == 0:
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty")
    return output_path
