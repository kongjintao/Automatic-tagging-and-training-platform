from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_dataset_access, require_dataset_version_access
from app.db.models import Dataset, DatasetVersion, User
from app.db.session import get_db
from app.schemas import DatasetVersionCreate
from app.services.export_service import (
    DatasetExportError,
    create_dataset_version,
    delete_dataset_version,
    export_unet_mask_dataset_version,
    export_yolo_dataset_version,
    list_dataset_versions,
)


router = APIRouter(tags=["dataset-versions"])


def _serialize_version(version: DatasetVersion) -> dict:
    class_map = version.class_map_json or {}
    foreground_class_count = len(class_map.get("classes", []))
    class_count = foreground_class_count + (1 if class_map.get("background") else 0)
    return {
        "id": version.id,
        "dataset_id": version.dataset_id,
        "name": version.name,
        "task_type": version.task_type,
        "export_format": version.export_format,
        "export_path": version.export_path,
        "image_count": version.image_count,
        "annotation_count": version.annotation_count,
        "train_ratio": version.train_ratio,
        "val_ratio": version.val_ratio,
        "test_ratio": version.test_ratio,
        "class_map": class_map or None,
        "class_count": class_count,
        "foreground_class_count": foreground_class_count,
        "created_at": version.created_at,
    }


@router.get("/datasets/{dataset_id}/versions")
def list_versions(dataset: Dataset = Depends(require_dataset_access), db: Session = Depends(get_db)) -> list[dict]:
    return [_serialize_version(version) for version in list_dataset_versions(db, dataset.id)]


@router.post("/datasets/{dataset_id}/versions")
def create_version(
    dataset_id: int,
    payload: DatasetVersionCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    require_dataset_access(dataset_id, user, db)
    try:
        version = create_dataset_version(db, dataset_id, payload, user.id)
    except DatasetExportError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _serialize_version(version)


@router.get("/dataset-versions/{version_id}")
def get_version(version: DatasetVersion = Depends(require_dataset_version_access)) -> dict:
    return _serialize_version(version)


@router.delete("/dataset-versions/{version_id}")
def delete_version(version: DatasetVersion = Depends(require_dataset_version_access), db: Session = Depends(get_db)) -> dict:
    try:
        return delete_dataset_version(db, version)
    except DatasetExportError as exc:
        detail = str(exc)
        status_code = status.HTTP_409_CONFLICT if "training jobs" in detail else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=status_code, detail=detail) from exc


@router.post("/dataset-versions/{version_id}/export-yolo")
def export_yolo_version(version: DatasetVersion = Depends(require_dataset_version_access), db: Session = Depends(get_db)) -> dict:
    try:
        export_yolo_dataset_version(db, version)
    except DatasetExportError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _serialize_version(version)


@router.post("/dataset-versions/{version_id}/export-unet-mask")
def export_unet_version(version: DatasetVersion = Depends(require_dataset_version_access), db: Session = Depends(get_db)) -> dict:
    try:
        export_unet_mask_dataset_version(db, version)
    except DatasetExportError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _serialize_version(version)
