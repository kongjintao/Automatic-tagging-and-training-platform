from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from PIL import Image as PillowImage
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import assert_project_access, get_current_user, require_dataset_access
from app.core.config import get_settings
from app.db.models import Annotation, Dataset, DatasetImport, Image, Label, Project, User
from app.db.session import get_db
from app.schemas import DatasetCreate, LabelCreate
from app.services.dataset_import_service import (
    DatasetImportError,
    import_platform_archive,
    save_uploaded_archive,
    validate_zip_archive,
)
from app.services.dataset_service import (
    DatasetDeleteError,
    create_dataset,
    create_label,
    delete_dataset,
    get_dataset_summary,
)


router = APIRouter(prefix="/datasets", tags=["datasets"])
DEFAULT_IMAGE_PAGE_SIZE = 100
MAX_IMAGE_PAGE_SIZE = 500


@router.get("")
def list_datasets(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict]:
    query = db.query(Dataset).join(Project, Dataset.project_id == Project.id).order_by(Dataset.id.desc())
    if user.permission != "admin":
        query = query.filter(or_(Dataset.created_by == user.id, Project.owner_id == user.id))
    return [
        {
            "id": item.id,
            "project_id": item.project_id,
            "name": item.name,
            "task_type": item.task_type,
            "image_count": item.image_count,
            "status": item.status,
        }
        for item in query
    ]


@router.post("")
def create_dataset_endpoint(payload: DatasetCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    assert_project_access(db, payload.project_id, user)
    try:
        dataset = create_dataset(db, payload, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"id": dataset.id, "project_id": dataset.project_id, "name": dataset.name, "task_type": dataset.task_type}


@router.delete("/{dataset_id}")
def delete_dataset_endpoint(
    dataset_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    require_dataset_access(dataset_id, user, db)
    try:
        return delete_dataset(db, dataset_id, settings.resolved_storage_root)
    except DatasetDeleteError as exc:
        detail = str(exc)
        status_code = status.HTTP_409_CONFLICT if "queued or running" in detail else status.HTTP_404_NOT_FOUND
        raise HTTPException(status_code=status_code, detail=detail) from exc


@router.get("/{dataset_id}/summary")
def dataset_summary(dataset: Dataset = Depends(require_dataset_access), db: Session = Depends(get_db)) -> dict:
    try:
        return get_dataset_summary(db, dataset.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{dataset_id}/images")
def dataset_images(
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_IMAGE_PAGE_SIZE, ge=1, le=MAX_IMAGE_PAGE_SIZE),
    dataset: Dataset = Depends(require_dataset_access),
    db: Session = Depends(get_db),
) -> dict:
    offset = (page - 1) * page_size
    query = db.query(Image).filter(Image.dataset_id == dataset.id)
    total = query.count()
    rows = query.order_by(Image.id).offset(offset).limit(page_size).all()
    image_ids = [image.id for image in rows]
    mask_label_ids_by_image: dict[int, list[int]] = {image_id: [] for image_id in image_ids}
    mask_file_image_ids: set[int] = set()
    mask_preview_image_ids: set[int] = set()
    if image_ids:
        mask_rows = (
            db.query(Annotation.image_id, Annotation.label_id, Annotation.type)
            .filter(Annotation.image_id.in_(image_ids), Annotation.type.in_(["mask", "polygon", "bbox"]))
            .order_by(Annotation.image_id, Annotation.id)
            .all()
        )
        for image_id, label_id, annotation_type in mask_rows:
            mask_preview_image_ids.add(image_id)
            if annotation_type == "mask":
                mask_file_image_ids.add(image_id)
            if label_id is None:
                continue
            if label_id not in mask_label_ids_by_image[image_id]:
                mask_label_ids_by_image[image_id].append(label_id)
    return {
        "items": [
            {
                "id": image.id,
                "filename": image.filename,
                "width": image.width,
                "height": image.height,
                "status": image.status,
                "classification_label_id": image.classification_label_id,
                "mask_count": len(mask_label_ids_by_image.get(image.id, [])),
                "mask_label_ids": mask_label_ids_by_image.get(image.id, []),
                "has_mask_file": image.id in mask_file_image_ids,
                "has_mask_preview": image.id in mask_preview_image_ids,
            }
            for image in rows
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("/{dataset_id}/images")
async def upload_image(
    dataset_id: int,
    image: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    dataset = require_dataset_access(dataset_id, user, db)

    suffix = Path(image.filename or "").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported image suffix")

    storage_dir = settings.resolved_storage_root / "uploads" / f"dataset_{dataset_id}"
    storage_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid4().hex}{suffix}"
    file_path = storage_dir / filename
    size = 0
    with file_path.open("wb") as output:
        while chunk := await image.read(1024 * 1024):
            size += len(chunk)
            output.write(chunk)

    with PillowImage.open(file_path) as opened:
        width, height = opened.size

    row = Image(
        dataset_id=dataset_id,
        filename=filename,
        original_filename=image.filename or filename,
        file_path=str(file_path),
        width=width,
        height=height,
        file_size=size,
        uploaded_by=user.id,
    )
    db.add(row)
    dataset.image_count += 1
    db.commit()
    db.refresh(row)
    return {"id": row.id, "filename": row.filename, "width": row.width, "height": row.height}


@router.get("/{dataset_id}/labels")
def list_labels(dataset: Dataset = Depends(require_dataset_access), db: Session = Depends(get_db)) -> list[dict]:
    labels = db.query(Label).filter(Label.dataset_id == dataset.id).order_by(Label.sort_order, Label.id)
    return [{"id": item.id, "name": item.name, "color": item.color, "sort_order": item.sort_order} for item in labels]


@router.post("/{dataset_id}/labels")
def create_label_endpoint(
    dataset_id: int,
    payload: LabelCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    require_dataset_access(dataset_id, user, db)
    try:
        label = create_label(db, dataset_id, payload, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Label name already exists") from exc
    return {"id": label.id, "name": label.name, "color": label.color, "sort_order": label.sort_order}


@router.post("/{dataset_id}/import-archive")
async def import_archive(
    dataset_id: int,
    archive: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    dataset = require_dataset_access(dataset_id, user, db)
    suffix = Path(archive.filename or "").suffix.lower()
    if suffix != ".zip":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only .zip dataset archives are supported")
    target = settings.resolved_storage_root / "tmp" / "imports" / f"dataset_{dataset_id}_{uuid4().hex}{suffix}"
    try:
        saved = await save_uploaded_archive(archive, target)
        report = validate_zip_archive(saved)
    except DatasetImportError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    dataset_import = DatasetImport(
        dataset_id=dataset_id,
        archive_path=str(Path(saved).resolve()),
        status="validated",
        report_json=report,
        created_by=user.id,
    )
    db.add(dataset_import)
    db.commit()
    db.refresh(dataset_import)
    try:
        import_summary = import_platform_archive(
            db=db,
            dataset=dataset,
            dataset_import=dataset_import,
            archive_path=Path(saved),
            report=report,
            storage_root=settings.resolved_storage_root,
            user_id=user.id,
        )
    except DatasetImportError as exc:
        db.rollback()
        dataset_import.status = "failed"
        report["import_error"] = str(exc)
        dataset_import.report_json = report
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    report["import_summary"] = import_summary
    dataset_import.status = "imported" if import_summary.get("imported") else "validated"
    dataset_import.report_json = report
    db.commit()
    db.refresh(dataset_import)
    return {"import_id": dataset_import.id, "status": dataset_import.status, "report": report, "import_summary": import_summary}


@router.get("/imports/{import_id}")
def get_dataset_import(import_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    row = db.get(DatasetImport, import_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Import not found")
    require_dataset_access(row.dataset_id, user, db)
    return {"id": row.id, "dataset_id": row.dataset_id, "status": row.status, "report": row.report_json}
