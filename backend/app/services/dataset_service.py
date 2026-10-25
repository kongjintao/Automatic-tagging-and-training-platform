from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import (
    Annotation,
    Dataset,
    DatasetImport,
    DatasetVersion,
    Image,
    Label,
    ModelVersion,
    Project,
    TrainingJob,
    TrainingMetric,
)
from app.schemas import DatasetCreate, LabelCreate


DEFAULT_LABELS = [
    ("目标 A", "#00d9ff"),
    ("目标 B", "#00d084"),
    ("目标 C", "#ffb020"),
    ("背景", "#8f98a8"),
    ("其他", "#ff6b35"),
]

SUPPORTED_TASK_TYPES = {"detection", "segmentation", "instance_segmentation", "classification", "pose", "obb"}
ACTIVE_TRAINING_STATUSES = {"queued", "running"}


class DatasetDeleteError(ValueError):
    pass


def create_dataset(db: Session, payload: DatasetCreate, user_id: int) -> Dataset:
    if payload.task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError(f"task_type must be one of: {', '.join(sorted(SUPPORTED_TASK_TYPES))}")
    if db.get(Project, payload.project_id) is None:
        raise ValueError("Project not found")

    dataset = Dataset(
        project_id=payload.project_id,
        name=payload.name,
        task_type=payload.task_type,
        created_by=user_id,
    )
    db.add(dataset)
    db.flush()
    db.add_all(
        [
            Label(
                dataset_id=dataset.id,
                name=name,
                color=color,
                sort_order=index,
                created_by=user_id,
            )
            for index, (name, color) in enumerate(DEFAULT_LABELS)
        ]
    )
    db.commit()
    db.refresh(dataset)
    return dataset


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _remove_storage_path(path: Path, storage_root: Path) -> str | None:
    resolved = path.resolve()
    root = storage_root.resolve()
    if resolved == root or not _is_within_root(resolved, root) or not resolved.exists():
        return None
    try:
        if resolved.is_dir():
            shutil.rmtree(resolved)
            return None
        resolved.unlink()
    except OSError as exc:
        return f"{resolved}: {exc}"
    return None


def _collect_path(value: str | None, paths: set[Path]) -> None:
    if value:
        paths.add(Path(value))


def delete_dataset(db: Session, dataset_id: int, storage_root: Path) -> dict:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise DatasetDeleteError("Dataset not found")

    version_ids = list(db.scalars(select(DatasetVersion.id).where(DatasetVersion.dataset_id == dataset_id)))
    job_ids: list[int] = []
    if version_ids:
        job_ids = list(db.scalars(select(TrainingJob.id).where(TrainingJob.dataset_version_id.in_(version_ids))))
        active_count = (
            db.query(TrainingJob)
            .filter(TrainingJob.id.in_(job_ids), TrainingJob.status.in_(ACTIVE_TRAINING_STATUSES))
            .count()
        )
        if active_count:
            raise DatasetDeleteError("Dataset has queued or running training jobs")

    image_ids = list(db.scalars(select(Image.id).where(Image.dataset_id == dataset_id)))
    storage_paths: set[Path] = set()

    for image_path in db.scalars(select(Image.file_path).where(Image.dataset_id == dataset_id)):
        _collect_path(image_path, storage_paths)
    for archive_path in db.scalars(select(DatasetImport.archive_path).where(DatasetImport.dataset_id == dataset_id)):
        _collect_path(archive_path, storage_paths)
    for export_path in db.scalars(select(DatasetVersion.export_path).where(DatasetVersion.dataset_id == dataset_id)):
        _collect_path(export_path, storage_paths)

    model_count = 0
    metric_count = 0
    if job_ids:
        for model_path, onnx_path in db.query(ModelVersion.model_path, ModelVersion.onnx_path).filter(
            ModelVersion.training_job_id.in_(job_ids)
        ):
            _collect_path(model_path, storage_paths)
            _collect_path(onnx_path, storage_paths)
        for work_dir, log_path in db.query(TrainingJob.work_dir, TrainingJob.log_path).filter(TrainingJob.id.in_(job_ids)):
            _collect_path(work_dir, storage_paths)
            _collect_path(log_path, storage_paths)

        model_count = db.query(ModelVersion).filter(ModelVersion.training_job_id.in_(job_ids)).count()
        metric_count = db.query(TrainingMetric).filter(TrainingMetric.training_job_id.in_(job_ids)).count()
        db.execute(delete(ModelVersion).where(ModelVersion.training_job_id.in_(job_ids)))
        db.execute(delete(TrainingMetric).where(TrainingMetric.training_job_id.in_(job_ids)))
        db.execute(delete(TrainingJob).where(TrainingJob.id.in_(job_ids)))

    annotation_count = 0
    if image_ids:
        annotation_count = db.query(Annotation).filter(Annotation.image_id.in_(image_ids)).count()
        db.execute(delete(Annotation).where(Annotation.image_id.in_(image_ids)))

    image_count = db.query(Image).filter(Image.dataset_id == dataset_id).count()
    label_count = db.query(Label).filter(Label.dataset_id == dataset_id).count()
    import_count = db.query(DatasetImport).filter(DatasetImport.dataset_id == dataset_id).count()
    version_count = db.query(DatasetVersion).filter(DatasetVersion.dataset_id == dataset_id).count()

    db.execute(delete(Image).where(Image.dataset_id == dataset_id))
    db.execute(delete(Label).where(Label.dataset_id == dataset_id))
    db.execute(delete(DatasetImport).where(DatasetImport.dataset_id == dataset_id))
    db.execute(delete(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id))
    db.delete(dataset)
    db.commit()

    upload_dir = storage_root / "uploads" / f"dataset_{dataset_id}"
    storage_paths.add(upload_dir)
    storage_errors = []
    for path in sorted(storage_paths, key=lambda item: len(item.parts), reverse=True):
        storage_error = _remove_storage_path(path, storage_root)
        if storage_error:
            storage_errors.append(storage_error)

    return {
        "dataset_id": dataset_id,
        "deleted_images": image_count,
        "deleted_labels": label_count,
        "deleted_annotations": annotation_count,
        "deleted_imports": import_count,
        "deleted_versions": version_count,
        "deleted_training_jobs": len(job_ids),
        "deleted_training_metrics": metric_count,
        "deleted_models": model_count,
        "storage_errors": storage_errors,
    }


def delete_image(db: Session, image: Image, storage_root: Path) -> dict:
    dataset = db.get(Dataset, image.dataset_id)
    if dataset is None:
        raise DatasetDeleteError("Dataset not found")

    annotations = db.query(Annotation).filter(Annotation.image_id == image.id).all()
    annotation_count = len(annotations)
    image_path = Path(image.file_path)
    image_id = image.id
    dataset_id = image.dataset_id
    storage_paths = {image_path}
    for annotation in annotations:
        if annotation.type == "mask":
            mask_path = (annotation.geometry_json or {}).get("mask_path")
            _collect_path(mask_path, storage_paths)

    db.execute(delete(Annotation).where(Annotation.image_id == image.id))
    db.delete(image)
    db.flush()
    dataset.image_count = db.query(Image).filter(Image.dataset_id == dataset_id).count()
    db.commit()

    storage_errors = []
    for path in sorted(storage_paths, key=lambda item: len(item.parts), reverse=True):
        storage_error = _remove_storage_path(path, storage_root)
        if storage_error:
            storage_errors.append(storage_error)

    return {
        "image_id": image_id,
        "dataset_id": dataset_id,
        "deleted_annotations": annotation_count,
        "image_count": dataset.image_count,
        "storage_errors": storage_errors,
    }


def list_dataset_images(db: Session, dataset_id: int) -> list[Image]:
    return list(db.scalars(select(Image).where(Image.dataset_id == dataset_id).order_by(Image.id)))


def create_label(db: Session, dataset_id: int, payload: LabelCreate, user_id: int) -> Label:
    if db.get(Dataset, dataset_id) is None:
        raise ValueError("Dataset not found")
    label = Label(
        dataset_id=dataset_id,
        name=payload.name,
        color=payload.color,
        sort_order=payload.sort_order,
        created_by=user_id,
    )
    db.add(label)
    db.commit()
    db.refresh(label)
    return label


def get_dataset_summary(db: Session, dataset_id: int) -> dict:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise ValueError("Dataset not found")
    image_count = db.query(Image).filter(Image.dataset_id == dataset_id).count()
    label_count = db.query(Label).filter(Label.dataset_id == dataset_id).count()
    annotation_count = (
        db.query(Annotation)
        .join(Image, Annotation.image_id == Image.id)
        .filter(Image.dataset_id == dataset_id)
        .count()
    )
    return {
        "dataset_id": dataset_id,
        "name": dataset.name,
        "task_type": dataset.task_type,
        "image_count": image_count,
        "label_count": label_count,
        "annotation_count": annotation_count,
    }
