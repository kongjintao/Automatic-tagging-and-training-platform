from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from PIL import Image as PillowImage
from PIL import ImageDraw
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Annotation, Dataset, DatasetVersion, Image, Label, TrainingJob
from app.schemas import DatasetVersionCreate


class DatasetExportError(ValueError):
    pass


EXPORT_FORMAT_TASKS = {
    "yolo": {"detection"},
    "yolo_seg": {"instance_segmentation"},
    "yolo_classify": {"classification"},
    "yolo_pose": {"pose"},
    "yolo_obb": {"obb"},
    "unet_mask": {"segmentation"},
}


def _ensure_child_path(path: Path, parent: Path) -> None:
    resolved_path = path.resolve()
    resolved_parent = parent.resolve()
    if resolved_parent not in resolved_path.parents and resolved_path != resolved_parent:
        raise DatasetExportError(f"Unsafe export path: {resolved_path}")


def _safe_export_filename(image: Image) -> str:
    suffix = Path(image.filename or image.original_filename).suffix.lower()
    if not suffix:
        suffix = Path(image.original_filename).suffix.lower() or ".jpg"
    return f"image_{image.id}{suffix}"


def _safe_class_dir(class_id: int, name: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z._-]+", "_", name.strip()).strip("_") or "class"
    return f"{class_id}_{slug}"


def _split_images(images: list[Image], train_ratio: float, val_ratio: float, test_ratio: float) -> dict[int, str]:
    if not images:
        raise DatasetExportError("Dataset contains no images")

    total_ratio = train_ratio + val_ratio + test_ratio
    normalized_train = train_ratio / total_ratio
    normalized_val = val_ratio / total_ratio

    total = len(images)
    train_count = round(total * normalized_train)
    val_count = round(total * normalized_val)

    if total >= 2 and train_ratio > 0 and train_count == 0:
        train_count = 1
    if total >= 2 and val_ratio > 0 and val_count == 0:
        val_count = 1
    if train_count + val_count > total:
        overflow = train_count + val_count - total
        train_count = max(1, train_count - overflow)

    result: dict[int, str] = {}
    for index, image in enumerate(images):
        if index < train_count:
            split = "train"
        elif index < train_count + val_count:
            split = "val"
        else:
            split = "test" if test_ratio > 0 else "val"
        result[image.id] = split
    return result


def _normalize_bbox(annotation: Annotation, image: Image) -> tuple[float, float, float, float]:
    geometry = annotation.geometry_json or {}
    try:
        x = float(geometry["x"])
        y = float(geometry["y"])
        width = float(geometry["width"])
        height = float(geometry["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetExportError(f"Invalid bbox geometry for annotation {annotation.id}") from exc

    if width <= 0 or height <= 0:
        raise DatasetExportError(f"Annotation {annotation.id} has non-positive bbox size")
    if x < 0 or y < 0 or x + width > image.width or y + height > image.height:
        raise DatasetExportError(f"Annotation {annotation.id} is outside image {image.id}")

    x_center = (x + width / 2) / image.width
    y_center = (y + height / 2) / image.height
    normalized_width = width / image.width
    normalized_height = height / image.height
    return x_center, y_center, normalized_width, normalized_height


def _bbox_corner_points(annotation: Annotation, image: Image) -> list[tuple[float, float]]:
    geometry = annotation.geometry_json or {}
    try:
        x = float(geometry["x"])
        y = float(geometry["y"])
        width = float(geometry["width"])
        height = float(geometry["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DatasetExportError(f"Invalid bbox geometry for annotation {annotation.id}") from exc
    if width <= 0 or height <= 0:
        raise DatasetExportError(f"Annotation {annotation.id} has non-positive bbox size")
    points = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    for px, py in points:
        if px < 0 or py < 0 or px > image.width or py > image.height:
            raise DatasetExportError(f"Annotation {annotation.id} is outside image {image.id}")
    return points


def _polygon_points(annotation: Annotation, image: Image) -> list[tuple[float, float]]:
    points = (annotation.geometry_json or {}).get("points")
    if not isinstance(points, list) or len(points) < 3:
        raise DatasetExportError(f"Annotation {annotation.id} has invalid polygon geometry")
    result = []
    for point in points:
        try:
            px = float(point["x"])
            py = float(point["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetExportError(f"Annotation {annotation.id} has invalid polygon point") from exc
        if px < 0 or py < 0 or px > image.width or py > image.height:
            raise DatasetExportError(f"Annotation {annotation.id} is outside image {image.id}")
        result.append((px, py))
    return result


def _normalized_points(points: list[tuple[float, float]], image: Image) -> list[float]:
    result: list[float] = []
    for x, y in points:
        result.extend([x / image.width, y / image.height])
    return result


def _ordered_labels(db: Session, dataset_id: int) -> list[Label]:
    return list(db.scalars(select(Label).where(Label.dataset_id == dataset_id).order_by(Label.sort_order, Label.id)))


def _dataset_annotations(db: Session, dataset_id: int) -> list[Annotation]:
    return list(
        db.scalars(
            select(Annotation)
            .join(Image, Annotation.image_id == Image.id)
            .where(Image.dataset_id == dataset_id)
            .order_by(Annotation.image_id, Annotation.id)
        )
    )


def _effective_labels(labels: list[Label], used_label_ids: set[int], source: str) -> list[Label]:
    label_by_id = {label.id: label for label in labels}
    unknown = sorted(used_label_ids - set(label_by_id))
    if unknown:
        raise DatasetExportError(f"{source} references labels outside this dataset: {unknown[:5]}")
    result = [label for label in labels if label.id in used_label_ids]
    if not result:
        raise DatasetExportError(f"No labeled samples found for {source}; assign labels before exporting")
    return result


def _build_class_map(labels: list[Label], start_index: int = 0, include_background: bool = False) -> dict:
    classes = [
        {
            "label_id": label.id,
            "label_name": label.name,
            "class_id": index + start_index,
            "color": label.color,
        }
        for index, label in enumerate(labels)
    ]
    class_map = {"policy": "actual_annotations", "classes": classes}
    if include_background:
        class_map["background"] = {"class_id": 0, "label_name": "background"}
    return class_map


def _write_dataset_yaml(
    *,
    export_dir: Path,
    labels: list[Label],
    has_test: bool,
    class_map: dict,
    export_format: str,
    extra: dict | None = None,
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    dataset_yaml = {
        "path": str(export_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(labels),
        "names": {idx: label.name for idx, label in enumerate(labels)},
        "class_map": class_map,
        "export_format": export_format,
    }
    if has_test:
        dataset_yaml["test"] = "images/test"
    if extra:
        dataset_yaml.update(extra)
    output = export_dir / "dataset.yaml"
    output.write_text(yaml.safe_dump(dataset_yaml, allow_unicode=True), encoding="utf-8")
    return output


def _prepare_export_dir(dataset_id: int, version_id: int) -> Path:
    settings = get_settings()
    storage_root = settings.resolved_storage_root
    export_dir = storage_root / "exports" / f"dataset_{dataset_id}" / f"version_{version_id}"
    _ensure_child_path(export_dir, storage_root / "exports")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    return export_dir


def _copy_image(image: Image, target: Path) -> str:
    source = Path(image.file_path)
    if not source.exists():
        raise DatasetExportError(f"Image file is missing: {image.file_path}")
    target.mkdir(parents=True, exist_ok=True)
    export_name = _safe_export_filename(image)
    shutil.copy2(source, target / export_name)
    return export_name


def create_dataset_version(db: Session, dataset_id: int, payload: DatasetVersionCreate, user_id: int) -> DatasetVersion:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if payload.export_format not in EXPORT_FORMAT_TASKS:
        formats = ", ".join(sorted(EXPORT_FORMAT_TASKS))
        raise DatasetExportError(f"export_format must be one of: {formats}")
    if dataset.task_type not in EXPORT_FORMAT_TASKS[payload.export_format]:
        raise DatasetExportError(f"{payload.export_format} is not compatible with {dataset.task_type} datasets")

    version = DatasetVersion(
        dataset_id=dataset_id,
        name=payload.name,
        task_type=dataset.task_type,
        export_format=payload.export_format,
        train_ratio=payload.train_ratio,
        val_ratio=payload.val_ratio,
        test_ratio=payload.test_ratio,
        created_by=user_id,
    )
    db.add(version)
    db.commit()
    db.refresh(version)

    exporter = {
        "yolo": export_yolo_dataset_version,
        "yolo_seg": export_yolo_segmentation_dataset_version,
        "yolo_classify": export_yolo_classification_dataset_version,
        "yolo_pose": export_yolo_pose_dataset_version,
        "yolo_obb": export_yolo_obb_dataset_version,
        "unet_mask": export_unet_mask_dataset_version,
    }[payload.export_format]
    exporter(db, version)
    db.refresh(version)
    return version


def list_dataset_versions(db: Session, dataset_id: int) -> list[DatasetVersion]:
    return list(
        db.scalars(
            select(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id).order_by(DatasetVersion.id.desc())
        )
    )


def delete_dataset_version(db: Session, version: DatasetVersion) -> dict:
    training_job_count = db.query(TrainingJob).filter(TrainingJob.dataset_version_id == version.id).count()
    if training_job_count:
        raise DatasetExportError("Dataset version is used by training jobs and cannot be deleted")

    settings = get_settings()
    storage_root = settings.resolved_storage_root
    export_path = Path(version.export_path) if version.export_path else None
    deleted_path = str(export_path) if export_path else None

    if export_path and export_path.exists():
        _ensure_child_path(export_path, storage_root / "exports")
        if export_path.is_dir():
            shutil.rmtree(export_path)
        else:
            export_path.unlink()

    version_id = version.id
    db.delete(version)
    db.commit()
    return {"id": version_id, "deleted": True, "deleted_path": deleted_path}


def export_yolo_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "detection":
        raise DatasetExportError("YOLO detection export only supports detection datasets")

    images = list(db.scalars(select(Image).where(Image.dataset_id == dataset.id).order_by(Image.id)))
    labels = _ordered_labels(db, dataset.id)
    annotations = [annotation for annotation in _dataset_annotations(db, dataset.id) if annotation.type == "bbox"]
    effective_labels = _effective_labels(labels, {annotation.label_id for annotation in annotations}, "detection annotations")
    label_index = {label.id: index for index, label in enumerate(effective_labels)}
    annotations_by_image_id: dict[int, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image_id.setdefault(annotation.image_id, []).append(annotation)

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    image_by_id = {image.id: image for image in images}
    exported_annotation_count = 0
    for image in images:
        split = split_by_image_id[image.id]
        export_name = _copy_image(image, export_dir / "images" / split)
        label_lines = []
        for annotation in annotations_by_image_id.get(image.id, []):
            if annotation.label_id not in label_index:
                continue
            x_center, y_center, width, height = _normalize_bbox(annotation, image_by_id[annotation.image_id])
            label_lines.append(
                f"{label_index[annotation.label_id]} {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}"
            )
            exported_annotation_count += 1
        (export_dir / "labels" / split / f"{Path(export_name).stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )

    class_map = _build_class_map(effective_labels)
    _write_dataset_yaml(
        export_dir=export_dir,
        labels=effective_labels,
        has_test=version.test_ratio > 0,
        class_map=class_map,
        export_format="yolo",
    )
    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = exported_annotation_count
    version.class_map_json = class_map
    db.commit()
    return version


def export_yolo_segmentation_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "instance_segmentation":
        raise DatasetExportError("YOLO segmentation export only supports instance_segmentation datasets")

    images = list(db.scalars(select(Image).where(Image.dataset_id == dataset.id).order_by(Image.id)))
    labels = _ordered_labels(db, dataset.id)
    annotations = [
        annotation for annotation in _dataset_annotations(db, dataset.id) if annotation.type in {"bbox", "polygon"}
    ]
    effective_labels = _effective_labels(labels, {annotation.label_id for annotation in annotations}, "segmentation annotations")
    label_index = {label.id: index for index, label in enumerate(effective_labels)}
    annotations_by_image_id: dict[int, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image_id.setdefault(annotation.image_id, []).append(annotation)

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    exported_annotation_count = 0
    for image in images:
        split = split_by_image_id[image.id]
        export_name = _copy_image(image, export_dir / "images" / split)
        label_lines = []
        for annotation in annotations_by_image_id.get(image.id, []):
            if annotation.label_id not in label_index:
                continue
            points = _polygon_points(annotation, image) if annotation.type == "polygon" else _bbox_corner_points(annotation, image)
            normalized = " ".join(f"{value:.8f}" for value in _normalized_points(points, image))
            label_lines.append(f"{label_index[annotation.label_id]} {normalized}")
            exported_annotation_count += 1
        (export_dir / "labels" / split / f"{Path(export_name).stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )

    class_map = _build_class_map(effective_labels)
    _write_dataset_yaml(
        export_dir=export_dir,
        labels=effective_labels,
        has_test=version.test_ratio > 0,
        class_map=class_map,
        export_format="yolo_seg",
    )
    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = exported_annotation_count
    version.class_map_json = class_map
    db.commit()
    return version


def export_yolo_obb_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "obb":
        raise DatasetExportError("YOLO OBB export only supports obb datasets")

    images = list(db.scalars(select(Image).where(Image.dataset_id == dataset.id).order_by(Image.id)))
    labels = _ordered_labels(db, dataset.id)
    annotations = [
        annotation for annotation in _dataset_annotations(db, dataset.id) if annotation.type in {"bbox", "polygon"}
    ]
    effective_labels = _effective_labels(labels, {annotation.label_id for annotation in annotations}, "OBB annotations")
    label_index = {label.id: index for index, label in enumerate(effective_labels)}
    annotations_by_image_id: dict[int, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image_id.setdefault(annotation.image_id, []).append(annotation)

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    exported_annotation_count = 0
    for image in images:
        split = split_by_image_id[image.id]
        export_name = _copy_image(image, export_dir / "images" / split)
        label_lines = []
        for annotation in annotations_by_image_id.get(image.id, []):
            if annotation.label_id not in label_index:
                continue
            if annotation.type == "polygon":
                points = _polygon_points(annotation, image)
                if len(points) < 4:
                    raise DatasetExportError(f"Annotation {annotation.id} needs at least 4 points for OBB export")
                points = points[:4]
            else:
                points = _bbox_corner_points(annotation, image)
            normalized = " ".join(f"{value:.8f}" for value in _normalized_points(points, image))
            label_lines.append(f"{label_index[annotation.label_id]} {normalized}")
            exported_annotation_count += 1
        (export_dir / "labels" / split / f"{Path(export_name).stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )

    class_map = _build_class_map(effective_labels)
    _write_dataset_yaml(
        export_dir=export_dir,
        labels=effective_labels,
        has_test=version.test_ratio > 0,
        class_map=class_map,
        export_format="yolo_obb",
    )
    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = exported_annotation_count
    version.class_map_json = class_map
    db.commit()
    return version


def export_yolo_pose_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "pose":
        raise DatasetExportError("YOLO pose export only supports pose datasets")

    images = list(db.scalars(select(Image).where(Image.dataset_id == dataset.id).order_by(Image.id)))
    labels = _ordered_labels(db, dataset.id)
    annotations = [
        annotation
        for annotation in _dataset_annotations(db, dataset.id)
        if isinstance((annotation.geometry_json or {}).get("keypoints"), list)
    ]
    effective_labels = _effective_labels(labels, {annotation.label_id for annotation in annotations}, "pose annotations")
    label_index = {label.id: index for index, label in enumerate(effective_labels)}
    annotations_by_image_id: dict[int, list[Annotation]] = {}
    keypoint_count: int | None = None
    for annotation in annotations:
        count = len((annotation.geometry_json or {}).get("keypoints") or [])
        if keypoint_count is None:
            keypoint_count = count
        if count != keypoint_count:
            raise DatasetExportError("All pose annotations must have the same keypoint count")
        annotations_by_image_id.setdefault(annotation.image_id, []).append(annotation)
    if not keypoint_count:
        raise DatasetExportError("Pose export requires keypoint annotations; the current UI does not create them yet")

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    exported_annotation_count = 0
    for image in images:
        split = split_by_image_id[image.id]
        export_name = _copy_image(image, export_dir / "images" / split)
        label_lines = []
        for annotation in annotations_by_image_id.get(image.id, []):
            if annotation.label_id not in label_index:
                continue
            bbox = _normalize_bbox(annotation, image)
            keypoint_values = []
            for keypoint in (annotation.geometry_json or {}).get("keypoints") or []:
                keypoint_values.extend(
                    [
                        float(keypoint["x"]) / image.width,
                        float(keypoint["y"]) / image.height,
                        float(keypoint.get("visible", 2)),
                    ]
                )
            normalized = " ".join(f"{value:.8f}" for value in [*bbox, *keypoint_values])
            label_lines.append(f"{label_index[annotation.label_id]} {normalized}")
            exported_annotation_count += 1
        (export_dir / "labels" / split / f"{Path(export_name).stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )

    class_map = _build_class_map(effective_labels)
    _write_dataset_yaml(
        export_dir=export_dir,
        labels=effective_labels,
        has_test=version.test_ratio > 0,
        class_map=class_map,
        export_format="yolo_pose",
        extra={"kpt_shape": [keypoint_count, 3]},
    )
    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = exported_annotation_count
    version.class_map_json = class_map
    db.commit()
    return version


def export_yolo_classification_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "classification":
        raise DatasetExportError("YOLO classification export only supports classification datasets")

    labels = _ordered_labels(db, dataset.id)
    images = list(
        db.scalars(
            select(Image)
            .where(Image.dataset_id == dataset.id)
            .where(Image.classification_label_id.is_not(None))
            .order_by(Image.id)
        )
    )
    effective_labels = _effective_labels(
        labels,
        {image.classification_label_id for image in images if image.classification_label_id is not None},
        "classification labels",
    )
    label_index = {label.id: index for index, label in enumerate(effective_labels)}
    class_dirs = {label.id: _safe_class_dir(index, label.name) for index, label in enumerate(effective_labels)}
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        for dirname in class_dirs.values():
            (export_dir / split / dirname).mkdir(parents=True, exist_ok=True)

    for image in images:
        if image.classification_label_id not in label_index:
            continue
        split = split_by_image_id[image.id]
        _copy_image(image, export_dir / split / class_dirs[image.classification_label_id])

    class_map = _build_class_map(effective_labels)
    dataset_yaml = {
        "path": str(export_dir.resolve()),
        "train": "train",
        "val": "val",
        "nc": len(effective_labels),
        "names": {idx: label.name for idx, label in enumerate(effective_labels)},
        "class_dirs": {label_index[label.id]: class_dirs[label.id] for label in effective_labels},
        "class_map": class_map,
        "export_format": "yolo_classify",
    }
    if version.test_ratio > 0:
        dataset_yaml["test"] = "test"
    (export_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, allow_unicode=True), encoding="utf-8")

    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = len(images)
    version.class_map_json = class_map
    db.commit()
    return version


def _draw_annotation_mask(
    draw: ImageDraw.ImageDraw,
    annotation: Annotation,
    fill_value: int,
    image: Image,
) -> bool:
    geometry = annotation.geometry_json or {}
    if annotation.type == "polygon":
        points = geometry.get("points")
        if not isinstance(points, list) or len(points) < 3:
            return False
        polygon = []
        for point in points:
            try:
                polygon.append((float(point["x"]), float(point["y"])))
            except (KeyError, TypeError, ValueError):
                return False
        draw.polygon(polygon, fill=fill_value)
        return True

    if annotation.type == "bbox":
        try:
            x = float(geometry["x"])
            y = float(geometry["y"])
            width = float(geometry["width"])
            height = float(geometry["height"])
        except (KeyError, TypeError, ValueError):
            return False
        if width <= 0 or height <= 0:
            return False
        x1 = max(0, min(image.width, x))
        y1 = max(0, min(image.height, y))
        x2 = max(0, min(image.width, x + width))
        y2 = max(0, min(image.height, y + height))
        draw.rectangle([x1, y1, x2, y2], fill=fill_value)
        return True

    return False


def _mask_path_from_annotation(annotation: Annotation) -> Path:
    mask_path = (annotation.geometry_json or {}).get("mask_path")
    if not isinstance(mask_path, str) or not mask_path.strip():
        raise DatasetExportError(f"Mask annotation {annotation.id} is missing mask_path")
    source = Path(mask_path)
    _ensure_child_path(source, get_settings().resolved_storage_root)
    if not source.exists():
        raise DatasetExportError(f"Mask file is missing for annotation {annotation.id}: {source}")
    return source


def _paste_file_mask(
    target: PillowImage.Image,
    annotation: Annotation,
    fill_value: int,
    image: Image,
) -> bool:
    source_path = _mask_path_from_annotation(annotation)
    with PillowImage.open(source_path) as source:
        source_mask = source.convert("L")
        if source_mask.size != (image.width, image.height):
            raise DatasetExportError(
                f"Mask annotation {annotation.id} size {source_mask.size} does not match image {image.id} "
                f"size {(image.width, image.height)}"
            )
        alpha = source_mask.point(lambda value: 255 if value > 0 else 0)
        target.paste(fill_value, mask=alpha)
    return True


def export_unet_mask_dataset_version(db: Session, version: DatasetVersion) -> DatasetVersion:
    dataset = db.get(Dataset, version.dataset_id)
    if dataset is None:
        raise DatasetExportError("Dataset not found")
    if dataset.task_type != "segmentation":
        raise DatasetExportError("U-Net mask export only supports segmentation datasets")

    images = list(db.scalars(select(Image).where(Image.dataset_id == dataset.id).order_by(Image.id)))
    labels = _ordered_labels(db, dataset.id)
    annotations = [
        annotation for annotation in _dataset_annotations(db, dataset.id) if annotation.type in {"bbox", "polygon", "mask"}
    ]
    effective_labels = _effective_labels(labels, {annotation.label_id for annotation in annotations}, "mask annotations")
    label_index = {label.id: index + 1 for index, label in enumerate(effective_labels)}
    split_by_image_id = _split_images(images, version.train_ratio, version.val_ratio, version.test_ratio)

    export_dir = _prepare_export_dir(dataset.id, version.id)
    for split in {"train", "val", "test"}:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "masks" / split).mkdir(parents=True, exist_ok=True)

    annotations_by_image_id: dict[int, list[Annotation]] = {}
    for annotation in annotations:
        annotations_by_image_id.setdefault(annotation.image_id, []).append(annotation)

    exported_annotation_count = 0
    for image in images:
        split = split_by_image_id[image.id]
        export_name = _copy_image(image, export_dir / "images" / split)
        mask = PillowImage.new("L", (image.width, image.height), 0)
        draw = ImageDraw.Draw(mask)
        for annotation in annotations_by_image_id.get(image.id, []):
            if annotation.label_id not in label_index:
                continue
            if annotation.type == "mask":
                did_export = _paste_file_mask(mask, annotation, label_index[annotation.label_id], image)
            else:
                did_export = _draw_annotation_mask(draw, annotation, label_index[annotation.label_id], image)
            if did_export:
                exported_annotation_count += 1
        mask.save(export_dir / "masks" / split / f"{Path(export_name).stem}.png")

    names = {0: "background"}
    names.update({index + 1: label.name for index, label in enumerate(effective_labels)})
    class_map = _build_class_map(effective_labels, start_index=1, include_background=True)
    dataset_yaml = {
        "path": str(export_dir.resolve()),
        "train_images": "images/train",
        "train_masks": "masks/train",
        "val_images": "images/val",
        "val_masks": "masks/val",
        "num_classes": len(names),
        "names": names,
        "class_map": class_map,
        "export_format": "unet_mask",
    }
    if version.test_ratio > 0:
        dataset_yaml["test_images"] = "images/test"
        dataset_yaml["test_masks"] = "masks/test"
    (export_dir / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, allow_unicode=True), encoding="utf-8")

    version.export_path = str(export_dir.resolve())
    version.image_count = len(images)
    version.annotation_count = exported_annotation_count
    version.class_map_json = class_map
    db.commit()
    return version
