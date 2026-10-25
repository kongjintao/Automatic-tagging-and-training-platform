from __future__ import annotations

from io import BytesIO
import json
import shutil
import zipfile
from pathlib import Path

from fastapi import UploadFile
from PIL import Image as PillowImage
from sqlalchemy import select
from sqlalchemy.orm import Session
import yaml

from app.db.models import Annotation, Dataset, DatasetImport, DatasetVersion, Image, Label

ALLOWED_ARCHIVE_SUFFIXES = {".zip"}
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_ARCHIVE_SIZE_BYTES = 2 * 1024 * 1024 * 1024
MAX_ARCHIVE_FILES = 50000


class DatasetImportError(ValueError):
    pass


def _is_safe_relative_path(path: str) -> bool:
    normalized = Path(path)
    return not normalized.is_absolute() and ".." not in normalized.parts


def validate_zip_archive(archive_path: Path) -> dict:
    if archive_path.suffix.lower() not in ALLOWED_ARCHIVE_SUFFIXES:
        raise DatasetImportError("Only .zip dataset archives are supported")
    if archive_path.stat().st_size > MAX_ARCHIVE_SIZE_BYTES:
        raise DatasetImportError("Dataset archive is too large")

    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) > MAX_ARCHIVE_FILES:
            raise DatasetImportError("Dataset archive contains too many files")
        unsafe = [name for name in names if not _is_safe_relative_path(name)]
        if unsafe:
            raise DatasetImportError(f"Unsafe paths found: {unsafe[:3]}")

        has_manifest = "manifest.json" in names
        has_dataset_yaml = "dataset.yaml" in names
        if not has_manifest and not has_dataset_yaml:
            raise DatasetImportError("Archive root must contain manifest.json or dataset.yaml")

        image_files = [name for name in names if Path(name).suffix.lower() in ALLOWED_IMAGE_SUFFIXES]
        if not image_files:
            raise DatasetImportError("Archive contains no supported image files")

        report = {
            "format": "platform-json" if has_manifest else "yolo",
            "file_count": len(names),
            "image_count": len(image_files),
            "warnings": [],
        }
        if has_manifest:
            manifest_raw = archive.read("manifest.json").decode("utf-8")
            report["manifest"] = json.loads(manifest_raw)
            manifest_images = report["manifest"].get("images")
            if isinstance(manifest_images, list):
                report["sample_count"] = len(manifest_images)
                report["asset_image_count"] = len(image_files)
        return report


async def save_uploaded_archive(upload: UploadFile, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with target_path.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_ARCHIVE_SIZE_BYTES:
                raise DatasetImportError("Dataset archive is too large")
            output.write(chunk)
    return target_path


def _archive_member_bytes(archive: zipfile.ZipFile, member_name: str) -> bytes:
    if not _is_safe_relative_path(member_name):
        raise DatasetImportError(f"Unsafe path in manifest: {member_name}")
    try:
        return archive.read(member_name)
    except KeyError as exc:
        raise DatasetImportError(f"Manifest references missing file: {member_name}") from exc


def _label_name_from_value(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, dict):
        name = value.get("name") or value.get("label")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _safe_output_name(member_name: str, fallback_suffix: str = ".jpg") -> str:
    name = Path(member_name).name
    stem = Path(name).stem.strip() or "image"
    suffix = Path(name).suffix.lower() or fallback_suffix
    safe_stem = "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in stem).strip("._")
    return f"{safe_stem or 'image'}{suffix}"


def _write_member(archive: zipfile.ZipFile, member_name: str, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = _archive_member_bytes(archive, member_name)
    output_path.write_bytes(content)
    return len(content)


def _write_binary_mask(archive: zipfile.ZipFile, member_name: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = _archive_member_bytes(archive, member_name)
    with PillowImage.open(BytesIO(content)) as mask:
        mask = mask.convert("L")
        mask = mask.point(lambda value: 1 if value > 0 else 0)
        mask.save(output_path)


def _build_import_class_map(labels: list[Label]) -> dict:
    return {
        "policy": "imported_manifest",
        "background": {"class_id": 0, "label_name": "background"},
        "classes": [
            {
                "label_id": label.id,
                "label_name": label.name,
                "class_id": index + 1,
                "color": label.color,
            }
            for index, label in enumerate(labels)
        ],
    }


def _create_or_update_labels(db: Session, dataset_id: int, manifest: dict, user_id: int) -> dict[str, Label]:
    existing = {
        label.name: label
        for label in db.scalars(select(Label).where(Label.dataset_id == dataset_id).order_by(Label.sort_order, Label.id))
    }
    labels = manifest.get("labels") or []
    for index, item in enumerate(labels):
        name = _label_name_from_value(item)
        if not name:
            continue
        color = "#00d9ff"
        sort_order = index
        if isinstance(item, dict):
            color = str(item.get("color") or color)
            sort_order = int(item.get("sort_order", index))
        if name in existing:
            existing[name].color = color
            existing[name].sort_order = sort_order
            continue
        label = Label(
            dataset_id=dataset_id,
            name=name,
            color=color,
            sort_order=sort_order,
            created_by=user_id,
        )
        db.add(label)
        db.flush()
        existing[name] = label
    return existing


def _annotation_label(annotation_payload: dict, label_by_name: dict[str, Label]) -> Label:
    name = _label_name_from_value(annotation_payload.get("label"))
    if not name:
        name = _label_name_from_value(annotation_payload.get("labels"))
    if not name or name not in label_by_name:
        raise DatasetImportError(f"Annotation references unknown label: {name}")
    return label_by_name[name]


def _image_label(image_payload: dict, label_by_name: dict[str, Label]) -> Label | None:
    for key in ("label", "classification_label"):
        name = _label_name_from_value(image_payload.get(key))
        if name:
            return label_by_name.get(name)
    labels = image_payload.get("labels")
    if isinstance(labels, list) and labels:
        name = _label_name_from_value(labels[0])
        return label_by_name.get(name) if name else None
    return None


def _write_import_dataset_yaml(export_dir: Path, labels: list[Label]) -> None:
    names = {0: "background"}
    names.update({index + 1: label.name for index, label in enumerate(labels)})
    payload = {
        "path": str(export_dir.resolve()),
        "train_images": "images/train",
        "train_masks": "masks/train",
        "val_images": "images/val",
        "val_masks": "masks/val",
        "num_classes": len(names),
        "names": names,
        "class_map": _build_import_class_map(labels),
        "export_format": "unet_mask",
        "source_format": "platform-json",
    }
    (export_dir / "dataset.yaml").write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")


def import_platform_archive(
    *,
    db: Session,
    dataset: Dataset,
    dataset_import: DatasetImport,
    archive_path: Path,
    report: dict,
    storage_root: Path,
    user_id: int,
) -> dict:
    manifest = report.get("manifest")
    if not isinstance(manifest, dict):
        return {"imported": False, "reason": "Archive has no platform manifest"}

    images_payload = manifest.get("images")
    if not isinstance(images_payload, list) or not images_payload:
        raise DatasetImportError("manifest.json must contain a non-empty images list")

    import_root = storage_root / "imports" / f"dataset_{dataset.id}" / f"import_{dataset_import.id}"
    upload_root = storage_root / "uploads" / f"dataset_{dataset.id}" / f"import_{dataset_import.id}"
    if import_root.exists():
        shutil.rmtree(import_root)
    if upload_root.exists():
        shutil.rmtree(upload_root)

    try:
        with zipfile.ZipFile(archive_path) as archive:
            label_by_name = _create_or_update_labels(db, dataset.id, manifest, user_id)
            label_names_in_manifest = [
                name
                for item in manifest.get("labels") or []
                if (name := _label_name_from_value(item)) and name in label_by_name
            ]
            effective_labels = [label_by_name[name] for name in label_names_in_manifest]

            imported_images = 0
            imported_annotations = 0
            imported_masks = 0
            split_counts: dict[str, int] = {}
            has_masks = False
            for index, item in enumerate(images_payload, start=1):
                if not isinstance(item, dict):
                    raise DatasetImportError(f"manifest.images[{index}] must be an object")
                member_name = item.get("file")
                if not isinstance(member_name, str) or not member_name:
                    raise DatasetImportError(f"manifest.images[{index}] is missing file")
                split = str(item.get("split") or "train").strip() or "train"
                if split not in {"train", "val", "test"}:
                    split = "train"

                output_name = _safe_output_name(member_name)
                upload_path = upload_root / "images" / split / output_name
                file_size = _write_member(archive, member_name, upload_path)
                with PillowImage.open(upload_path) as opened:
                    width, height = opened.size

                classification_label = _image_label(item, label_by_name)
                image_row = Image(
                    dataset_id=dataset.id,
                    filename=output_name,
                    original_filename=Path(member_name).name,
                    file_path=str(upload_path.resolve()),
                    width=width,
                    height=height,
                    file_size=file_size,
                    status="completed" if item.get("mask") or item.get("annotations") else "unannotated",
                    uploaded_by=user_id,
                    classification_label_id=classification_label.id if classification_label else None,
                )
                db.add(image_row)
                db.flush()

                version_image_path = import_root / "images" / split / output_name
                version_image_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(upload_path, version_image_path)

                mask_member = item.get("mask")
                if isinstance(mask_member, str) and mask_member:
                    mask_label = classification_label or (effective_labels[0] if effective_labels else None)
                    if mask_label is None:
                        raise DatasetImportError(f"Mask for {member_name} has no matching label")
                    mask_path = import_root / "masks" / split / f"{Path(output_name).stem}.png"
                    _write_binary_mask(archive, mask_member, mask_path)
                    db.add(
                        Annotation(
                            image_id=image_row.id,
                            label_id=mask_label.id,
                            type="mask",
                            geometry_json={
                                "type": "mask",
                                "mask_path": str(mask_path.resolve()),
                                "split": split,
                            },
                            created_by=user_id,
                        )
                    )
                    has_masks = True
                    imported_masks += 1
                    imported_annotations += 1

                annotations = item.get("annotations") or []
                if isinstance(annotations, list):
                    for annotation_payload in annotations:
                        if not isinstance(annotation_payload, dict):
                            continue
                        label = _annotation_label(annotation_payload, label_by_name)
                        geometry = annotation_payload.get("geometry") or annotation_payload.get("geometry_json")
                        if not isinstance(geometry, dict):
                            raise DatasetImportError(f"Annotation for {member_name} is missing geometry")
                        annotation_type = str(annotation_payload.get("type") or geometry.get("type") or "bbox")
                        db.add(
                            Annotation(
                                image_id=image_row.id,
                                label_id=label.id,
                                type=annotation_type,
                                geometry_json=geometry,
                                created_by=user_id,
                            )
                        )
                        imported_annotations += 1

                imported_images += 1
                split_counts[split] = split_counts.get(split, 0) + 1

            version_id = None
            if has_masks and dataset.task_type == "segmentation":
                if not effective_labels:
                    raise DatasetImportError("Segmentation mask import requires at least one label in manifest.json")
                _write_import_dataset_yaml(import_root, effective_labels)
                class_map = _build_import_class_map(effective_labels)
                version = DatasetVersion(
                    dataset_id=dataset.id,
                    name=f"import-{dataset_import.id}",
                    task_type=dataset.task_type,
                    export_format="unet_mask",
                    export_path=str(import_root.resolve()),
                    image_count=imported_images,
                    annotation_count=imported_masks,
                    train_ratio=split_counts.get("train", 0) / max(1, imported_images),
                    val_ratio=split_counts.get("val", 0) / max(1, imported_images),
                    test_ratio=split_counts.get("test", 0) / max(1, imported_images),
                    class_map_json=class_map,
                    created_by=user_id,
                )
                db.add(version)
                db.flush()
                version_id = version.id

            dataset.image_count = db.query(Image).filter(Image.dataset_id == dataset.id).count()
            summary = {
                "imported": True,
                "imported_labels": len(effective_labels),
                "imported_images": imported_images,
                "imported_annotations": imported_annotations,
                "imported_masks": imported_masks,
                "created_dataset_version_id": version_id,
                "splits": split_counts,
            }
            return summary
    except Exception:
        if import_root.exists():
            shutil.rmtree(import_root, ignore_errors=True)
        if upload_root.exists():
            shutil.rmtree(upload_root, ignore_errors=True)
        raise
