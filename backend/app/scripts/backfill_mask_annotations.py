from __future__ import annotations

import argparse
from pathlib import Path

from sqlalchemy import select

from app.db.models import Annotation, DatasetVersion, Image, Label
from app.db.session import SessionLocal


def _infer_split(image_path: str) -> str:
    parts = Path(image_path).parts
    for index, part in enumerate(parts):
        if part == "images" and index + 1 < len(parts):
            split = parts[index + 1]
            if split in {"train", "val", "test"}:
                return split
    return "train"


def backfill_dataset(dataset_id: int) -> int:
    with SessionLocal() as db:
        version = db.scalars(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id, DatasetVersion.export_format == "unet_mask")
            .order_by(DatasetVersion.id.desc())
        ).first()
        if version is None or not version.export_path:
            raise RuntimeError(f"Dataset {dataset_id} has no unet_mask dataset version")

        labels = list(
            db.scalars(select(Label).where(Label.dataset_id == dataset_id).order_by(Label.sort_order, Label.id))
        )
        if not labels:
            raise RuntimeError(f"Dataset {dataset_id} has no labels")

        export_root = Path(version.export_path)
        images = list(db.scalars(select(Image).where(Image.dataset_id == dataset_id).order_by(Image.id)))
        created = 0
        for image in images:
            existing = db.scalar(
                select(Annotation.id).where(Annotation.image_id == image.id, Annotation.type == "mask").limit(1)
            )
            if existing:
                continue
            split = _infer_split(image.file_path)
            mask_path = export_root / "masks" / split / f"{Path(image.filename).stem}.png"
            if not mask_path.exists():
                continue
            label_id = image.classification_label_id or labels[0].id
            db.add(
                Annotation(
                    image_id=image.id,
                    label_id=label_id,
                    type="mask",
                    geometry_json={
                        "type": "mask",
                        "mask_path": str(mask_path.resolve()),
                        "split": split,
                    },
                    created_by=image.uploaded_by,
                )
            )
            image.status = "completed"
            created += 1
        db.commit()
        return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill mask annotations for imported U-Net datasets.")
    parser.add_argument("--dataset-id", type=int, required=True)
    args = parser.parse_args()
    created = backfill_dataset(args.dataset_id)
    print(f"created_mask_annotations={created}")


if __name__ == "__main__":
    main()
