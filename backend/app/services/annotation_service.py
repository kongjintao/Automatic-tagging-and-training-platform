from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.models import Annotation, Image, Label
from app.schemas import AnnotationUpsert


class AnnotationValidationError(ValueError):
    pass


def _validate_annotation(db: Session, image: Image, annotation: AnnotationUpsert) -> None:
    label = db.get(Label, annotation.label_id)
    if label is None or label.dataset_id != image.dataset_id:
        raise AnnotationValidationError("Annotation label does not belong to this image dataset")

    if annotation.type not in {"bbox", "polygon", "mask"}:
        raise AnnotationValidationError("Annotation type must be bbox, polygon or mask")

    geometry = annotation.geometry_json or {}
    if annotation.type == "bbox":
        try:
            x = float(geometry["x"])
            y = float(geometry["y"])
            width = float(geometry["width"])
            height = float(geometry["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnnotationValidationError("bbox geometry must include x, y, width and height") from exc
        if width <= 0 or height <= 0:
            raise AnnotationValidationError("bbox width and height must be positive")
        if x < 0 or y < 0 or x + width > image.width or y + height > image.height:
            raise AnnotationValidationError("bbox must stay inside the original image")
        keypoints = geometry.get("keypoints")
        if keypoints is not None:
            if not isinstance(keypoints, list):
                raise AnnotationValidationError("keypoints must be a list")
            for point in keypoints:
                try:
                    point_x = float(point["x"])
                    point_y = float(point["y"])
                    visible = int(point.get("visible", 2))
                except (KeyError, TypeError, ValueError) as exc:
                    raise AnnotationValidationError("each keypoint must include x, y and visible") from exc
                if visible not in {0, 1, 2}:
                    raise AnnotationValidationError("keypoint visible must be 0, 1 or 2")
                if point_x < 0 or point_y < 0 or point_x > image.width or point_y > image.height:
                    raise AnnotationValidationError("keypoints must stay inside the original image")
    elif annotation.type == "polygon":
        points = geometry.get("points")
        if not isinstance(points, list) or len(points) < 3:
            raise AnnotationValidationError("polygon geometry must include at least 3 points")
    else:
        if geometry.get("type") != "mask":
            raise AnnotationValidationError("mask geometry type must be mask")
        mask_path = geometry.get("mask_path")
        if not isinstance(mask_path, str) or not mask_path.strip():
            raise AnnotationValidationError("mask geometry must include mask_path")


def replace_image_annotations(db: Session, image_id: int, annotations: list[AnnotationUpsert], user_id: int) -> list[Annotation]:
    image = db.get(Image, image_id)
    if image is None:
        raise AnnotationValidationError("Image not found")

    for item in annotations:
        _validate_annotation(db, image, item)

    db.query(Annotation).filter(Annotation.image_id == image_id).delete()
    rows = [
        Annotation(
            image_id=image_id,
            label_id=item.label_id,
            type=item.type,
            geometry_json=item.geometry_json,
            created_by=user_id,
        )
        for item in annotations
    ]
    db.add_all(rows)
    image.status = "completed" if rows else "unannotated"
    db.commit()
    return rows
