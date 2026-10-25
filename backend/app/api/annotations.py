from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse, Response
from PIL import Image as PillowImage, ImageDraw
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_image_access
from app.core.config import get_settings
from app.db.models import Annotation, Image, Label, User
from app.db.session import get_db
from app.schemas import AnnotationUpsert, ImageClassificationLabelUpdate
from app.services.annotation_service import AnnotationValidationError, replace_image_annotations
from app.services.dataset_service import DatasetDeleteError, delete_image


router = APIRouter(prefix="/images", tags=["annotations"])
MASK_PREVIEW_ALPHA = 180
MASK_PREVIEW_TYPES = ("mask", "polygon", "bbox")


@router.get("/{image_id}/file")
def get_image_file(image: Image = Depends(require_image_access)) -> FileResponse:
    file_path = Path(image.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file is missing")
    return FileResponse(file_path)


def _parse_hex_color(value: str | None) -> tuple[int, int, int]:
    if not value:
        return 0, 217, 255
    color = value.strip().lstrip("#")
    if len(color) != 6:
        return 0, 217, 255
    try:
        return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
    except ValueError:
        return 0, 217, 255


def _assert_storage_child(path: Path) -> Path:
    settings = get_settings()
    resolved_path = path.resolve()
    resolved_root = settings.resolved_storage_root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Mask path is outside storage root") from exc
    return resolved_path


def _clamp_coordinate(value: float, upper_bound: int) -> float:
    return max(0.0, min(float(upper_bound), value))


def _annotation_color(annotation: Annotation, db: Session) -> tuple[int, int, int]:
    label = db.get(Label, annotation.label_id)
    return _parse_hex_color(label.color if label else None)


def _apply_alpha_mask(overlay: PillowImage.Image, alpha: PillowImage.Image, color: tuple[int, int, int]) -> bool:
    if not alpha.getbbox():
        return False
    red, green, blue = color
    layer = PillowImage.new("RGBA", overlay.size, (red, green, blue, 0))
    layer.putalpha(alpha)
    overlay.alpha_composite(layer)
    return True


def _render_file_mask_preview(
    overlay: PillowImage.Image,
    annotation: Annotation,
    color: tuple[int, int, int],
) -> bool:
    mask_path_value = (annotation.geometry_json or {}).get("mask_path")
    if not isinstance(mask_path_value, str) or not mask_path_value.strip():
        return False

    mask_path = _assert_storage_child(Path(mask_path_value))
    if not mask_path.exists():
        return False

    with PillowImage.open(mask_path) as source:
        mask = source.convert("L")
        if mask.size != overlay.size:
            mask = mask.resize(overlay.size, PillowImage.Resampling.NEAREST)
        alpha = mask.point(lambda value: MASK_PREVIEW_ALPHA if value > 0 else 0)
    return _apply_alpha_mask(overlay, alpha, color)


def _render_polygon_mask_preview(
    overlay: PillowImage.Image,
    annotation: Annotation,
    color: tuple[int, int, int],
    image: Image,
) -> bool:
    points = (annotation.geometry_json or {}).get("points")
    if not isinstance(points, list) or len(points) < 3:
        return False

    polygon: list[tuple[float, float]] = []
    for point in points:
        try:
            x = _clamp_coordinate(float(point["x"]), image.width)
            y = _clamp_coordinate(float(point["y"]), image.height)
        except (KeyError, TypeError, ValueError):
            return False
        polygon.append((x, y))

    alpha = PillowImage.new("L", overlay.size, 0)
    ImageDraw.Draw(alpha).polygon(polygon, fill=MASK_PREVIEW_ALPHA)
    return _apply_alpha_mask(overlay, alpha, color)


def _render_bbox_mask_preview(
    overlay: PillowImage.Image,
    annotation: Annotation,
    color: tuple[int, int, int],
    image: Image,
) -> bool:
    geometry = annotation.geometry_json or {}
    try:
        x = _clamp_coordinate(float(geometry["x"]), image.width)
        y = _clamp_coordinate(float(geometry["y"]), image.height)
        width = float(geometry["width"])
        height = float(geometry["height"])
    except (KeyError, TypeError, ValueError):
        return False
    if width <= 0 or height <= 0:
        return False

    right = _clamp_coordinate(x + width, image.width)
    bottom = _clamp_coordinate(y + height, image.height)
    if right <= x or bottom <= y:
        return False

    alpha = PillowImage.new("L", overlay.size, 0)
    ImageDraw.Draw(alpha).rectangle([x, y, right, bottom], fill=MASK_PREVIEW_ALPHA)
    return _apply_alpha_mask(overlay, alpha, color)


def _render_mask_preview_annotation(
    overlay: PillowImage.Image,
    annotation: Annotation,
    image: Image,
    db: Session,
) -> bool:
    color = _annotation_color(annotation, db)
    if annotation.type == "mask":
        return _render_file_mask_preview(overlay, annotation, color)
    if annotation.type == "polygon":
        return _render_polygon_mask_preview(overlay, annotation, color, image)
    if annotation.type == "bbox":
        return _render_bbox_mask_preview(overlay, annotation, color, image)
    return False


@router.get("/{image_id}/mask")
def get_image_mask_preview(
    image: Image = Depends(require_image_access),
    db: Session = Depends(get_db),
) -> Response:
    annotations = (
        db.query(Annotation)
        .filter(Annotation.image_id == image.id, Annotation.type.in_(MASK_PREVIEW_TYPES))
        .order_by(Annotation.id)
        .all()
    )
    if not annotations:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image mask is missing")

    overlay = PillowImage.new("RGBA", (image.width, image.height), (0, 0, 0, 0))
    rendered = False
    for annotation in annotations:
        rendered = _render_mask_preview_annotation(overlay, annotation, image, db) or rendered
    if not rendered:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image mask is missing")

    output = BytesIO()
    overlay.save(output, format="PNG")
    return Response(content=output.getvalue(), media_type="image/png")


@router.delete("/{image_id}")
def delete_image_endpoint(
    image: Image = Depends(require_image_access),
    db: Session = Depends(get_db),
) -> dict:
    settings = get_settings()
    try:
        return delete_image(db, image, settings.resolved_storage_root)
    except DatasetDeleteError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{image_id}/annotations")
def list_annotations(
    image: Image = Depends(require_image_access),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.query(Annotation).filter(Annotation.image_id == image.id).order_by(Annotation.id)
    return [
        {"id": row.id, "label_id": row.label_id, "type": row.type, "geometry_json": row.geometry_json}
        for row in rows
    ]


@router.put("/{image_id}/annotations")
def put_annotations(
    image_id: int,
    payload: list[AnnotationUpsert],
    user: User = Depends(get_current_user),
    _: Image = Depends(require_image_access),
    db: Session = Depends(get_db),
) -> dict:
    try:
        rows = replace_image_annotations(db, image_id, payload, user.id)
    except AnnotationValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"image_id": image_id, "annotation_count": len(rows)}


@router.put("/{image_id}/classification-label")
def put_classification_label(
    payload: ImageClassificationLabelUpdate,
    image: Image = Depends(require_image_access),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if payload.label_id is not None:
        label = db.get(Label, payload.label_id)
        if label is None or label.dataset_id != image.dataset_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Label does not belong to this dataset")
    image.classification_label_id = payload.label_id
    db.commit()
    return {"image_id": image.id, "classification_label_id": image.classification_label_id}
