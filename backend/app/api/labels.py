from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import require_label_access
from app.db.models import Annotation, Label
from app.db.session import get_db
from app.schemas import LabelUpdate


router = APIRouter(prefix="/labels", tags=["labels"])


@router.put("/{label_id}")
def update_label(
    payload: LabelUpdate,
    label: Label = Depends(require_label_access),
    db: Session = Depends(get_db),
) -> dict:
    if payload.name is not None:
        label.name = payload.name
    if payload.color is not None:
        label.color = payload.color
    if payload.sort_order is not None:
        label.sort_order = payload.sort_order

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Label name already exists") from exc

    db.refresh(label)
    return {"id": label.id, "name": label.name, "color": label.color, "sort_order": label.sort_order}


@router.delete("/{label_id}")
def delete_label(label: Label = Depends(require_label_access), db: Session = Depends(get_db)) -> dict:
    used_count = db.query(Annotation).filter(Annotation.label_id == label.id).count()
    if used_count:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Label is used by annotations")

    db.delete(label)
    db.commit()
    return {"id": label.id, "deleted": True}
