from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import assert_dataset_access, get_current_user
from app.db.models import DatasetImport, User
from app.db.session import get_db


router = APIRouter(prefix="/dataset-imports", tags=["dataset-imports"])


@router.get("/{import_id}")
def get_dataset_import(import_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    row = db.get(DatasetImport, import_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Import not found")
    assert_dataset_access(db, row.dataset_id, user)
    return {"id": row.id, "dataset_id": row.dataset_id, "status": row.status, "report": row.report_json}
