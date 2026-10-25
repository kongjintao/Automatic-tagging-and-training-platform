from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.core.permissions import UserPermission
from app.core.security import hash_password
from app.db.models import User
from app.db.session import get_db
from app.schemas import LoginRequest


router = APIRouter(prefix="/users", tags=["users"])


@router.get("")
def list_users(_: User = Depends(require_admin), db: Session = Depends(get_db)) -> list[dict]:
    return [
        {"id": user.id, "username": user.username, "permission": user.permission, "is_active": user.is_active}
        for user in db.query(User).order_by(User.id)
    ]


@router.post("")
def create_user(payload: LoginRequest, _: User = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    user = User(username=payload.username, password_hash=hash_password(payload.password), permission=UserPermission.USER)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"id": user.id, "username": user.username, "permission": user.permission}
