from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.permissions import UserPermission
from app.core.security import create_access_token, hash_password, verify_password
from app.db.models import User
from app.db.session import get_db
from app.schemas import LoginRequest, TokenResponse
from app.api.deps import get_current_user


router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.query(User).filter(User.username == payload.username).one_or_none()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
    token = create_access_token(str(user.id), {"permission": user.permission})
    return TokenResponse(access_token=token)


@router.get("/me")
def me(user: User = Depends(get_current_user)) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "permission": user.permission,
        "is_active": user.is_active,
    }


@router.post("/bootstrap-admin")
def bootstrap_admin(payload: LoginRequest, db: Session = Depends(get_db)) -> dict:
    if db.query(User).count() > 0:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Users already exist")
    user = User(
        username=payload.username,
        password_hash=hash_password(payload.password),
        permission=UserPermission.ADMIN,
    )
    db.add(user)
    db.commit()
    return {"id": user.id, "username": user.username, "permission": user.permission}
