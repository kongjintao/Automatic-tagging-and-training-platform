from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.permissions import UserPermission
from app.core.security import decode_access_token
from app.db.models import Dataset, DatasetVersion, Image, Label, ModelVersion, Project, TrainingJob, User
from app.db.session import get_db


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    try:
        payload = decode_access_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    user = db.get(User, int(user_id))
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Inactive or missing user")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.permission != UserPermission.ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin permission required")
    return user


def _is_admin(user: User) -> bool:
    return user.permission == UserPermission.ADMIN


def _assert_project_access(project: Project | None, user: User) -> Project:
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    if not _is_admin(user) and project.owner_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Project access denied")
    return project


def _assert_dataset_access(dataset: Dataset | None, user: User, db: Session) -> Dataset:
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")
    project = db.get(Project, dataset.project_id)
    if not _is_admin(user) and dataset.created_by != user.id and (project is None or project.owner_id != user.id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Dataset access denied")
    return dataset


def assert_dataset_access(db: Session, dataset_id: int, user: User) -> Dataset:
    return _assert_dataset_access(db.get(Dataset, dataset_id), user, db)


def assert_project_access(db: Session, project_id: int, user: User) -> Project:
    return _assert_project_access(db.get(Project, project_id), user)


def assert_image_access(db: Session, image_id: int, user: User) -> Image:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")
    assert_dataset_access(db, image.dataset_id, user)
    return image


def assert_label_access(db: Session, label_id: int, user: User) -> Label:
    label = db.get(Label, label_id)
    if label is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Label not found")
    assert_dataset_access(db, label.dataset_id, user)
    return label


def assert_dataset_version_access(db: Session, version_id: int, user: User) -> DatasetVersion:
    version = db.get(DatasetVersion, version_id)
    if version is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version not found")
    assert_dataset_access(db, version.dataset_id, user)
    return version


def assert_training_job_access(db: Session, job_id: int, user: User) -> TrainingJob:
    job = db.get(TrainingJob, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training job not found")
    version = assert_dataset_version_access(db, job.dataset_version_id, user)
    if not _is_admin(user) and job.created_by != user.id:
        dataset = db.get(Dataset, version.dataset_id)
        project = db.get(Project, dataset.project_id) if dataset else None
        if dataset is None or (dataset.created_by != user.id and (project is None or project.owner_id != user.id)):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Training job access denied")
    return job


def assert_model_access(db: Session, model_id: int, user: User) -> ModelVersion:
    model = db.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found")
    assert_training_job_access(db, model.training_job_id, user)
    return model


def require_project_access(
    project_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Project:
    return _assert_project_access(db.get(Project, project_id), user)


def require_dataset_access(
    dataset_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dataset:
    return assert_dataset_access(db, dataset_id, user)


def require_image_access(
    image_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Image:
    return assert_image_access(db, image_id, user)


def require_label_access(
    label_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Label:
    return assert_label_access(db, label_id, user)


def require_dataset_version_access(
    version_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DatasetVersion:
    return assert_dataset_version_access(db, version_id, user)


def require_training_job_access(
    job_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TrainingJob:
    return assert_training_job_access(db, job_id, user)


def require_model_access(
    model_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ModelVersion:
    return assert_model_access(db, model_id, user)
