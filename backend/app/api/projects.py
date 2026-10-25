from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.models import Dataset, Project, User
from app.db.session import get_db
from app.schemas import ProjectCreate


router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("")
def list_projects(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[dict]:
    query = db.query(Project).order_by(Project.id.desc())
    if user.permission != "admin":
        query = query.filter(Project.owner_id == user.id)
    return [{"id": row.id, "name": row.name, "description": row.description, "owner_id": row.owner_id} for row in query]


@router.post("")
def create_project(payload: ProjectCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    project = Project(name=payload.name, description=payload.description, owner_id=user.id)
    db.add(project)
    db.commit()
    db.refresh(project)
    return {"id": project.id, "name": project.name, "description": project.description}


@router.get("/{project_id}/datasets")
def list_project_datasets(
    project_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    if user.permission != "admin" and project.owner_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Project access denied")

    rows = db.query(Dataset).filter(Dataset.project_id == project_id).order_by(Dataset.id.desc())
    return [
        {
            "id": row.id,
            "project_id": row.project_id,
            "name": row.name,
            "task_type": row.task_type,
            "image_count": row.image_count,
            "status": row.status,
        }
        for row in rows
    ]
