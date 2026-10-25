from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import assert_dataset_access, assert_model_access, assert_training_job_access, get_current_user
from app.db.models import User
from app.db.session import get_db
from app.schemas import AgentChatRequest
from app.services.agent_context_service import build_agent_context
from app.services.agent_service import ask_agent


router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/chat")
def chat(payload: AgentChatRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    if payload.dataset_id:
        assert_dataset_access(db, payload.dataset_id, user)
    if payload.training_job_id:
        assert_training_job_access(db, payload.training_job_id, user)
    if payload.model_id:
        assert_model_access(db, payload.model_id, user)

    context = build_agent_context(
        db,
        frontend_context=payload.context,
        dataset_id=payload.dataset_id,
        training_job_id=payload.training_job_id,
        model_id=payload.model_id,
    )
    try:
        history = [message.model_dump() for message in payload.history]
        answer = ask_agent(payload.message, context, history=history)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"Agent service unavailable: {exc}") from exc
    return {"answer": answer, "context": context}
