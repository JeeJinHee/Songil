import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.errors import ConflictResponse
from app.db.session import get_db
from app.schemas.session import SessionEndRequest, SessionEndResponse, SessionResponse
from app.services import session_service

router = APIRouter(prefix="/api/sessions", tags=["BE-01 Session 관리"])


@router.post(
    "",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_session(db: Session = Depends(get_db)):
    return session_service.create_session(db)

@router.get(
    "/{sessionId}",
    response_model=SessionResponse,
    responses={404: {"description": "Session이 존재하지 않음"}},
)
def get_session(sessionId: uuid.UUID, db: Session = Depends(get_db)):
    return session_service.get_session(db, sessionId)

@router.post(
    "/{sessionId}/end",
    response_model=SessionEndResponse,
    responses={
        404: {"description": "Session이 존재하지 않음"},
        409: {"model": ConflictResponse, "description": "이미 종료된 Session"},
    },
)
def end_session(sessionId: uuid.UUID, body: SessionEndRequest, db: Session = Depends(get_db)):
    return session_service.end_session(db, sessionId, body.end_reason)
