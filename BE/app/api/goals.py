import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.errors import ConflictResponse
from app.db.session import get_db
from app.schemas.goal import (
    GoalConfirmRequest,
    GoalConfirmResponse,
    GoalCreateRequest,
    GoalCreateResponse,
    GoalResponse,
)
from app.services import goal_service

router = APIRouter(prefix="/api/sessions/{sessionId}/goal", tags=["BE-02 주문 목표"])


@router.post(
    "",
    response_model=GoalCreateResponse,
    responses={
        404: {"description": "Session이 존재하지 않음"},
        409: {"model": ConflictResponse, "description": "종료된 Session 또는 이미 확정된 목표"},
    },
)
def create_goal(sessionId: uuid.UUID, body: GoalCreateRequest, db: Session = Depends(get_db)):
    return goal_service.create_goal(db, sessionId, body.text)


@router.post(
    "/confirm",
    response_model=GoalConfirmResponse,
    responses={
        404: {"description": "Session이 존재하지 않음"},
        409: {"model": ConflictResponse, "description": "확정할 목표가 없음, 이미 확정된 목표 또는 종료된 Session"},
    },
)
def confirm_goal(sessionId: uuid.UUID, body: GoalConfirmRequest, db: Session = Depends(get_db)):
    return goal_service.confirm_goal(db, sessionId, body.action)


@router.get(
    "",
    response_model=GoalResponse,
    responses={404: {"description": "Session 또는 목표가 존재하지 않음"}},
)
def get_goal(sessionId: uuid.UUID, db: Session = Depends(get_db)):
    return goal_service.get_goal(db, sessionId)
