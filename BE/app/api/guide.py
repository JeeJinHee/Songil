import uuid
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.errors import ConflictResponse
from app.db.session import get_db
from app.schemas.guide import NextTargetRequest, NextTargetResponse, SelectionResultRequest, SelectionResultResponse
from app.services import guide_service

router = APIRouter(prefix="/api/sessions/{sessionId}", tags=["BE-03 주문 진행"])

@router.post(
    "/next-target",
    response_model=NextTargetResponse,
    responses={
        404: {"description": "Session이 존재하지 않음"},
        409: {"model": ConflictResponse, "description": "종료된 Session, 확정 전 목표 또는 옛날 화면"},
    },
)
def decide_next_target(sessionId: uuid.UUID, body: NextTargetRequest, db: Session = Depends(get_db)):
    return guide_service.decide_next_target(db, sessionId, body)

@router.post(
    "/selection-result",
    response_model=SelectionResultResponse,
    responses={
        404: {"description": "Session이 존재하지 않음"},
        409: {"model": ConflictResponse, "description": "종료된 Session, 옛날 화면 또는 안내하지 않은 버튼"},
    },
)
def check_selection_result(sessionId: uuid.UUID, body: SelectionResultRequest, db: Session = Depends(get_db)):
    return guide_service.check_selection_result(db, sessionId, body)
