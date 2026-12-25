import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import Conflict, NotFound
from app.models import OrderGoal, OrderItem
from app.models.goal import GoalStatus
from app.models.session import CurrentStep, utcnow
from app.schemas.goal import (
    GoalConfirmAction,
    GoalConfirmResponse,
    GoalCreateResponse,
    GoalResponse,
    GoalResultStatus,
    Item,
)
from app.services.goal_parser import parse_order
from app.services.screen_matcher import TEMPERATURE_NAMES
from app.services.session_service import get_active_session, get_session, log_event


class GoalNotFound(NotFound):
    message = "저장된 목표가 없습니다."


class GoalAlreadyConfirmed(Conflict):
    code = "GOAL_ALREADY_CONFIRMED"
    message = "이미 확정된 목표가 있습니다."


class GoalNotReady(Conflict):
    code = "GOAL_NOT_READY"
    message = "확정할 목표가 없습니다."


def _find_goal(db: Session, session_id: uuid.UUID) -> OrderGoal | None:
    return db.scalar(select(OrderGoal).where(OrderGoal.session_id == session_id))


def _confirm_message(items: list[Item]) -> str:
    names = []
    for item in items:
        words = [TEMPERATURE_NAMES.get(item.temperature), item.menu, f"{item.quantity}개"]
        names.append(" ".join(w for w in words if w))
    return f"{', '.join(names)} 맞나요?"


def create_goal(db: Session, session_id: uuid.UUID, text: str) -> GoalCreateResponse:
    get_active_session(db, session_id)
    order_goal = _find_goal(db, session_id)
    if order_goal is not None and order_goal.status == GoalStatus.CONFIRMED:
        raise GoalAlreadyConfirmed

    items = parse_order(text)
    if not items:
        log_event(db, session_id, "GOAL_NOT_UNDERSTOOD", {"text": text})
        db.commit()
        return GoalCreateResponse(
            order_items=[],
            goal_status=GoalResultStatus.NOT_UNDERSTOOD,
            message="잘 알아듣지 못했어요. 메뉴를 다시 말씀해 주세요.",
        )

    if order_goal is None:
        order_goal = OrderGoal(session_id=session_id)
        db.add(order_goal)
    order_goal.items = [OrderItem(**item.model_dump()) for item in items]
    order_goal.status = GoalStatus.NEED_CONFIRM

    log_event(db, session_id, "GOAL_PARSED", {"text": text, "orderItems": [item.model_dump() for item in items]})
    db.commit()
    return GoalCreateResponse(
        order_items=items,
        goal_status=GoalResultStatus.NEED_CONFIRM,
        message=_confirm_message(items),
    )


def confirm_goal(db: Session, session_id: uuid.UUID, action: GoalConfirmAction) -> GoalConfirmResponse:
    order_session = get_active_session(db, session_id)
    order_goal = _find_goal(db, session_id)

    if action == GoalConfirmAction.CONFIRM:
        if order_goal is not None and order_goal.status == GoalStatus.CONFIRMED:
            raise GoalAlreadyConfirmed
        if order_goal is None or order_goal.status != GoalStatus.NEED_CONFIRM:
            raise GoalNotReady
        order_goal.status = GoalStatus.CONFIRMED
        order_goal.confirmed_at = utcnow()
        order_session.current_step = CurrentStep.MENU_SELECT
        result = GoalResultStatus.CONFIRMED
        message = "주문을 시작할게요. 키오스크 화면을 비춰 주세요."

    elif action == GoalConfirmAction.RETRY:
        if order_goal is not None:
            db.delete(order_goal)
        order_session.current_step = CurrentStep.ORDER_INPUT
        result = GoalResultStatus.CLEARED
        message = "주문하실 메뉴를 다시 말씀해 주세요."

    else:
        if order_goal is None:
            order_goal = OrderGoal(session_id=session_id)
            db.add(order_goal)
        order_goal.items = []
        order_goal.status = GoalStatus.BROWSING
        order_session.current_step = CurrentStep.MENU_SELECT
        result = GoalResultStatus.BROWSING
        message = "화면에 있는 메뉴를 읽어 드릴게요. 키오스크 화면을 비춰 주세요."

    log_event(db, session_id, "GOAL_" + result.value)
    db.commit()
    return GoalConfirmResponse(
        goal_status=result, current_step=order_session.current_step, message=message
    )


def get_goal(db: Session, session_id: uuid.UUID) -> GoalResponse:
    get_session(db, session_id)
    order_goal = _find_goal(db, session_id)
    if order_goal is None:
        raise GoalNotFound
    return GoalResponse(
        order_items=order_goal.items,
        goal_status=GoalResultStatus(order_goal.status.value),
    )
