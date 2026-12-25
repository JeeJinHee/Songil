import enum, uuid
from datetime import datetime

from sqlalchemy import JSON, DateTime, Enum, ForeignKey, Integer, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base
from app.models.session import utcnow

class GoalStatus(str, enum.Enum):
    NEED_CONFIRM = "NEED_CONFIRM"
    CONFIRMED = "CONFIRMED"
    BROWSING = "BROWSING"

class OrderGoal(Base): # 사용자가 말한 주문 목표 (Session당 1개)
    __tablename__ = "order_goals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("sessions.id"), unique=True, nullable=False
    )

    status: Mapped[GoalStatus] = mapped_column(
        Enum(GoalStatus, native_enum=False, length=20), default=GoalStatus.NEED_CONFIRM
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    items: Mapped[list["OrderItem"]] = relationship(order_by="OrderItem.id", cascade="all, delete-orphan")

class OrderItem(Base): # 주문한 메뉴 하나 (목표 하나에 여러 개)
    __tablename__ = "order_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    goal_id: Mapped[int] = mapped_column(Integer, ForeignKey("order_goals.id"), nullable=False, index=True)

    menu: Mapped[str] = mapped_column(String(100))
    temperature: Mapped[str | None] = mapped_column(String(10), nullable=True)      # ICE / HOT / 없음
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
