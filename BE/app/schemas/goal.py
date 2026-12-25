import enum
from typing import Literal

from pydantic import Field
from app.models.session import CurrentStep
from app.schemas.common import CamelModel

class GoalResultStatus(str, enum.Enum):
    NEED_CONFIRM = "NEED_CONFIRM"
    NOT_UNDERSTOOD = "NOT_UNDERSTOOD"
    CONFIRMED = "CONFIRMED"
    CLEARED = "CLEARED"
    BROWSING = "BROWSING"

class GoalConfirmAction(str, enum.Enum):
    CONFIRM = "CONFIRM"
    RETRY = "RETRY"
    BROWSE = "BROWSE"

class Item(CamelModel):
    menu: str
    temperature: Literal["ICE", "HOT"] | None = None
    options: dict[str, str] = {}
    quantity: int = Field(default=1, ge=1)

class GoalCreateRequest(CamelModel):
    text: str = Field(min_length=1)

class GoalCreateResponse(CamelModel):
    order_items: list[Item]
    goal_status: GoalResultStatus
    message: str

class GoalConfirmRequest(CamelModel):
    action: GoalConfirmAction

class GoalConfirmResponse(CamelModel):
    goal_status: GoalResultStatus
    current_step: CurrentStep
    message: str

class GoalResponse(CamelModel):
    order_items: list[Item]
    goal_status: GoalResultStatus
