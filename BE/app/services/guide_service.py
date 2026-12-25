import uuid

from sqlalchemy.orm import Session
from sqlalchemy import select

from app.core.errors import Conflict
from app.models import GuideStep, OrderItem
from app.models.goal import GoalStatus
from app.models.session import CurrentStep
from app.schemas.guide import (Button, NextTargetRequest, NextTargetResponse, NextTargetResult, Target, SelectionResultResponse, SelectionResultRequest)
from app.services.goal_service import _find_goal
from app.services.session_service import get_active_session, log_event

from app.services.screen_matcher import match_choice, normalize, split_temperature, temperature_of, group_name, is_required, spoken
from app.models.guide import SelectionResult
from app.services.menu_dict import category_of, pages_of

# 예외처리
class GoalNotConfirmed(Conflict):
    code = "GOAL_NOT_CONFIRMED"
    message = "주문 목표가 아직 확정되지 않았습니다."
class StaleScreen(Conflict):
    code = "OUTDATED_SCREEN"
    message = "이미 더 최신 화면을 처리했습니다."
class NoGuidedStep(Conflict):
    code = "TARGET_BUTTON_MISMATCH"
    message = "안내한 버튼과 다릅니다."

def _reply(order_session, request, result, message, choices=None) -> NextTargetResponse:
    return NextTargetResponse(
        screen_seq=request.screen_seq,
        result=result,
        choices=choices,
        current_step=order_session.current_step,
        message=message,
    )

def _target(db, order_session, item, request, button: Button, step: CurrentStep, message=None, source="rule", reason=None) -> NextTargetResponse:
    db.add(GuideStep(
        session_id=order_session.id,
        order_item_id=item.id,
        screen_seq=request.screen_seq,
        step=step,
        target_button_id=button.button_id,
        target_text=button.text,
        target_group=button.group,
    ))
    order_session.current_step = step
    return NextTargetResponse(
        screen_seq=request.screen_seq,
        result=NextTargetResult.TARGET,
        target=Target(button_id=button.button_id, text=button.text),
        current_step=step,
        message=message or f"{spoken(button.text)} 버튼을 누르세요.",
        source=source,
        reason=reason,
    )

def _is_option_popup(buttons: list[Button]) -> bool:
    for b in buttons:
        if b.text == "선택완료":
            return True
        if b.group and ("필수" in b.group or "(선택)" in b.group):
            return True
    return False


# 화면 글자가 주문한 메뉴인지 (온도를 둘 다 알면 온도까지 비교)
def _is_item(item, text) -> bool:
    temp, name = split_temperature(text)
    if name != normalize(item.menu):
        return False
    return not (item.temperature and temp and temp != item.temperature)

# 장바구니에 이 메뉴가 몇 개 담겼는지?
def _cart_quantity(goal, item, cart_rows) -> int:
    same_menu = [i for i in goal.items if normalize(i.menu) == normalize(item.menu)]
    count = 0
    for row in cart_rows:
        text = next((t for t in row.texts if _is_item(item, t)), None)
        if text is None: continue
        # 온도를 아직 모르면, 온도가 정해진 다른 주문이 담긴 줄은 빼기
        if not item.temperature and split_temperature(text)[0] in [i.temperature for i in same_menu if i.temperature]:
            continue
        numbers = [t for t in row.texts if t.isdigit()]
        count += int(numbers[0]) if numbers else 1

    # 메뉴와 온도가 같은 앞 주문의 수량은 빼기
    for i in same_menu:
        if i is item: break
        if i.temperature == item.temperature:
            count -= i.quantity
    return max(count, 0)

# 지금 안내할 메뉴 (다 담았으면 None)
def _current_item(db, order_session, goal, request) -> OrderItem | None:
    # 옵션 팝업은 마지막으로 누른 메뉴의 옵션
    if _is_option_popup(request.buttons):
        for s in reversed(_guide_steps(db, order_session.id)):
            if s.step == CurrentStep.MENU_SELECT and s.order_item_id:
                return db.get(OrderItem, s.order_item_id)
        return goal.items[0]
    for item in goal.items:
        if _cart_quantity(goal, item, request.cart_rows) < item.quantity:
            return item
    return None

# 화면에서 목표 메뉴 버튼 찾기 (온도가 정해져 있으면 그 온도만)
def _find_menu_buttons(item, buttons) -> list[Button]:
    return [b for b in buttons if not b.group and b.type != "tab" and _is_item(item, b.text)]

# 메인화면 판단
def _decide_on_main(db, order_session, goal, item, request) -> NextTargetResponse:
    # 1. 장바구니 확인
    if item is None:
        order_session.current_step = CurrentStep.DONE
        return _reply(order_session, request, NextTargetResult.DONE, "주문 목표를 다 담았어요.")
    count = _cart_quantity(goal, item, request.cart_rows)
    if count > 0:
        for b in request.buttons:
            if b.text == "+" and b.group and _is_item(item, b.group):
                return _target(db, order_session, item, request, b, CurrentStep.QUANTITY_SELECT, f"+ 버튼을 누르세요. 지금 {count}개예요.")
    
    # 2. 메뉴 찾기
    found = _find_menu_buttons(item, request.buttons)
    if request.answer and len(found) > 1:
        want = temperature_of(request.answer)
        if want:
            item.temperature = want
            found = [b for b in found if split_temperature(b.text)[0] == want]

    if len(found) == 1:
        button = found[0]                   # 첫번째 버튼
        # 품절이라면
        if button.sold_out:                 # AI가 "일시품절"이 붙은 메뉴를 True로 보내줌
            return _reply(order_session, request, NextTargetResult.SOLD_OUT, f"{spoken(button.text)}는 지금 품절이에요.")
        item.temperature = item.temperature or split_temperature(button.text)[0]
        return _target(db, order_session, item, request, button, CurrentStep.MENU_SELECT)
    if len(found) > 1:
        order_session.current_step = CurrentStep.MENU_SELECT
        return _reply(order_session, request, NextTargetResult.NEED_CHOICE, f"{item.menu}, 아이스와 따뜻한 중 어떤 걸로 할까요?", choices=[b.text for b in found])   # 버튼 글자 목록

     # 3. 메뉴가 없을 때
    tabs_seen, pages, last_tab = _browse_history(db, order_session.id, item.id)
    # 3-1. 사전 힌트: 목표 메뉴의 카테고리 탭
    category = category_of(item.menu)
    if category:
        for tab in _tab_buttons(request.buttons):
            if normalize(tab.text) == normalize(category) and tab.text not in tabs_seen:
                return _target(db, order_session, item, request, tab, CurrentStep.CATEGORY_SELECT, f"{tab.text} 탭을 누르세요.",
                               source="fallback", reason=f"메뉴 사전에서 {item.menu}는 {category} 탭에 있음")

    # 3-2. 이 탭에서 아직 덜 넘겼으면 다음 페이지 (사전에 페이지 수가 있으면 그만큼만)
    limit = MAX_PAGES
    if last_tab and pages_of(last_tab):
        limit = pages_of(last_tab) - 1
    if pages < limit:
        for b in request.buttons:
            if "다음" in b.text:
                return _target(db, order_session, item, request, b, CurrentStep.PAGE_NEXT, "이 화면에 없어서 다음 페이지로 넘기겠습니다.",
                               source="fallback", reason="이 화면에 메뉴가 없어서 다음 페이지 확인")

    # 3-3. 아직 안 본 탭
    for tab in _tab_buttons(request.buttons):
        if tab.text not in tabs_seen:
            return _target(db, order_session, item, request, tab, CurrentStep.CATEGORY_SELECT, f"{tab.text} 탭을 누르세요.",
                           source="fallback", reason="아직 안 본 탭을 차례로 확인")
    # 3-4. 다 봤는데 없음
    return _reply(order_session, request, NextTargetResult.NOT_FOUND, "이 화면에서 메뉴를 못 찾았어요. 다른 카테고리 탭을 눌러주세요. ")


# 이 세션에서 안내한 버튼들 (오래된 것부터, item_id가 있으면 그 메뉴만)
def _guide_steps(db, session_id, item_id=None) -> list[GuideStep]:
    query = select(GuideStep).where(GuideStep.session_id == session_id)
    if item_id:
        query = query.where(GuideStep.order_item_id == item_id)
    return db.scalars(query.order_by(GuideStep.id)).all()

# 다시 안내해야 하는 버튼인지 (안 눌린 버튼은 한 번만 더 안내)
def _need_retry(step, before) -> bool:
    if step.result == SelectionResult.UNCONFIRMED:
        return not (
            before
            and before.result == SelectionResult.UNCONFIRMED
            and before.target_text == step.target_text
            and before.target_group == step.target_group
        )
    return step.result == SelectionResult.WRONG_SELECTION

# 메뉴를 고른 뒤에 이미 안내한 옵션 묶음들
def _guided_groups(db, session_id, item_id) -> set[str]:
    groups = set()
    before = None
    for s in _guide_steps(db, session_id, item_id):
        if s.step == CurrentStep.MENU_SELECT:
            groups = set()
        elif s.step == CurrentStep.OPTION_SELECT and s.target_group:
            # (선택) 옵션은 다시 누르면 해제될 수 있음
            if not is_required(s.target_group) or not _need_retry(s, before):
                groups.add(s.target_group)                 # 안내했던 묶음 이름
        before = s
    return groups

# 묶음에서 누를 옵션 (아직 모르면 None)
def _pick_option(item, key, texts, answer) -> str | None:
    if key == "온도":
        if answer and not item.temperature:
            item.temperature = temperature_of(answer)
        return next((t for t in texts if item.temperature and temperature_of(t) == item.temperature), None)

    picked = match_choice(item.options[key], texts) if key in item.options else None
    if picked is None and answer:
        picked = match_choice(answer, texts)
        if picked:
            item.options = {**item.options, key: picked}
    return picked

# 옵션 팝업 판단
def _decide_on_popup(db, order_session, item, request) -> NextTargetResponse:
    groups = []
    for b in request.buttons:
        if b.group and b.group not in groups:
            groups.append(b.group)
    guided = _guided_groups(db, order_session.id, item.id)

    for group in groups:
        key = group_name(group)
        if not is_required(group) and key not in item.options:
            continue
        if group in guided: continue

        buttons = [b for b in request.buttons if b.group == group and not b.sold_out]
        texts = [b.text for b in buttons]

        picked = _pick_option(item, key, texts, request.answer)
        if picked is None:
            order_session.current_step = CurrentStep.OPTION_SELECT
            return _reply(order_session, request, NextTargetResult.NEED_CHOICE, f"{key}을 골라 주세요.", choices=texts)
        for b in buttons:
            if b.text == picked:
                return _target(db, order_session, item, request, b, CurrentStep.OPTION_SELECT)

    # 다 골랐으면 선택완료
    for b in request.buttons:
        if b.text == "선택완료":
            return _target(db, order_session, item, request, b, CurrentStep.OPTION_SELECT)

    return _reply(order_session, request, NextTargetResult.NOT_FOUND, "선택완료 버튼을 못 찾았어요.")


# 늦게 도착한 옛날 화면이면 무시하기
def _check_screen(order_session, screen_seq):
    last = order_session.last_screen_seq
    if last is not None and screen_seq < last:
        raise StaleScreen
    order_session.last_screen_seq = screen_seq

def decide_next_target(db: Session, session_id: uuid.UUID, request: NextTargetRequest) -> NextTargetResponse:
    order_session = get_active_session(db, session_id)
    # 주문 목표가 확정되었는지 확인
    goal = _find_goal(db, session_id)
    if goal is None or goal.status != GoalStatus.CONFIRMED:
        raise GoalNotConfirmed
    _check_screen(order_session, request.screen_seq)

    # 옵션 팝업/메인 화면 나눠서 판단하기
    item = _current_item(db, order_session, goal, request)
    if _is_option_popup(request.buttons):
        response = _decide_on_popup(db, order_session, item, request)
    else:
        response = _decide_on_main(db, order_session, goal, item, request)

    log_event(db, session_id, "NEXT_TARGET", {"screenSeq": request.screen_seq, "result": response.result.value})
    db.commit()
    return response

######

# 가장 마지막으로 안내한 버튼
def _last_step(db, session_id) -> GuideStep | None:
    return db.scalars(
        select(GuideStep).where(GuideStep.session_id == session_id).order_by(GuideStep.id.desc())
    ).first()

# 눌렀는지 판단
def _judge(goal, item, step, request) -> SelectionResult:
    # 메뉴 버튼: 옵션 팝업이 떴거나 장바구니에 담겼으면 성공
    if step.step == CurrentStep.MENU_SELECT:
        if _is_option_popup(request.buttons) or (item and _cart_quantity(goal, item, request.cart_rows) > 0):
            return SelectionResult.SUCCESS
        if request.screen_changed:
            return SelectionResult.WRONG_SELECTION
        return SelectionResult.UNCONFIRMED
    
    # 탭이나 다음 버튼을 안내했는데 옵션 팝업이 뜨면 메뉴를 잘못 누른 것
    if step.step in (CurrentStep.CATEGORY_SELECT, CurrentStep.PAGE_NEXT) and _is_option_popup(request.buttons):
        return SelectionResult.WRONG_SELECTION

    # 그 외 버튼: 화면이 바뀌면 성공
    if request.screen_changed:
        return SelectionResult.SUCCESS
    return SelectionResult.UNCONFIRMED

MESSAGES = {
    SelectionResult.SUCCESS: "{text}을(를) 눌렀어요.",
    SelectionResult.WRONG_SELECTION: "다른 버튼이 눌린 것 같아요. 화면을 다시 확인할게요.",
    SelectionResult.UNCONFIRMED: "눌렸는지 확인하지 못했어요. 화면을 다시 확인할게요.",
}

def check_selection_result(db: Session, session_id: uuid.UUID, request: SelectionResultRequest) -> SelectionResultResponse:
    order_session = get_active_session(db, session_id)
    _check_screen(order_session, request.screen_seq)

    # 안내한 버튼이 맞는지 확인
    step = _last_step(db, session_id)
    if step is None or step.target_button_id != request.target_button_id:
        raise NoGuidedStep

    goal = _find_goal(db, session_id)
    item = db.get(OrderItem, step.order_item_id) if step.order_item_id else None
    result = _judge(goal, item, step, request)
    step.result = result

    log_event(db, session_id, "SELECTION_RESULT", {"screenSeq": request.screen_seq, "result": result.value})
    db.commit()
    return SelectionResultResponse(
        result=result,
        current_step=order_session.current_step,
        message=MESSAGES[result].format(text=spoken(step.target_text)),
    )

MAX_PAGES = 3
# 화면 버튼 중 카테고리 탭만
def _tab_buttons(buttons) -> list[Button]:
    return [b for b in buttons if b.type == "tab"]

# 지금까지 안내한 탭들, 마지막 탭에서 다음 ▶를 몇 번 눌렀는지, 마지막 탭 이름
def _browse_history(db, session_id, item_id) -> tuple[set[str], int, str | None]:
    tabs = set()
    pages = 0
    last_tab = None
    before = None
    for s in _guide_steps(db, session_id, item_id):
        retry = _need_retry(s, before)
        before = s
        if retry:
            continue
        if s.step == CurrentStep.CATEGORY_SELECT:
            tabs.add(s.target_text)
            last_tab = s.target_text
            pages = 0                       # 탭을 옮기면 다시 1페이지
        elif s.step == CurrentStep.PAGE_NEXT:
            pages += 1
    return tabs, pages, last_tab

