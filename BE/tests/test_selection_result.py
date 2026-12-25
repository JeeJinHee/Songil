import uuid
from tests.test_next_target import MENU, POPUP, TABS, confirmed_url, screen

# 아이스 아메리카노 목표로 m1을 안내받은 상태를 만들고 selection-result 주소를 돌려줌
def guided_url(client):
    next_url = confirmed_url(client, "아이스 아메리카노 두 잔")
    client.post(next_url, json=screen(1, MENU))
    return next_url.replace("next-target", "selection-result")

# 선택 결과 요청 본문 만들기
def pressed(seq, target, changed, buttons, cart_rows=None):
    return {
        "targetButtonId": target,
        "screenSeq": seq,
        "screenChanged": changed,
        "buttons": buttons,
        "cartRows": cart_rows or [],
    }

# 메뉴를 눌렀더니 옵션 팝업이 뜸
def test_menu_success_by_popup(client):
    body = client.post(guided_url(client), json=pressed(2, "m1", True, POPUP)).json()
    assert body["result"] == "SUCCESS"
    assert body["currentStep"] == "MENU_SELECT"

# 화면은 그대로인데 장바구니에 담김 (이화상점)
def test_menu_success_by_cart(client):
    cart = [{"texts": ["(아) 아메리카노", "1"]}]
    body = client.post(guided_url(client), json=pressed(2, "m1", False, MENU, cart)).json()
    assert body["result"] == "SUCCESS"

# 화면은 바뀌었는데 팝업도 장바구니도 없음
def test_menu_wrong_selection(client):
    other = [{"buttonId": "x1", "text": "카페라떼"}]
    body = client.post(guided_url(client), json=pressed(2, "m1", True, other)).json()
    assert body["result"] == "WRONG_SELECTION"

# 아무 변화 없음
def test_menu_unconfirmed(client):
    body = client.post(guided_url(client), json=pressed(2, "m1", False, MENU)).json()
    assert body["result"] == "UNCONFIRMED"

# 결과가 DB에 저장되고, 다음 next-target도 이어서 됨
def test_then_next_target(client):
    url = guided_url(client)
    client.post(url, json=pressed(2, "m1", True, POPUP))
    body = client.post(url.replace("selection-result", "next-target"), json=screen(2, POPUP)).json()
    assert body["result"] == "NEED_CHOICE"

# 안내하지 않은 버튼 ID
def test_wrong_target_id(client):
    response = client.post(guided_url(client), json=pressed(2, "m2", True, POPUP))
    assert response.status_code == 409
    assert response.json() == {"code": "TARGET_BUTTON_MISMATCH", "message": "안내한 버튼과 다릅니다."}

# 아직 아무것도 안내 안 함
def test_no_guided_step(client):
    url = confirmed_url(client).replace("next-target", "selection-result")
    response = client.post(url, json=pressed(1, "m1", True, POPUP))
    assert response.status_code == 409
    assert response.json()["code"] == "TARGET_BUTTON_MISMATCH"

# 옛날 화면
def test_stale_screen(client):
    url = guided_url(client)
    client.post(url, json=pressed(5, "m1", True, POPUP))
    response = client.post(url, json=pressed(3, "m1", True, POPUP))
    assert response.status_code == 409
    assert response.json()["code"] == "OUTDATED_SCREEN"

# 없는 세션
def test_unknown_session(client):
    url = f"/api/sessions/{uuid.uuid4()}/selection-result"
    assert client.post(url, json=pressed(1, "m1", True, POPUP)).status_code == 404

# 다음 버튼을 눌러 페이지가 넘어가면 성공
def test_next_page_success(client):
    next_url = confirmed_url(client, "카페라떼")
    target = client.post(next_url, json=screen(1, MENU)).json()
    assert target["currentStep"] == "PAGE_NEXT"

    url = next_url.replace("next-target", "selection-result")
    page2 = [{"buttonId": "x1", "text": "(핫) 카페라떼"}]
    body = client.post(url, json=pressed(2, "n1", True, page2)).json()
    assert body["result"] == "SUCCESS"

# 안내를 받고, 안내받은 버튼의 선택 결과까지 보냄
def guide_and_press(client, next_url, seq, buttons, changed, after=None, answer=None):
    guide = client.post(next_url, json=screen(seq, buttons, answer=answer)).json()
    url = next_url.replace("next-target", "selection-result")
    result = client.post(url, json=pressed(seq, guide["target"]["buttonId"], changed, after or buttons)).json()
    return guide["target"]["text"], result["result"]

# 탭이 안 눌렸으면 같은 탭을 한 번 더, 그래도 안 바뀌면 다음 탭으로
def test_unconfirmed_tab_guided_once_more(client):
    url = confirmed_url(client, "딸기스무디")
    assert guide_and_press(client, url, 1, TABS, False) == ("이화김밥", "UNCONFIRMED")
    assert guide_and_press(client, url, 2, TABS, False) == ("이화김밥", "UNCONFIRMED")
    assert guide_and_press(client, url, 3, TABS, True) == ("COFFEE", "SUCCESS")
    assert client.post(url, json=screen(4, TABS)).json()["result"] == "NOT_FOUND"

# 안 넘어간 다음 버튼은 한 번은 페이지 수로 세지 않음
def test_unconfirmed_page_not_counted(client):
    url = confirmed_url(client, "딸기스무디")
    assert guide_and_press(client, url, 1, MENU + TABS, False) == ("다음 ▶", "UNCONFIRMED")
    for seq in range(2, 5):
        assert guide_and_press(client, url, seq, MENU + TABS, True) == ("다음 ▶", "SUCCESS")
    assert guide_and_press(client, url, 5, MENU + TABS, True) == ("이화김밥", "SUCCESS")

# 다음 버튼이 계속 안 눌려도 무한 반복하지 않음
def test_unconfirmed_page_does_not_loop(client):
    url = confirmed_url(client, "딸기스무디")
    texts = [guide_and_press(client, url, seq, MENU + TABS, False)[0] for seq in range(1, 6)]
    assert texts == ["다음 ▶"] * 4 + ["이화김밥"]

# 필수 옵션이 안 눌렸으면 한 번 더 안내하고 선택완료로
def test_unconfirmed_required_option_guided_once_more(client):
    url = confirmed_url(client)
    assert guide_and_press(client, url, 1, POPUP, False, answer="일회용컵") == ("일회용컵", "UNCONFIRMED")
    assert guide_and_press(client, url, 2, POPUP, False) == ("일회용컵", "UNCONFIRMED")
    assert client.post(url, json=screen(3, POPUP)).json()["target"]["text"] == "선택완료"

# 탭을 안내했는데 옵션 팝업이 뜨면 메뉴를 잘못 누른 것, 그 탭은 아직 안 본 탭
def test_popup_after_tab_is_wrong_selection(client):
    url = confirmed_url(client, "딸기스무디")
    assert guide_and_press(client, url, 1, TABS, True, after=POPUP) == ("이화김밥", "WRONG_SELECTION")
    assert client.post(url, json=screen(2, TABS)).json()["target"]["text"] == "이화김밥"
