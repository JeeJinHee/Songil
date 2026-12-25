from tests.test_next_target import POPUP, TABS, confirmed_url, screen
from tests.test_selection_result import pressed

COFFEE = [
    {"buttonId": "m1", "text": "(아) 아메리카노"},
    {"buttonId": "m2", "text": "(핫) 아메리카노"},
    {"buttonId": "m3", "text": "(아) 카페라떼"},
    {"buttonId": "m4", "text": "(핫) 카페라떼"},
]

def cart(*rows):
    return [{"texts": ["×", name, "-", str(count), "+", "2,400"]} for name, count in rows]

def ask(client, url, *args, **kwargs):
    return client.post(url, json=screen(*args, **kwargs)).json()

# 하나씩 안내하고 다 담으면 DONE
def test_items_in_order(client):
    url = confirmed_url(client, "아아 하나랑 따뜻한 라떼 하나")
    assert ask(client, url, 1, COFFEE)["target"]["buttonId"] == "m1"

    first = cart(("(아) 아메리카노", 1))
    assert ask(client, url, 2, COFFEE, first)["target"]["buttonId"] == "m4"

    both = cart(("(아) 아메리카노", 1), ("(핫) 카페라떼", 1))
    assert ask(client, url, 3, COFFEE, both)["result"] == "DONE"

# 같은 메뉴를 온도별로 주문
def test_same_menu_by_temperature(client):
    url = confirmed_url(client, "아이스 아메리카노 하나 따뜻한 아메리카노 하나")
    ice = cart(("(아) 아메리카노", 1))
    assert ask(client, url, 1, COFFEE, ice)["target"]["buttonId"] == "m2"
    assert ask(client, url, 2, COFFEE, cart(("(아) 아메리카노", 1), ("(핫) 아메리카노", 1)))["result"] == "DONE"

# 온도를 안 말한 쪽도 아이스로 고르면 아이스 2개가 필요함
def test_unknown_temperature_counted_separately(client):
    url = confirmed_url(client, "아이스 아메리카노 하나랑 아메리카노 하나")
    ice = cart(("(아) 아메리카노", 1))
    assert ask(client, url, 1, COFFEE, ice)["result"] == "NEED_CHOICE"
    assert ask(client, url, 2, COFFEE, ice, answer="아이스")["target"]["buttonId"] == "m1"
    assert ask(client, url, 3, COFFEE, ice)["target"]["buttonId"] == "m1"
    assert ask(client, url, 4, COFFEE, cart(("(아) 아메리카노", 2)))["result"] == "DONE"

# + 버튼도 온도가 맞는 줄에서 고름
def test_plus_matches_temperature(client):
    url = confirmed_url(client, "따뜻한 아메리카노 두 잔")
    plus = [
        {"buttonId": "p1", "text": "+", "group": "(아) 아메리카노"},
        {"buttonId": "p2", "text": "+", "group": "(핫) 아메리카노"},
    ]
    rows = cart(("(아) 아메리카노", 1), ("(핫) 아메리카노", 1))
    assert ask(client, url, 1, COFFEE + plus, rows)["target"]["buttonId"] == "p2"

# 팝업에서 장바구니가 안 보여도 지금 메뉴의 옵션을 물어봄
def test_popup_options_per_item(client):
    url = confirmed_url(client, "아아 하나랑 따뜻한 라떼 하나")
    first = cart(("(아) 아메리카노", 1))
    ask(client, url, 1, COFFEE)
    assert ask(client, url, 2, POPUP, answer="일회용컵")["target"]["text"] == "일회용컵"
    assert ask(client, url, 3, POPUP)["target"]["text"] == "선택완료"

    assert ask(client, url, 4, COFFEE, first)["target"]["buttonId"] == "m4"
    assert ask(client, url, 5, POPUP)["result"] == "NEED_CHOICE"
    assert ask(client, url, 6, POPUP, answer="매장컵")["target"]["text"] == "매장컵"

    items = client.get(url.replace("next-target", "goal")).json()["orderItems"]
    assert [i["options"] for i in items] == [{"컵선택": "일회용컵"}, {"컵선택": "매장컵"}]

# 첫 메뉴를 찾을 때 본 탭도 두 번째 메뉴에서는 다시 볼 수 있음
def test_tabs_per_item(client):
    url = confirmed_url(client, "카페라떼 하나랑 딸기스무디 하나")
    assert ask(client, url, 1, TABS)["target"]["text"] == "COFFEE"
    done = cart(("(아) 카페라떼", 1))
    assert ask(client, url, 2, TABS, done)["target"]["text"] == "이화김밥"
    assert ask(client, url, 3, TABS, done)["target"]["text"] == "COFFEE"

# 두 번째 메뉴를 안내했는데 첫 메뉴만 담겨 있으면 성공이 아님
def test_selection_result_checks_guided_item(client):
    url = confirmed_url(client, "아아 하나랑 따뜻한 라떼 하나")
    first = cart(("(아) 아메리카노", 1))
    ask(client, url, 1, COFFEE, first)
    result_url = url.replace("next-target", "selection-result")
    assert client.post(result_url, json=pressed(2, "m4", False, COFFEE, first)).json()["result"] == "UNCONFIRMED"
    both = cart(("(아) 아메리카노", 1), ("(핫) 카페라떼", 1))
    assert client.post(result_url, json=pressed(3, "m4", False, COFFEE, both)).json()["result"] == "SUCCESS"

# 온도를 팝업에서 고르는 키오스크
def test_temperature_in_popup(client):
    url = confirmed_url(client, "아이스 아메리카노")
    popup = [
        {"buttonId": "h", "text": "HOT", "group": "온도(필수)"},
        {"buttonId": "i", "text": "ICE", "group": "온도(필수)"},
        {"buttonId": "ok", "text": "선택완료"},
    ]
    assert ask(client, url, 1, popup)["target"]["buttonId"] == "i"
