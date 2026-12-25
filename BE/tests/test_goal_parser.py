import pytest
from app.services.goal_parser import parse_order

@pytest.mark.parametrize("text, expected", [
    ("아메리카노", [("아메리카노", None, 1)]),
    ("아메리카노 두 잔 주세요", [("아메리카노", None, 2)]),
    ("두 잔 아메리카노", [("아메리카노", None, 2)]),
    ("아메리카노 두 잔 아이스로 주세요", [("아메리카노", "ICE", 2)]),
    ("아메리카노랑 카페라떼 주세요", [("아메리카노", None, 1), ("카페라떼", None, 1)]),
    ("아아 하나랑 라떼 둘이요", [("아메리카노", "ICE", 1), ("카페라떼", None, 2)]),
    ("참치김밥 2개, 뜨아 한 잔 그리고 녹차라떼", [("참치김밥", None, 2), ("아메리카노", "HOT", 1), ("녹차라떼", None, 1)]),
    ("아메리카노 한 잔과 녹차라떼 두잔이요", [("아메리카노", None, 1), ("녹차라떼", None, 2)]),
    # 같은 메뉴는 합치고, 온도가 다르면 따로
    ("아메리카노 하나 아메리카노 둘", [("아메리카노", None, 3)]),
    ("아이스 아메리카노 하나 따뜻한 아메리카노 하나", [("아메리카노", "ICE", 1), ("아메리카노", "HOT", 1)]),
    # 온도 단어로 시작하는 메뉴 이름
    ("아이스티노 한 잔", [("아이스티노", None, 1)]),
    ("두 잔", []),
])
def test_parse_order(text, expected):
    assert [(i.menu, i.temperature, i.quantity) for i in parse_order(text)] == expected
