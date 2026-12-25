import re
from app.schemas.goal import Item
from app.services.menu_dict import find_menu

# GPT 연결 전까지 쓰는 규칙 기반 해석
KOREAN_NUMBERS = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5}
TEMPERATURE_WORDS = {"아이스": "ICE", "차가운": "ICE", "따뜻한": "HOT", "핫": "HOT"}
SHORT_NAMES = {"아아": "ICE", "뜨아": "HOT"}
JOIN_WORDS = ("이랑", "랑", "하고")
END_WORDS = {"주세요", "줘", "줘요", "주문할게요", "할게요", "부탁해요", "요", "이요", "로", "으로"}

# "두 잔", "2개", "하나" + 뒤에 붙는 "이랑", "하고"
QUANTITY_PATTERN = re.compile(
    r"(?:(\d+|하나|한|둘|두|셋|세|넷|네|다섯)\s*(?:잔|개)|(?<!\S)(하나|둘|셋|넷|다섯)(?=\s|,|이랑|랑|하고|요|이요|$))(?:이랑|랑|하고|과|와|이요|요)?"
)

# "아메리카노랑 라떼" → ["아메리카노", "라떼"]
def _split_menus(text: str) -> list[str]:
    parts = [[]]
    for word in re.sub(r"그리고|,", " , ", text).split():
        if word == ",":
            parts.append([])
            continue
        if word in END_WORDS:
            continue
        join = next((j for j in JOIN_WORDS if word.endswith(j) and word != j), None)
        parts[-1].append(word.removesuffix(join) if join else word)
        if join:
            parts.append([])
    return [" ".join(p) for p in parts if p]

# 메뉴 이름과 온도 나누기
def _menu_and_temperature(text: str) -> tuple[str, str | None]:
    temperature = None
    names = []
    if find_menu(text):
        names.append(text)
    else:
        for word in text.split():
            for temp_word, temp in TEMPERATURE_WORDS.items():
                if word.startswith(temp_word) and not find_menu(word):      # "아이스티노"는 메뉴 이름
                    temperature = temp
                    word = word[len(temp_word):]
                    break
            if word and word not in END_WORDS:
                names.append(word)

    name = " ".join(names)
    menu = find_menu(name)
    if menu:
        temperature = temperature or SHORT_NAMES.get(name)
        name = menu["name"]
    return name, temperature

def _add(items: list[Item], menu: str, temperature: str | None, quantity: int):
    for item in items:
        if item.menu == menu and item.temperature == temperature:
            item.quantity += quantity
            return
    items.append(Item(menu=menu, temperature=temperature, quantity=quantity))

def parse_order(text: str) -> list[Item]:
    items: list[Item] = []
    first_quantity = 1          # "두 잔 아메리카노"처럼 수량을 먼저 말한 경우
    start = 0
    for match in [*QUANTITY_PATTERN.finditer(text), None]:
        quantity = 1
        if match:
            number = match.group(1) or match.group(2)
            quantity = int(number) if number.isdigit() else KOREAN_NUMBERS[number]
        menus = _split_menus(text[start : match.start() if match else len(text)])
        if match:
            start = match.end()
            if not menus and not items:
                first_quantity = quantity
                continue

        for i, part in enumerate(menus):
            menu, temperature = _menu_and_temperature(part)
            if not menu:
                # "아메리카노 두 잔 아이스로"
                if items and temperature and not items[-1].temperature:
                    items[-1].temperature = temperature
                continue
            count = quantity if i == len(menus) - 1 else 1
            if not items and first_quantity > 1:
                count = first_quantity
            _add(items, menu, temperature, count)
    return items
