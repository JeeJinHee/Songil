import json
from functools import lru_cache
from pathlib import Path
from app.services.screen_matcher import normalize

MENU_FILE = Path(__file__).resolve().parent.parent / "data" / "kiosk_menu.json"

# 사전 파일은 처음 한 번만 읽기
@lru_cache
def _load() -> dict:
    with open(MENU_FILE, encoding="utf-8") as f:
        return json.load(f)

# 이름이나 별명으로 메뉴 찾기 ("라떼" → 카페라떼)
def find_menu(name: str) -> dict | None:
    want = normalize(name)
    for m in _load()["menus"]:
        names = [m["name"], *m.get("aliases", [])]
        if want in [normalize(n) for n in names]:
            return m
    return None

# 목표 메뉴가 있는 카테고리 이름 (사전에 없으면 None)
def category_of(menu: str) -> str | None:
    found = find_menu(menu)
    return found["category"] if found else None

# 카테고리의 페이지 수
def pages_of(category: str) -> int | None:
    for c in _load()["categories"]:
        if normalize(c["name"]) == normalize(category):
            return c["pages"]
    return None
