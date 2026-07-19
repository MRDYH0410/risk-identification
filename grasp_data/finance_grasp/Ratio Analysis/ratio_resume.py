# -*- coding: utf-8 -*-
import csv
import re
import time
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Tuple, Dict
from urllib.parse import quote

from openpyxl import load_workbook
from playwright.sync_api import (
    sync_playwright,
    Page,
    Frame,
    Route,
    Request,
    Download,
    Locator,
)

# =========================
# 配置
# =========================
START_URL = "https://my.apps.factset.com/workstation/navigator/company-security/ratios/137225108"
BASE_URL = "https://my.apps.factset.com/workstation/navigator/company-security/ratios"

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_ROOT = PROJECT_ROOT / "output"

TYPE_TO_FILEKEY = {
    "type_1": "TYPE 1",
    "type_2": "TYPE 2",
    "type_3": "TYPE 3",
}

HEADLESS = False
WAIT_LOGIN_SECONDS = 180
SEARCH_TIMEOUT_SECONDS = 45
PAGE_READY_TIMEOUT_SECONDS = 45
DIRECT_OPEN_TIMEOUT_SECONDS = 40
DOWNLOAD_TIMEOUT = 120000
POST_SEARCH_WAIT_MS = 1800
DEBUG = True
SKIP_EXISTING = True
SAVE_DEBUG_SCREENSHOT = False

# ===== 新增：断点续跑配置 =====
# 例1：从 type_2 的第 119 个开始，然后自动继续 type_3
RESUME_FROM_TYPE = "type_2"   # None / "" / "type_1" / "type_2" / "type_3"
RESUME_FROM_INDEX = 131       # 1-based，只对 RESUME_FROM_TYPE 生效

# 例2：如果以后只想跑 type_3：
# RESUME_FROM_TYPE = "type_3"
# RESUME_FROM_INDEX = 1

RETRY_PER_SYMBOL = 2
RECOVER_WAIT_MS = 1500

# =========================
# 关键 selector
# =========================
SEARCH_INPUT_SELECTORS = [
    "input[data-qa-class='textbox-idWidget']",
    "input[placeholder='Enter ID or Name'][data-qa-class='textbox-idWidget']",
    "div.idw-typeahead-wrapper input[data-qa-class='textbox-idWidget']",
    "div.tfv-textbox-fake-input input[data-qa-class='textbox-idWidget']",
]

RATIO_READY_TEXT_MARKERS = [
    r"Ratio\s*Analysis",
    r"Profitability",
    r"Liquidity/Coverage",
    r"Valuation",
    r"Current\s+Ratio",
    r"Quick\s+Ratio",
    r"Total\s+Debt/Total\s+Assets",
    r"Return\s+on\s+Assets",
]

# 用于定位 Ratio (%) 那个 tile 的 download 按钮
RATIO_TILE_HEADER_SELECTORS = [
    "div[class*='tile-header-container']",
    "div.tile-header-container_bVZ3ZxoJ",
]

RATIO_TILE_DOWNLOAD_BUTTON_SELECTORS = [
    "div[role='button'][aria-label='Download']",
    "button[aria-label='Download']",
    "[role='button'][aria-label='Download']",
    "[aria-label='Download']",
    "[title='Download']",
    "div[alt='Download Button'][role='button']",
    "div[alt='Download Button']",
    ".tfv-icon-download",
    "[class*='tfv-icon-download']",
    "div[class*='download_']",
]

# =========================
# 工具函数
# =========================
def log(*a):
    if DEBUG:
        print(*a)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def safe_stem(s: str) -> str:
    s = re.sub(r'[\\/*?"<>|:]', "_", s or "")
    return re.sub(r"\s+", " ", s).strip()


def norm_symbol(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-]+", "", (s or "").upper())


def symbol_core(s: str) -> str:
    s = norm_symbol(s)
    return s.split("-")[0] if s else ""


def url_last_token(url: str) -> str:
    u = (url or "").rstrip("/")
    if not u:
        return ""
    return norm_symbol(u.split("/")[-1])


def symbol_like_match(symbol: str, cur_url: str = "", current_val: str = "") -> bool:
    """
    放宽匹配，兼容：
    - MPAD-USA -> MPAD-US
    - SBN-TSE -> SBN-CA
    - 纯数字 / CUSIP / 代码直开
    """
    target = norm_symbol(symbol)
    target_core = symbol_core(symbol)

    candidates = [
        norm_symbol(current_val),
        url_last_token(cur_url),
    ]

    for cand in candidates:
        if not cand:
            continue
        if cand == target:
            return True
        if target_core and cand == target_core:
            return True
        if target_core and cand.startswith(target_core):
            return True
        if target and target.startswith(cand):
            return True

    return False


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    i = 1
    while True:
        p = parent / f"{stem}_{i}{suffix}"
        if not p.exists():
            return p
        i += 1


def ensure_dirs():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for t in TYPE_TO_FILEKEY:
        (OUTPUT_ROOT / t).mkdir(parents=True, exist_ok=True)


def save_debug_screenshot(page: Page, name: str):
    if not SAVE_DEBUG_SCREENSHOT:
        return
    try:
        debug_dir = OUTPUT_ROOT / "_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        outp = debug_dir / f"debug_{safe_stem(name)}.png"
        page.screenshot(path=str(outp), full_page=True)
        log(f"[debug] screenshot saved: {outp}")
    except Exception:
        pass


def route_main(route: Route, request: Request):
    rtype = request.resource_type
    if rtype in ("media", "font"):
        return route.abort()
    return route.continue_()


@contextmanager
def browser_ctx():
    with sync_playwright() as p:
        b = p.chromium.launch(
            headless=HEADLESS,
            args=[
                "--disable-features=PreloadMediaEngagementData,AutofillServerCommunication",
            ],
        )
        ctx = b.new_context(
            viewport={"width": 1400, "height": 900},
            accept_downloads=True,
        )
        ctx.set_default_timeout(8000)
        ctx.route("**/*", route_main)
        page = ctx.new_page()
        yield page, ctx, b
        ctx.close()
        b.close()


def visible_candidates(scope, selectors: List[str], limit_each: int = 80) -> List[Tuple[Locator, dict]]:
    out = []
    seen = set()

    for sel in selectors:
        try:
            loc = scope.locator(sel)
            count = min(loc.count(), limit_each)
        except Exception:
            continue

        for i in range(count):
            item = loc.nth(i)
            try:
                if not item.is_visible():
                    continue
                box = item.bounding_box()
                if not box:
                    continue
                key = (
                    round(box["x"]),
                    round(box["y"]),
                    round(box["width"]),
                    round(box["height"]),
                )
                if key in seen:
                    continue
                seen.add(key)
                out.append((item, box))
            except Exception:
                continue
    return out


def pick_locator(
    scope,
    selectors: List[str],
    prefer: str = "top_left",
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
    limit_each: int = 80,
) -> Optional[Locator]:
    cands = visible_candidates(scope, selectors, limit_each=limit_each)
    filtered = []

    for item, box in cands:
        x = box["x"]
        y = box["y"]
        if x_min is not None and x < x_min:
            continue
        if x_max is not None and x > x_max:
            continue
        if y_min is not None and y < y_min:
            continue
        if y_max is not None and y > y_max:
            continue
        filtered.append((item, box))

    if not filtered:
        return None

    if prefer == "lowest":
        filtered.sort(key=lambda t: (-t[1]["y"], -t[1]["x"]))
    elif prefer == "largest":
        filtered.sort(key=lambda t: (t[1]["width"] * t[1]["height"]), reverse=True)
    elif prefer == "bottom_right":
        filtered.sort(key=lambda t: (-t[1]["y"], -t[1]["x"]))
    elif prefer == "top_right":
        filtered.sort(key=lambda t: (t[1]["y"], -t[1]["x"]))
    else:
        filtered.sort(key=lambda t: (t[1]["y"], t[1]["x"]))

    return filtered[0][0]


def click_locator(loc: Locator, timeout: int = 3000) -> bool:
    try:
        loc.click(timeout=timeout)
        return True
    except Exception:
        pass

    try:
        loc.scroll_into_view_if_needed(timeout=1000)
        loc.click(timeout=timeout)
        return True
    except Exception:
        pass

    try:
        loc.focus()
        loc.click(timeout=timeout, force=True)
        return True
    except Exception:
        pass

    try:
        loc.dispatch_event("click")
        return True
    except Exception:
        return False


def current_url(page: Page) -> str:
    try:
        return page.url or ""
    except Exception:
        return ""


def build_ratio_url(symbol: str) -> str:
    return f"{BASE_URL}/{quote(symbol, safe='')}"


def is_ratio_url(url: str) -> bool:
    u = (url or "").lower()
    return "/workstation/navigator/company-security/ratios/" in u


def looks_like_id_for_direct_open(symbol: str) -> bool:
    s = (symbol or "").strip().upper()
    if not s:
        return False
    if re.fullmatch(r"[A-Z0-9\-\.]{6,}", s):
        if any(ch.isdigit() for ch in s):
            return True
        if "-" in s or "." in s:
            return True
    return False


def sleep_ms(ms: int):
    try:
        time.sleep(ms / 1000.0)
    except Exception:
        pass


# =========================
# 页面识别
# =========================
def frame_has_ratio_markers(fr: Frame) -> bool:
    score = 0
    try:
        body_text = norm_text(fr.locator("body").inner_text(timeout=2000))
    except Exception:
        body_text = ""

    if not body_text:
        return False

    for pat in RATIO_READY_TEXT_MARKERS:
        try:
            if re.search(pat, body_text, flags=re.I):
                score += 1
        except Exception:
            pass

    return score >= 2


def pick_ratio_frame(page: Page) -> Frame:
    best = page.main_frame
    best_score = -1

    for fr in page.frames:
        score = 0
        try:
            body_text = norm_text(fr.locator("body").inner_text(timeout=1500))
        except Exception:
            body_text = ""

        for pat in RATIO_READY_TEXT_MARKERS:
            if re.search(pat, body_text, flags=re.I):
                score += 1

        if score > best_score:
            best = fr
            best_score = score

    return best


def iter_scopes(page: Page):
    yield page
    for fr in page.frames:
        yield fr


def page_has_ratio_content(page: Page) -> bool:
    fr = pick_ratio_frame(page)
    return frame_has_ratio_markers(fr)


def page_is_ratio_analysis(page: Page, require_url: bool = False) -> bool:
    if require_url and not is_ratio_url(current_url(page)):
        return False
    return page_has_ratio_content(page)


def wait_for_ratio_page_ready(
    page: Page,
    timeout_seconds: int = PAGE_READY_TIMEOUT_SECONDS,
    require_url: bool = False
) -> Frame:
    deadline = time.time() + timeout_seconds
    last_fr = page.main_frame

    while time.time() < deadline:
        fr = pick_ratio_frame(page)
        last_fr = fr

        if require_url:
            if is_ratio_url(current_url(page)) and frame_has_ratio_markers(fr):
                try:
                    fr.wait_for_timeout(800)
                except Exception:
                    pass
                return fr
        else:
            if frame_has_ratio_markers(fr):
                try:
                    fr.wait_for_timeout(800)
                except Exception:
                    pass
                return fr

        time.sleep(0.6)

    return last_fr


def wait_login_and_open(page: Page):
    page.goto(START_URL, wait_until="domcontentloaded")
    print("请完成登录与验证码，系统进入 Ratio Analysis 页面后脚本会继续。")

    deadline = time.time() + WAIT_LOGIN_SECONDS
    while time.time() < deadline:
        try:
            fr = pick_ratio_frame(page)
            if frame_has_ratio_markers(fr):
                log("已检测到 Ratio Analysis 页面。")
                return
        except Exception:
            pass
        time.sleep(1.0)

    save_debug_screenshot(page, "login_timeout")
    raise RuntimeError("等待登录完成超时，未检测到 Ratio Analysis 页面。")


def recover_to_ratio_home(page: Page) -> bool:
    log("[recover] 尝试恢复到 Ratio Analysis 首页...")
    try:
        page.goto(START_URL, wait_until="domcontentloaded", timeout=30000)
    except Exception as e:
        log("[recover] goto START_URL 失败：", e)
        try:
            page.reload(wait_until="domcontentloaded", timeout=30000)
        except Exception as e2:
            log("[recover] reload 也失败：", e2)
            return False

    sleep_ms(RECOVER_WAIT_MS)
    return page_has_ratio_content(page) or is_ratio_url(current_url(page))


# =========================
# 读取 input 目录里的 TYPE 文件
# =========================
def find_lookup_file_for_type(type_key: str) -> Path:
    if type_key not in TYPE_TO_FILEKEY:
        raise ValueError(f"未知类型: {type_key}")

    file_key = TYPE_TO_FILEKEY[type_key]

    exact_names = [
        f"ID Lookup Selections {file_key}.xlsx",
        f"ID Lookup Selections {file_key}.xlsm",
        f"ID Lookup Selections {file_key}.csv",
        f"ID Lookup Selections {file_key}.xls",
    ]

    for name in exact_names:
        p = INPUT_DIR / name
        if p.exists():
            return p

    glob_patterns = [
        f"*{file_key}*.xlsx",
        f"*{file_key}*.xlsm",
        f"*{file_key}*.csv",
        f"*{file_key}*.xls",
    ]

    for pat in glob_patterns:
        matches = sorted(INPUT_DIR.glob(pat))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"未在 {INPUT_DIR} 中找到 {type_key} 对应的 ID Lookup Selections 文件。"
    )


def load_symbols_from_csv(path: Path) -> List[str]:
    symbols = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return symbols

    header = [norm_text(x).lower() for x in rows[0]]
    symbol_idx = 0
    if "symbol" in header:
        symbol_idx = header.index("symbol")

    for row in rows[1:]:
        if symbol_idx >= len(row):
            continue
        val = norm_text(row[symbol_idx])
        if val:
            symbols.append(val)

    return symbols


def load_symbols_from_xlsx(path: Path) -> List[str]:
    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]

    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []

    header = [norm_text(str(x) if x is not None else "").lower() for x in rows[0]]
    symbol_idx = 0
    if "symbol" in header:
        symbol_idx = header.index("symbol")

    symbols = []
    for row in rows[1:]:
        if row is None or symbol_idx >= len(row):
            continue
        val = norm_text("" if row[symbol_idx] is None else str(row[symbol_idx]))
        if val:
            symbols.append(val)

    return symbols


def load_symbols_for_type(type_key: str) -> List[str]:
    lookup_path = find_lookup_file_for_type(type_key)
    log(f"[{type_key}] 读取公司列表文件: {lookup_path}")

    suffix = lookup_path.suffix.lower()
    if suffix == ".csv":
        raw = load_symbols_from_csv(lookup_path)
    elif suffix in (".xlsx", ".xlsm"):
        raw = load_symbols_from_xlsx(lookup_path)
    else:
        raise RuntimeError(
            f"[{type_key}] 当前代码不支持该文件格式: {lookup_path.suffix}，请改成 .xlsx / .xlsm / .csv"
        )

    seen = set()
    symbols = []
    for s in raw:
        key = norm_symbol(s)
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        symbols.append(s)

    if not symbols:
        raise RuntimeError(f"[{type_key}] 文件中没有读到有效的 Symbol。")

    return symbols


# =========================
# 直接打开 ratio 页面
# =========================
def open_ratio_direct(page: Page, symbol: str, timeout_seconds: int = DIRECT_OPEN_TIMEOUT_SECONDS) -> bool:
    target_url = build_ratio_url(symbol)
    log("direct open:", target_url)

    # 首次 goto，若遇到网络挂起，补一次恢复
    for nav_try in range(1, 3):
        try:
            page.goto(target_url, wait_until="domcontentloaded", timeout=30000)
            break
        except Exception as e:
            log(f"direct goto failed (try={nav_try}):", e)

            # 有时候页面虽然报错，但已经部分跳转了，先检查一下
            try:
                cur_url = current_url(page)
                fr = pick_ratio_frame(page)
                if is_ratio_url(cur_url) and symbol_like_match(symbol, cur_url, get_search_input_value(page)):
                    if frame_has_ratio_markers(fr):
                        log("direct open success despite goto exception:", cur_url)
                        return True
            except Exception:
                pass

            if nav_try >= 2:
                return False

            recover_to_ratio_home(page)
            sleep_ms(1200)

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        fr = pick_ratio_frame(page)
        cur_url = current_url(page)

        if is_ratio_url(cur_url) and symbol_like_match(symbol, cur_url, get_search_input_value(page)):
            if frame_has_ratio_markers(fr):
                try:
                    page.wait_for_timeout(1000)
                except Exception:
                    time.sleep(1.0)
                log("direct open success:", cur_url)
                return True

        time.sleep(0.5)

    # 再给一次 reload 机会
    try:
        page.reload(wait_until="domcontentloaded")
    except Exception:
        pass

    deadline = time.time() + 15
    while time.time() < deadline:
        fr = pick_ratio_frame(page)
        cur_url = current_url(page)

        if is_ratio_url(cur_url) and symbol_like_match(symbol, cur_url, get_search_input_value(page)):
            if frame_has_ratio_markers(fr):
                try:
                    page.wait_for_timeout(1000)
                except Exception:
                    time.sleep(1.0)
                log("direct open success after reload:", cur_url)
                return True

        time.sleep(0.5)

    # 最后再宽松等一小段，避免已经是 ratio 页但 markers 还没完全稳定
    fr = wait_for_ratio_page_ready(page, timeout_seconds=8, require_url=False)
    cur_url = current_url(page)
    if is_ratio_url(cur_url) and symbol_like_match(symbol, cur_url, get_search_input_value(page)):
        if frame_has_ratio_markers(fr):
            log("direct open success after extra wait:", cur_url)
            return True

    log("direct open not confirmed, current url:", current_url(page))
    return False


# =========================
# 搜索栏切换公司
# =========================
def find_search_input(page: Page) -> Optional[Locator]:
    for scope in iter_scopes(page):
        for sel in SEARCH_INPUT_SELECTORS:
            try:
                base = scope.locator(sel)
                if base.count() <= 0:
                    continue
                loc = base.first
                if loc.is_visible():
                    return loc
            except Exception:
                pass
    return None


def get_search_input_value(page: Page) -> str:
    inp = find_search_input(page)
    if not inp:
        return ""
    try:
        return norm_text(inp.input_value())
    except Exception:
        try:
            return norm_text(inp.get_attribute("value") or "")
        except Exception:
            return ""


def wait_for_symbol_loaded(page: Page, symbol: str, prev_url: str, timeout_seconds: int = SEARCH_TIMEOUT_SECONDS) -> bool:
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        fr = pick_ratio_frame(page)
        ready = frame_has_ratio_markers(fr)

        cur_url = current_url(page)
        current_val = get_search_input_value(page)

        if ready and is_ratio_url(cur_url):
            if symbol_like_match(symbol, cur_url, current_val) or cur_url != prev_url:
                try:
                    page.wait_for_timeout(1000)
                except Exception:
                    time.sleep(1.0)
                return True

        time.sleep(0.5)

    return False


def switch_company_via_search(page: Page, symbol: str) -> bool:
    inp = find_search_input(page)
    if not inp:
        log("未找到左上角搜索框。")
        return False

    prev_url = current_url(page)

    try:
        inp.click(timeout=2000)
    except Exception:
        pass

    try:
        inp.press("Control+A")
        inp.press("Backspace")
    except Exception:
        pass

    try:
        inp.fill(symbol)
    except Exception:
        try:
            inp.click()
            inp.type(symbol, delay=20)
        except Exception:
            log("搜索框输入失败：", symbol)
            return False

    try:
        inp.press("Enter")
    except Exception:
        try:
            page.keyboard.press("Enter")
        except Exception:
            log("搜索框回车失败：", symbol)
            return False

    try:
        page.wait_for_timeout(POST_SEARCH_WAIT_MS)
    except Exception:
        time.sleep(POST_SEARCH_WAIT_MS / 1000)

    if wait_for_symbol_loaded(page, symbol, prev_url, timeout_seconds=SEARCH_TIMEOUT_SECONDS):
        return True

    # 再额外给一点加载时间，兼容 USA -> US 这种变体
    fr = wait_for_ratio_page_ready(page, timeout_seconds=8, require_url=False)
    cur_url = current_url(page)
    if is_ratio_url(cur_url) and symbol_like_match(symbol, cur_url, get_search_input_value(page)):
        if frame_has_ratio_markers(fr):
            return True

    log("搜索方式未成功进入 ratio，当前 URL：", current_url(page))
    return False


def switch_company(page: Page, symbol: str, type_key: str) -> bool:
    direct_first = type_key in {"type_2", "type_3"} or looks_like_id_for_direct_open(symbol)

    if direct_first:
        if open_ratio_direct(page, symbol, timeout_seconds=DIRECT_OPEN_TIMEOUT_SECONDS):
            return True

        log("direct open failed, fallback to search:", symbol)
        if switch_company_via_search(page, symbol):
            if page_is_ratio_analysis(page, require_url=True):
                return True
            return open_ratio_direct(page, symbol, timeout_seconds=25)
        return False

    if switch_company_via_search(page, symbol):
        if page_is_ratio_analysis(page, require_url=True):
            return True

        log("搜索已返回内容，但 URL 不是 ratio，尝试强制改写：", current_url(page))
        if open_ratio_direct(page, symbol, timeout_seconds=25):
            return True

    return open_ratio_direct(page, symbol, timeout_seconds=25)


# =========================
# 下载弹窗识别
# =========================
def find_download_confirm_button(page: Page) -> Optional[Locator]:
    footer_selectors = [
        "div[class*='dialog-footer-primary']",
        "div[class*='dialog-footer']",
    ]

    button_selectors = [
        "div[role='button']",
        ".tfv-button[role='button']",
        ".tfv-button",
        "button",
    ]

    for scope in iter_scopes(page):
        for footer_sel in footer_selectors:
            try:
                footers = scope.locator(footer_sel)
                footer_count = min(footers.count(), 30)
            except Exception:
                continue

            for i in range(footer_count):
                footer = footers.nth(i)
                try:
                    if not footer.is_visible():
                        continue
                except Exception:
                    continue

                try:
                    footer_text = norm_text(footer.inner_text()).lower()
                except Exception:
                    footer_text = ""

                if "download" not in footer_text or "cancel" not in footer_text:
                    continue

                for btn_sel in button_selectors:
                    try:
                        btns = footer.locator(btn_sel)
                        btn_count = min(btns.count(), 20)
                    except Exception:
                        continue

                    for j in range(btn_count):
                        btn = btns.nth(j)
                        try:
                            if not btn.is_visible():
                                continue
                            txt = norm_text(btn.inner_text()).lower()
                            if txt == "download":
                                return btn
                        except Exception:
                            continue

                content_selectors = [
                    "div[class*='tfv-button-content']",
                    ".tfv-button-content",
                ]
                for csel in content_selectors:
                    try:
                        contents = footer.locator(csel)
                        ccount = min(contents.count(), 20)
                    except Exception:
                        continue

                    for k in range(ccount):
                        content = contents.nth(k)
                        try:
                            if not content.is_visible():
                                continue
                            txt = norm_text(content.inner_text()).lower()
                            if txt != "download":
                                continue
                        except Exception:
                            continue

                        try:
                            parent_btn = content.locator("xpath=ancestor::div[@role='button'][1]").first
                            if parent_btn.count() and parent_btn.is_visible():
                                return parent_btn
                        except Exception:
                            pass

    return None


def wait_download_dialog(page: Page, timeout_seconds: int = 15):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        confirm_btn = find_download_confirm_button(page)
        if confirm_btn is not None:
            return True, confirm_btn
        time.sleep(0.2)
    return False, None


# =========================
# Ratio (%) tile 下载按钮定位
# =========================
def _find_ratio_tile_header(scope) -> Optional[Locator]:
    for sel in RATIO_TILE_HEADER_SELECTORS:
        try:
            headers = scope.locator(sel)
            count = min(headers.count(), 60)
        except Exception:
            continue

        for i in range(count):
            header = headers.nth(i)
            try:
                if not header.is_visible():
                    continue
                txt = norm_text(header.inner_text()).lower()
            except Exception:
                continue

            if "ratio" in txt:
                return header
    return None


def _find_clickable_download_within(root: Locator) -> Optional[Locator]:
    for sel in RATIO_TILE_DOWNLOAD_BUTTON_SELECTORS:
        try:
            locs = root.locator(sel)
            count = min(locs.count(), 40)
        except Exception:
            continue

        for i in range(count):
            loc = locs.nth(i)
            try:
                if not loc.is_visible():
                    continue
            except Exception:
                continue

            try:
                role = (loc.get_attribute("role") or "").lower()
                aria = (loc.get_attribute("aria-label") or "").lower()
                alt = (loc.get_attribute("alt") or "").lower()
                cls = (loc.get_attribute("class") or "").lower()

                if role == "button" or "download" in aria or "download button" in alt:
                    return loc

                if "download" in cls or "tfv-icon-download" in cls:
                    parent_btn = loc.locator("xpath=ancestor::*[@role='button' or self::button][1]").first
                    if parent_btn.count():
                        try:
                            if parent_btn.is_visible():
                                return parent_btn
                        except Exception:
                            pass
            except Exception:
                continue
    return None


def find_ratio_tile_download_button(page: Page) -> Optional[Locator]:
    scopes = [pick_ratio_frame(page), page]
    for scope in scopes:
        header = _find_ratio_tile_header(scope)
        if not header:
            continue

        btn = _find_clickable_download_within(header)
        if btn:
            return btn

        try:
            parent_tile = header.locator(
                "xpath=ancestor::*[contains(@class,'tfv-tile') or contains(@class,'tile')][1]"
            ).first
            if parent_tile.count():
                btn = _find_clickable_download_within(parent_tile)
                if btn:
                    return btn
        except Exception:
            pass

    fallback_selectors = [
        "div[role='button'][aria-label='Download']",
        "button[aria-label='Download']",
        "[aria-label='Download']",
        "[title='Download']",
        "div[alt='Download Button'][role='button']",
        "div[alt='Download Button']",
        ".tfv-icon-download",
        "[class*='tfv-icon-download']",
        "div[class*='download_']",
        "div[role='button']",
        "button",
    ]

    btn = pick_locator(
        pick_ratio_frame(page),
        fallback_selectors,
        prefer="top_right",
        x_min=900,
        y_min=80,
        y_max=380,
        limit_each=300,
    )
    if btn:
        try:
            cls = (btn.get_attribute("class") or "").lower()
            role = (btn.get_attribute("role") or "").lower()
            if role == "button":
                return btn
            if "download" in cls or "tfv-icon-download" in cls:
                parent_btn = btn.locator("xpath=ancestor::*[@role='button' or self::button][1]").first
                if parent_btn.count():
                    return parent_btn
        except Exception:
            pass
        return btn

    return None


def wait_for_ratio_tile_download_button(page: Page, timeout_seconds: int = 15) -> Optional[Locator]:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        btn = find_ratio_tile_download_button(page)
        if btn:
            return btn
        time.sleep(0.4)
    return None


# =========================
# 下载 Excel
# =========================
def download_current_excel(page: Page, symbol: str, output_dir: Path) -> Optional[Path]:
    if not page_is_ratio_analysis(page, require_url=True):
        log("当前页面不是 ratio，尝试直接修正：", current_url(page))
        ok = open_ratio_direct(page, symbol, timeout_seconds=30)
        if not ok:
            log("无法打开正确的 ratio 页面：", symbol, current_url(page))
            save_debug_screenshot(page, f"not_ratio_page_{symbol}")
            return None

    wait_for_ratio_page_ready(page, timeout_seconds=40, require_url=True)

    try:
        page.wait_for_timeout(1500)
    except Exception:
        time.sleep(1.5)

    btn = wait_for_ratio_tile_download_button(page, timeout_seconds=15)
    if not btn:
        log("未找到 Ratio (%) 表格下载按钮。当前URL：", current_url(page))
        save_debug_screenshot(page, f"ratio_download_btn_not_found_{symbol}")
        return None

    if not click_locator(btn, timeout=4000):
        log("Ratio (%) 下载按钮点击失败。当前URL：", current_url(page))
        save_debug_screenshot(page, f"ratio_download_btn_click_failed_{symbol}")
        return None

    ok, confirm_btn = wait_download_dialog(page, timeout_seconds=12)
    if not ok or not confirm_btn:
        log("未识别到下载弹窗。当前URL：", current_url(page))
        save_debug_screenshot(page, f"download_dialog_not_found_{symbol}")
        return None

    try:
        with page.expect_download(timeout=DOWNLOAD_TIMEOUT) as ev:
            if not click_locator(confirm_btn, timeout=4000):
                raise RuntimeError("弹窗中的 Download 点击失败")
        dl: Download = ev.value
    except Exception as e:
        log("等待下载失败：", e)
        save_debug_screenshot(page, f"download_expect_failed_{symbol}")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = unique_path(output_dir / f"{safe_stem(symbol)}.xlsx")
    dl.save_as(str(save_path))
    return save_path


# =========================
# 续跑计划
# =========================
def build_run_plan() -> List[Tuple[str, int]]:
    ordered = ["type_1", "type_2", "type_3"]

    resume_type = (RESUME_FROM_TYPE or "").strip()
    if not resume_type:
        return [(t, 1) for t in ordered]

    if resume_type not in ordered:
        raise ValueError(f"RESUME_FROM_TYPE 配置非法: {resume_type}")

    out = []
    started = False
    for t in ordered:
        if not started:
            if t != resume_type:
                continue
            started = True
            out.append((t, max(1, int(RESUME_FROM_INDEX))))
        else:
            out.append((t, 1))
    return out


# =========================
# 单个 type 的处理
# =========================
def process_one_type(page: Page, type_key: str, start_index: int = 1) -> Dict[str, object]:
    output_dir = OUTPUT_ROOT / type_key
    symbols = load_symbols_for_type(type_key)

    total_symbols = len(symbols)
    start_index = max(1, int(start_index))

    print(f"\n==================== {type_key} ====================")
    print(f"[{type_key}] 共读取到 {total_symbols} 个 Symbol。")
    print(f"[{type_key}] 输出目录：{output_dir.resolve()}")
    print(f"[{type_key}] 本轮从第 {start_index} 个开始。")

    if start_index > total_symbols:
        print(f"[{type_key}] start_index={start_index} 超过总数 {total_symbols}，该 type 直接跳过。")
        return {
            "type_key": type_key,
            "total": total_symbols,
            "success": 0,
            "failed": [],
            "skipped_existing": 0,
        }

    success = 0
    failed = []
    skipped_existing = 0

    for idx in range(start_index, total_symbols + 1):
        symbol = symbols[idx - 1]
        print(f"\n[{type_key}] [{idx}/{total_symbols}] 开始处理：{symbol}")

        target_file = output_dir / f"{safe_stem(symbol)}.xlsx"
        if SKIP_EXISTING and target_file.exists():
            print(f"  - 已存在导出文件，跳过：{target_file.name}")
            skipped_existing += 1
            continue

        done = False
        last_reason = "unknown"

        for attempt in range(1, RETRY_PER_SYMBOL + 1):
            if attempt > 1:
                print(f"  - 重试第 {attempt} 次：{symbol}")

            try:
                ok = switch_company(page, symbol, type_key=type_key)
                if not ok:
                    last_reason = "switch_failed"
                    save_debug_screenshot(page, f"switch_failed_{symbol}")
                else:
                    outp = download_current_excel(page, symbol, output_dir=output_dir)
                    if outp:
                        print(f"  ✓ 下载完成：{outp}")
                        success += 1
                        done = True
                        break
                    else:
                        last_reason = "download_failed"

            except Exception as e:
                last_reason = f"unexpected_error: {e}"
                log(f"[{type_key}] [{idx}/{total_symbols}] unexpected error on {symbol}: {e}")

            if attempt < RETRY_PER_SYMBOL:
                recover_to_ratio_home(page)
                sleep_ms(RECOVER_WAIT_MS)

        if not done:
            if last_reason.startswith("switch_failed"):
                print(f"  × 切换公司失败：{symbol}")
            elif last_reason.startswith("download_failed"):
                print(f"  × 下载失败：{symbol}")
            else:
                print(f"  × 处理异常：{symbol} | {last_reason}")
            failed.append((symbol, last_reason))

    print(f"\n[{type_key}] 完成。")
    print(f"[{type_key}] 本轮新下载：{success}")
    print(f"[{type_key}] 已存在跳过：{skipped_existing}")
    print(f"[{type_key}] 失败数量：{len(failed)}")

    if failed:
        print(f"[{type_key}] 失败列表：")
        for sym, reason in failed:
            print(f"  - {sym}: {reason}")

    return {
        "type_key": type_key,
        "total": total_symbols,
        "success": success,
        "failed": failed,
        "skipped_existing": skipped_existing,
    }


# =========================
# 主流程
# =========================
def run():
    ensure_dirs()

    run_plan = build_run_plan()
    print("本次运行计划：")
    for t, idx in run_plan:
        print(f"  - {t} 从第 {idx} 个开始")

    all_results = []

    with browser_ctx() as (page, ctx, browser):
        wait_login_and_open(page)

        for type_key, start_idx in run_plan:
            result = process_one_type(page, type_key, start_index=start_idx)
            all_results.append(result)

    print("\n==================== 全部完成 ====================")
    total_symbols = sum(x["total"] for x in all_results)
    total_success = sum(x["success"] for x in all_results)
    total_failed = sum(len(x["failed"]) for x in all_results)
    total_skipped = sum(x.get("skipped_existing", 0) for x in all_results)

    print(f"涉及 type 的总公司数：{total_symbols}")
    print(f"本轮新下载：{total_success}")
    print(f"已存在跳过：{total_skipped}")
    print(f"失败数量：{total_failed}")

    for res in all_results:
        print(
            f"{res['type_key']}: total={res['total']}, "
            f"success={res['success']}, "
            f"skipped_existing={res.get('skipped_existing', 0)}, "
            f"failed={len(res['failed'])}"
        )


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\n用户中断。")