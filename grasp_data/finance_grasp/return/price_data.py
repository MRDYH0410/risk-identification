# price.py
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
START_URL = "https://my.apps.factset.com/workstation/navigator/company-security/price-history/55003T107"
BASE_URL = "https://my.apps.factset.com/workstation/navigator/company-security/price-history"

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
DOWNLOAD_TIMEOUT = 120000
POST_SEARCH_WAIT_MS = 1800
DEBUG = True
SKIP_EXISTING = True
SAVE_DEBUG_SCREENSHOT = False

# =========================
# 关键 selector
# =========================

# 左上角搜索框
SEARCH_INPUT_SELECTORS = [
    "input[data-qa-class='textbox-idWidget']",
    "input[placeholder='Enter ID or Name'][data-qa-class='textbox-idWidget']",
    "div.idw-typeahead-wrapper input[data-qa-class='textbox-idWidget']",
    "div.tfv-textbox-fake-input input[data-qa-class='textbox-idWidget']",
]

# 下载按钮
DOWNLOAD_BUTTON_DIRECT_SELECTORS = [
    "[data-qa-id='price-history-grid-download'] tf-button[on-press='$ctrl.downloadComponent()']",
    "component-download-button[data-qa-id='price-history-grid-download'] tf-button[on-press='$ctrl.downloadComponent()']",
    "tf-button[icon='download'][on-press='$ctrl.downloadComponent()']",
    "[data-qa-id='price-history-grid-download'] tf-button",
    "[data-qa-id='price-history-grid-download']",
]

# 下载弹窗
DOWNLOAD_DIALOG_ROOT_SELECTORS = [
    "tf-dialog-wrap.tf-dialog-modal",
    "tf-dialog-wrap[ng-if='ctrl.open']",
    "tf-dialog-wrap",
]

DOWNLOAD_OK_SELECTORS = [
    "tf-dialog-wrap.tf-dialog-modal tf-button[on-press='$ctrl.ok()']",
    "tf-button[on-press='$ctrl.ok()']",
    "tf-dialog-footer tf-button[on-press='$ctrl.ok()']",
    "tf-button:has-text('OK')",
    "text=/^OK$/i",
]

PRICE_READY_TEXT_MARKERS = [
    "text=/Price\\s*History/i",
    "text=/\\bDate\\b/i",
    "text=/\\bPrice\\b/i",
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
    s = re.sub(r"[\\/*?\"<>|:]", "_", s or "")
    return re.sub(r"\s+", " ", s).strip()


def norm_symbol(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", (s or "").upper())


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
        filtered.sort(key=lambda t: (t[1]["y"], t[1]["x"]), reverse=True)
    elif prefer == "largest":
        filtered.sort(key=lambda t: (t[1]["width"] * t[1]["height"]), reverse=True)
    elif prefer == "bottom_right":
        filtered.sort(key=lambda t: (t[1]["y"], t[1]["x"]), reverse=True)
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


# =========================
# 页面识别
# =========================
def frame_has_price_markers(fr: Frame) -> bool:
    score = 0
    for sel in PRICE_READY_TEXT_MARKERS:
        try:
            if fr.locator(sel).first.is_visible():
                score += 1
        except Exception:
            pass
    return score >= 2


def pick_price_frame(page: Page) -> Frame:
    best = page.main_frame
    best_score = -1

    for fr in page.frames:
        score = 0
        for sel in PRICE_READY_TEXT_MARKERS:
            try:
                if fr.locator(sel).first.is_visible():
                    score += 1
            except Exception:
                pass
        if score > best_score:
            best = fr
            best_score = score

    return best


def iter_scopes(page: Page):
    yield page
    for fr in page.frames:
        yield fr


def wait_for_price_page_ready(page: Page, timeout_seconds: int = 60) -> Frame:
    deadline = time.time() + timeout_seconds
    last_fr = page.main_frame

    while time.time() < deadline:
        fr = pick_price_frame(page)
        last_fr = fr
        if frame_has_price_markers(fr):
            try:
                fr.wait_for_timeout(800)
            except Exception:
                pass
            return fr
        time.sleep(0.8)

    return last_fr


def wait_login_and_open(page: Page):
    page.goto(START_URL, wait_until="domcontentloaded")
    print("请完成登录与验证码，系统进入 Price History 页面后脚本会继续。")

    deadline = time.time() + WAIT_LOGIN_SECONDS
    while time.time() < deadline:
        try:
            fr = pick_price_frame(page)
            if frame_has_price_markers(fr):
                log("已检测到 Price History 页面。")
                return
        except Exception:
            pass
        time.sleep(1.0)

    save_debug_screenshot(page, "login_timeout")
    raise RuntimeError("等待登录完成超时，未检测到 Price History 页面。")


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
# 搜索栏切换公司
# =========================
def find_search_input(page: Page) -> Optional[Locator]:
    for scope in iter_scopes(page):
        for sel in SEARCH_INPUT_SELECTORS:
            try:
                loc = scope.locator(sel).first
                if loc.count() and loc.is_visible():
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
    target = norm_symbol(symbol)
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        fr = pick_price_frame(page)
        ready = frame_has_price_markers(fr)

        current_val = get_search_input_value(page)
        current_val_norm = norm_symbol(current_val)
        url_norm = norm_symbol(page.url)

        if ready and (
            target == current_val_norm
            or target in url_norm
            or page.url != prev_url
        ):
            try:
                page.wait_for_timeout(800)
            except Exception:
                time.sleep(0.8)
            return True

        time.sleep(0.5)

    return False


def switch_company_via_search(page: Page, symbol: str) -> bool:
    inp = find_search_input(page)
    if not inp:
        log("未找到左上角搜索框。")
        return False

    prev_url = page.url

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

    try:
        url = f"{BASE_URL}/{quote(symbol, safe='')}"
        log("搜索栏切换超时，回退到直接 URL：", url)
        page.goto(url, wait_until="domcontentloaded")
        wait_for_price_page_ready(page, timeout_seconds=40)
        return True
    except Exception:
        return False


# =========================
# 下载弹窗
# =========================
def get_download_dialog(page: Page):
    for scope in iter_scopes(page):
        dialog_root = None

        for sel in DOWNLOAD_DIALOG_ROOT_SELECTORS:
            try:
                loc = scope.locator(sel).last
                if loc.count() and loc.is_visible():
                    dialog_root = loc
                    break
            except Exception:
                pass

        if not dialog_root:
            continue

        try:
            txt = norm_text(dialog_root.inner_text()).lower()
        except Exception:
            txt = ""

        if "download" not in txt or "new workbook" not in txt:
            continue

        ok_btn = None
        for sel in DOWNLOAD_OK_SELECTORS:
            try:
                loc = dialog_root.locator(sel).last
                if loc.count() and loc.is_visible():
                    ok_btn = loc
                    break
            except Exception:
                pass

        if ok_btn:
            return scope, dialog_root, ok_btn

    return None, None, None


def wait_download_dialog(page: Page, timeout_seconds: int = 15):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        scope, dialog_root, ok_btn = get_download_dialog(page)
        if scope is not None and dialog_root is not None and ok_btn is not None:
            return scope, dialog_root, ok_btn
        time.sleep(0.2)
    return None, None, None


# =========================
# 下载 Excel
# =========================
def find_table_download_button(page: Page, fr: Frame) -> Optional[Locator]:
    for sel in DOWNLOAD_BUTTON_DIRECT_SELECTORS:
        try:
            loc = fr.locator(sel).first
            if loc.count() and loc.is_visible():
                return loc
        except Exception:
            pass

        try:
            loc = page.locator(sel).first
            if loc.count() and loc.is_visible():
                return loc
        except Exception:
            pass

    fallback_selectors = [
        "tf-button[on-press='$ctrl.downloadComponent()']",
        "[data-qa-id='price-history-grid-download'] tf-button",
        "[data-qa-id*='download' i]",
        ".tf-icon-download",
        "tf-button",
        "button",
        "a",
        "span",
        "div",
    ]

    btn = pick_locator(fr, fallback_selectors, prefer="lowest", y_min=200, limit_each=300)
    if btn:
        return btn

    btn = pick_locator(page, fallback_selectors, prefer="lowest", y_min=200, limit_each=300)
    return btn


def download_current_excel(page: Page, symbol: str, output_dir: Path) -> Optional[Path]:
    fr = wait_for_price_page_ready(page, timeout_seconds=40)

    try:
        page.wait_for_timeout(1000)
    except Exception:
        time.sleep(1.0)

    btn = find_table_download_button(page, fr)
    if not btn:
        log("未找到表格下载按钮。")
        save_debug_screenshot(page, f"download_btn_not_found_{symbol}")
        return None

    if not click_locator(btn, timeout=4000):
        log("下载按钮点击失败。")
        save_debug_screenshot(page, f"download_btn_click_failed_{symbol}")
        return None

    scope, dialog_root, ok_btn = wait_download_dialog(page, timeout_seconds=12)
    if not dialog_root or not ok_btn:
        log("未识别到下载弹窗。")
        save_debug_screenshot(page, f"download_dialog_not_found_{symbol}")
        return None

    try:
        with page.expect_download(timeout=DOWNLOAD_TIMEOUT) as ev:
            if not click_locator(ok_btn, timeout=4000):
                raise RuntimeError("OK 点击失败")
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
# 单个 type 的处理
# =========================
def process_one_type(page: Page, type_key: str) -> Dict[str, object]:
    output_dir = OUTPUT_ROOT / type_key
    symbols = load_symbols_for_type(type_key)

    print(f"\n==================== {type_key} ====================")
    print(f"[{type_key}] 共读取到 {len(symbols)} 个 Symbol。")
    print(f"[{type_key}] 输出目录：{output_dir.resolve()}")

    success = 0
    failed = []

    for idx, symbol in enumerate(symbols, start=1):
        print(f"\n[{type_key}] [{idx}/{len(symbols)}] 开始处理：{symbol}")

        target_file = output_dir / f"{safe_stem(symbol)}.xlsx"
        if SKIP_EXISTING and target_file.exists():
            print(f"  - 已存在导出文件，跳过：{target_file.name}")
            continue

        ok = switch_company_via_search(page, symbol)
        if not ok:
            print(f"  × 切换公司失败：{symbol}")
            failed.append((symbol, "switch_failed"))
            continue

        outp = download_current_excel(page, symbol, output_dir=output_dir)
        if not outp:
            print(f"  × 下载失败：{symbol}")
            failed.append((symbol, "download_failed"))
            continue

        print(f"  ✓ 下载完成：{outp}")
        success += 1

    print(f"\n[{type_key}] 完成。成功下载 {success}/{len(symbols)} 个文件。")
    if failed:
        print(f"[{type_key}] 失败列表：")
        for sym, reason in failed:
            print(f"  - {sym}: {reason}")

    return {
        "type_key": type_key,
        "total": len(symbols),
        "success": success,
        "failed": failed,
    }


# =========================
# 主流程
# =========================
def run():
    ensure_dirs()

    all_results = []

    with browser_ctx() as (page, ctx, browser):
        wait_login_and_open(page)

        for type_key in ["type_1", "type_2", "type_3"]:
            result = process_one_type(page, type_key)
            all_results.append(result)

    print("\n==================== 全部完成 ====================")
    total_symbols = sum(x["total"] for x in all_results)
    total_success = sum(x["success"] for x in all_results)
    total_failed = sum(len(x["failed"]) for x in all_results)

    print(f"总公司数：{total_symbols}")
    print(f"成功下载：{total_success}")
    print(f"失败数量：{total_failed}")

    for res in all_results:
        print(
            f"{res['type_key']}: total={res['total']}, "
            f"success={res['success']}, failed={len(res['failed'])}"
        )


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\n用户中断。")