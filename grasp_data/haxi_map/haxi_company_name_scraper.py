# -*- coding: utf-8 -*-
"""
FactSet ID -> company name mapping scraper

用途
1. 从 grasp_data/haxi_map/haxi_map.xlsx 读取公司 ID。
2. 逐个在 FactSet company-security 页面直接打开或搜索 ID。
3. 从页面顶部公司信息栏提取公司名称，例如：
   <span class="tfv-infobox-link ks-infobox-target">
       DWS Strategic Municipal Income Trust of Benef Interest (KSM)
   </span>
4. 输出 ID 与公司名称的映射表，供 combine_identification 对齐
   Model A 的证券 ID/CUSIP 与 Model B 的 transcript 公司名称。

运行方式
在项目根目录运行：
    python grasp_data/haxi_map/haxi_company_name_scraper.py

或在本文件所在目录运行：
    python haxi_company_name_scraper.py

输入文件
    grasp_data/haxi_map/haxi_map.xlsx

输出文件
    grasp_data/haxi_map/output/haxi_id_company_name_mapping.csv
    grasp_data/haxi_map/output/haxi_id_company_name_failed.csv

说明
- 本脚本沿用之前 FactSet Playwright 爬虫的 direct open + search fallback 逻辑。
- 本脚本只提取页面 header 中的公司名称，不下载任何文件。
- 如果中途停止，重新运行时默认跳过已经成功提取的 ID。
"""

import csv
import json
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

from openpyxl import load_workbook
from playwright.sync_api import (
    Frame,
    Locator,
    Page,
    Request,
    Route,
    sync_playwright,
)


# =========================
# 配置
# =========================
# 用一个已知可打开的页面作为登录入口即可。登录后脚本会逐个切换公司。
START_URL = "https://my.apps.factset.com/workstation/navigator/company-security/balance-sheet/137225108"
BASE_URL = "https://my.apps.factset.com/workstation/navigator/company-security/balance-sheet"

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_ROOT / "haxi_map.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"

OUTPUT_MAPPING_CSV = OUTPUT_DIR / "haxi_id_company_name_mapping.csv"
OUTPUT_FAILED_CSV = OUTPUT_DIR / "haxi_id_company_name_failed.csv"
OUTPUT_SUMMARY_JSON = OUTPUT_DIR / "haxi_id_company_name_summary.json"

HEADLESS = False
WAIT_LOGIN_SECONDS = 180
DIRECT_OPEN_TIMEOUT_SECONDS = 35
SEARCH_TIMEOUT_SECONDS = 45
HEADER_READY_TIMEOUT_SECONDS = 35
POST_SEARCH_WAIT_MS = 1800

# 断点续跑。True 时，已经成功写入 mapping csv 的 input_id 会自动跳过。
SKIP_SUCCESS_EXISTING = True

# 从第几个有效 ID 开始处理，1 表示从第一个开始。用于手动断点。
RESUME_FROM_INDEX = 1

DEBUG = True
SAVE_DEBUG_SCREENSHOT = False


# =========================
# 页面 selector
# =========================
SEARCH_INPUT_SELECTORS = [
    "input[data-qa-class='textbox-idWidget']",
    "input[placeholder='Enter ID or Name'][data-qa-class='textbox-idWidget']",
    "div.idw-typeahead-wrapper input[data-qa-class='textbox-idWidget']",
    "div.tfv-textbox-fake-input input[data-qa-class='textbox-idWidget']",
]

# 目标公司名称所在位置。用户给出的前端结构核心是：
# div.tfv-app-header > div.tfv-app-header-primary > span.tfv-infobox-link.ks-infobox-target
COMPANY_HEADER_SELECTORS = [
    "div.tfv-app-header div.tfv-app-header-primary span.tfv-infobox-link.ks-infobox-target",
    "div.tfv-app-header-primary span.tfv-infobox-link.ks-infobox-target",
    "div.tfv-app-header-primary span.ks-infobox-target",
    "span.tfv-infobox-link.ks-infobox-target",
    ".tfv-app-header-primary .ks-infobox-target",
    ".ks-infobox-target",
]


# =========================
# 工具函数
# =========================
def log(*a):
    if DEBUG:
        print(*a)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def norm_key(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", (s or "").upper())


def safe_stem(s: str) -> str:
    s = re.sub(r'[\\/*?"<>|:]', "_", s or "")
    return re.sub(r"\s+", " ", s).strip()


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def route_main(route: Route, request: Request):
    # FactSet 页面里 font/media 会拖慢页面，保持之前脚本的轻量拦截策略。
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
            accept_downloads=False,
        )
        ctx.set_default_timeout(8000)
        ctx.route("**/*", route_main)
        page = ctx.new_page()
        try:
            yield page, ctx, b
        finally:
            ctx.close()
            b.close()


def save_debug_screenshot(page: Page, name: str):
    if not SAVE_DEBUG_SCREENSHOT:
        return
    try:
        outp = LOG_DIR / f"debug_{safe_stem(name)}.png"
        page.screenshot(path=str(outp), full_page=True)
        log(f"[debug] screenshot saved: {outp}")
    except Exception:
        pass


def iter_scopes(page: Page) -> Iterable[object]:
    yield page
    for fr in page.frames:
        yield fr


def current_url(page: Page) -> str:
    try:
        return page.url or ""
    except Exception:
        return ""


def build_company_url(input_id: str) -> str:
    return f"{BASE_URL}/{quote(str(input_id).strip(), safe='')}"


def is_company_security_url(url: str) -> bool:
    return "/workstation/navigator/company-security/" in (url or "").lower()


def looks_like_id_for_direct_open(input_id: str) -> bool:
    s = (input_id or "").strip().upper()
    if not s:
        return False

    # CUSIP / ISIN-like / ticker-market suffix 一般可以直接拼 URL。
    if re.fullmatch(r"[A-Z0-9\-\.]{4,}", s):
        if any(ch.isdigit() for ch in s):
            return True
        if "-" in s:
            return True
        if "." in s:
            return True

    return False


# =========================
# 读取 haxi_map.xlsx
# =========================
def detect_id_column(header: List[str]) -> int:
    normalized = [norm_text(h).lower() for h in header]
    candidates = [
        "symbol",
        "id",
        "input_id",
        "company_id",
        "finance_company_id",
        "cusip",
        "ticker",
        "tic",
        "factset_id",
        "security_id",
        "security",
    ]
    for name in candidates:
        if name in normalized:
            return normalized.index(name)

    # 如果没有标准列名，则默认使用第一列。
    return 0


def load_haxi_ids(path: Path = INPUT_FILE) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"未找到输入文件：{path}\n"
            f"请把包含公司 ID 的 haxi_map.xlsx 放在 grasp_data/haxi_map/ 文件夹内。"
        )

    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        raise RuntimeError(f"输入文件为空：{path}")

    header = [norm_text("" if x is None else str(x)) for x in rows[0]]
    id_idx = detect_id_column(header)

    out: List[Dict[str, str]] = []
    seen = set()

    for excel_row_no, row in enumerate(rows[1:], start=2):
        if row is None or id_idx >= len(row):
            continue

        input_id = norm_text("" if row[id_idx] is None else str(row[id_idx]))
        if not input_id:
            continue

        dedup_key = norm_key(input_id)
        if not dedup_key or dedup_key in seen:
            continue
        seen.add(dedup_key)

        record: Dict[str, str] = {
            "row_index": str(len(out) + 1),
            "excel_row_no": str(excel_row_no),
            "input_id": input_id,
        }

        for cidx, col_name in enumerate(header):
            if not col_name:
                continue
            val = ""
            if cidx < len(row) and row[cidx] is not None:
                val = norm_text(str(row[cidx]))
            # 保留原始列，避免与标准字段冲突。
            key = f"input__{col_name}"
            record[key] = val

        out.append(record)

    if not out:
        raise RuntimeError(f"{path} 中没有读到有效公司 ID。")

    return out


def load_existing_success_ids(path: Path = OUTPUT_MAPPING_CSV) -> set:
    if not path.exists():
        return set()
    success = set()
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                status = norm_text(row.get("status", "")).lower()
                input_id = norm_text(row.get("input_id", ""))
                if input_id and status == "success":
                    success.add(norm_key(input_id))
    except Exception:
        return set()
    return success


def append_csv(path: Path, row: Dict[str, object], fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# =========================
# 页面元素读取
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


def extract_company_header_text(page: Page) -> str:
    """提取用户指定的 FactSet 页面顶部公司名称 span 文本。"""
    for scope in iter_scopes(page):
        for sel in COMPANY_HEADER_SELECTORS:
            try:
                loc = scope.locator(sel)
                count = min(loc.count(), 20)
            except Exception:
                continue

            for i in range(count):
                item = loc.nth(i)
                try:
                    if not item.is_visible():
                        continue
                    txt = norm_text(item.inner_text(timeout=1500))
                    if txt and not txt.lower().startswith("inboxlink"):
                        return txt
                except Exception:
                    continue
    return ""


def parse_header_company_and_ticker(header_text: str) -> Tuple[str, str]:
    """
    将类似 'DWS Strategic Municipal Income Trust of Benef Interest (KSM)'
    拆成 company_name_clean 和 ticker_from_header。

    注意：公司名中也可能有括号，例如 Columbia Bancorp (Oregon)。
    因此只在最后一个括号内容像 ticker/security code 时才拆分。
    """
    raw = norm_text(header_text)
    if not raw:
        return "", ""

    m = re.match(r"^(?P<name>.+?)\s*\((?P<ticker>[A-Za-z0-9.\-:]{1,15})\)\s*$", raw)
    if not m:
        return raw, ""

    possible_ticker = norm_text(m.group("ticker"))
    name = norm_text(m.group("name"))

    # 防止把 (Oregon) 这种地名错误拆成 ticker。
    # ticker 通常含大写字母/数字/.:-，且不应是常见长单词。
    if re.fullmatch(r"[A-Z0-9.\-:]{1,15}", possible_ticker):
        return name, possible_ticker

    return raw, ""


def wait_for_company_header(page: Page, timeout_seconds: int = HEADER_READY_TIMEOUT_SECONDS) -> str:
    deadline = time.time() + timeout_seconds
    last = ""
    while time.time() < deadline:
        header = extract_company_header_text(page)
        if header:
            try:
                page.wait_for_timeout(500)
            except Exception:
                time.sleep(0.5)
            return header
        time.sleep(0.4)
    return last


# =========================
# 打开/搜索公司
# =========================
def wait_login_and_open(page: Page):
    page.goto(START_URL, wait_until="domcontentloaded")
    print("请完成登录与验证码。检测到 FactSet 公司页面 header 后脚本会继续。")

    deadline = time.time() + WAIT_LOGIN_SECONDS
    while time.time() < deadline:
        header = extract_company_header_text(page)
        if header:
            log("已检测到公司页面 header：", header)
            return
        time.sleep(1.0)

    save_debug_screenshot(page, "login_timeout")
    raise RuntimeError("等待登录完成超时，未检测到公司页面 header。")


def open_company_direct(page: Page, input_id: str, timeout_seconds: int = DIRECT_OPEN_TIMEOUT_SECONDS) -> bool:
    target_url = build_company_url(input_id)
    log("direct open:", target_url)

    try:
        page.goto(target_url, wait_until="domcontentloaded")
    except Exception as e:
        log("direct goto failed:", e)
        return False

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        header = extract_company_header_text(page)
        cur_url = current_url(page)
        if header and is_company_security_url(cur_url):
            log("direct open success:", cur_url, "|", header)
            return True
        time.sleep(0.5)

    # 给一次 reload 机会。
    try:
        page.reload(wait_until="domcontentloaded")
    except Exception:
        pass

    deadline = time.time() + 12
    while time.time() < deadline:
        header = extract_company_header_text(page)
        cur_url = current_url(page)
        if header and is_company_security_url(cur_url):
            log("direct open success after reload:", cur_url, "|", header)
            return True
        time.sleep(0.5)

    log("direct open not confirmed, current url:", current_url(page))
    return False


def wait_for_id_loaded(page: Page, input_id: str, prev_url: str, timeout_seconds: int = SEARCH_TIMEOUT_SECONDS) -> bool:
    target = norm_key(input_id)
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        header = extract_company_header_text(page)
        cur_url = current_url(page)
        current_val = get_search_input_value(page)

        if header and is_company_security_url(cur_url):
            current_val_norm = norm_key(current_val)
            url_norm = norm_key(cur_url)
            if target == current_val_norm or target in url_norm or cur_url != prev_url:
                try:
                    page.wait_for_timeout(600)
                except Exception:
                    time.sleep(0.6)
                return True

        time.sleep(0.5)

    return False


def switch_company_via_search(page: Page, input_id: str) -> bool:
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
        inp.fill(input_id)
    except Exception:
        try:
            inp.click()
            inp.type(input_id, delay=20)
        except Exception:
            log("搜索框输入失败：", input_id)
            return False

    try:
        inp.press("Enter")
    except Exception:
        try:
            page.keyboard.press("Enter")
        except Exception:
            log("搜索框回车失败：", input_id)
            return False

    try:
        page.wait_for_timeout(POST_SEARCH_WAIT_MS)
    except Exception:
        time.sleep(POST_SEARCH_WAIT_MS / 1000)

    if wait_for_id_loaded(page, input_id, prev_url, timeout_seconds=SEARCH_TIMEOUT_SECONDS):
        return True

    log("搜索方式未成功进入公司页面，当前 URL：", current_url(page))
    return False


def switch_company(page: Page, input_id: str) -> Tuple[bool, str]:
    """
    返回：
        ok, method
    """
    direct_first = looks_like_id_for_direct_open(input_id)

    if direct_first:
        if open_company_direct(page, input_id, timeout_seconds=DIRECT_OPEN_TIMEOUT_SECONDS):
            return True, "direct_open"

        log("direct open failed, fallback to search:", input_id)
        if switch_company_via_search(page, input_id):
            return True, "search_fallback"

        return False, "direct_and_search_failed"

    if switch_company_via_search(page, input_id):
        return True, "search"

    log("search failed, fallback to direct open:", input_id)
    if open_company_direct(page, input_id, timeout_seconds=25):
        return True, "direct_fallback"

    return False, "search_and_direct_failed"


# =========================
# 单个 ID 处理
# =========================
def build_output_row(base_record: Dict[str, str], status: str, **kwargs) -> Dict[str, object]:
    row = dict(base_record)
    row.update(
        {
            "status": status,
            "processed_at": now_iso(),
            "resolved_header_text": kwargs.get("resolved_header_text", ""),
            "resolved_company_name": kwargs.get("resolved_company_name", ""),
            "resolved_ticker_from_header": kwargs.get("resolved_ticker_from_header", ""),
            "resolved_url": kwargs.get("resolved_url", ""),
            "search_input_value": kwargs.get("search_input_value", ""),
            "method": kwargs.get("method", ""),
            "reason": kwargs.get("reason", ""),
        }
    )
    return row


def get_all_fieldnames(records: List[Dict[str, str]]) -> List[str]:
    base_fields = [
        "row_index",
        "excel_row_no",
        "input_id",
        "status",
        "processed_at",
        "resolved_header_text",
        "resolved_company_name",
        "resolved_ticker_from_header",
        "resolved_url",
        "search_input_value",
        "method",
        "reason",
    ]
    extra = []
    for r in records:
        for k in r.keys():
            if k not in base_fields and k not in extra:
                extra.append(k)
    return base_fields + extra


def process_one_id(page: Page, record: Dict[str, str]) -> Dict[str, object]:
    input_id = record["input_id"]

    ok, method = switch_company(page, input_id)
    if not ok:
        save_debug_screenshot(page, f"switch_failed_{input_id}")
        return build_output_row(
            record,
            status="failed",
            method=method,
            reason="switch_company_failed",
            resolved_url=current_url(page),
            search_input_value=get_search_input_value(page),
        )

    header_text = wait_for_company_header(page, timeout_seconds=HEADER_READY_TIMEOUT_SECONDS)
    if not header_text:
        save_debug_screenshot(page, f"header_not_found_{input_id}")
        return build_output_row(
            record,
            status="failed",
            method=method,
            reason="company_header_not_found",
            resolved_url=current_url(page),
            search_input_value=get_search_input_value(page),
        )

    company_name, ticker = parse_header_company_and_ticker(header_text)
    return build_output_row(
        record,
        status="success",
        method=method,
        resolved_header_text=header_text,
        resolved_company_name=company_name,
        resolved_ticker_from_header=ticker,
        resolved_url=current_url(page),
        search_input_value=get_search_input_value(page),
    )


# =========================
# 主流程
# =========================
def run():
    ensure_dirs()
    records = load_haxi_ids(INPUT_FILE)
    fieldnames = get_all_fieldnames(records)

    print("==================== HAXI ID -> Company Name Mapping ====================")
    print(f"输入文件：{INPUT_FILE.resolve()}")
    print(f"共读取到 {len(records)} 个唯一 ID。")
    print(f"输出文件：{OUTPUT_MAPPING_CSV.resolve()}")

    existing_success = load_existing_success_ids(OUTPUT_MAPPING_CSV) if SKIP_SUCCESS_EXISTING else set()
    if existing_success:
        print(f"检测到已成功处理 ID：{len(existing_success)} 个，将自动跳过。")

    results = []
    success_count = 0
    failed_count = 0
    skipped_count = 0

    with browser_ctx() as (page, ctx, browser):
        wait_login_and_open(page)

        for idx, record in enumerate(records, start=1):
            input_id = record["input_id"]

            if idx < RESUME_FROM_INDEX:
                skipped_count += 1
                continue

            if SKIP_SUCCESS_EXISTING and norm_key(input_id) in existing_success:
                print(f"\n[{idx}/{len(records)}] 已有成功记录，跳过：{input_id}")
                skipped_count += 1
                continue

            print(f"\n[{idx}/{len(records)}] 开始处理：{input_id}")
            row = process_one_id(page, record)
            results.append(row)

            if row["status"] == "success":
                success_count += 1
                print(
                    f"  ✓ {input_id} -> {row.get('resolved_company_name', '')} "
                    f"({row.get('resolved_ticker_from_header', '')})"
                )
                append_csv(OUTPUT_MAPPING_CSV, row, fieldnames)
            else:
                failed_count += 1
                print(f"  × {input_id}: {row.get('reason', '')}")
                append_csv(OUTPUT_FAILED_CSV, row, fieldnames)

    summary = {
        "input_file": str(INPUT_FILE.resolve()),
        "output_mapping_csv": str(OUTPUT_MAPPING_CSV.resolve()),
        "output_failed_csv": str(OUTPUT_FAILED_CSV.resolve()),
        "total_unique_ids": len(records),
        "success_this_run": success_count,
        "failed_this_run": failed_count,
        "skipped_this_run": skipped_count,
        "skip_success_existing": SKIP_SUCCESS_EXISTING,
        "resume_from_index": RESUME_FROM_INDEX,
        "finished_at": now_iso(),
    }
    with open(OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n==================== 全部完成 ====================")
    print(f"本次成功：{success_count}")
    print(f"本次失败：{failed_count}")
    print(f"本次跳过：{skipped_count}")
    print(f"映射输出：{OUTPUT_MAPPING_CSV}")
    print(f"失败输出：{OUTPUT_FAILED_CSV}")


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\n用户中断。")


