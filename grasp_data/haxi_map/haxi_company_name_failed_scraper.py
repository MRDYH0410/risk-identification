# -*- coding: utf-8 -*-
"""
Fix wrong Company/Security rows in haxi_id_company_name_recovered.csv

Purpose
1. Read output/haxi_id_company_name_recovered.csv, not failed.csv.
2. Find rows whose extracted company name is wrongly recorded as Company/Security.
3. Re-open/search those input_id values in FactSet.
4. Re-extract the real company/fund/security name from the correct page header DOM.
5. Write a full corrected file:
      output/haxi_id_company_name_recovered_fixed.csv
   and a still-failed file:
      output/haxi_id_company_name_recovered_company_security_still_failed.csv

Place this file in the same folder as haxi_company_name_failed_scraper.py:
      grasp_data/haxi_map/haxi_company_name_recovered_fix_scraper.py
"""

import csv
import json
import re
import shutil
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

from playwright.sync_api import (
    Locator,
    Page,
    Request,
    Route,
    sync_playwright,
)


# =========================
# Config
# =========================
START_URL = "https://my.apps.factset.com/workstation/navigator/company-security/balance-sheet/137225108"
BASE_URL = "https://my.apps.factset.com/workstation/navigator/company-security/balance-sheet"

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
LOG_DIR = PROJECT_ROOT / "logs"

# Important: target file is recovered.csv, not failed.csv
INPUT_RECOVERED_CSV = OUTPUT_DIR / "haxi_id_company_name_recovered.csv"

OUTPUT_FIXED_CSV = OUTPUT_DIR / "haxi_id_company_name_recovered_fixed.csv"
OUTPUT_STILL_FAILED_CSV = OUTPUT_DIR / "haxi_id_company_name_recovered_company_security_still_failed.csv"
OUTPUT_SUMMARY_JSON = OUTPUT_DIR / "haxi_id_company_name_recovered_fix_summary.json"

# Safer default: do not overwrite the original recovered.csv automatically.
# After checking recovered_fixed.csv, replace manually if needed.
OVERWRITE_RECOVERED_CSV = False

HEADLESS = False
WAIT_LOGIN_SECONDS = 180
DIRECT_OPEN_TIMEOUT_SECONDS = 35
SEARCH_TIMEOUT_SECONDS = 45
HEADER_READY_TIMEOUT_SECONDS = 35
POST_SEARCH_WAIT_MS = 1800

# Start from the N-th bad row, 1 means from the first bad row.
RESUME_FROM_BAD_INDEX = 1

DEBUG = True
SAVE_DEBUG_SCREENSHOT = True


# =========================
# Selectors
# =========================
SEARCH_INPUT_SELECTORS = [
    "input[data-qa-class='textbox-idWidget']",
    "input[placeholder='Enter ID or Name'][data-qa-class='textbox-idWidget']",
    "div.idw-typeahead-wrapper input[data-qa-class='textbox-idWidget']",
    "div.tfv-textbox-fake-input input[data-qa-class='textbox-idWidget']",
]

# Safe selectors for login detection only.
SAFE_COMPANY_HEADER_SELECTORS = [
    "div.tfv-app-header div.tfv-app-header-primary span.tfv-infobox-link.ks-infobox-target",
    "div.tfv-app-header-primary span.tfv-infobox-link.ks-infobox-target",
    "div.tfv-app-header-primary span.ks-infobox-target",
    "span.tfv-infobox-link.ks-infobox-target",
    ".tfv-app-header-primary .ks-infobox-target",

    # Newer entity header structures.
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2'] div.fds-fusion-auto-tooltip > span:first-child",
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2'] .fds-fusion-auto-tooltip > span:first-child",
    "div[data-qa-class='entity-header-name'] .fds-fusion-auto-tooltip > span:first-child",
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2']",

    # Issuer summary pages, such as Van Eck Associates Corp.
    "div[class*='_issuerSummary_'] div.fds-fusion-heading div[role='heading'][aria-level='2'] > div",
    "div[class*='_issuerSummary_'] div[role='heading'][aria-level='2'] > div",
    "div[class*='_issuerSummary_'] div[role='heading'][aria-level='2']",
]

# Main extraction selectors.
# These are intentionally strict. Do not add generic:
#   div[role='heading'][aria-level='2'] > div
#   .fds-fusion-auto-tooltip > span
# because they can capture the top navigation label "Company/Security".
EXTENDED_COMPANY_HEADER_SELECTORS = [
    # Highest priority: entity-header-name, e.g. SRQ-USA:
    # DWS RREEF Real Estate Fund Inc
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2'] div.fds-fusion-auto-tooltip > span:first-child",
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2'] .fds-fusion-auto-tooltip > span:first-child",
    "div[data-qa-class='entity-header-name'] .fds-fusion-auto-tooltip > span:first-child",
    "div[aria-labelledby] div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2'] .fds-fusion-auto-tooltip > span:first-child",
    "div[aria-labelledby] div[data-qa-class='entity-header-name'] .fds-fusion-auto-tooltip > span:first-child",

    # Attribute fallback. Your example has:
    # <div aria-labelledby="DWS RREEF Real Estate Fund Inc" ...>
    "div[aria-labelledby] div[data-qa-class='entity-header-name']",
    "div[aria-labelledby][class*='_fullWidth_']",

    # Entity header without auto-tooltip.
    "div[data-qa-class='entity-header-name'] div[role='heading'][aria-level='2']",

    # Issuer/partner summary, e.g. Van Eck Associates Corp.
    "div[class*='_issuerSummary_'] div.fds-fusion-heading div[role='heading'][aria-level='2'] > div",
    "div[class*='_issuerSummary_'] div[role='heading'][aria-level='2'] > div",
    "div[class*='_issuerSummary_'] div[role='heading'][aria-level='2']",

    # Role heading containing explicit auto-tooltip.
    "div[role='heading'][aria-level='2'] div.fds-fusion-auto-tooltip > span:first-child",
    "div[role='heading'][aria-level='2'] .fds-fusion-auto-tooltip > span:first-child",
    "div[role='heading'][aria-level='2'] span div.fds-fusion-auto-tooltip > span:first-child",
] + SAFE_COMPANY_HEADER_SELECTORS


BAD_EXACT_TEXTS = {
    "company/security",
    "company security",
    "document search",
    "charting",
    "my apps",
    "today's top news",
    "watchlist",
    "markets",
    "portfolio monitor",
    "bond",
    "etf",
    "etfs",
    "mutual fund",
    "fund",
    "security",
    "resources",
    "download",
    "about us",
    "tools/resources",
    "key insights",
    "webinars",
    "contact us",
    "loading",
    "sign in",
    "sign-in",
    "email",
    "password",
    "next",
    "current amount outstanding",
    "liquidity score",
    "total products",
    "mutual funds",
    "models",
}

BAD_CONTAINS_TEXTS = [
    "there is no data",
    "questions and support contacts",
    "market insights and analysis",
    "resources provided by the partner",
    "upcoming and on-demand",
    "learn more about the partner",
    "navigation newtab",
    "resolving entity",
    "one day price",
    "price change",
]


# =========================
# Helpers
# =========================
def log(*a):
    if DEBUG:
        print(*a)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def norm_key(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", (s or "").upper())


def bad_token_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", norm_text(s).lower())


def is_company_security_bad_value(value: str) -> bool:
    """
    Robustly detect wrong Company/Security values, including:
      Company/Security
      company security
      Company / Security
      values polluted with file:/...Company/Security...
    """
    key = bad_token_key(value)
    return key == "companysecurity" or "companysecurity" in key


def safe_stem(s: str) -> str:
    s = re.sub(r'[\\/*?"<>|:]', "_", s or "")
    return re.sub(r"\s+", " ", s).strip()


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def route_main(route: Route, request: Request):
    # Do not block document/xhr/script. Only block heavy resources.
    if request.resource_type in ("media", "font"):
        return route.abort()
    return route.continue_()


@contextmanager
def browser_ctx():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=HEADLESS,
            args=[
                "--disable-features=PreloadMediaEngagementData,AutofillServerCommunication",
            ],
        )
        ctx = browser.new_context(
            viewport={"width": 1500, "height": 900},
            accept_downloads=False,
        )
        ctx.set_default_timeout(8000)
        ctx.route("**/*", route_main)
        page = ctx.new_page()
        try:
            yield page, ctx, browser
        finally:
            ctx.close()
            browser.close()


def save_debug_screenshot(page: Page, name: str):
    if not SAVE_DEBUG_SCREENSHOT:
        return
    try:
        outp = LOG_DIR / f"debug_recovered_fix_{safe_stem(name)}.png"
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


# =========================
# CSV
# =========================
def load_recovered_records(path: Path = INPUT_RECOVERED_CSV) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find recovered input file: {path}\n"
            f"Expected: output/haxi_id_company_name_recovered.csv"
        )

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        records = [dict(row) for row in reader]

    if not records:
        raise RuntimeError(f"No valid records were read from {path}")

    return records, fieldnames


def collect_output_fieldnames(original_fieldnames: List[str], records: List[Dict[str, str]]) -> List[str]:
    out = list(original_fieldnames)

    must_have = [
        "input_id",
        "resolved_company_name",
    ]
    extra = [
        "status",
        "recovery_status",
        "processed_at",
        "resolved_header_text",
        "resolved_ticker_from_header",
        "resolved_url",
        "search_input_value",
        "method",
        "reason",
        "extraction_selector",
        "company_security_fix_status",
        "company_security_fix_processed_at",
        "company_security_fix_old_name",
        "company_security_fix_old_header",
        "company_security_fix_method",
        "company_security_fix_reason",
        "company_security_fix_selector",
    ]

    for k in must_have + extra:
        if k not in out:
            out.append(k)

    for row in records:
        for k in row.keys():
            if k not in out:
                out.append(k)

    return out


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def row_needs_fix(row: Dict[str, str]) -> bool:
    """
    Detect Company/Security in common result columns.
    The user's recovered.csv may only have:
      input_id, resolved_company_name
    so do not rely on resolved_header_text existing.
    """
    fields_to_check = [
        "resolved_company_name",
        "resolved_header_text",
        "company_name",
        "header_text",
        "name",
    ]

    for f in fields_to_check:
        if is_company_security_bad_value(row.get(f, "")):
            return True

    return False


def find_company_security_problem_indices(records: List[Dict[str, str]]) -> List[int]:
    return [idx for idx, row in enumerate(records) if row_needs_fix(row)]


# =========================
# Page extraction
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


def is_workspace_shell_ready(page: Page) -> bool:
    if not is_company_security_url(current_url(page)):
        return False

    try:
        if find_search_input(page):
            return True
    except Exception:
        pass

    tokens = [
        "Company/Security",
        "FactSet Fundamentals",
        "REPORTS",
        "Balance Sheet",
        "Income Statement",
        "Cash Flow",
    ]

    for scope in iter_scopes(page):
        try:
            body_text = norm_text(scope.locator("body").inner_text(timeout=1000))
        except Exception:
            continue

        if any(tok in body_text for tok in tokens):
            return True

    return False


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


def clean_candidate_text(text: str) -> str:
    txt = norm_text(text)
    txt = txt.replace("\u200b", "").strip()

    # Remove subheader prefixes:
    # MUTUAL FUND | SRQ-USA (US Composite)
    # BOND | 14064B208 (US OTC)
    txt = re.sub(
        r"^(BOND|ETF|FUND|STOCK|MUTUAL FUND|CLOSED-END FUND|OPEN-END FUND|SECURITY)\s*\|\s*[A-Z0-9 .():/-]+\s+",
        "",
        txt,
        flags=re.I,
    )

    return norm_text(txt)


def looks_like_company_name(text: str) -> bool:
    txt = clean_candidate_text(text)
    if not txt:
        return False

    low = txt.lower()

    if low in BAD_EXACT_TEXTS:
        return False

    if is_company_security_bad_value(txt):
        return False

    for bad in BAD_CONTAINS_TEXTS:
        if bad in low:
            return False

    if len(txt) < 3:
        return False

    if len(txt) > 180:
        return False

    if re.fullmatch(r"[\d\W_]+", txt):
        return False

    if re.fullmatch(r"[A-Z]{1,8}", txt) and txt.upper() in {"BOND", "ETF", "FUND", "STOCK", "SECURITY"}:
        return False

    if not re.search(r"[A-Za-z]", txt):
        return False

    return True


def candidate_score(text: str, selector_rank: int, selector: str) -> int:
    txt = clean_candidate_text(text)
    score = 1000 - selector_rank * 25

    if "entity-header-name" in selector:
        score += 400

    if "aria-labelledby" in selector:
        score += 250

    if "_issuerSummary_" in selector:
        score += 180

    if "first-child" in selector:
        score += 80

    if re.search(
        r"\b(Inc|Corp|Corporation|Ltd|PLC|LLC|Trust|Fund|ETF|LP|SA|AG|NV|Co\.?|Company|Associates|Group|Real Estate)\b",
        txt,
        re.I,
    ):
        score += 100

    if len(txt) >= 12:
        score += 20

    if len(txt) < 8:
        score -= 80

    if txt.lower() in BAD_EXACT_TEXTS or is_company_security_bad_value(txt):
        score -= 2000

    return score


def extract_text_from_locator(item: Locator) -> List[str]:
    """
    Return possible texts for one locator.
    Includes inner_text and useful aria attributes.
    """
    out: List[str] = []

    try:
        txt = clean_candidate_text(item.inner_text(timeout=1500))
        if txt:
            out.append(txt)
    except Exception:
        pass

    for attr in ["aria-labelledby", "aria-label", "title"]:
        try:
            val = clean_candidate_text(item.get_attribute(attr) or "")
            if val:
                out.append(val)
        except Exception:
            pass

    return out


def extract_company_header_text(page: Page, include_extended: bool = True) -> Tuple[str, str]:
    selectors = EXTENDED_COMPANY_HEADER_SELECTORS if include_extended else SAFE_COMPANY_HEADER_SELECTORS
    candidates: List[Tuple[int, str, str]] = []

    for selector_rank, sel in enumerate(selectors):
        for scope in iter_scopes(page):
            try:
                loc = scope.locator(sel)
                count = min(loc.count(), 30)
            except Exception:
                continue

            for i in range(count):
                item = loc.nth(i)
                try:
                    try:
                        visible = item.is_visible(timeout=500)
                    except Exception:
                        visible = True
                    if not visible:
                        continue

                    for txt in extract_text_from_locator(item):
                        if not looks_like_company_name(txt):
                            continue
                        candidates.append((candidate_score(txt, selector_rank, sel), txt, sel))

                except Exception:
                    continue

    if not candidates:
        return "", ""

    best_by_text: Dict[str, Tuple[int, str, str]] = {}
    for score, txt, sel in candidates:
        key = norm_key(txt)
        if key not in best_by_text or score > best_by_text[key][0]:
            best_by_text[key] = (score, txt, sel)

    best = sorted(best_by_text.values(), key=lambda x: x[0], reverse=True)[0]
    return best[1], best[2]


def parse_header_company_and_ticker(header_text: str) -> Tuple[str, str]:
    raw = norm_text(header_text)
    if not raw:
        return "", ""

    m = re.match(r"^(?P<name>.+?)\s*\((?P<ticker>[A-Za-z0-9.:-]{1,20})\)\s*$", raw)
    if not m:
        return raw, ""

    possible_ticker = norm_text(m.group("ticker"))
    name = norm_text(m.group("name"))

    if re.fullmatch(r"[A-Z0-9.:-]{1,20}", possible_ticker):
        return name, possible_ticker

    return raw, ""


def wait_for_company_header(
    page: Page,
    timeout_seconds: int = HEADER_READY_TIMEOUT_SECONDS,
    include_extended: bool = True,
) -> Tuple[str, str]:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        header, selector = extract_company_header_text(page, include_extended=include_extended)
        if header:
            try:
                page.wait_for_timeout(500)
            except Exception:
                time.sleep(0.5)
            return header, selector
        time.sleep(0.4)
    return "", ""


# =========================
# Open/search company
# =========================
def wait_login_and_open(page: Page):
    page.goto(START_URL, wait_until="domcontentloaded")
    print("请完成登录与验证码。检测到 FactSet 工作台页面后脚本会继续。")

    deadline = time.time() + WAIT_LOGIN_SECONDS

    while time.time() < deadline:
        cur = current_url(page)

        header, selector = extract_company_header_text(page, include_extended=False)
        if header and is_company_security_url(cur):
            log("已检测到公司页面 header：", header, "| selector:", selector)
            return

        if is_workspace_shell_ready(page):
            log("已检测到 FactSet Company/Security 工作台页面：", cur)
            return

        time.sleep(1.0)

    save_debug_screenshot(page, "login_timeout")
    raise RuntimeError("等待登录完成超时，未检测到 FactSet 工作台页面。")


def open_company_direct(page: Page, input_id: str, timeout_seconds: int = DIRECT_OPEN_TIMEOUT_SECONDS) -> bool:
    target_url = build_company_url(input_id)
    log("direct open:", target_url)

    try:
        page.goto(target_url, wait_until="domcontentloaded")
    except Exception as e:
        log("direct goto failed:", e)
        return False

    header, selector = wait_for_company_header(page, timeout_seconds=timeout_seconds, include_extended=True)
    if header:
        log("direct open recovered:", current_url(page), "|", header, "|", selector)
        return True

    try:
        page.reload(wait_until="domcontentloaded")
    except Exception:
        pass

    header, selector = wait_for_company_header(page, timeout_seconds=12, include_extended=True)
    if header:
        log("direct open recovered after reload:", current_url(page), "|", header, "|", selector)
        return True

    log("direct open not confirmed, current url:", current_url(page))
    return False


def wait_for_id_loaded_or_header(page: Page, input_id: str, prev_url: str, timeout_seconds: int = SEARCH_TIMEOUT_SECONDS) -> bool:
    target = norm_key(input_id)
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        header, _ = extract_company_header_text(page, include_extended=True)
        cur_url = current_url(page)
        current_val = get_search_input_value(page)

        if header:
            current_val_norm = norm_key(current_val)
            url_norm = norm_key(cur_url)

            if (
                is_company_security_url(cur_url)
                and (
                    target == current_val_norm
                    or target in url_norm
                    or cur_url != prev_url
                    or not current_val_norm
                )
            ):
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

    if wait_for_id_loaded_or_header(page, input_id, prev_url, timeout_seconds=SEARCH_TIMEOUT_SECONDS):
        return True

    log("搜索方式未成功进入公司页面，当前 URL：", current_url(page))
    return False


def switch_company(page: Page, input_id: str) -> Tuple[bool, str]:
    if open_company_direct(page, input_id, timeout_seconds=DIRECT_OPEN_TIMEOUT_SECONDS):
        return True, "fix_direct_open"

    log("direct open failed, fallback to search:", input_id)
    if switch_company_via_search(page, input_id):
        return True, "fix_search_fallback"

    return False, "fix_direct_and_search_failed"


# =========================
# Fix one bad row
# =========================
def build_fixed_row(base_record: Dict[str, str], status: str, **kwargs) -> Dict[str, object]:
    row = dict(base_record)

    old_name = norm_text(base_record.get("resolved_company_name", ""))
    old_header = norm_text(base_record.get("resolved_header_text", ""))

    row["company_security_fix_status"] = status
    row["company_security_fix_processed_at"] = now_iso()
    row["company_security_fix_old_name"] = old_name
    row["company_security_fix_old_header"] = old_header
    row["company_security_fix_method"] = kwargs.get("method", "")
    row["company_security_fix_reason"] = kwargs.get("reason", "")
    row["company_security_fix_selector"] = kwargs.get("selector", "")

    if status == "success":
        row["status"] = "success"
        row["recovery_status"] = "success"
        row["processed_at"] = now_iso()
        row["resolved_header_text"] = kwargs.get("resolved_header_text", "")
        row["resolved_company_name"] = kwargs.get("resolved_company_name", "")
        row["resolved_ticker_from_header"] = kwargs.get("resolved_ticker_from_header", "")
        row["resolved_url"] = kwargs.get("resolved_url", "")
        row["search_input_value"] = kwargs.get("search_input_value", "")
        row["method"] = kwargs.get("method", "")
        row["reason"] = ""
        row["extraction_selector"] = kwargs.get("selector", "")

    return row


def fix_one_company_security_row(page: Page, record: Dict[str, str]) -> Dict[str, object]:
    input_id = norm_text(record.get("input_id", ""))

    if not input_id:
        return build_fixed_row(record, "still_failed", reason="empty_input_id")

    ok, method = switch_company(page, input_id)
    if not ok:
        save_debug_screenshot(page, f"fix_switch_failed_{input_id}")
        return build_fixed_row(record, "still_failed", method=method, reason="switch_company_failed")

    header_text, selector = wait_for_company_header(
        page,
        timeout_seconds=HEADER_READY_TIMEOUT_SECONDS,
        include_extended=True,
    )

    if not header_text:
        save_debug_screenshot(page, f"fix_header_not_found_{input_id}")
        return build_fixed_row(record, "still_failed", method=method, reason="company_header_not_found")

    company_name, ticker = parse_header_company_and_ticker(header_text)

    if not looks_like_company_name(company_name) or is_company_security_bad_value(company_name):
        save_debug_screenshot(page, f"fix_invalid_header_{input_id}")
        return build_fixed_row(
            record,
            "still_failed",
            method=method,
            reason=f"invalid_header_candidate: {company_name}",
            selector=selector,
        )

    return build_fixed_row(
        record,
        "success",
        method=method,
        resolved_header_text=header_text,
        resolved_company_name=company_name,
        resolved_ticker_from_header=ticker,
        resolved_url=current_url(page),
        search_input_value=get_search_input_value(page),
        selector=selector,
    )


# =========================
# Main
# =========================
def run():
    ensure_dirs()

    records, original_fieldnames = load_recovered_records(INPUT_RECOVERED_CSV)
    output_fieldnames = collect_output_fieldnames(original_fieldnames, records)

    bad_indices = find_company_security_problem_indices(records)

    print("==================== HAXI recovered.csv Company/Security Fix ====================")
    print(f"输入 recovered 文件：{INPUT_RECOVERED_CSV.resolve()}")
    print(f"总记录数：{len(records)}")
    print(f"需要修复的 Company/Security 记录数：{len(bad_indices)}")

    if bad_indices:
        sample_ids = [records[i].get("input_id", "") for i in bad_indices[:10]]
        print(f"前几个需要修复的 ID：{sample_ids}")
    else:
        # Extra debug information if a wrong file is being read.
        sample_names = sorted({norm_text(r.get('resolved_company_name', '')) for r in records})[:15]
        print("未发现 Company/Security 问题行。请检查当前脚本读取的 recovered.csv 是否为你在 Excel 中查看的同一个文件。")
        print(f"resolved_company_name 样例：{sample_names}")

    print(f"修复后完整输出：{OUTPUT_FIXED_CSV.resolve()}")
    print(f"仍未修复输出：{OUTPUT_STILL_FAILED_CSV.resolve()}")

    if not bad_indices:
        write_csv(OUTPUT_FIXED_CSV, records, output_fieldnames)
        return

    fixed_records: List[Dict[str, object]] = [dict(r) for r in records]
    still_failed_rows: List[Dict[str, object]] = []

    success_count = 0
    failed_count = 0
    skipped_count = 0

    with browser_ctx() as (page, ctx, browser):
        wait_login_and_open(page)

        for bad_no, row_idx in enumerate(bad_indices, start=1):
            record = fixed_records[row_idx]
            input_id = norm_text(record.get("input_id", ""))

            if bad_no < RESUME_FROM_BAD_INDEX:
                skipped_count += 1
                continue

            print(f"\n[{bad_no}/{len(bad_indices)}] 修复 recovered.csv 错误行：{input_id}")
            new_row = fix_one_company_security_row(page, record)
            fixed_records[row_idx] = new_row

            if new_row.get("company_security_fix_status") == "success":
                success_count += 1
                print(
                    f"  ✓ {input_id} -> {new_row.get('resolved_company_name', '')} "
                    f"| selector: {new_row.get('company_security_fix_selector', '')}"
                )
            else:
                failed_count += 1
                print(f"  × {input_id}: {new_row.get('company_security_fix_reason', '')}")
                still_failed_rows.append(new_row)

    write_csv(OUTPUT_FIXED_CSV, fixed_records, output_fieldnames)
    write_csv(OUTPUT_STILL_FAILED_CSV, still_failed_rows, output_fieldnames)

    if OVERWRITE_RECOVERED_CSV:
        backup_path = INPUT_RECOVERED_CSV.with_name(
            f"{INPUT_RECOVERED_CSV.stem}_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}{INPUT_RECOVERED_CSV.suffix}"
        )
        shutil.copy2(INPUT_RECOVERED_CSV, backup_path)
        shutil.copy2(OUTPUT_FIXED_CSV, INPUT_RECOVERED_CSV)
        print(f"已备份原 recovered.csv：{backup_path}")
        print(f"已用 fixed 文件覆盖 recovered.csv：{INPUT_RECOVERED_CSV}")

    summary = {
        "input_recovered_csv": str(INPUT_RECOVERED_CSV.resolve()),
        "output_fixed_csv": str(OUTPUT_FIXED_CSV.resolve()),
        "output_still_failed_csv": str(OUTPUT_STILL_FAILED_CSV.resolve()),
        "total_records": len(records),
        "company_security_problem_rows": len(bad_indices),
        "success_this_run": success_count,
        "failed_this_run": failed_count,
        "skipped_this_run": skipped_count,
        "overwrite_recovered_csv": OVERWRITE_RECOVERED_CSV,
        "resume_from_bad_index": RESUME_FROM_BAD_INDEX,
        "finished_at": now_iso(),
    }

    with open(OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n==================== 修复完成 ====================")
    print(f"本次修复成功：{success_count}")
    print(f"本次仍失败：{failed_count}")
    print(f"本次跳过：{skipped_count}")
    print(f"修复后完整输出：{OUTPUT_FIXED_CSV}")
    print(f"仍失败输出：{OUTPUT_STILL_FAILED_CSV}")


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("\n用户中断。")
