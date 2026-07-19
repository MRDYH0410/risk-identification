# -*- coding: utf-8 -*-
"""
Extract optional accounting ratio controls from FactSet Ratio Analysis outputs.

These controls are not required for the minimal four-variable Model A, but they
help operationalize the broader reviewer suggestion that Model A may include
leverage, liquidity, profitability, cash-flow and market-value controls.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, TYPE_TO_OUTCOME_Z, add_outcome_columns, clean_company_id, ensure_dirs, normalize_period_text, write_csv

RATIO_ROOT = FINANCE_GRASP / "Ratio Analysis" / "output"
OUTPUT = OUTPUT_DIR / "ratio_controls.csv"

# Output name -> accepted label variants in FactSet file
RATIO_LABELS: Dict[str, Tuple[str, ...]] = {
    "roa": ("Return on Assets", "= Return on Assets (%)"),
    "current_ratio": ("Current Ratio (x)",),
    "quick_ratio": ("Quick Ratio (x)",),
    "cfo_current_liabilities": ("CFO/Current Liabilities",),
    "free_cash_flow_margin": ("Free Cash Flow Margin",),
    "total_debt_total_assets_pct": ("Total Debt/Total Assets (%)",),
    "total_debt_equity_pct": ("Total Debt/Equity (%)",),
    "lt_debt_total_assets": ("LT Debt/Total Assets",),
    "shares_outstanding_m": ("Total Shares Outstanding  (M)", "Diluted Shares Outstanding  (M)", "Basic Shares Outstanding  (M)"),
    "price_book": ("Price/Book Value",),
}

MONTH_PATTERN = re.compile(r"^(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\s*['’]?\d{2,4}$", re.I)


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("’", "'").replace("\u00a0", " ").strip()).lower()


def _num(value: object) -> Optional[float]:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "")
    if not text:
        return None
    neg = text.startswith("(") and text.endswith(")")
    if neg:
        text = text[1:-1]
    try:
        v = float(text)
        return -v if neg else v
    except ValueError:
        return None


def _find_header_row(df: pd.DataFrame) -> Optional[int]:
    best_idx, best_count = None, 0
    for idx in range(min(len(df), 25)):
        vals = df.iloc[idx, 1:].tolist()
        count = sum(1 for v in vals if pd.notna(v) and MONTH_PATTERN.match(str(v).strip().replace("’", "'")))
        if count > best_count:
            best_idx, best_count = idx, count
    return best_idx if best_count else None


def _extract_one_file(path: Path, type_name: str) -> Dict[str, object]:
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    company_id = clean_company_id(path.stem)
    row: Dict[str, object] = {
        "type": type_name,
        "company_id": company_id,
        "source_file": path.name,
        "sheet_name": path.stem,
    }

    header_idx = _find_header_row(raw)
    row["header_row"] = None if header_idx is None else int(header_idx + 1)
    if header_idx is None:
        row["ratio_error"] = "header row not found"
        return row

    periods = []
    for pos, value in enumerate(raw.iloc[header_idx, 1:].tolist(), start=1):
        period = normalize_period_text(value)
        if period:
            periods.append((pos, period))
    if not periods:
        row["ratio_error"] = "period columns not found"
        return row
    latest_col_idx, latest_period = periods[0]
    row["ratio_period"] = latest_period

    col0_norm = raw.iloc[:, 0].map(_norm)
    for out_name, labels in RATIO_LABELS.items():
        targets = {_norm(x) for x in labels}
        matches = col0_norm[col0_norm.isin(targets)].index.tolist()
        label_idx = matches[0] if matches else None
        row[f"row_{out_name}"] = None if label_idx is None else int(label_idx + 1)
        row[out_name] = None if label_idx is None else _num(raw.iat[label_idx, latest_col_idx])
    return row


def build_ratio_controls() -> pd.DataFrame:
    ensure_dirs()
    rows = []
    for type_name in TYPE_TO_OUTCOME_Z:
        folder = RATIO_ROOT / type_name
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.xlsx")):
            if path.name.startswith("~$"):
                continue
            try:
                rows.append(_extract_one_file(path, type_name))
            except Exception as exc:
                rows.append({"type": type_name, "company_id": clean_company_id(path.stem), "source_file": path.name, "ratio_error": str(exc)})

    df = pd.DataFrame(rows)
    if df.empty:
        write_csv(df, OUTPUT)
        return df
    df = add_outcome_columns(df)
    front = ["sample_id", "type", "outcome_z", "outcome_name", "company_id", "ratio_period"]
    remaining = [c for c in df.columns if c not in front]
    df = df[front + remaining]
    write_csv(df, OUTPUT)
    return df


if __name__ == "__main__":
    df = build_ratio_controls()
    print(f"Saved {len(df)} rows to {OUTPUT}")
