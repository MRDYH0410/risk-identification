from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DATE_IN_DOC = re.compile(r"_(\d{4}-\d{2}-\d{2})_Q", re.I)
PERIOD_RE = re.compile(r"^(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)\s*['’]?\s*(\d{2,4})$", re.I)
MONTHS = {m: i for i, m in enumerate(("JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"), 1)}
MONTHS["SEPT"] = 9

def parse_call_date(doc_id: object) -> pd.Timestamp:
    m = DATE_IN_DOC.search(str(doc_id))
    return pd.Timestamp(m.group(1)) if m else pd.NaT

def parse_period(value: object) -> pd.Timestamp:
    if value is None or pd.isna(value):
        return pd.NaT
    text = re.sub(r"\s+", " ", str(value).strip().replace("鈥?", "'").replace("’", "'"))
    m = PERIOD_RE.match(text)
    if not m:
        return pd.NaT
    year = int(m.group(2)); year += 2000 if year < 50 else (1900 if year < 100 else 0)
    return pd.Timestamp(year=year, month=MONTHS[m.group(1).upper()], day=1) + pd.offsets.MonthEnd(0)

def clean_text(text: object, company: object = "") -> str:
    x = re.sub(r"\s+", " ", str(text or "")).strip()
    if company:
        x = re.sub(re.escape(str(company)), " ", x, flags=re.I)
    x = re.sub(r"\b(?:q[1-4]|fy)\s*\d{2,4}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", x, flags=re.I)
    x = re.sub(r"\b(?:earnings|conference)\s+call\b", " ", x, flags=re.I)
    return re.sub(r"\s+", " ", x).strip()

def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False).str.replace("(", "-", regex=False).str.replace(")", "", regex=False), errors="coerce")

def asof_row(frame: pd.DataFrame, date_col: str, when: pd.Timestamp) -> pd.Series | None:
    if frame.empty or pd.isna(when):
        return None
    dates = pd.to_datetime(frame[date_col], errors="coerce")
    valid = frame.loc[dates.le(when) & dates.notna()]
    if valid.empty:
        return None
    return valid.loc[pd.to_datetime(valid[date_col]).idxmax()]

def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

def ci95(values: Iterable[float]) -> tuple[float, float, float]:
    x = pd.Series(values, dtype=float).dropna()
    if x.empty:
        return np.nan, np.nan, np.nan
    return float(x.mean()), float(x.quantile(.025)), float(x.quantile(.975))
