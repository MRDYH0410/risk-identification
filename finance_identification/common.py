# -*- coding: utf-8 -*-
"""
Common utilities for Model A financial identification.

This folder is intentionally independent from identification/ because Model A
is not a text-identification module. It constructs firm-level hard-information
features that can later be compared with Model B at the prediction stage.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FINANCE_GRASP = PROJECT_ROOT / "grasp_data" / "finance_grasp"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"

TYPE_TO_OUTCOME_Z: Dict[str, int] = {
    "type_1": 1,
    "type_2": 2,
    "type_3": 3,
}

OUTCOME_NAMES: Dict[int, str] = {
    1: "acquisition_merger",
    2: "bankruptcy",
    3: "liquidation_or_other_failure",
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def clean_company_id(value: object) -> str:
    """Normalize ids across files and strip the balance-sheet suffix."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"_balance_sheet$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\.xlsx$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\.csv$", "", text, flags=re.IGNORECASE)
    return text


def add_outcome_columns(df: pd.DataFrame, type_col: str = "type") -> pd.DataFrame:
    out = df.copy()
    if type_col not in out.columns:
        out[type_col] = None
    out["outcome_z"] = out[type_col].map(TYPE_TO_OUTCOME_Z)
    out["outcome_name"] = out["outcome_z"].map(OUTCOME_NAMES)
    out["sample_id"] = out[type_col].astype(str) + "::" + out["company_id"].astype(str)
    return out


def to_datetime_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def to_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def month_floor(date_like: object) -> Optional[pd.Timestamp]:
    dt = pd.to_datetime(date_like, errors="coerce")
    if pd.isna(dt):
        return None
    return pd.Timestamp(dt).to_period("M").to_timestamp()


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def safe_log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    n = pd.to_numeric(numerator, errors="coerce")
    d = pd.to_numeric(denominator, errors="coerce")
    valid = (n > 0) & (d > 0)
    out = pd.Series(np.nan, index=n.index, dtype="float64")
    out.loc[valid] = np.log(n.loc[valid] / d.loc[valid])
    return out


def normalize_period_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().replace("’", "'").replace("\u00a0", " ")
