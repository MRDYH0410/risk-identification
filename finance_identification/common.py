# -*- coding: utf-8 -*-
"""Shared utilities for point-in-time Model A construction."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FINANCE_GRASP = PROJECT_ROOT / "grasp_data" / "finance_grasp"
IDENTIFICATION_OUTPUT = PROJECT_ROOT / "identification" / "output"
EVENT_FILE = PROJECT_ROOT / "term_analyse" / "input" / "bankrupt  all.csv"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"
COHORT_FILE = INPUT_DIR / "cohort_mapping.csv"
DATA_CONTRACT_FILE = OUTPUT_DIR / "data_contract.csv"

DISCLOSURE_LAG_DAYS = 90
FORECAST_HORIZON_DAYS = 365

TYPE_TO_OUTCOME_Z: Dict[str, int] = {"type_1": 1, "type_2": 2, "type_3": 3}
OUTCOME_NAMES: Dict[int, str] = {
    1: "acquisition_merger",
    2: "bankruptcy",
    3: "liquidation_or_other_failure",
}


def ensure_dirs() -> None:
    for path in (INPUT_DIR, OUTPUT_DIR, LOG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def clean_company_id(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"_balance_sheet$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\.(xlsx|csv)$", "", text, flags=re.IGNORECASE)
    return text


def normalize_source_type(value: object) -> str:
    match = re.search(r"(?i)type[_ -]?([123])", str(value or ""))
    return f"Type_{match.group(1)}" if match else str(value or "").strip()


def add_outcome_columns(df: pd.DataFrame, type_col: str = "type") -> pd.DataFrame:
    out = df.copy()
    out["outcome_z"] = out[type_col].map(TYPE_TO_OUTCOME_Z)
    out["outcome_name"] = out["outcome_z"].map(OUTCOME_NAMES)
    out["sample_id"] = out[type_col].astype(str) + "::" + out["company_id"].astype(str)
    return out


def parse_period(value: object) -> pd.Timestamp:
    """Parse FactSet labels such as DEC '23 as fiscal period end dates."""
    if value is None or pd.isna(value):
        return pd.NaT
    text = str(value).strip().replace("’", "'")
    match = re.match(r"^([A-Za-z]{3,4})\s*'?\s*(\d{2,4})$", text)
    if not match:
        return pd.NaT
    month_map = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "SEPT": 9, "OCT": 10,
        "NOV": 11, "DEC": 12,
    }
    month = month_map.get(match.group(1).upper())
    if month is None:
        return pd.NaT
    year = int(match.group(2))
    if year < 100:
        year = 2000 + year if year <= 40 else 1900 + year
    return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)


def safe_log_ratio(numerator: object, denominator: object) -> float:
    n = pd.to_numeric(numerator, errors="coerce")
    d = pd.to_numeric(denominator, errors="coerce")
    if pd.isna(n) or pd.isna(d) or n <= 0 or d <= 0:
        return np.nan
    return float(np.log(n / d))


def month_floor(value: object) -> Optional[pd.Timestamp]:
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return pd.Timestamp(dt).to_period("M").to_timestamp()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_data_contract(primary_only: bool = True) -> pd.DataFrame:
    if not DATA_CONTRACT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {DATA_CONTRACT_FILE}. Run finance_identification/build_data_contract.py first."
        )
    df = pd.read_csv(DATA_CONTRACT_FILE)
    for col in ["event_date", "target_cutoff_date", "cutoff_date", "legacy_reference_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if primary_only:
        flag = df["primary_eligible"].astype(str).str.lower().isin(["true", "1", "yes"])
        df = df.loc[flag].copy()
    return df

