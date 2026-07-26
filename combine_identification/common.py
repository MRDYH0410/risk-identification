# -*- coding: utf-8 -*-
"""
Common utilities for Model C combined identification.

The combined identification layer keeps the LLM risk classifier as a pure
textual identification module and builds a prediction-ready late-fusion table:

    X_C = [X_B, X_A]

where X_B is derived from identification/output/a_mij__sentence_ctx.csv or,
when necessary, reconstructed from sentences_scored_llm_ctx.csv, and X_A is
loaded from finance_identification/output/model_a_features.csv.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PROJ_ROOT = BASE_DIR.parent
IDENTIFICATION_OUTPUT_DIR = PROJ_ROOT / "identification" / "output"
FINANCE_OUTPUT_DIR = PROJ_ROOT / "finance_identification" / "output"
PREDICT_OUTPUT_DIR = PROJ_ROOT / "predict" / "output"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"

# The current identification code writes sentence-level context outputs.
DEFAULT_LEVELS = ["sentence_ctx"]
DEFAULT_OUTCOME_CLASSES = [1, 2, 3]

TYPE_TO_Z = {
    "TYPE_1": 1,
    "TYPE_2": 2,
    "TYPE_3": 3,
    "type_1": 1,
    "type_2": 2,
    "type_3": 3,
    "Type_1": 1,
    "Type_2": 2,
    "Type_3": 3,
}
Z_TO_OUTCOME_NAME = {
    1: "acquisition_merger",
    2: "bankruptcy",
    3: "liquidation",
}

# Locked point-in-time Model A schema.  The market distance has constant
# semantics and is never replaced by the book distance.  Default Point and the
# asset-gap transform remain construction/robustness fields, not primary inputs.
MODEL_A_CURRENT_FEATURES = [
    "firm_return_1y",
    "market_dd_proxy",
    "book_dd_proxy",
    "market_dd_available",
    "market_equity_m",
    "roa",
    "current_ratio",
    "quick_ratio",
    "cfo_current_liabilities",
    "free_cash_flow_margin",
    "total_debt_total_assets_pct",
    "total_debt_equity_pct",
    "lt_debt_total_assets",
    "price_book",
    "tb3ms_decimal",
]

MODEL_A_CORE_FEATURES = list(MODEL_A_CURRENT_FEATURES)
MODEL_A_EXPANDED_FEATURES = [
    # Kept empty by design.  The formal Model A block is the 15-variable list
    # above; robustness variables are loaded through separate files.
]

MODEL_A_ID_COLUMNS = [
    "sample_id",
    "company_id",
    "type",
    "outcome_z",
    "outcome_name",
    "firm_return_date",
]

TEXT_ID_COLUMNS = [
    "sample_id",
    "text_company_id",
    "source_type",
    "outcome_z",
    "outcome_name",
]

MAPPING_FILE = INPUT_DIR / "company_id_mapping.csv"
MAPPING_TEMPLATE = OUTPUT_DIR / "company_id_mapping_template.csv"


def ensure_dirs() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def safe_name(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^0-9A-Za-z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "UNKNOWN"


def safe_key(value: object) -> str:
    """Stable key fragment for sample_id, preserving readability."""
    return safe_name(str(value)).lower()


def normalize_source_type(value: object) -> str:
    text = str(value).strip()
    text = text.replace(" ", "_").replace("-", "_")
    m = re.search(r"(?i)type[_ ]?([123])", text)
    if m:
        return f"Type_{m.group(1)}"
    return text


def source_type_to_z(value: object):
    st = normalize_source_type(value)
    return TYPE_TO_Z.get(st, TYPE_TO_Z.get(st.upper(), pd.NA))


def lower_col_map(df: pd.DataFrame) -> dict:
    return {str(c).lower(): c for c in df.columns}


def first_existing(cols: dict, candidates: Iterable[str]) -> str | None:
    for c in candidates:
        if c.lower() in cols:
            return cols[c.lower()]
    return None


def get_existing_columns(df: pd.DataFrame, cols: Iterable[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def bool_filter(df: pd.DataFrame, column: str, expected: bool = True) -> pd.DataFrame:
    if column not in df.columns:
        return df
    s = df[column]
    if s.dtype == bool:
        return df[s == expected].copy()
    flag = s.astype(str).str.lower().isin(["true", "1", "yes", "y"])
    return df[flag == expected].copy()


def prefix_columns(df: pd.DataFrame, columns: Iterable[str], prefix: str) -> pd.DataFrame:
    rename = {c: f"{prefix}{c}" for c in columns if c in df.columns and not str(c).startswith(prefix)}
    return df.rename(columns=rename)
