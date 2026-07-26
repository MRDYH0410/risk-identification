# -*- coding: utf-8 -*-
"""Extract the most recent accounting ratios available by each cutoff date."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from common import (
    DISCLOSURE_LAG_DAYS,
    FINANCE_GRASP,
    OUTPUT_DIR,
    load_data_contract,
    parse_period,
    write_csv,
)

RATIO_ROOT = FINANCE_GRASP / "Ratio Analysis" / "output"
OUTPUT = OUTPUT_DIR / "ratio_controls.csv"

RATIO_LABELS: Dict[str, Tuple[str, ...]] = {
    "roa": ("Return on Assets", "= Return on Assets (%)"),
    "current_ratio": ("Current Ratio (x)",),
    "quick_ratio": ("Quick Ratio (x)",),
    "cfo_current_liabilities": ("CFO/Current Liabilities",),
    "free_cash_flow_margin": ("Free Cash Flow Margin",),
    "total_debt_total_assets_pct": ("Total Debt/Total Assets (%)",),
    "total_debt_equity_pct": ("Total Debt/Equity (%)",),
    "lt_debt_total_assets": ("LT Debt/Total Assets",),
    "shares_outstanding_m": (
        "Total Shares Outstanding  (M)",
        "Diluted Shares Outstanding  (M)",
        "Basic Shares Outstanding  (M)",
    ),
    "price_book": ("Price/Book Value",),
}


def _norm(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("’", "'").strip()).lower()


def _load_ratio_history(source_type: str, company_id: str) -> pd.DataFrame:
    path = RATIO_ROOT / source_type.lower() / f"{company_id}.xlsx"
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    header_idx = None
    for idx in range(min(25, len(raw))):
        periods = [parse_period(v) for v in raw.iloc[idx, 1:]]
        if sum(pd.notna(periods)) >= 2:
            header_idx = idx
            break
    if header_idx is None:
        return pd.DataFrame()
    labels = raw.iloc[:, 0].map(_norm)
    rows = []
    for col in range(1, raw.shape[1]):
        period_end = parse_period(raw.iat[header_idx, col])
        if pd.isna(period_end):
            continue
        rec = {
            "ratio_period_end": period_end,
            "ratio_available_date": period_end + pd.to_timedelta(DISCLOSURE_LAG_DAYS, unit="D"),
        }
        for name, variants in RATIO_LABELS.items():
            matches = labels[labels.isin({_norm(v) for v in variants})].index.tolist()
            value = raw.iat[matches[0], col] if matches else None
            rec[name] = pd.to_numeric(str(value).replace(",", "") if value is not None else None, errors="coerce")
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("ratio_available_date")


def build_ratio_controls() -> pd.DataFrame:
    contract = load_data_contract(primary_only=True)
    rows = []
    for row in contract.itertuples(index=False):
        history = _load_ratio_history(str(row.source_type), str(row.finance_company_id))
        eligible = history.loc[history["ratio_available_date"] <= pd.Timestamp(row.cutoff_date)] if len(history) else history
        selected = eligible.iloc[-1] if len(eligible) else None
        rec = {
            "sample_id": f"{str(row.source_type).lower()}::{row.finance_company_id}",
            "type": str(row.source_type).lower(),
            "source_type": row.source_type,
            "outcome_z": int(row.outcome_z),
            "outcome_name": row.outcome_name,
            "company_id": str(row.finance_company_id),
            "cutoff_date": row.cutoff_date,
        }
        for col in ["ratio_period_end", "ratio_available_date", *RATIO_LABELS]:
            rec[col] = selected.get(col) if selected is not None else np.nan
        rec["ratio_lag_days"] = (
            (pd.Timestamp(row.cutoff_date) - pd.Timestamp(rec["ratio_available_date"])).days
            if pd.notna(rec["ratio_available_date"]) else np.nan
        )
        rows.append(rec)
    out = pd.DataFrame(rows)
    comparable = out["ratio_available_date"].notna()
    if not (pd.to_datetime(out.loc[comparable, "ratio_available_date"]) <= pd.to_datetime(out.loc[comparable, "cutoff_date"])).all():
        raise AssertionError("Ratio availability dates must not exceed cutoff_date")
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    result = build_ratio_controls()
    print(f"Saved {len(result)} point-in-time ratio rows to {OUTPUT}")

