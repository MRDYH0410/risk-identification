# -*- coding: utf-8 -*-
"""
Build the final Model A feature table.

Model A is a hard-information baseline. It does not output x_mij/a_mij. Its
output is a firm-level feature table X_A that can be passed to the same
prediction protocol as Model B and Model C.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, ensure_dirs, write_csv
from calc_firm_return_1y import build_firm_return_1y
from calc_ratio_controls import build_ratio_controls
from calc_treasury_rate import build_tb3ms_aligned
from calc_market_return_1y import build_market_return_1y
from calc_default_point_distance import build_default_point_distance

OUTPUT = OUTPUT_DIR / "model_a_features.csv"
METADATA_OUTPUT = OUTPUT_DIR / "model_a_feature_metadata.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "model_a_build_summary.json"

CORE_FEATURES = [
    "firm_return_1y",
    "distance_to_default",
    "tb3ms_decimal",
    "market_return_1y",
]

EXPANDED_FEATURES = [
    "book_dd_proxy",
    "asset_default_gap_ratio",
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
]


def build_model_a_features() -> pd.DataFrame:
    ensure_dirs()
    firm = build_firm_return_1y()
    dd = build_default_point_distance()
    tb = build_tb3ms_aligned(firm)
    market = build_market_return_1y(firm)
    ratios = build_ratio_controls()

    base = firm[["sample_id", "type", "outcome_z", "outcome_name", "company_id", "firm_return_1y", "firm_return_date", "price_t"]].copy()
    keep_dd = [
        "sample_id", "distance_to_default", "dd_method", "merton_dd_proxy", "book_dd_proxy", "asset_default_gap_ratio",
        "default_point_used", "total_assets", "market_equity_m", "asset_value_proxy_m", "financial_statement_period",
        "shares_outstanding_m", "distance_to_default_available"
    ]
    base = base.merge(dd[[c for c in keep_dd if c in dd.columns]], on="sample_id", how="left")
    base = base.merge(tb[["sample_id", "tb3ms", "tb3ms_decimal", "tb3ms_date", "tb3ms_available"]], on="sample_id", how="left")
    market_cols = ["sample_id", "market_return_1y", "market_return_date", "market_return_source", "market_return_available", "legacy_latest_SPX_t"]
    market_cols = [c for c in market_cols if c in market.columns]
    base = base.merge(market[market_cols], on="sample_id", how="left")

    ratio_cols = ["sample_id"] + [c for c in EXPANDED_FEATURES if c in ratios.columns and c not in base.columns]
    if len(ratio_cols) > 1:
        base = base.merge(ratios[ratio_cols], on="sample_id", how="left")

    # Quality flags for prediction-stage filtering and reviewer audit.
    base["model_a_core_nonmissing_count"] = base[[c for c in CORE_FEATURES if c in base.columns]].notna().sum(axis=1)
    base["model_a_core_complete"] = base[[c for c in CORE_FEATURES if c in base.columns]].notna().all(axis=1)
    base["model_a_without_market_complete"] = base[["firm_return_1y", "distance_to_default", "tb3ms_decimal"]].notna().all(axis=1)
    base["model_a_feature_set"] = np.where(base["model_a_core_complete"], "core_complete", np.where(base["model_a_without_market_complete"], "missing_market_return", "incomplete"))

    preferred_cols = [
        "sample_id", "type", "outcome_z", "outcome_name", "company_id", "firm_return_date",
        "firm_return_1y", "distance_to_default", "dd_method", "tb3ms_decimal", "tb3ms", "market_return_1y",
        "market_return_source", "model_a_feature_set", "model_a_core_complete", "model_a_without_market_complete",
        "merton_dd_proxy", "book_dd_proxy", "asset_default_gap_ratio", "default_point_used", "total_assets",
        "market_equity_m", "asset_value_proxy_m", "shares_outstanding_m", "price_t", "financial_statement_period",
        "tb3ms_date", "market_return_date", "market_return_available", "legacy_latest_SPX_t",
    ] + EXPANDED_FEATURES
    cols_raw = [c for c in preferred_cols if c in base.columns] + [c for c in base.columns if c not in preferred_cols]
    cols = []
    for c in cols_raw:
        if c not in cols:
            cols.append(c)
    base = base[cols]
    write_csv(base, OUTPUT)

    metadata_rows = [
        {"feature": "firm_return_1y", "formula": "ln(P_m,t / P_m,t-12)", "source": "one year stock/calculate_outcome", "used_in_core_model_a": True},
        {"feature": "default_point_used", "formula": "max(ST debt and current portion LT debt, total current liabilities) + 0.5 * long-term debt", "source": "debt in current liabilities/calculate_output", "used_in_core_model_a": False},
        {"feature": "distance_to_default", "formula": "merton_dd_proxy if available, else ln(total assets / default point)", "source": "constructed in finance_identification", "used_in_core_model_a": True},
        {"feature": "merton_dd_proxy", "formula": "[ln((E+D)/D) + (r - 0.5*sigma_V^2)] / sigma_V, with E=price*shares and sigma_V=(E/(E+D))*sigma_E", "source": "price history + ratio analysis + debt + TB3MS", "used_in_core_model_a": False},
        {"feature": "tb3ms_decimal", "formula": "TB3MS / 100 matched to firm reference month", "source": "3-Month Treasury Bill Rate/TB3MS.xlsx", "used_in_core_model_a": True},
        {"feature": "market_return_1y", "formula": "ln(SPX_t / SPX_t-12), matched to firm reference month", "source": "requires true S&P 500 price history file", "used_in_core_model_a": True},
        {"feature": "roa", "formula": "FactSet Return on Assets", "source": "Ratio Analysis/output", "used_in_core_model_a": False},
        {"feature": "current_ratio", "formula": "FactSet Current Ratio", "source": "Ratio Analysis/output", "used_in_core_model_a": False},
        {"feature": "cfo_current_liabilities", "formula": "FactSet CFO / Current Liabilities", "source": "Ratio Analysis/output", "used_in_core_model_a": False},
        {"feature": "total_debt_total_assets_pct", "formula": "FactSet Total Debt / Total Assets", "source": "Ratio Analysis/output", "used_in_core_model_a": False},
    ]
    write_csv(pd.DataFrame(metadata_rows), METADATA_OUTPUT)

    summary = {
        "rows": int(len(base)),
        "core_complete_rows": int(base["model_a_core_complete"].sum()),
        "without_market_complete_rows": int(base["model_a_without_market_complete"].sum()),
        "market_return_available_rows": int(base.get("market_return_available", pd.Series(False, index=base.index)).fillna(False).sum()),
        "distance_to_default_available_rows": int(base["distance_to_default"].notna().sum()),
        "merton_dd_proxy_rows": int(base.get("merton_dd_proxy", pd.Series(dtype=float)).notna().sum()),
        "book_dd_proxy_rows": int(base.get("book_dd_proxy", pd.Series(dtype=float)).notna().sum()),
        "note": "Current uploaded project lacks a true S&P 500 price-history file; market_return_1y is left missing rather than using the legacy duplicated latest_SPX_t field.",
    }
    SUMMARY_OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return base


if __name__ == "__main__":
    df = build_model_a_features()
    print(f"Saved {len(df)} rows to {OUTPUT}")
    print(SUMMARY_OUTPUT.read_text(encoding="utf-8"))
