# -*- coding: utf-8 -*-
"""Build the final point-in-time 15-variable Model A feature table."""

from __future__ import annotations

import pandas as pd

from common import DISCLOSURE_LAG_DAYS, OUTPUT_DIR, write_csv, write_json
from calc_default_point_distance import build_default_point_distance
from calc_ratio_controls import RATIO_LABELS, build_ratio_controls

OUTPUT = OUTPUT_DIR / "model_a_features.csv"
EXACT_EVENT_OUTPUT = OUTPUT_DIR / "model_a_features_exact_event.csv"
ROBUST_AG_OUTPUT = OUTPUT_DIR / "model_a_features_robust_ag.csv"
METADATA_OUTPUT = OUTPUT_DIR / "model_a_feature_metadata.csv"

MODEL_A_FEATURES = [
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

FORBIDDEN_PRIMARY_FEATURES = {
    "distance_to_default", "asset_default_gap_ratio", "default_point_used"
}


def build_model_a_features() -> pd.DataFrame:
    structural = build_default_point_distance()
    ratios = build_ratio_controls()
    ratio_cols = [c for c in RATIO_LABELS if c != "shares_outstanding_m"]
    base = structural.merge(
        ratios[["sample_id", *ratio_cols]], on="sample_id", how="left", validate="one_to_one"
    )

    missing_schema = [c for c in MODEL_A_FEATURES if c not in base.columns]
    if missing_schema:
        raise AssertionError(f"Missing Model A features: {missing_schema}")
    if FORBIDDEN_PRIMARY_FEATURES.intersection(MODEL_A_FEATURES):
        raise AssertionError("Deprecated structural fields entered the primary Model A schema")
    if len(MODEL_A_FEATURES) != 15 or len(set(MODEL_A_FEATURES)) != 15:
        raise AssertionError("Model A must contain exactly 15 unique primary features")

    base["model_a_nonmissing_count"] = base[MODEL_A_FEATURES].notna().sum(axis=1)
    base["model_a_complete_15"] = base[MODEL_A_FEATURES].notna().all(axis=1).astype(int)
    base["model_a_primary_eligible"] = 1
    base["model_a_feature_set"] = "point_in_time_constant_semantics_15"

    audit_cols = [
        "sample_id", "type", "source_type", "outcome_z", "outcome_name", "company_id",
        "text_company_id", "event_date", "event_date_source", "exact_event_date", "cutoff_date",
        "firm_return_date", "statement_period_end", "statement_available_date", "ratio_period_end",
        "ratio_available_date", "tb3ms_date", "dd_method", "model_a_nonmissing_count",
        "model_a_complete_15", "model_a_primary_eligible", "model_a_feature_set",
    ]
    intermediate = [
        "default_point_used", "total_assets", "asset_default_gap_ratio", "asset_value_proxy_m",
        "equity_vol_annualized_proxy", "asset_vol_annualized_proxy", "price_t",
        "shares_outstanding_m", "tb3ms",
    ]
    ordered = [c for c in audit_cols + MODEL_A_FEATURES + intermediate if c in base.columns]
    base = base[ordered].sort_values(["outcome_z", "company_id"]).reset_index(drop=True)
    write_csv(base, OUTPUT)

    exact = base.loc[base["exact_event_date"].eq(1)].copy()
    write_csv(exact, EXACT_EVENT_OUTPUT)

    robust = base.copy()
    robust["asset_default_gap_ratio"] = pd.to_numeric(robust["asset_default_gap_ratio"], errors="coerce")
    robust_features = [
        "asset_default_gap_ratio" if c == "book_dd_proxy" else c for c in MODEL_A_FEATURES
    ]
    robust["robustness_feature_set"] = "asset_gap_replaces_book_dd"
    robust["robustness_feature_count"] = robust[robust_features].notna().sum(axis=1)
    write_csv(robust, ROBUST_AG_OUTPUT)

    metadata = pd.DataFrame([
        {"feature": "firm_return_1y", "family": "market", "definition": "ln(P_t/P_t-12) at cutoff"},
        {"feature": "market_dd_proxy", "family": "structural", "definition": "Merton-style market-informed DD proxy; no book fallback"},
        {"feature": "book_dd_proxy", "family": "structural", "definition": "ln(total assets/default point)"},
        {"feature": "market_dd_available", "family": "measurement", "definition": "1 if market_dd_proxy observed; 0 otherwise"},
        {"feature": "market_equity_m", "family": "market", "definition": "cutoff price times latest available shares"},
        {"feature": "roa", "family": "profitability", "definition": "Return on Assets"},
        {"feature": "current_ratio", "family": "liquidity", "definition": "Current Ratio"},
        {"feature": "quick_ratio", "family": "liquidity", "definition": "Quick Ratio"},
        {"feature": "cfo_current_liabilities", "family": "cash_flow", "definition": "CFO/Current Liabilities"},
        {"feature": "free_cash_flow_margin", "family": "cash_flow", "definition": "Free Cash Flow Margin"},
        {"feature": "total_debt_total_assets_pct", "family": "leverage", "definition": "Total Debt/Total Assets"},
        {"feature": "total_debt_equity_pct", "family": "leverage", "definition": "Total Debt/Equity"},
        {"feature": "lt_debt_total_assets", "family": "leverage", "definition": "Long-Term Debt/Total Assets"},
        {"feature": "price_book", "family": "valuation", "definition": "Price/Book Value"},
        {"feature": "tb3ms_decimal", "family": "macro_rate", "definition": "FRED TB3MS/100 at cutoff month"},
    ])
    metadata["primary_model_a"] = True
    write_csv(metadata, METADATA_OUTPUT)

    write_json(
        {
            "rows": int(len(base)),
            "exact_event_rows": int(len(exact)),
            "outcome_counts": base["outcome_z"].value_counts().sort_index().to_dict(),
            "feature_count": 15,
            "feature_names": MODEL_A_FEATURES,
            "complete_15_rows": int(base["model_a_complete_15"].sum()),
            "market_dd_available_rows": int(base["market_dd_available"].sum()),
            "disclosure_lag_days": DISCLOSURE_LAG_DAYS,
            "market_dd_book_fallback": False,
            "robustness": "asset_default_gap_ratio replaces book_dd_proxy; never enters with it",
        },
        OUTPUT_DIR / "model_a_build_summary.json",
    )
    return base


if __name__ == "__main__":
    result = build_model_a_features()
    print(result[["outcome_z", "model_a_complete_15", "market_dd_available"]].value_counts().to_string())
    print(f"Saved {len(result)} rows and 15 primary features to {OUTPUT}")

