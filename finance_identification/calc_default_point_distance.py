# -*- coding: utf-8 -*-
"""
Compute default point and distance-to-default proxies for Model A.

Default point follows the reviewer note:
  DP = max(ST Debt & Current Portion LT Debt, Total Current Liabilities)
       + 0.5 * Long-Term Debt

Two distance measures are produced:
1. merton_dd_proxy: a market-based Merton-style approximation using
   market equity = price * shares outstanding and equity volatility.
2. book_dd_proxy: log(Total Assets / Default Point), an accounting fallback.

The final distance_to_default column chooses merton_dd_proxy when available,
otherwise book_dd_proxy, and records dd_method.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, add_outcome_columns, clean_company_id, ensure_dirs, safe_log_ratio, write_csv
from calc_firm_return_1y import build_firm_return_1y
from calc_ratio_controls import build_ratio_controls
from calc_treasury_rate import build_tb3ms_aligned

DEBT_SOURCE = FINANCE_GRASP / "debt in current liabilities" / "calculate_output" / "all_types_latest_snapshot.csv"
OUTPUT = OUTPUT_DIR / "default_point_distance.csv"


def _load_debt_snapshot() -> pd.DataFrame:
    df = pd.read_csv(DEBT_SOURCE)
    df["company_id"] = df["company_id"].map(clean_company_id)
    df = add_outcome_columns(df)
    df = df.rename(
        columns={
            "period": "financial_statement_period",
            "data45_st_debt_curr_portion_lt_debt": "st_debt_current_portion_lt_debt",
            "data49_total_current_liabilities": "total_current_liabilities",
            "data51_long_term_debt": "long_term_debt",
        }
    )
    return df


def _compute_equity_volatility() -> pd.DataFrame:
    """Annualized volatility from monthly firm returns already calculated in one year stock/calculate_outcome/type_*/*.csv."""
    rows = []
    root = FINANCE_GRASP / "one year stock" / "calculate_outcome"
    for type_dir in ["type_1", "type_2", "type_3"]:
        folder = root / type_dir
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.csv")):
            cid = clean_company_id(path.stem)
            try:
                df = pd.read_csv(path)
                if "RET_it" not in df.columns:
                    continue
                r = pd.to_numeric(df["RET_it"], errors="coerce").dropna()
                # Use the most recent 12 valid monthly trailing return observations if possible.
                # It is a proxy because the source provides monthly price observations, not daily returns.
                r_recent = r.head(12) if len(r) >= 12 else r
                vol = float(r_recent.std(ddof=1) * np.sqrt(12)) if len(r_recent) >= 3 else np.nan
                rows.append({"type": type_dir, "company_id": cid, "equity_vol_annualized_proxy": vol, "equity_vol_obs": int(len(r_recent))})
            except Exception as exc:
                rows.append({"type": type_dir, "company_id": cid, "equity_vol_annualized_proxy": np.nan, "equity_vol_obs": 0, "equity_vol_error": str(exc)})
    return pd.DataFrame(rows)


def build_default_point_distance() -> pd.DataFrame:
    ensure_dirs()
    debt = _load_debt_snapshot()
    ret = build_firm_return_1y()[["sample_id", "type", "outcome_z", "outcome_name", "company_id", "firm_return_1y", "firm_return_date", "price_t"]]
    ratios = build_ratio_controls()
    if not ratios.empty:
        ratios = ratios[["sample_id", "type", "company_id", "shares_outstanding_m"] + [c for c in ["roa", "current_ratio", "cfo_current_liabilities", "free_cash_flow_margin", "total_debt_total_assets_pct", "total_debt_equity_pct", "lt_debt_total_assets", "price_book"] if c in ratios.columns]]
    tb = build_tb3ms_aligned(ret.rename(columns={"firm_return_date": "firm_return_date"}))[["sample_id", "tb3ms_decimal", "tb3ms", "tb3ms_date"]]
    vol = _compute_equity_volatility()

    out = debt.merge(ret.drop(columns=["outcome_z", "outcome_name"], errors="ignore"), on=["sample_id", "type", "company_id"], how="left")
    if not ratios.empty:
        out = out.merge(ratios, on=["sample_id", "type", "company_id"], how="left")
    out = out.merge(tb, on="sample_id", how="left")
    if not vol.empty:
        out = out.merge(vol, on=["type", "company_id"], how="left")

    # Recompute/verify default point from components to make this script self-contained.
    out["short_term_debt_recomputed"] = out[["st_debt_current_portion_lt_debt", "total_current_liabilities"]].max(axis=1, skipna=True)
    out["default_point_recomputed"] = out["short_term_debt_recomputed"] + 0.5 * out["long_term_debt"]
    out["default_point_used"] = out["default_point"].where(out["default_point"].notna(), out["default_point_recomputed"])

    # Accounting fallback distance.
    out["book_dd_proxy"] = safe_log_ratio(out["total_assets"], out["default_point_used"])
    out["asset_default_gap_ratio"] = (pd.to_numeric(out["total_assets"], errors="coerce") - pd.to_numeric(out["default_point_used"], errors="coerce")) / pd.to_numeric(out["total_assets"], errors="coerce")

    # Merton-style market approximation.
    out["market_equity_m"] = pd.to_numeric(out.get("price_t"), errors="coerce") * pd.to_numeric(out.get("shares_outstanding_m"), errors="coerce")
    out["asset_value_proxy_m"] = out["market_equity_m"] + pd.to_numeric(out["default_point_used"], errors="coerce")
    out["asset_vol_annualized_proxy"] = (
        out["market_equity_m"] / out["asset_value_proxy_m"]
    ) * pd.to_numeric(out.get("equity_vol_annualized_proxy"), errors="coerce")
    r = pd.to_numeric(out.get("tb3ms_decimal"), errors="coerce")
    sigma = pd.to_numeric(out["asset_vol_annualized_proxy"], errors="coerce")
    V = pd.to_numeric(out["asset_value_proxy_m"], errors="coerce")
    D = pd.to_numeric(out["default_point_used"], errors="coerce")
    valid = (V > 0) & (D > 0) & (sigma > 0)
    out["merton_dd_proxy"] = np.nan
    out.loc[valid, "merton_dd_proxy"] = (np.log(V.loc[valid] / D.loc[valid]) + (r.loc[valid].fillna(0.0) - 0.5 * sigma.loc[valid] ** 2)) / sigma.loc[valid]

    out["distance_to_default"] = out["merton_dd_proxy"].where(out["merton_dd_proxy"].notna(), out["book_dd_proxy"])
    out["dd_method"] = np.where(out["merton_dd_proxy"].notna(), "merton_style_market_proxy", np.where(out["book_dd_proxy"].notna(), "book_asset_default_point_proxy", "missing"))
    out["distance_to_default_available"] = out["distance_to_default"].notna()

    cols_front = [
        "sample_id", "type", "outcome_z", "outcome_name", "company_id", "financial_statement_period",
        "st_debt_current_portion_lt_debt", "total_current_liabilities", "short_term_debt", "long_term_debt",
        "default_point_used", "total_assets", "distance_to_default", "dd_method",
        "merton_dd_proxy", "book_dd_proxy", "asset_default_gap_ratio", "market_equity_m",
        "asset_value_proxy_m", "equity_vol_annualized_proxy", "asset_vol_annualized_proxy",
        "firm_return_1y", "firm_return_date", "price_t", "shares_outstanding_m", "tb3ms", "tb3ms_decimal", "tb3ms_date",
    ]
    cols = [c for c in cols_front if c in out.columns] + [c for c in out.columns if c not in cols_front]
    out = out[cols]
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    df = build_default_point_distance()
    print(f"Saved {len(df)} rows to {OUTPUT}")
