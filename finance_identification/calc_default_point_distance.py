# -*- coding: utf-8 -*-
"""Construct constant-semantics structural variables at the common cutoff.

Primary structural inputs
-------------------------
market_dd_proxy       Merton-style market-informed proxy; never book-filled.
book_dd_proxy         log(total assets / default point).
market_dd_available   one when market_dd_proxy is observed, zero otherwise.

Default point is an auditable intermediate only.  The asset gap is exported
solely for the prespecified robustness specification that replaces book DD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    DISCLOSURE_LAG_DAYS,
    FINANCE_GRASP,
    OUTPUT_DIR,
    load_data_contract,
    parse_period,
    safe_log_ratio,
    write_csv,
)
from calc_firm_return_1y import build_firm_return_1y
from calc_ratio_controls import build_ratio_controls
from calc_treasury_rate import build_tb3ms_aligned

OUTPUT = OUTPUT_DIR / "default_point_distance.csv"


def _load_balance_history(source_type: str, company_id: str) -> pd.DataFrame:
    path = (
        FINANCE_GRASP / "debt in current liabilities" / "calculate_output"
        / source_type.lower() / f"{company_id}_balance_sheet.csv"
    )
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["statement_period_end"] = df["period"].map(parse_period)
    df["statement_available_date"] = (
        df["statement_period_end"] + pd.to_timedelta(DISCLOSURE_LAG_DAYS, unit="D")
    )
    numeric = [
        "data45_st_debt_curr_portion_lt_debt", "data49_total_current_liabilities",
        "short_term_debt", "data51_long_term_debt", "default_point", "total_assets",
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("statement_available_date")


def _select_balance(source_type: str, company_id: str, cutoff: pd.Timestamp) -> dict:
    history = _load_balance_history(source_type, company_id)
    if history.empty:
        return {}
    eligible = history.loc[history["statement_available_date"] <= cutoff]
    return eligible.iloc[-1].to_dict() if len(eligible) else {}


def build_default_point_distance() -> pd.DataFrame:
    contract = load_data_contract(primary_only=True)
    returns = build_firm_return_1y().set_index("sample_id")
    ratios = build_ratio_controls().set_index("sample_id")
    rates = build_tb3ms_aligned().set_index("sample_id")
    rows = []

    for row in contract.itertuples(index=False):
        sample_id = f"{str(row.source_type).lower()}::{row.finance_company_id}"
        cutoff = pd.Timestamp(row.cutoff_date)
        balance = _select_balance(str(row.source_type), str(row.finance_company_id), cutoff)
        market = returns.loc[sample_id] if sample_id in returns.index else pd.Series(dtype=object)
        ratio = ratios.loc[sample_id] if sample_id in ratios.index else pd.Series(dtype=object)
        rate = rates.loc[sample_id] if sample_id in rates.index else pd.Series(dtype=object)

        data45 = pd.to_numeric(balance.get("data45_st_debt_curr_portion_lt_debt"), errors="coerce")
        data49 = pd.to_numeric(balance.get("data49_total_current_liabilities"), errors="coerce")
        long_debt = pd.to_numeric(balance.get("data51_long_term_debt"), errors="coerce")
        short_candidates = [x for x in (data45, data49) if pd.notna(x)]
        short_debt = max(short_candidates) if short_candidates else np.nan
        default_point = short_debt + 0.5 * long_debt if pd.notna(short_debt) and pd.notna(long_debt) else np.nan
        if pd.isna(default_point):
            default_point = pd.to_numeric(balance.get("default_point"), errors="coerce")
        total_assets = pd.to_numeric(balance.get("total_assets"), errors="coerce")
        book_dd = safe_log_ratio(total_assets, default_point)
        asset_gap = (
            float((total_assets - default_point) / total_assets)
            if pd.notna(total_assets) and pd.notna(default_point) and total_assets > 0 else np.nan
        )

        price = pd.to_numeric(market.get("price_t"), errors="coerce")
        shares = pd.to_numeric(ratio.get("shares_outstanding_m"), errors="coerce")
        sigma_e = pd.to_numeric(market.get("equity_vol_annualized_proxy"), errors="coerce")
        rf = pd.to_numeric(rate.get("tb3ms_decimal"), errors="coerce")
        market_equity = price * shares if pd.notna(price) and pd.notna(shares) else np.nan
        asset_value = market_equity + default_point if pd.notna(market_equity) and pd.notna(default_point) else np.nan
        sigma_v = (
            market_equity / asset_value * sigma_e
            if pd.notna(asset_value) and asset_value > 0 and pd.notna(sigma_e) and sigma_e > 0 else np.nan
        )
        market_dd = np.nan
        if all(pd.notna(x) and x > 0 for x in (asset_value, default_point, sigma_v)):
            market_dd = (
                np.log(asset_value / default_point)
                + ((rf if pd.notna(rf) else 0.0) - 0.5 * sigma_v ** 2)
            ) / sigma_v

        rec = {
            "sample_id": sample_id,
            "type": str(row.source_type).lower(),
            "source_type": row.source_type,
            "outcome_z": int(row.outcome_z),
            "outcome_name": row.outcome_name,
            "company_id": str(row.finance_company_id),
            "text_company_id": row.text_company_id,
            "event_date": row.event_date,
            "event_date_source": row.event_date_source,
            "exact_event_date": int(row.exact_event_date),
            "cutoff_date": cutoff,
            "statement_period_end": balance.get("statement_period_end"),
            "statement_available_date": balance.get("statement_available_date"),
            "data45_st_debt_curr_portion_lt_debt": data45,
            "data49_total_current_liabilities": data49,
            "long_term_debt": long_debt,
            "short_term_debt": short_debt,
            "default_point_used": default_point,
            "total_assets": total_assets,
            "book_dd_proxy": book_dd,
            "asset_default_gap_ratio": asset_gap,
            "market_equity_m": market_equity,
            "asset_value_proxy_m": asset_value,
            "equity_vol_annualized_proxy": sigma_e,
            "asset_vol_annualized_proxy": sigma_v,
            "market_dd_proxy": market_dd,
            "market_dd_available": int(pd.notna(market_dd)),
            "dd_method": "merton_style_market_proxy" if pd.notna(market_dd) else "market_proxy_missing",
            "firm_return_1y": market.get("firm_return_1y"),
            "firm_return_date": market.get("firm_return_date"),
            "price_t": price,
            "shares_outstanding_m": shares,
            "tb3ms": rate.get("tb3ms"),
            "tb3ms_decimal": rf,
            "tb3ms_date": rate.get("tb3ms_date"),
            "ratio_period_end": ratio.get("ratio_period_end"),
            "ratio_available_date": ratio.get("ratio_available_date"),
        }
        rows.append(rec)

    out = pd.DataFrame(rows)
    for date_col in ["firm_return_date", "statement_available_date", "ratio_available_date", "tb3ms_date"]:
        comparable = out[date_col].notna()
        if not (pd.to_datetime(out.loc[comparable, date_col]) <= pd.to_datetime(out.loc[comparable, "cutoff_date"])).all():
            raise AssertionError(f"{date_col} contains observations after cutoff_date")
    if not out["market_dd_available"].eq(out["market_dd_proxy"].notna().astype(int)).all():
        raise AssertionError("market_dd_available is inconsistent with market_dd_proxy")
    # Constant semantics: the market measure is never replaced by book DD.
    missing_market = out["market_dd_proxy"].isna() & out["book_dd_proxy"].notna()
    if out.loc[missing_market, "market_dd_proxy"].notna().any():
        raise AssertionError("Market DD must not use the book-distance fallback")
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    result = build_default_point_distance()
    print(result["dd_method"].value_counts(dropna=False).to_string())
    print(f"Saved {len(result)} structural rows to {OUTPUT}")

