# -*- coding: utf-8 -*-
"""Construct point-in-time market variables at the unified cutoff date."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, load_data_contract, write_csv

OUTPUT = OUTPUT_DIR / "firm_return_1y.csv"


def _load_price_history(source_type: str, company_id: str) -> pd.DataFrame:
    path = (
        FINANCE_GRASP / "one year stock" / "calculate_outcome"
        / source_type.lower() / f"{company_id}.csv"
    )
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["price_date"] = pd.to_datetime(df.get("Date"), errors="coerce")
    df["price_t"] = pd.to_numeric(df.get("Price_t"), errors="coerce")
    df["firm_return_1y"] = pd.to_numeric(df.get("RET_it"), errors="coerce")
    df["date_t_minus_12"] = pd.to_datetime(df.get("Date_t_minus_12"), errors="coerce")
    df["price_t_minus_12"] = pd.to_numeric(df.get("Price_t_minus_12"), errors="coerce")
    df = df.dropna(subset=["price_date"]).sort_values("price_date")
    # Non-overlapping monthly returns are the volatility input.  The prior
    # implementation incorrectly took the standard deviation of overlapping
    # trailing-one-year returns.
    df["monthly_log_return"] = np.log(df["price_t"] / df["price_t"].shift(1))
    df["equity_vol_annualized_proxy"] = (
        df["monthly_log_return"].rolling(12, min_periods=6).std(ddof=1) * np.sqrt(12)
    )
    df["equity_vol_obs"] = df["monthly_log_return"].rolling(12, min_periods=1).count()
    return df


def build_firm_return_1y() -> pd.DataFrame:
    contract = load_data_contract(primary_only=True)
    rows = []
    for row in contract.itertuples(index=False):
        history = _load_price_history(str(row.source_type), str(row.finance_company_id))
        eligible = history.loc[history["price_date"] <= pd.Timestamp(row.cutoff_date)]
        selected = eligible.iloc[-1] if len(eligible) else None
        rec = {
            "sample_id": f"{str(row.source_type).lower()}::{row.finance_company_id}",
            "type": str(row.source_type).lower(),
            "source_type": row.source_type,
            "outcome_z": int(row.outcome_z),
            "outcome_name": row.outcome_name,
            "company_id": str(row.finance_company_id),
            "text_company_id": row.text_company_id,
            "event_date": row.event_date,
            "event_date_source": row.event_date_source,
            "exact_event_date": int(row.exact_event_date),
            "cutoff_date": row.cutoff_date,
        }
        for col in [
            "firm_return_1y", "price_date", "price_t", "date_t_minus_12",
            "price_t_minus_12", "monthly_log_return", "equity_vol_annualized_proxy",
            "equity_vol_obs",
        ]:
            rec[col] = selected.get(col) if selected is not None else np.nan
        rec["firm_return_date"] = rec.pop("price_date")
        rec["price_lag_days"] = (
            (pd.Timestamp(row.cutoff_date) - pd.Timestamp(rec["firm_return_date"])).days
            if pd.notna(rec["firm_return_date"]) else np.nan
        )
        rows.append(rec)
    out = pd.DataFrame(rows)
    comparable = out["firm_return_date"].notna()
    if not (pd.to_datetime(out.loc[comparable, "firm_return_date"]) <= pd.to_datetime(out.loc[comparable, "cutoff_date"])).all():
        raise AssertionError("Market reference dates must not exceed cutoff_date")
    out["firm_return_available"] = out["firm_return_1y"].notna().astype(int)
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    result = build_firm_return_1y()
    print(f"Saved {len(result)} point-in-time return rows to {OUTPUT}")

