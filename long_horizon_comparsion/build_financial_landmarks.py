"""Reconstruct Model A at each earnings-call date with point-in-time joins."""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .build_call_documents import build_call_documents
from .config import (DISCLOSURE_LAG_DAYS, FINANCE_ROOT, FINANCIAL_FEATURES,
                     FINANCIAL_LANDMARKS, RATIO_LABELS, ensure_dirs)
from .utils import asof_row, parse_period, safe_numeric, write_json

def _norm(x: object) -> str:
    return re.sub(r"\s+", " ", str(x or "").strip()).lower()

def load_prices(type_name: str, company_id: str) -> pd.DataFrame:
    p = FINANCE_ROOT / "one year stock" / "calculate_outcome" / type_name.lower() / f"{company_id}.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p); d["price_date"] = pd.to_datetime(d["Date"], errors="coerce")
    d["firm_return_1y"] = pd.to_numeric(d.get("RET_it"), errors="coerce"); d["price_t"] = pd.to_numeric(d.get("Price_t"), errors="coerce")
    d = d.sort_values("price_date")
    d["monthly_log_return"] = np.log(d.price_t / d.price_t.shift(1))
    d["equity_volatility"] = d.monthly_log_return.rolling(12, min_periods=6).std() * np.sqrt(12)
    return d

def load_balance(type_name: str, company_id: str, disclosure_lag: int) -> pd.DataFrame:
    p = FINANCE_ROOT / "debt in current liabilities" / "calculate_output" / type_name.lower() / f"{company_id}_balance_sheet.csv"
    if not p.exists(): return pd.DataFrame()
    d = pd.read_csv(p); d["statement_period_end"] = d["period"].map(parse_period); d["statement_available_date"] = d.statement_period_end + pd.to_timedelta(disclosure_lag, unit="D")
    for c in [
        "data45_st_debt_curr_portion_lt_debt",
        "data49_total_current_liabilities", "short_term_debt",
        "data51_long_term_debt", "default_point", "total_assets",
    ]:
        if c in d: d[c] = pd.to_numeric(d[c], errors="coerce")
    return d

def load_ratios(type_name: str, company_id: str, disclosure_lag: int) -> pd.DataFrame:
    p = FINANCE_ROOT / "Ratio Analysis" / "output" / type_name.lower() / f"{company_id}.xlsx"
    if not p.exists(): return pd.DataFrame()
    raw = pd.read_excel(p, sheet_name=0, header=None, engine="openpyxl")
    header_idx = None
    for idx in range(min(25, len(raw))):
        if sum(pd.notna(raw.iloc[idx, 1:])) >= 2 and sum(pd.notna([parse_period(v) for v in raw.iloc[idx, 1:]])) >= 2:
            header_idx = idx; break
    if header_idx is None: return pd.DataFrame()
    col0 = raw.iloc[:, 0].map(_norm); rows = []
    for col in range(1, raw.shape[1]):
        period_end = parse_period(raw.iat[header_idx, col])
        if pd.isna(period_end): continue
        rec = {"ratio_period_end": period_end, "ratio_available_date": period_end + pd.to_timedelta(disclosure_lag, unit="D")}
        for name, labels in RATIO_LABELS.items():
            targets = {_norm(v) for v in labels}; matches = col0[col0.isin(targets)].index.tolist()
            rec[name] = pd.to_numeric(str(raw.iat[matches[0], col]).replace(",", "") if matches else None, errors="coerce")
        rows.append(rec)
    return pd.DataFrame(rows)

def load_tb3ms() -> pd.DataFrame:
    p = FINANCE_ROOT / "3-Month Treasury Bill Rate" / "TB3MS.xlsx"
    d = pd.read_excel(p, sheet_name="Monthly", engine="openpyxl"); d["tb3ms_date"] = pd.to_datetime(d.observation_date, errors="coerce"); d["tb3ms_decimal"] = pd.to_numeric(d.TB3MS, errors="coerce") / 100
    return d.sort_values("tb3ms_date")

def _feature_row(call, price: pd.DataFrame, balance: pd.DataFrame, ratios: pd.DataFrame, tb: pd.DataFrame) -> dict:
    when = pd.Timestamp(call.call_date); pr = asof_row(price, "price_date", when); bs = asof_row(balance, "statement_available_date", when); ra = asof_row(ratios, "ratio_available_date", when); tr = asof_row(tb, "tb3ms_date", when)
    out = {"call_id": call.call_id, "finance_company_id": str(call.finance_company_id), "source_type": call.source_type, "call_date": when}
    for c in FINANCIAL_FEATURES: out[c] = np.nan
    if pr is not None:
        out.update(firm_return_1y=pr.get("firm_return_1y"), price_t=pr.get("price_t"), price_ref_date=pr.get("price_date"), equity_volatility=pr.get("equity_volatility"))
    if tr is not None: out.update(tb3ms_decimal=tr.get("tb3ms_decimal"), tb3ms_date=tr.get("tb3ms_date"))
    if ra is not None:
        for c in RATIO_LABELS: out[c] = ra.get(c)
        out.update(ratio_period_end=ra.get("ratio_period_end"), ratio_available_date=ra.get("ratio_available_date"))
    if bs is not None:
        assets = pd.to_numeric(bs.get("total_assets"), errors="coerce")
        data45 = pd.to_numeric(
            bs.get("data45_st_debt_curr_portion_lt_debt"), errors="coerce"
        )
        data49 = pd.to_numeric(
            bs.get("data49_total_current_liabilities"), errors="coerce"
        )
        long_debt = pd.to_numeric(bs.get("data51_long_term_debt"), errors="coerce")
        short_candidates = [x for x in (data45, data49) if pd.notna(x)]
        short_debt = max(short_candidates) if short_candidates else np.nan
        dp = (
            short_debt + 0.5 * long_debt
            if pd.notna(short_debt) and pd.notna(long_debt)
            else pd.to_numeric(bs.get("default_point"), errors="coerce")
        )
        out.update(
            total_assets=assets, default_point_used=dp,
            statement_period_end=bs.get("statement_period_end"),
            statement_available_date=bs.get("statement_available_date"),
        )
        if pd.notna(assets) and pd.notna(dp) and assets > 0 and dp > 0:
            out["book_dd_proxy"] = math.log(assets / dp)
    price_t = pd.to_numeric(out.get("price_t"), errors="coerce"); shares = pd.to_numeric(out.get("shares_outstanding_m"), errors="coerce")
    if pd.notna(price_t) and pd.notna(shares): out["market_equity_m"] = price_t * shares
    E = pd.to_numeric(out.get("market_equity_m"), errors="coerce"); D = pd.to_numeric(out.get("default_point_used"), errors="coerce"); sigE = pd.to_numeric(out.get("equity_volatility"), errors="coerce"); rf = pd.to_numeric(out.get("tb3ms_decimal"), errors="coerce")
    out["market_dd_proxy"] = np.nan
    out["market_dd_available"] = 0
    out["dd_method"] = "market_proxy_missing"
    if all(pd.notna(x) and x > 0 for x in (E, D, sigE)):
        V = E + D; sigV = E / V * sigE
        if sigV > 0:
            out["market_dd_proxy"] = (math.log(V / D) + ((rf if pd.notna(rf) else 0) - .5 * sigV ** 2)) / sigV
            out["market_dd_available"] = 1
            out["dd_method"] = "merton_style_market_proxy"
    for src, dst in [("price_ref_date", "price_lag_days"), ("ratio_available_date", "ratio_lag_days"), ("statement_available_date", "statement_lag_days"), ("tb3ms_date", "tb3ms_lag_days")]:
        out[dst] = (when - pd.Timestamp(out[src])).days if pd.notna(out.get(src)) else np.nan
    out["financial_nonmissing_count"] = int(sum(pd.notna(out[c]) for c in FINANCIAL_FEATURES))
    return out

def build_financial_landmarks(disclosure_lag: int = DISCLOSURE_LAG_DAYS, rebuild: bool = False) -> pd.DataFrame:
    ensure_dirs()
    if FINANCIAL_LANDMARKS.exists() and not rebuild:
        return pd.read_csv(FINANCIAL_LANDMARKS, compression="gzip", parse_dates=["call_date"])
    calls = build_call_documents(rebuild=False); tb = load_tb3ms(); rows=[]
    for (typ, cid), group in calls.groupby(["source_type", "finance_company_id"], sort=False):
        price=load_prices(typ, str(cid)); balance=load_balance(typ, str(cid), disclosure_lag); ratios=load_ratios(typ, str(cid), disclosure_lag)
        rows.extend(_feature_row(call, price, balance, ratios, tb) for call in group.itertuples(index=False))
    out=pd.DataFrame(rows).sort_values(["finance_company_id", "call_date"])
    if not out["market_dd_available"].eq(
        out["market_dd_proxy"].notna().astype(int)
    ).all():
        raise AssertionError("market_dd_available does not match market DD")
    if {"distance_to_default", "asset_default_gap_ratio"}.intersection(
        FINANCIAL_FEATURES
    ):
        raise AssertionError("Deprecated structural fields entered Model A")
    out.to_csv(FINANCIAL_LANDMARKS,index=False,compression="gzip",encoding="utf-8")
    write_json({"rows":len(out),"companies":out.finance_company_id.nunique(),"median_financial_nonmissing":float(out.financial_nonmissing_count.median()),"complete_15":int((out.financial_nonmissing_count==15).sum()),"disclosure_lag_days":disclosure_lag,"date_min":out.call_date.min(),"date_max":out.call_date.max()},FINANCIAL_LANDMARKS.with_suffix(".summary.json"))
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--rebuild",action="store_true"); ap.add_argument("--disclosure-lag",type=int,default=DISCLOSURE_LAG_DAYS); a=ap.parse_args()
    d=build_financial_landmarks(a.disclosure_lag,a.rebuild); print(f"Saved {len(d):,} point-in-time financial landmarks to {FINANCIAL_LANDMARKS}")
if __name__=="__main__": main()
