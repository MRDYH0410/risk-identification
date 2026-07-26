# -*- coding: utf-8 -*-
"""Align FRED TB3MS to the unified Model A/B/C cutoff month."""

from __future__ import annotations

import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, load_data_contract, write_csv

TB3MS_FILE = FINANCE_GRASP / "3-Month Treasury Bill Rate" / "TB3MS.xlsx"
OUTPUT = OUTPUT_DIR / "tb3ms_aligned.csv"


def load_tb3ms() -> pd.DataFrame:
    df = pd.read_excel(TB3MS_FILE, sheet_name="Monthly", engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"observation_date": "tb3ms_date"})
    df["tb3ms_date"] = pd.to_datetime(df["tb3ms_date"], errors="coerce")
    df["tb3ms"] = pd.to_numeric(df["TB3MS"], errors="coerce")
    return df.dropna(subset=["tb3ms_date"]).sort_values("tb3ms_date")[["tb3ms_date", "tb3ms"]]


def build_tb3ms_aligned(base: pd.DataFrame | None = None) -> pd.DataFrame:
    contract = load_data_contract(primary_only=True)
    tb = load_tb3ms().copy()
    tb["month"] = tb["tb3ms_date"].dt.to_period("M")
    tb = tb.drop_duplicates("month", keep="last")
    lookup = tb.set_index("month")
    rows = []
    for row in contract.itertuples(index=False):
        month = pd.Timestamp(row.cutoff_date).to_period("M")
        selected = lookup.loc[month] if month in lookup.index else None
        rows.append({
            "sample_id": f"{str(row.source_type).lower()}::{row.finance_company_id}",
            "type": str(row.source_type).lower(),
            "source_type": row.source_type,
            "outcome_z": int(row.outcome_z),
            "outcome_name": row.outcome_name,
            "company_id": str(row.finance_company_id),
            "cutoff_date": row.cutoff_date,
            "tb3ms_date": selected.get("tb3ms_date") if selected is not None else pd.NaT,
            "tb3ms": selected.get("tb3ms") if selected is not None else float("nan"),
        })
    out = pd.DataFrame(rows)
    out["tb3ms_decimal"] = pd.to_numeric(out["tb3ms"], errors="coerce") / 100.0
    out["tb3ms_available"] = out["tb3ms_decimal"].notna().astype(int)
    comparable = out["tb3ms_date"].notna()
    if not (pd.to_datetime(out.loc[comparable, "tb3ms_date"]) <= pd.to_datetime(out.loc[comparable, "cutoff_date"])).all():
        raise AssertionError("TB3MS dates must not exceed cutoff_date")
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    result = build_tb3ms_aligned()
    print(f"Saved {len(result)} cutoff-aligned TB3MS rows to {OUTPUT}")

