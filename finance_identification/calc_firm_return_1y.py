# -*- coding: utf-8 -*-
"""Calculate/standardize firm trailing one-year stock return for Model A."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import FINANCE_GRASP, OUTPUT_DIR, add_outcome_columns, clean_company_id, ensure_dirs, write_csv

SOURCE = FINANCE_GRASP / "one year stock" / "calculate_outcome" / "all_types_latest_values.csv"
OUTPUT = OUTPUT_DIR / "firm_return_1y.csv"


def build_firm_return_1y() -> pd.DataFrame:
    ensure_dirs()
    df = pd.read_csv(SOURCE)
    df["company_id"] = df["company_id"].map(clean_company_id)
    df = add_outcome_columns(df)

    out = df.rename(
        columns={
            "latest_RET_it": "firm_return_1y",
            "latest_date": "firm_return_date",
            "latest_price_t": "price_t",
        }
    )[
        [
            "sample_id", "type", "outcome_z", "outcome_name", "company_id",
            "firm_return_1y", "firm_return_date", "price_t", "date_t_minus_12",
            "price_t_minus_12", "num_months_raw", "num_months_ret_valid",
        ]
    ].copy()

    out["firm_return_1y"] = pd.to_numeric(out["firm_return_1y"], errors="coerce")
    out["price_t"] = pd.to_numeric(out["price_t"], errors="coerce")
    out["firm_return_available"] = out["firm_return_1y"].notna()
    write_csv(out, OUTPUT)
    return out


if __name__ == "__main__":
    df = build_firm_return_1y()
    print(f"Saved {len(df)} rows to {OUTPUT}")
