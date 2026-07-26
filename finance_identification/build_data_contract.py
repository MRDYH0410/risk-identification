# -*- coding: utf-8 -*-
"""Build the firm-level event/cutoff contract shared by Models A, B, and C.

The primary cutoff is the latest earnings call no later than 365 days before
the recorded exit event.  Compustat delisting dates are used when available;
the locked legacy finance reference date is retained only as an explicitly
flagged fallback.  No outcome label is used to select features or tune models.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from common import (
    COHORT_FILE,
    DATA_CONTRACT_FILE,
    EVENT_FILE,
    FORECAST_HORIZON_DAYS,
    IDENTIFICATION_OUTPUT,
    ensure_dirs,
    normalize_source_type,
    write_csv,
    write_json,
)

BOOTSTRAP_SOURCE = (
    Path(__file__).resolve().parent.parent
    / "compare_prediction" / "output" / "prepared_inputs" / "model_c_comparison.csv"
)
SENTENCE_CANDIDATES = [
    IDENTIFICATION_OUTPUT / "sentences_scored_llm_ctx_finbert.csv",
    IDENTIFICATION_OUTPUT / "sentences_scored_llm_ctx.csv",
]


def bootstrap_cohort() -> pd.DataFrame:
    """Freeze the current matched 150-firm cohort before rebuilding Model C."""
    if not BOOTSTRAP_SOURCE.exists():
        raise FileNotFoundError(f"Cannot bootstrap cohort: {BOOTSTRAP_SOURCE} not found")
    df = pd.read_csv(BOOTSTRAP_SOURCE)
    keep = [
        "finance_company_id", "text_company_id", "source_type", "outcome_z",
        "outcome_name",
    ]
    out = df[keep].drop_duplicates().copy()
    out["source_type"] = out["source_type"].map(normalize_source_type)

    legacy = (
        Path(__file__).resolve().parent / "output" / "model_a_features.csv"
    )
    if legacy.exists():
        old = pd.read_csv(legacy, usecols=lambda c: c in {"company_id", "type", "firm_return_date"})
        old["source_type"] = old["type"].map(normalize_source_type)
        old = old.rename(columns={"company_id": "finance_company_id", "firm_return_date": "legacy_reference_date"})
        old = old[["finance_company_id", "source_type", "legacy_reference_date"]].drop_duplicates()
        out = out.merge(old, on=["finance_company_id", "source_type"], how="left")
    else:
        out["legacy_reference_date"] = pd.NaT
    out = out.sort_values(["outcome_z", "finance_company_id"]).reset_index(drop=True)
    write_csv(out, COHORT_FILE)
    return out


def _load_cohort(bootstrap: bool = False) -> pd.DataFrame:
    if bootstrap or not COHORT_FILE.exists():
        return bootstrap_cohort()
    df = pd.read_csv(COHORT_FILE, dtype={"finance_company_id": str})
    df["source_type"] = df["source_type"].map(normalize_source_type)
    return df


def _load_event_dates() -> pd.DataFrame:
    event = pd.read_csv(EVENT_FILE, dtype=str)
    event["cusip"] = event["cusip"].astype(str).str.strip()
    event["dldte"] = pd.to_datetime(event["dldte"], errors="coerce")
    return (
        event.sort_values("dldte")
        .drop_duplicates("cusip", keep="last")
        [["cusip", "dldte", "dlrsn", "conm"]]
    )


def _sentence_source() -> Path:
    for path in SENTENCE_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError("No sentence-level Model B source file found")


def _load_document_dates(cohort: pd.DataFrame) -> pd.DataFrame:
    keys = set(zip(cohort["text_company_id"].astype(str), cohort["source_type"].astype(str)))
    pieces = []
    source = _sentence_source()
    for chunk in pd.read_csv(source, usecols=["company_id", "source_type", "doc_id"], chunksize=200_000):
        chunk["source_type"] = chunk["source_type"].map(normalize_source_type)
        mask = [(str(a), str(b)) in keys for a, b in zip(chunk["company_id"], chunk["source_type"])]
        pieces.append(chunk.loc[mask].drop_duplicates())
    docs = pd.concat(pieces, ignore_index=True).drop_duplicates()
    docs["doc_date"] = pd.to_datetime(
        docs["doc_id"].astype(str).str.extract(r"_(\d{4}-\d{2}-\d{2})_", expand=False),
        errors="coerce",
    )
    return docs.dropna(subset=["doc_date"])


def build_data_contract(bootstrap: bool = False) -> pd.DataFrame:
    ensure_dirs()
    cohort = _load_cohort(bootstrap=bootstrap)
    cohort["legacy_reference_date"] = pd.to_datetime(cohort["legacy_reference_date"], errors="coerce")
    events = _load_event_dates()
    out = cohort.merge(events, left_on="finance_company_id", right_on="cusip", how="left")
    out["event_date"] = out["dldte"].where(out["dldte"].notna(), out["legacy_reference_date"])
    out["event_date_source"] = out["dldte"].notna().map(
        {True: "compustat_delisting_date", False: "legacy_finance_reference_fallback"}
    )
    out["exact_event_date"] = out["dldte"].notna().astype(int)
    out["target_cutoff_date"] = out["event_date"] - pd.to_timedelta(FORECAST_HORIZON_DAYS, unit="D")

    docs = _load_document_dates(out)
    grouped = {
        key: grp["doc_date"].sort_values().drop_duplicates().tolist()
        for key, grp in docs.groupby(["company_id", "source_type"], sort=False)
    }
    cutoffs = []
    call_counts = []
    for row in out.itertuples(index=False):
        dates = pd.Series(
            grouped.get((str(row.text_company_id), str(row.source_type)), []),
            dtype="datetime64[ns]",
        )
        eligible = dates[dates <= row.target_cutoff_date]
        cutoffs.append(eligible.max() if len(eligible) else pd.NaT)
        call_counts.append(int(len(eligible)))
    out["cutoff_date"] = cutoffs
    out["eligible_call_count"] = call_counts
    out["days_cutoff_to_event"] = (out["event_date"] - out["cutoff_date"]).dt.days
    out["primary_eligible"] = (
        out["cutoff_date"].notna()
        & out["event_date"].notna()
        & out["days_cutoff_to_event"].ge(FORECAST_HORIZON_DAYS)
    )

    primary = out.loc[out["primary_eligible"]].copy()
    if not (primary["cutoff_date"] < primary["event_date"]).all():
        raise AssertionError("Every primary cutoff must precede its event date")
    if not primary["days_cutoff_to_event"].ge(FORECAST_HORIZON_DAYS).all():
        raise AssertionError("Every primary cutoff must be at least one year before the event")

    front = [
        "finance_company_id", "text_company_id", "source_type", "outcome_z", "outcome_name",
        "event_date", "event_date_source", "exact_event_date", "target_cutoff_date", "cutoff_date",
        "days_cutoff_to_event", "eligible_call_count", "primary_eligible", "legacy_reference_date",
        "dlrsn", "conm",
    ]
    out = out[[c for c in front if c in out.columns]].sort_values(["outcome_z", "finance_company_id"])
    write_csv(out, DATA_CONTRACT_FILE)
    write_json(
        {
            "cohort_rows": int(len(out)),
            "primary_rows": int(out["primary_eligible"].sum()),
            "exact_event_rows": int(out["exact_event_date"].sum()),
            "primary_outcome_counts": primary["outcome_z"].value_counts().sort_index().to_dict(),
            "forecast_horizon_days": FORECAST_HORIZON_DAYS,
            "sentence_source": str(_sentence_source()),
            "excluded_no_valid_cutoff": out.loc[~out["primary_eligible"], "finance_company_id"].astype(str).tolist(),
        },
        DATA_CONTRACT_FILE.with_suffix(".summary.json"),
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the unified Model A/B/C event-cutoff contract")
    parser.add_argument("--bootstrap-cohort", action="store_true")
    args = parser.parse_args()
    result = build_data_contract(bootstrap=args.bootstrap_cohort)
    print(result[["event_date_source", "primary_eligible"]].value_counts().to_string())
    print(f"Saved {len(result)} rows to {DATA_CONTRACT_FILE}")


if __name__ == "__main__":
    main()

