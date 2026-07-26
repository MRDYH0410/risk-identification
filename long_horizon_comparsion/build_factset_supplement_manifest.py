"""Build the RQ2 FactSet transcript-supplement search manifest.

The manifest is an audit artifact, not a substitute for querying FactSet.  It
uses the current RQ2 call panel to identify which bankruptcy firms need more
transcripts and creates company-specific search windows and identifiers for a
second pass through FactSet Events & Transcripts.

The current RQ2 endpoint is also carried into the output with an explicit
warning: for bankruptcy firms it is normally the Compustat delisting date, not
the legal petition date.  The latter must be collected and validated before a
formal early-warning experiment is rerun.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import (
        CALL_DOCUMENTS,
        DATA_CONTRACT_FILE,
        INPUT_DIR,
        TABLES_DIR,
        ensure_dirs,
    )
except ImportError:  # Support direct execution as well as ``python -m``.
    from config import (  # type: ignore[no-redef]
        CALL_DOCUMENTS,
        DATA_CONTRACT_FILE,
        INPUT_DIR,
        TABLES_DIR,
        ensure_dirs,
    )


MANIFEST_FILE = INPUT_DIR / "factset_rq2_supplement_manifest.csv"
AUDIT_FILE = TABLES_DIR / "factset_rq2_data_gap_audit.csv"
SUMMARY_FILE = TABLES_DIR / "factset_rq2_data_gap_summary.csv"
PUBLIC_EXISTENCE_CHECK_FILE = (
    TABLES_DIR / "factset_rq2_public_call_existence_checks.csv"
)

WINDOWS_Q = (4, 8, 12, 16, 20, 24)
TARGET_CALLS_16Q = 8


def _eligible_bankruptcy_contract() -> pd.DataFrame:
    contract = pd.read_csv(DATA_CONTRACT_FILE, dtype=str)
    eligible = contract["primary_eligible"].astype(str).str.lower().isin(
        {"true", "1", "yes"}
    )
    contract = contract.loc[
        eligible & contract["outcome_name"].eq("bankruptcy")
    ].copy()
    contract["event_date"] = pd.to_datetime(
        contract["event_date"], errors="coerce"
    )
    if len(contract) != 77:
        raise AssertionError(
            f"Expected 77 bankruptcy firms in the current contract; got "
            f"{len(contract)}."
        )
    return contract


def _call_counts(contract: pd.DataFrame) -> pd.DataFrame:
    calls = pd.read_csv(
        CALL_DOCUMENTS,
        usecols=[
            "finance_company_id",
            "call_date",
            "event_date",
            "outcome_name",
        ],
        dtype={"finance_company_id": str},
        parse_dates=["call_date", "event_date"],
    )
    calls = calls.loc[calls["outcome_name"].eq("bankruptcy")].copy()
    calls["quarters_to_proxy_event"] = (
        calls["event_date"] - calls["call_date"]
    ).dt.days / 91.3125

    rows: list[dict[str, object]] = []
    for record in contract.itertuples(index=False):
        firm = calls.loc[
            calls["finance_company_id"].eq(str(record.finance_company_id))
        ].copy()
        row: dict[str, object] = {
            "finance_company_id": str(record.finance_company_id),
            "text_company_id": str(record.text_company_id),
            "compustat_company_name": str(record.conm),
            "source_type": str(record.source_type),
            "proxy_event_date": record.event_date,
            "proxy_event_date_source": str(record.event_date_source),
            "legal_bankruptcy_date_status": "REQUIRES_EXTERNAL_VALIDATION",
            "search_window_start_24q": record.event_date
            - pd.DateOffset(years=6),
            "search_window_end": record.event_date - pd.Timedelta(days=1),
            "current_calls_all_pre_proxy_event": int(len(firm)),
            "current_earliest_call": firm["call_date"].min()
            if len(firm)
            else pd.NaT,
            "current_latest_call": firm["call_date"].max()
            if len(firm)
            else pd.NaT,
        }
        for horizon in WINDOWS_Q:
            in_window = firm.loc[
                firm["quarters_to_proxy_event"].between(
                    0, horizon, inclusive="both"
                )
            ]
            row[f"current_calls_{horizon}q"] = int(len(in_window))
        rows.append(row)

    audit = pd.DataFrame(rows)
    audit["calls_needed_to_8_in_16q"] = np.maximum(
        TARGET_CALLS_16Q - audit["current_calls_16q"], 0
    ).astype(int)
    audit["supplement_priority"] = np.select(
        [
            audit["current_calls_16q"].eq(0),
            audit["current_calls_16q"].between(1, 3),
            audit["current_calls_16q"].between(4, 7),
        ],
        ["P0_ZERO_CALLS", "P1_LT4_CALLS", "P2_4_TO_7_CALLS"],
        default="P3_AT_LEAST_8",
    )
    audit["search_identifiers"] = (
        audit["finance_company_id"].fillna("")
        + " | "
        + audit["text_company_id"].fillna("")
        + " | "
        + audit["compustat_company_name"].fillna("")
    )
    audit["required_factset_search_variants"] = (
        "CUSIP/FactSet ID; current and legacy ticker; legal and former company "
        "names; predecessor entity"
    )
    audit["factset_event_types"] = (
        "Earnings (E); Sales/Revenue (SA); Guidance (G)"
    )
    audit["preferred_transcript_variant"] = "Corrected > Raw > NearRealTime"
    audit["absence_classification_required"] = (
        "event_and_transcript | event_without_transcript | no_event | "
        "scrape_failure"
    )
    audit = audit.sort_values(
        ["supplement_priority", "calls_needed_to_8_in_16q", "proxy_event_date"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    return audit


def _summary(audit: pd.DataFrame) -> pd.DataFrame:
    records = [
        ("bankruptcy_firms", len(audit), "Current primary contract"),
        (
            "zero_calls_16q",
            int(audit["current_calls_16q"].eq(0).sum()),
            "Highest-priority FactSet search",
        ),
        (
            "fewer_than_4_calls_16q",
            int(audit["current_calls_16q"].lt(4).sum()),
            "Cannot support a stable longitudinal content model",
        ),
        (
            "at_least_8_calls_16q",
            int(audit["current_calls_16q"].ge(8).sum()),
            "Meets provisional content-history threshold",
        ),
        (
            "proxy_dates_from_compustat_delisting",
            int(
                audit["proxy_event_date_source"]
                .eq("compustat_delisting_date")
                .sum()
            ),
            "Must not be described as exact legal bankruptcy dates",
        ),
    ]
    return pd.DataFrame(records, columns=["diagnostic", "value", "interpretation"])


def _public_existence_checks(audit: pd.DataFrame) -> pd.DataFrame:
    """Calls found on public pages that are absent from the current call panel.

    These rows do not authorize substituting public-page text for licensed
    FactSet content.  They establish that a call existed and therefore justify
    a second FactSet search using legacy identifiers and corrected date ranges.
    """
    evidence = pd.DataFrame(
        [
            {
                "text_company_id": "CalAmp Corp.",
                "evidence_call_date": "2023-04-26",
                "evidence_description": "CalAmp Q4 FY2023 earnings call",
                "source_url": (
                    "https://www.calamp.com/press-releases/"
                    "calamp-reports-fourth-quarter-and-fiscal-year-2023-"
                    "financial-results/"
                ),
            },
            {
                "text_company_id": "Rite Aid Corp.",
                "evidence_call_date": "2023-04-20",
                "evidence_description": "Rite Aid Q4 FY2023 earnings call",
                "source_url": (
                    "https://s27.q4cdn.com/633053956/files/doc_financials/"
                    "2023/q4/Rite-Aid-Corporation-Q4-2023-Earnings-Call-"
                    "Apr-20-2023-1.pdf"
                ),
            },
            {
                "text_company_id": "Fleetwood Enterprises",
                "evidence_call_date": "2008-08-28",
                "evidence_description": (
                    "Fleetwood Q1 FY2009 earnings call; transcript filed as "
                    "SEC exhibit"
                ),
                "source_url": (
                    "https://www.sec.gov/Archives/edgar/data/314132/"
                    "000114420408050764/v125360_8k.htm"
                ),
            },
        ]
    )
    evidence["evidence_call_date"] = pd.to_datetime(
        evidence["evidence_call_date"]
    )
    evidence = evidence.merge(
        audit[
            [
                "text_company_id",
                "finance_company_id",
                "current_latest_call",
                "proxy_event_date",
            ]
        ],
        on="text_company_id",
        how="left",
        validate="one_to_one",
    )
    evidence["evidence_is_later_than_current_latest"] = (
        evidence["evidence_call_date"] > evidence["current_latest_call"]
    )
    evidence["use"] = (
        "Existence check only; re-query licensed FactSet transcript by legacy "
        "identifier and event date"
    )
    return evidence


def build_manifest() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    contract = _eligible_bankruptcy_contract()
    audit = _call_counts(contract)
    summary = _summary(audit)
    evidence = _public_existence_checks(audit)

    audit.to_csv(AUDIT_FILE, index=False, encoding="utf-8-sig")
    summary.to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")
    evidence.to_csv(
        PUBLIC_EXISTENCE_CHECK_FILE, index=False, encoding="utf-8-sig"
    )

    manifest_cols = [
        "supplement_priority",
        "finance_company_id",
        "text_company_id",
        "compustat_company_name",
        "source_type",
        "proxy_event_date",
        "proxy_event_date_source",
        "legal_bankruptcy_date_status",
        "search_window_start_24q",
        "search_window_end",
        "current_calls_4q",
        "current_calls_8q",
        "current_calls_12q",
        "current_calls_16q",
        "current_calls_20q",
        "current_calls_24q",
        "calls_needed_to_8_in_16q",
        "current_earliest_call",
        "current_latest_call",
        "search_identifiers",
        "required_factset_search_variants",
        "factset_event_types",
        "preferred_transcript_variant",
        "absence_classification_required",
    ]
    audit[manifest_cols].to_csv(
        MANIFEST_FILE, index=False, encoding="utf-8-sig"
    )
    return audit, summary, evidence


def main() -> None:
    audit, summary, evidence = build_manifest()
    print(f"Saved {len(audit)}-firm search manifest to {MANIFEST_FILE}")
    print(summary.to_string(index=False))
    print(
        "Public existence checks later than the local latest call: "
        f"{int(evidence['evidence_is_later_than_current_latest'].sum())}/"
        f"{len(evidence)}"
    )


if __name__ == "__main__":
    main()
