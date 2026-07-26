"""Build the FactSet transcript-supplement queue used before the RQ1 rebuild.

This module deliberately lives in ``grasp_data`` even though the initial gap
definition was developed during RQ2.  It is an acquisition/audit utility only:
it reads the locked company contract and the current call-document inventory,
identifies the 77 bankruptcy firms with incomplete call histories, and writes a
human-search queue.  It never modifies the frozen RQ2 package and it never
pretends that a search row is a downloaded transcript.

Downloaded and validated transcripts must be written to
``grasp_data/output/Type_2`` and then processed together with all existing
Type_1/2/3 text by ``wordbag/calculate_distance.py``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_CONTRACT = (
    PROJECT_ROOT / "finance_identification" / "output" / "data_contract.csv"
)
DEFAULT_CALL_DOCUMENTS = (
    PROJECT_ROOT
    / "long_horizon_comparsion"
    / "output"
    / "intermediate"
    / "call_documents.csv.gz"
)
SUPPLEMENT_ROOT = HERE / "factset_supplement"
INPUT_DIR = SUPPLEMENT_ROOT / "input"
OUTPUT_DIR = SUPPLEMENT_ROOT / "output"
MANIFEST_FILE = INPUT_DIR / "factset_supplement_manifest.csv"
AUDIT_FILE = OUTPUT_DIR / "factset_data_gap_audit.csv"
SUMMARY_FILE = OUTPUT_DIR / "factset_data_gap_summary.csv"
PUBLIC_CHECK_FILE = OUTPUT_DIR / "factset_public_call_existence_checks.csv"

WINDOWS_Q = (4, 8, 12, 16, 20, 24)
TARGET_CALLS_16Q = 8


def _ensure_dirs() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_contract(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing data contract: {path}")
    contract = pd.read_csv(path, dtype=str)
    required = {
        "finance_company_id",
        "text_company_id",
        "conm",
        "source_type",
        "outcome_name",
        "event_date",
        "event_date_source",
        "primary_eligible",
    }
    missing = sorted(required.difference(contract.columns))
    if missing:
        raise ValueError(f"Data contract is missing columns: {missing}")
    eligible = contract["primary_eligible"].str.lower().isin(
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
            "The locked RQ1 contract must contain 77 eligible bankruptcy "
            f"firms; found {len(contract)}."
        )
    if not contract["source_type"].eq("Type_2").all():
        raise AssertionError("All bankruptcy supplement rows must be Type_2.")
    return contract


def _load_calls(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing call-document inventory: {path}. Rebuild it from the "
            "current sentence output before regenerating the search queue."
        )
    calls = pd.read_csv(
        path,
        usecols=[
            "finance_company_id",
            "call_date",
            "event_date",
            "outcome_name",
        ],
        dtype={"finance_company_id": str},
        parse_dates=["call_date", "event_date"],
    )
    return calls.loc[calls["outcome_name"].eq("bankruptcy")].copy()


def _build_audit(contract: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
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
            "current_earliest_call": (
                firm["call_date"].min() if len(firm) else pd.NaT
            ),
            "current_latest_call": (
                firm["call_date"].max() if len(firm) else pd.NaT
            ),
            "raw_output_target": str(
                HERE / "output" / str(record.source_type)
            ),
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
    audit["required_search_variants"] = (
        "CUSIP/FactSet ID; current and legacy ticker; legal/former company "
        "names; predecessor entity"
    )
    audit["factset_event_types"] = "Earnings (E); Sales/Revenue (SA); Guidance (G)"
    audit["preferred_variant"] = "Corrected > Raw > NearRealTime"
    audit["absence_status_required"] = (
        "event_and_transcript | event_without_transcript | no_event | "
        "scrape_failure"
    )
    audit["rq1_rebuild_status"] = "PENDING_FACTSET_SEARCH"
    return audit.sort_values(
        ["supplement_priority", "calls_needed_to_8_in_16q", "proxy_event_date"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def _summary(audit: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("bankruptcy_firms", len(audit), "Locked RQ1 Type_2 contract"),
            (
                "zero_calls_16q",
                int(audit["current_calls_16q"].eq(0).sum()),
                "Highest-priority search",
            ),
            (
                "fewer_than_4_calls_16q",
                int(audit["current_calls_16q"].lt(4).sum()),
                "Insufficient longitudinal coverage",
            ),
            (
                "at_least_8_calls_16q",
                int(audit["current_calls_16q"].ge(8).sum()),
                "Provisional history threshold met",
            ),
            (
                "proxy_dates_from_compustat_delisting",
                int(
                    audit["proxy_event_date_source"]
                    .eq("compustat_delisting_date")
                    .sum()
                ),
                "Not a legal-bankruptcy date",
            ),
        ],
        columns=["diagnostic", "value", "interpretation"],
    )


def _public_checks(audit: pd.DataFrame) -> pd.DataFrame:
    evidence = pd.DataFrame(
        [
            {
                "text_company_id": "CalAmp Corp.",
                "evidence_call_date": "2023-04-26",
                "description": "CalAmp Q4 FY2023 earnings call",
                "source_url": (
                    "https://www.calamp.com/press-releases/"
                    "calamp-reports-fourth-quarter-and-fiscal-year-2023-"
                    "financial-results/"
                ),
            },
            {
                "text_company_id": "Rite Aid Corp.",
                "evidence_call_date": "2023-04-20",
                "description": "Rite Aid Q4 FY2023 earnings call",
                "source_url": (
                    "https://s27.q4cdn.com/633053956/files/doc_financials/"
                    "2023/q4/Rite-Aid-Corporation-Q4-2023-Earnings-Call-"
                    "Apr-20-2023-1.pdf"
                ),
            },
            {
                "text_company_id": "Fleetwood Enterprises",
                "evidence_call_date": "2008-08-28",
                "description": "Fleetwood Q1 FY2009 conference call",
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
    evidence["later_than_current_latest"] = (
        evidence["evidence_call_date"] > evidence["current_latest_call"]
    )
    evidence["use"] = (
        "Existence check only; re-query the licensed FactSet transcript"
    )
    return evidence


def build_manifest(
    contract_path: Path = DEFAULT_CONTRACT,
    call_documents_path: Path = DEFAULT_CALL_DOCUMENTS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    _ensure_dirs()
    contract = _load_contract(contract_path)
    calls = _load_calls(call_documents_path)
    audit = _build_audit(contract, calls)
    summary = _summary(audit)
    evidence = _public_checks(audit)

    audit.to_csv(AUDIT_FILE, index=False, encoding="utf-8-sig")
    summary.to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")
    evidence.to_csv(PUBLIC_CHECK_FILE, index=False, encoding="utf-8-sig")
    audit.to_csv(MANIFEST_FILE, index=False, encoding="utf-8-sig")
    return audit, summary, evidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the 77-firm FactSet supplement search queue."
    )
    parser.add_argument(
        "--data-contract", type=Path, default=DEFAULT_CONTRACT
    )
    parser.add_argument(
        "--call-documents", type=Path, default=DEFAULT_CALL_DOCUMENTS
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit, summary, evidence = build_manifest(
        args.data_contract, args.call_documents
    )
    print(f"Saved {len(audit)} search rows to {MANIFEST_FILE}")
    print(summary.to_string(index=False))
    print(
        "Public existence checks later than local latest: "
        f"{int(evidence['later_than_current_latest'].sum())}/{len(evidence)}"
    )


if __name__ == "__main__":
    main()
