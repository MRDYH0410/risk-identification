"""Build the frozen-RQ1, coverage-aware RQ2 event-time panel.

This module does not retrain or modify any RQ1 model.  It treats the sentence
scores produced by the frozen RQ1 identification pipeline as measurements and
constructs low-dimensional, theory-guided call features.  Every temporal
feature is computed from the current or earlier calls only.

The primary RQ2 panel contains one earnings-call landmark per company and
event-time band.  Bankruptcy and comparison firms are therefore evaluated at
the same relative lead time without allowing firms with many calls to dominate
the experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DATA_CONTRACT_FILE,
    FINANCIAL_FEATURES,
    FULL_SENTENCE_FILE,
    INTERMEDIATE_DIR,
    TABLES_DIR,
    ensure_dirs,
)
from .utils import write_json


COVERAGE_ROOT = INTERMEDIATE_DIR.parent / "coverage_aware"
CALL_FEATURES_FILE = COVERAGE_ROOT / "call_features_frozen_rq1.csv.gz"
FIRM_BAND_PANEL_FILE = COVERAGE_ROOT / "firm_band_panel.csv.gz"
COVERAGE_TABLE_FILE = TABLES_DIR / "coverage_aware_band_coverage.csv"
PANEL_SUMMARY_FILE = COVERAGE_ROOT / "firm_band_panel.summary.json"

CALL_DOCUMENTS_FILE = INTERMEDIATE_DIR / "call_documents.csv.gz"
FINANCIAL_LANDMARKS_FILE = INTERMEDIATE_DIR / "financial_landmarks.csv.gz"

THEMES = (
    "risk_uncertainty",
    "risk_legal",
    "risk_constraint",
    "risk_external",
)
MANAGEMENT_ROLES = {
    "CEO", "CFO", "CIO", "COO", "CTO", "Chair", "EVP", "Head",
    "President", "SVP", "VP",
}

# Target lead times use +/- two-quarter windows.  The 0-4-quarter band is
# retained as an explicitly exploratory near-event diagnostic.
BAND_SPECS = (
    ("0-4", 2.0, 0.0, 4.0, False),
    ("4-8", 6.0, 4.0, 8.0, True),
    ("8-12", 10.0, 8.0, 12.0, True),
    ("12-16", 14.0, 12.0, 16.0, True),
    ("16-20", 18.0, 16.0, 20.0, True),
    ("20-24", 22.0, 20.0, 24.0, True),
)

SENTENCE_USECOLS = [
    "company_id",
    "source_type",
    "doc_id",
    "speaker_role",
    "sc_near_risk_ratio",
    "llm_pred_prob",
    *[f"prob_{theme}" for theme in THEMES],
    *[f"finbert_prob_{theme}" for theme in THEMES],
]
KEYS = ["company_id", "source_type", "doc_id"]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    den = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
    return pd.to_numeric(numerator, errors="coerce") / den


def _sentence_features() -> pd.DataFrame:
    """Aggregate frozen RQ1 sentence scores to auditable call measurements."""
    data = pd.read_csv(
        FULL_SENTENCE_FILE,
        usecols=SENTENCE_USECOLS,
        low_memory=False,
    )
    numeric = [
        "sc_near_risk_ratio",
        "llm_pred_prob",
        *[f"prob_{theme}" for theme in THEMES],
        *[f"finbert_prob_{theme}" for theme in THEMES],
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["llm_high"] = data["llm_pred_prob"].ge(0.50).astype(float)
    data["sc_positive"] = data["sc_near_risk_ratio"].gt(0).astype(float)
    data["speaker_group"] = np.select(
        [
            data["speaker_role"].eq("Analyst"),
            data["speaker_role"].isin(MANAGEMENT_ROLES),
        ],
        ["analyst", "management"],
        default="other",
    )

    grouped = data.groupby(KEYS, sort=False, dropna=False)
    call = grouped.agg(
        frozen_sentence_rows=("llm_pred_prob", "size"),
        text_llm_mean=("llm_pred_prob", "mean"),
        text_llm_std=("llm_pred_prob", "std"),
        text_llm_max=("llm_pred_prob", "max"),
        text_llm_high_share=("llm_high", "mean"),
        text_sc_mean=("sc_near_risk_ratio", "mean"),
        text_sc_std=("sc_near_risk_ratio", "std"),
        text_sc_max=("sc_near_risk_ratio", "max"),
        text_sc_positive_share=("sc_positive", "mean"),
    ).reset_index()

    quantile_columns = ["llm_pred_prob", "sc_near_risk_ratio"]
    quantiles = (
        grouped[quantile_columns]
        .quantile(0.90)
        .rename(columns={
            "llm_pred_prob": "text_llm_p90",
            "sc_near_risk_ratio": "text_sc_p90",
        })
        .reset_index()
    )
    call = call.merge(quantiles, on=KEYS, how="left", validate="one_to_one")

    for prefix, columns in (
        ("text_llm_theme", [f"prob_{theme}" for theme in THEMES]),
        ("text_finbert_theme", [f"finbert_prob_{theme}" for theme in THEMES]),
    ):
        means = grouped[columns].mean().reset_index()
        means = means.rename(columns={
            column: f"{prefix}_mean__{column.split('risk_', 1)[-1]}"
            for column in columns
        })
        p90 = grouped[columns].quantile(0.90).reset_index()
        p90 = p90.rename(columns={
            column: f"{prefix}_p90__{column.split('risk_', 1)[-1]}"
            for column in columns
        })
        call = call.merge(means, on=KEYS, how="left", validate="one_to_one")
        call = call.merge(p90, on=KEYS, how="left", validate="one_to_one")

    role = (
        data.loc[data["speaker_group"].isin(["analyst", "management"])]
        .groupby([*KEYS, "speaker_group"], sort=False)
        .agg(
            role_sentence_rows=("llm_pred_prob", "size"),
            role_llm_mean=("llm_pred_prob", "mean"),
            role_llm_high_share=("llm_high", "mean"),
            role_sc_mean=("sc_near_risk_ratio", "mean"),
            role_sc_positive_share=("sc_positive", "mean"),
        )
        .reset_index()
    )
    role_wide = role.pivot(
        index=KEYS,
        columns="speaker_group",
        values=[
            "role_sentence_rows",
            "role_llm_mean",
            "role_llm_high_share",
            "role_sc_mean",
            "role_sc_positive_share",
        ],
    )
    role_wide.columns = [
        f"text_{group}_{measure.replace('role_', '')}"
        for measure, group in role_wide.columns
    ]
    role_wide = role_wide.reset_index()
    call = call.merge(role_wide, on=KEYS, how="left", validate="one_to_one")
    call["text_analyst_management_llm_gap"] = (
        call.get("text_analyst_llm_mean", np.nan)
        - call.get("text_management_llm_mean", np.nan)
    )
    call["text_analyst_management_sc_gap"] = (
        call.get("text_analyst_sc_mean", np.nan)
        - call.get("text_management_sc_mean", np.nan)
    )
    return call


def _rolling_slope(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    mask = np.isfinite(array)
    if mask.sum() < 2:
        return 0.0
    x = np.arange(len(array), dtype=float)[mask]
    y = array[mask]
    x = x - x.mean()
    denominator = float(np.square(x).sum())
    if denominator <= 0:
        return 0.0
    return float(np.dot(x, y - y.mean()) / denominator)


def _add_past_only_history(
    frame: pd.DataFrame,
    columns: list[str],
    prefix: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Add current-and-prior rolling summaries within each company."""
    output = frame.sort_values(
        ["finance_company_id", "call_date", "call_id"]
    ).copy()
    groups = output.groupby("finance_company_id", sort=False)
    created: list[str] = []
    for column in columns:
        values = pd.to_numeric(output[column], errors="coerce")
        output[column] = values
        mean_name = f"{prefix}__{column}__rolling4_mean"
        delta_name = f"{prefix}__{column}__delta1"
        slope_name = f"{prefix}__{column}__rolling4_slope"
        expanding_name = f"{prefix}__{column}__expanding_mean"
        output[mean_name] = groups[column].transform(
            lambda series: series.rolling(4, min_periods=1).mean()
        )
        output[delta_name] = groups[column].diff()
        output[slope_name] = groups[column].transform(
            lambda series: series.rolling(4, min_periods=2).apply(
                _rolling_slope, raw=True
            )
        )
        output[expanding_name] = groups[column].transform(
            lambda series: series.expanding(min_periods=1).mean()
        )
        created.extend([mean_name, delta_name, slope_name, expanding_name])
    return output, created


def _contract_denominators() -> dict[int, int]:
    contract = pd.read_csv(
        DATA_CONTRACT_FILE, dtype={"finance_company_id": str}
    )
    eligible = contract["primary_eligible"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
    contract = contract.loc[eligible].copy()
    contract["is_bankruptcy"] = contract["outcome_name"].eq("bankruptcy").astype(int)
    return contract.groupby("is_bankruptcy")["finance_company_id"].nunique().to_dict()


def build_coverage_aware_panel(
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    COVERAGE_ROOT.mkdir(parents=True, exist_ok=True)
    if (
        FIRM_BAND_PANEL_FILE.exists()
        and COVERAGE_TABLE_FILE.exists()
        and not rebuild
    ):
        return (
            pd.read_csv(
                FIRM_BAND_PANEL_FILE,
                compression="gzip",
                parse_dates=["call_date", "endpoint_date"],
            ),
            pd.read_csv(COVERAGE_TABLE_FILE),
        )

    if not CALL_DOCUMENTS_FILE.exists() or not FINANCIAL_LANDMARKS_FILE.exists():
        raise FileNotFoundError(
            "Run the baseline RQ2 landmark builders before the coverage-aware "
            "experiment."
        )

    calls = pd.read_csv(
        CALL_DOCUMENTS_FILE,
        compression="gzip",
        parse_dates=["call_date", "event_date"],
        dtype={"finance_company_id": str},
    )
    sentence = _sentence_features()
    calls = calls.merge(
        sentence,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    calls["text_risk_salient_share"] = _safe_divide(
        calls["n_risk_salient"], calls["n_sentences_total"]
    )
    calls["text_log_sentence_count"] = np.log1p(
        pd.to_numeric(calls["n_sentences_total"], errors="coerce")
    )

    finance = pd.read_csv(
        FINANCIAL_LANDMARKS_FILE,
        compression="gzip",
        parse_dates=["call_date"],
        dtype={"finance_company_id": str},
    )
    finance_columns = [
        "call_id",
        "finance_company_id",
        "source_type",
        "call_date",
        *FINANCIAL_FEATURES,
    ]
    calls = calls.merge(
        finance[finance_columns],
        on=["call_id", "finance_company_id", "source_type", "call_date"],
        how="inner",
        validate="one_to_one",
    )
    calls["endpoint_date"] = pd.to_datetime(calls["event_date"], errors="coerce")
    calls["days_to_endpoint"] = (
        calls["endpoint_date"] - calls["call_date"]
    ).dt.days
    calls = calls.loc[calls["days_to_endpoint"].gt(0)].copy()
    calls["quarters_to_endpoint"] = calls["days_to_endpoint"] / 91.3125
    calls["is_bankruptcy"] = calls["outcome_name"].eq("bankruptcy").astype(int)

    current_text = [
        "text_log_sentence_count",
        "text_risk_salient_share",
        "mean_salience",
        "text_llm_mean",
        "text_llm_std",
        "text_llm_p90",
        "text_llm_max",
        "text_llm_high_share",
        "text_sc_mean",
        "text_sc_std",
        "text_sc_p90",
        "text_sc_max",
        "text_sc_positive_share",
        *[f"text_llm_theme_mean__{theme.split('risk_', 1)[-1]}" for theme in THEMES],
        *[
            f"text_finbert_theme_mean__{theme.split('risk_', 1)[-1]}"
            for theme in THEMES
        ],
        "text_analyst_llm_mean",
        "text_management_llm_mean",
        "text_analyst_llm_high_share",
        "text_management_llm_high_share",
        "text_analyst_sc_mean",
        "text_management_sc_mean",
        "text_analyst_management_llm_gap",
        "text_analyst_management_sc_gap",
    ]
    current_text = [column for column in current_text if column in calls.columns]
    temporal_text_base = [
        "text_risk_salient_share",
        "mean_salience",
        "text_llm_mean",
        "text_llm_p90",
        "text_llm_high_share",
        "text_sc_mean",
        "text_sc_p90",
        "text_sc_positive_share",
        *[f"text_llm_theme_mean__{theme.split('risk_', 1)[-1]}" for theme in THEMES],
    ]
    calls, text_history = _add_past_only_history(
        calls, temporal_text_base, "text_history"
    )
    calls, finance_history = _add_past_only_history(
        calls, list(FINANCIAL_FEATURES), "finance_history"
    )
    calls.to_csv(
        CALL_FEATURES_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )

    snapshots: list[pd.DataFrame] = []
    for band, target, lower, upper, prespecified_stable in BAND_SPECS:
        eligible = calls.loc[
            calls["quarters_to_endpoint"].gt(lower)
            & calls["quarters_to_endpoint"].le(upper)
        ].copy()
        eligible["distance_to_target_q"] = (
            eligible["quarters_to_endpoint"] - target
        ).abs()
        snapshot = (
            eligible.sort_values(
                [
                    "finance_company_id",
                    "distance_to_target_q",
                    "quarters_to_endpoint",
                    "call_date",
                ],
                ascending=[True, True, False, True],
            )
            .drop_duplicates("finance_company_id", keep="first")
            .copy()
        )
        snapshot["event_time_band"] = band
        snapshot["target_lead_q"] = target
        snapshot["band_lower_q"] = lower
        snapshot["band_upper_q"] = upper
        snapshot["prespecified_stable"] = prespecified_stable
        snapshots.append(snapshot)
    panel = pd.concat(snapshots, ignore_index=True)

    denominators = _contract_denominators()
    coverage_rows: list[dict[str, object]] = []
    for band, target, lower, upper, prespecified_stable in BAND_SPECS:
        block = panel.loc[panel["event_time_band"].eq(band)]
        row: dict[str, object] = {
            "event_time_band": band,
            "target_lead_q": target,
            "band_lower_q": lower,
            "band_upper_q": upper,
            "prespecified_stable": prespecified_stable,
        }
        for outcome, label in ((1, "bankruptcy"), (0, "comparison")):
            observed = block.loc[
                block["is_bankruptcy"].eq(outcome), "finance_company_id"
            ].nunique()
            denominator = int(denominators.get(outcome, 0))
            row[f"{label}_companies"] = int(observed)
            row[f"{label}_denominator"] = denominator
            row[f"{label}_coverage"] = (
                float(observed / denominator) if denominator else np.nan
            )
        row["empirically_stable"] = bool(
            row["bankruptcy_companies"] >= 30
            and row["comparison_companies"] >= 30
        )
        coverage_rows.append(row)
    coverage = pd.DataFrame(coverage_rows)

    feature_metadata = {
        "financial_current_features": list(FINANCIAL_FEATURES),
        "financial_history_features": finance_history,
        "text_current_features": current_text,
        "text_history_features": text_history,
    }
    for key, values in feature_metadata.items():
        panel.attrs[key] = values
    metadata_path = COVERAGE_ROOT / "feature_sets.json"
    write_json(feature_metadata, metadata_path)

    panel.to_csv(
        FIRM_BAND_PANEL_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    coverage.to_csv(
        COVERAGE_TABLE_FILE, index=False, encoding="utf-8-sig"
    )
    write_json(
        {
            "design": "one nearest call per firm per four-quarter event-time band",
            "rq1_frozen": True,
            "sentence_source": str(FULL_SENTENCE_FILE),
            "calls": int(calls["call_id"].nunique()),
            "companies": int(calls["finance_company_id"].nunique()),
            "firm_band_rows": int(len(panel)),
            "event_time_bands": [spec[0] for spec in BAND_SPECS],
            "history_rule": (
                "current and prior calls only; rolling window <= 4 calls"
            ),
            "feature_metadata": str(metadata_path),
            "endpoint_caveat": (
                "event_date is the locked RQ1 endpoint and is not asserted to "
                "be the legal bankruptcy filing date"
            ),
        },
        PANEL_SUMMARY_FILE,
    )
    return panel, coverage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    panel, coverage = build_coverage_aware_panel(args.rebuild)
    print(
        f"Saved {len(panel):,} firm-band observations for "
        f"{panel.finance_company_id.nunique()} firms"
    )
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
