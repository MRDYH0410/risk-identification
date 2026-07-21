# -*- coding: utf-8 -*-
"""Descriptive statistics built from the firm-role-risk matrix a_mij."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    RISK_LABELS,
    RISK_ORDER,
    SOURCE_LABELS,
    SOURCE_ORDER,
)
from .io_utils import iter_sentence_chunks


@dataclass(frozen=True)
class SentenceMetadata:
    total_rows: int
    total_documents: int
    by_source: pd.DataFrame


def _role_cells(a_df: pd.DataFrame) -> pd.DataFrame:
    return (
        a_df.groupby(["company_id", "role", "source_type"], as_index=False)
        .agg(N_sent=("N_sent", "first"))
    )


def scan_sentence_metadata(sentence_path: Path, chunksize: int = 100_000) -> SentenceMetadata:
    """Count sentence units and unique transcript documents without loading the large file at once."""
    usecols = ["company_id", "source_type", "doc_id"]
    total_rows = 0
    docs_by_source: dict[str, set[str]] = defaultdict(set)
    firms_by_source: dict[str, set[str]] = defaultdict(set)
    rows_by_source: dict[str, int] = defaultdict(int)

    for chunk in iter_sentence_chunks(sentence_path, usecols=usecols, chunksize=chunksize):
        chunk["source_type"] = chunk["source_type"].fillna("Unknown").astype(str).str.strip()
        chunk["company_id"] = chunk["company_id"].fillna("Unknown").astype(str).str.strip()
        chunk["doc_id"] = chunk["doc_id"].fillna("Unknown").astype(str).str.strip()
        total_rows += len(chunk)
        for source, group in chunk.groupby("source_type", sort=False):
            rows_by_source[source] += len(group)
            docs_by_source[source].update(group["doc_id"].unique().tolist())
            firms_by_source[source].update(group["company_id"].unique().tolist())

    sources = list(dict.fromkeys(SOURCE_ORDER + sorted(rows_by_source)))
    rows = []
    for source in sources:
        if source not in rows_by_source:
            continue
        rows.append(
            {
                "source_type": source,
                "firms": len(firms_by_source[source]),
                "documents": len(docs_by_source[source]),
                "sentence_units": rows_by_source[source],
            }
        )
    by_source = pd.DataFrame(rows)
    return SentenceMetadata(
        total_rows=total_rows,
        total_documents=sum(len(v) for v in docs_by_source.values()),
        by_source=by_source,
    )


def build_sample_overview(
    a_df: pd.DataFrame,
    sentence_meta: SentenceMetadata | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = _role_cells(a_df)
    firm_sentence = cells.groupby(["source_type", "company_id"], as_index=False)["N_sent"].sum()
    role_cells = cells.groupby("source_type").size().rename("role_firm_cells")
    firm_counts = cells.groupby("source_type")["company_id"].nunique().rename("firms")
    sentence_counts = firm_sentence.groupby("source_type")["N_sent"].sum().rename("sentence_units")
    median_per_firm = firm_sentence.groupby("source_type")["N_sent"].median().rename("median_sentences_per_firm")

    overview = pd.concat([firm_counts, role_cells, sentence_counts, median_per_firm], axis=1).reset_index()
    if sentence_meta is not None and not sentence_meta.by_source.empty:
        overview = overview.merge(
            sentence_meta.by_source[["source_type", "documents"]],
            on="source_type",
            how="left",
        )
    else:
        overview["documents"] = np.nan

    overview["source_sort"] = overview["source_type"].map({s: i for i, s in enumerate(SOURCE_ORDER)}).fillna(99)
    overview = overview.sort_values(["source_sort", "source_type"]).drop(columns="source_sort")

    total = pd.DataFrame(
        [
            {
                "source_type": "All",
                "firms": int(cells["company_id"].nunique()),
                "role_firm_cells": int(len(cells)),
                "sentence_units": int(cells["N_sent"].sum()),
                "median_sentences_per_firm": float(
                    cells.groupby("company_id")["N_sent"].sum().median()
                ),
                "documents": int(sentence_meta.total_documents) if sentence_meta else np.nan,
            }
        ]
    )
    raw = pd.concat([overview, total], ignore_index=True)
    raw = raw[
        [
            "source_type",
            "firms",
            "documents",
            "sentence_units",
            "role_firm_cells",
            "median_sentences_per_firm",
        ]
    ]

    display = raw.copy()
    display["Outcome"] = display["source_type"].map(SOURCE_LABELS).fillna(display["source_type"])
    display["Firms"] = display["firms"].map(lambda x: f"{int(x):,}")
    display["Transcripts"] = display["documents"].map(
        lambda x: "--" if pd.isna(x) else f"{int(x):,}"
    )
    display["Sentence units"] = display["sentence_units"].map(lambda x: f"{int(x):,}")
    display["Role-firm cells"] = display["role_firm_cells"].map(lambda x: f"{int(x):,}")
    display["Median sent./firm"] = display["median_sentences_per_firm"].map(lambda x: f"{x:,.0f}")
    display = display[
        ["Outcome", "Firms", "Transcripts", "Sentence units", "Role-firm cells", "Median sent./firm"]
    ]
    return raw, display


def _top_roles_by_volume(a_df: pd.DataFrame, top_n: int) -> list[str]:
    cells = _role_cells(a_df)
    return (
        cells.groupby("role")["N_sent"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index.tolist()
    )


def build_role_profile(
    a_df: pd.DataFrame,
    top_n: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cells = _role_cells(a_df)
    top_roles = _top_roles_by_volume(a_df, top_n=top_n)
    mapped = a_df.copy()
    mapped["role_group"] = np.where(mapped["role"].isin(top_roles), mapped["role"], "Other")

    cell_mapped = cells.copy()
    cell_mapped["role_group"] = np.where(cell_mapped["role"].isin(top_roles), cell_mapped["role"], "Other")

    volume = (
        cell_mapped.groupby("role_group", as_index=False)
        .agg(
            firms=("company_id", "nunique"),
            role_firm_cells=("company_id", "size"),
            sentence_units=("N_sent", "sum"),
        )
    )
    total_firms = a_df["company_id"].nunique()
    total_sentences = cells["N_sent"].sum()
    volume["firm_coverage_pct"] = 100.0 * volume["firms"] / total_firms
    volume["speech_share_pct"] = 100.0 * volume["sentence_units"] / total_sentences

    risk = (
        mapped.groupby(["role_group", "risk_bucket"], as_index=False)["sum_prob"]
        .sum()
        .pivot(index="role_group", columns="risk_bucket", values="sum_prob")
        .fillna(0.0)
        .reindex(columns=RISK_ORDER, fill_value=0.0)
    )
    risk = risk.div(risk.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0) * 100.0
    risk.columns = [f"{c}_pct" for c in risk.columns]
    risk = risk.reset_index()

    raw = volume.merge(risk, on="role_group", how="left")
    order = top_roles + (["Other"] if "Other" in raw["role_group"].values else [])
    raw["role_sort"] = raw["role_group"].map({r: i for i, r in enumerate(order)}).fillna(99)
    raw = raw.sort_values(["role_sort", "role_group"]).drop(columns="role_sort")

    total_risk = (
        a_df.groupby("risk_bucket")["sum_prob"].sum().reindex(RISK_ORDER).fillna(0.0)
    )
    total_risk = total_risk / total_risk.sum() * 100.0
    total_row = {
        "role_group": "All roles",
        "firms": total_firms,
        "role_firm_cells": len(cells),
        "sentence_units": total_sentences,
        "firm_coverage_pct": 100.0,
        "speech_share_pct": 100.0,
    }
    total_row.update({f"{k}_pct": float(total_risk[k]) for k in RISK_ORDER})
    raw = pd.concat([raw, pd.DataFrame([total_row])], ignore_index=True)

    display = pd.DataFrame(
        {
            "Role": raw["role_group"],
            "Firm coverage": raw["firm_coverage_pct"].map(lambda x: f"{x:.1f}%"),
            "Sentence units": raw["sentence_units"].map(lambda x: f"{int(x):,}"),
            "Speech share": raw["speech_share_pct"].map(lambda x: f"{x:.1f}%"),
            "Uncertainty": raw["risk_uncertainty_pct"].map(lambda x: f"{x:.1f}%"),
            "Legal": raw["risk_legal_pct"].map(lambda x: f"{x:.1f}%"),
            "Constraint": raw["risk_constraint_pct"].map(lambda x: f"{x:.1f}%"),
            "External": raw["risk_external_pct"].map(lambda x: f"{x:.1f}%"),
        }
    )
    return raw, display, top_roles


def build_outcome_risk_profile(a_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = _role_cells(a_df)
    volume = cells.groupby("source_type").agg(
        firms=("company_id", "nunique"), sentence_units=("N_sent", "sum")
    )
    risk = (
        a_df.groupby(["source_type", "risk_bucket"])["sum_prob"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=RISK_ORDER, fill_value=0.0)
    )
    risk = risk.div(risk.sum(axis=1), axis=0) * 100.0
    raw = volume.join(risk).reset_index()

    raw["sort"] = raw["source_type"].map({s: i for i, s in enumerate(SOURCE_ORDER)}).fillna(99)
    raw = raw.sort_values(["sort", "source_type"]).drop(columns="sort")

    total_risk = a_df.groupby("risk_bucket")["sum_prob"].sum().reindex(RISK_ORDER).fillna(0.0)
    total_risk = total_risk / total_risk.sum() * 100.0
    total = {
        "source_type": "All",
        "firms": int(a_df["company_id"].nunique()),
        "sentence_units": int(cells["N_sent"].sum()),
    }
    total.update({k: float(total_risk[k]) for k in RISK_ORDER})
    raw = pd.concat([raw, pd.DataFrame([total])], ignore_index=True)

    display = pd.DataFrame(
        {
            "Outcome": raw["source_type"].map(SOURCE_LABELS).fillna(raw["source_type"]),
            "Firms": raw["firms"].map(lambda x: f"{int(x):,}"),
            "Sentence units": raw["sentence_units"].map(lambda x: f"{int(x):,}"),
            "Uncertainty": raw["risk_uncertainty"].map(lambda x: f"{x:.1f}%"),
            "Legal": raw["risk_legal"].map(lambda x: f"{x:.1f}%"),
            "Constraint": raw["risk_constraint"].map(lambda x: f"{x:.1f}%"),
            "External": raw["risk_external"].map(lambda x: f"{x:.1f}%"),
        }
    )
    return raw, display


def build_top_role_theme_cells(
    a_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair = (
        a_df.groupby(["role", "risk_bucket"], as_index=False)
        .agg(
            total_probability=("sum_prob", "sum"),
            mean_a_mij=("a_mij", "mean"),
            median_a_mij=("a_mij", "median"),
            firms=("company_id", "nunique"),
        )
    )
    total_probability = pair["total_probability"].sum()
    pair["global_exposure_pct"] = 100.0 * pair["total_probability"] / total_probability
    pair = pair.sort_values("global_exposure_pct", ascending=False).head(top_n).reset_index(drop=True)
    pair.insert(0, "rank", np.arange(1, len(pair) + 1))

    display = pd.DataFrame(
        {
            "Rank": pair["rank"],
            "Role": pair["role"],
            "Risk theme": pair["risk_bucket"].map(RISK_LABELS),
            "Global exposure": pair["global_exposure_pct"].map(lambda x: f"{x:.1f}%"),
            "Mean $a_{mij}$": pair["mean_a_mij"].map(lambda x: f"{100*x:.1f}%"),
            "Firms": pair["firms"].map(lambda x: f"{int(x):,}"),
        }
    )
    return pair, display


def build_role_theme_matrix(a_df: pd.DataFrame, roles: Iterable[str]) -> pd.DataFrame:
    """Pooled within-role risk composition used by the figures."""
    role_list = list(roles)
    grouped = (
        a_df[a_df["role"].isin(role_list)]
        .groupby(["role", "risk_bucket"])["sum_prob"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(index=role_list, columns=RISK_ORDER, fill_value=0.0)
    )
    return grouped.div(grouped.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
