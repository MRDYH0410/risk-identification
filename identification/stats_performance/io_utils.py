# -*- coding: utf-8 -*-
"""I/O helpers and schema checks for a_mij and sentence-level identification outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from .config import RISK_ORDER

A_REQUIRED_COLUMNS = {
    "company_id",
    "role",
    "risk_bucket",
    "sum_prob",
    "N_sent",
    "a_mij",
    "source_type",
}

SENTENCE_REQUIRED_COLUMNS = {
    "sent_idx",
    "text",
    "doc_id",
    "source_type",
    "company_id",
    "speaker_role",
    "prob_risk_uncertainty",
    "prob_risk_legal",
    "prob_risk_constraint",
    "prob_risk_external",
}

SENTENCE_OPTIONAL_COLUMNS = {
    "token_len",
    "sc_near_risk_count",
    "sc_near_risk_ratio",
    "risk_distance",
    "llm_pred_bucket",
    "llm_pred_prob",
}

SENTENCE_ALLOWED_COLUMNS = SENTENCE_REQUIRED_COLUMNS | SENTENCE_OPTIONAL_COLUMNS


def ensure_output_dirs(output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return table_dir, figure_dir


def load_a_mij(path: Path) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"a_mij file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = sorted(A_REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"a_mij file is missing required columns: {missing}")

    df = df[list(A_REQUIRED_COLUMNS)].copy()
    for col in ["company_id", "role", "risk_bucket", "source_type"]:
        df[col] = df[col].astype(str).str.strip()
    for col in ["sum_prob", "N_sent", "a_mij"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid_risks = sorted(set(df["risk_bucket"].dropna()) - set(RISK_ORDER))
    if invalid_risks:
        raise ValueError(f"Unexpected risk buckets in a_mij: {invalid_risks}")

    if df[["sum_prob", "N_sent", "a_mij"]].isna().any().any():
        bad = int(df[["sum_prob", "N_sent", "a_mij"]].isna().any(axis=1).sum())
        raise ValueError(f"a_mij contains {bad} rows with non-numeric or missing values")

    key = ["company_id", "role", "source_type", "risk_bucket"]
    duplicate_rows = int(df.duplicated(key, keep=False).sum())

    role_cells = (
        df.groupby(["company_id", "role", "source_type"], as_index=False)
        .agg(
            risk_rows=("risk_bucket", "size"),
            a_sum=("a_mij", "sum"),
            prob_sum=("sum_prob", "sum"),
            n_sent_min=("N_sent", "min"),
            n_sent_max=("N_sent", "max"),
        )
    )
    complete_cells = int((role_cells["risk_rows"] == len(RISK_ORDER)).sum())
    normalization_abs_error = (role_cells["a_sum"] - 1.0).abs()
    n_sent_inconsistent = int((role_cells["n_sent_min"] != role_cells["n_sent_max"]).sum())

    # Because sentence-level probabilities sum to one, sum_prob should equal N_sent up to
    # floating-point rounding for every firm-role cell.
    prob_n_error = (role_cells["prob_sum"] - role_cells["n_sent_max"]).abs()

    audit = {
        "file": str(path),
        "rows": int(len(df)),
        "companies": int(df["company_id"].nunique()),
        "roles": int(df["role"].nunique()),
        "source_types": sorted(df["source_type"].dropna().unique().tolist()),
        "role_firm_cells": int(len(role_cells)),
        "duplicate_key_rows": duplicate_rows,
        "complete_four_bucket_cells": complete_cells,
        "incomplete_cells": int(len(role_cells) - complete_cells),
        "n_sent_inconsistent_cells": n_sent_inconsistent,
        "max_abs_a_sum_error": float(normalization_abs_error.max()) if len(normalization_abs_error) else 0.0,
        "mean_abs_a_sum_error": float(normalization_abs_error.mean()),
        "max_abs_sum_prob_minus_n_sent": float(prob_n_error.max()) if len(prob_n_error) else 0.0,
        "mean_abs_sum_prob_minus_n_sent": float(prob_n_error.mean()),
    }
    return df, audit


def iter_sentence_chunks(
    path: Path,
    usecols: Sequence[str] | None = None,
    chunksize: int = 50_000,
) -> Iterator[pd.DataFrame]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Sentence-level file not found: {path}")

    if usecols is None:
        usecols = sorted(SENTENCE_REQUIRED_COLUMNS)
    else:
        missing = sorted(set(usecols) - SENTENCE_ALLOWED_COLUMNS)
        if missing:
            raise ValueError(f"Unsupported sentence columns requested: {missing}")

    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    absent = sorted(set(usecols) - set(header.columns))
    if absent:
        raise ValueError(f"Sentence-level file is missing required columns: {absent}")

    for chunk in pd.read_csv(
        path,
        usecols=list(usecols),
        chunksize=chunksize,
        encoding="utf-8-sig",
        low_memory=False,
    ):
        yield chunk


def write_json(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _latex_escape(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def dataframe_to_booktabs(
    df: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    column_format: str | None = None,
    notes: Iterable[str] | None = None,
) -> None:
    """Write a compact booktabs-style LaTeX table without relying on Styler/Jinja."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if column_format is None:
        column_format = "l" + "r" * (len(df.columns) - 1)

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{_latex_escape(caption)}}}",
        rf"\label{{{_latex_escape(label)}}}",
        rf"\begin{{tabular}}{{{column_format}}}",
        r"\toprule",
        " & ".join(_latex_escape(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append(" & ".join(_latex_escape(v) for v in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if notes:
        lines.append(r"\begin{minipage}{0.98\linewidth}")
        lines.append(r"\footnotesize\textit{Notes:} " + " ".join(_latex_escape(n) for n in notes))
        lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table_bundle(
    df_raw: pd.DataFrame,
    df_display: pd.DataFrame,
    stem: str,
    table_dir: Path,
    caption: str,
    label: str,
    column_format: str | None = None,
    notes: Iterable[str] | None = None,
) -> None:
    """Write raw CSV, formatted CSV, Excel, and compact LaTeX versions of one table."""
    table_dir = Path(table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(table_dir / f"{stem}_raw.csv", index=False, encoding="utf-8-sig")
    df_display.to_csv(table_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
    df_display.to_excel(table_dir / f"{stem}.xlsx", index=False)
    dataframe_to_booktabs(
        df_display,
        table_dir / f"{stem}.tex",
        caption=caption,
        label=label,
        column_format=column_format,
        notes=notes,
    )
