# -*- coding: utf-8 -*-
"""
Build the Model C combined financial-text identification interface.

Latest project convention
-------------------------
Model B text identification writes:

    identification/output/a_mij__sentence_ctx.csv
    identification/output/sentences_scored_llm_ctx.csv

Model A finance identification writes:

    finance_identification/output/model_a_features.csv

The haxi ID-name scraper writes the preferred identifier mapping:

    grasp_data/haxi_map/output/haxi_id_company_name_mapping.csv

Model C is not a new sentence-level LLM classifier. It is a late-fusion,
prediction-ready wide table:

    X_C = [X_B, X_A]

where X_B contains the text role-risk shares and text priors, and X_A contains
traditional financial, market, and macro variables from Model A.

Typical commands from the project root
--------------------------------------
    python combine_identification/build_model_c_features.py
    python combine_identification/build_model_c_features.py --no-expanded-model-a

Mapping priority
----------------
1. Optional manual override:
       combine_identification/input/company_id_mapping.csv
   Expected columns: text_company_id, finance_company_id

2. Haxi scraper output:
       grasp_data/haxi_map/output/haxi_id_company_name_mapping.csv
   Expected minimum columns: input_id, resolved_company_name

3. Exact fallback: only works if Model B and Model A share the same IDs.

Outputs
-------
    combine_identification/output/model_b_features__sentence_ctx.csv
    combine_identification/output/model_c_features__sentence_ctx.csv
    combine_identification/output/model_c_features.csv
    combine_identification/output/haxi_mapping_normalized.csv
    combine_identification/output/model_b_haxi_mapping_diagnostics__sentence_ctx.csv
    combine_identification/output/unmatched_text_companies__sentence_ctx.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

from common import (
    DEFAULT_LEVELS,
    DEFAULT_OUTCOME_CLASSES,
    FINANCE_OUTPUT_DIR,
    IDENTIFICATION_OUTPUT_DIR,
    INPUT_DIR,
    MAPPING_FILE,
    MAPPING_TEMPLATE,
    MODEL_A_CORE_FEATURES,
    MODEL_A_CURRENT_FEATURES,
    MODEL_A_EXPANDED_FEATURES,
    MODEL_A_ID_COLUMNS,
    OUTPUT_DIR,
    PREDICT_OUTPUT_DIR,
    TEXT_ID_COLUMNS,
    Z_TO_OUTCOME_NAME,
    bool_filter,
    ensure_dirs,
    first_existing,
    get_existing_columns,
    lower_col_map,
    normalize_source_type,
    prefix_columns,
    safe_key,
    safe_name,
    source_type_to_z,
    write_csv,
    write_json,
)

# -----------------------------------------------------------------------------
# Paths for the new haxi ID-name mapping layer
# -----------------------------------------------------------------------------
PROJ_ROOT = Path(__file__).resolve().parent.parent
HAXI_OUTPUT_DIR = PROJ_ROOT / "grasp_data" / "haxi_map" / "output"
HAXI_NORMALIZED_OUT = OUTPUT_DIR / "haxi_mapping_normalized.csv"
HAXI_DIAGNOSTICS_PREFIX = OUTPUT_DIR / "model_b_haxi_mapping_diagnostics"

HAXI_MAPPING_CANDIDATES = [
    # Prefer the manually/second-pass fixed file if it exists because it often
    # contains corrected names for IDs that failed the first scrape.
    HAXI_OUTPUT_DIR / "haxi_id_company_name_recovered_fixed.csv",
    HAXI_OUTPUT_DIR / "haxi_id_company_name_mapping.csv",
    HAXI_OUTPUT_DIR / "haxi_id_company_name_recovered.csv",
]

LEGAL_SUFFIXES_STRICT = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY",
    "LTD", "LIMITED", "PLC", "LLC", "LP", "L", "P", "SA", "SAB",
    "CV", "ASA", "AG", "NV", "SE", "SPA", "BV", "NVSA", "AB",
}

LOOSE_EXTRA_STOPWORDS = {
    "PRIVATE", "PUBLIC", "SUBSIDIARY", "EXTINCT", "HOLDING", "HOLDINGS",
    "GROUP", "ADR", "ADS", "UNSPONSORED", "SPONSORED", "CLASS", "COMMON",
    "STOCK", "TRUST", "FUND", "ETF", "ETN", "UNIT", "UNITS",
}


def _level_aliases(level: str) -> List[str]:
    level = str(level).strip()
    aliases = [level]
    if level == "sentence_ctx":
        aliases += ["sentence", "sentences_ctx"]
    elif level == "sentence":
        aliases += ["sentence_ctx"]
    elif level == "chunk_ctx":
        aliases += ["chunk"]
    elif level == "chunk":
        aliases += ["chunk_ctx"]
    out = []
    for a in aliases:
        if a not in out:
            out.append(a)
    return out


def _candidate_a_mij_paths(level: str) -> List[Path]:
    paths = []
    for sfx in _level_aliases(level):
        paths.extend([
            IDENTIFICATION_OUTPUT_DIR / f"a_mij__{sfx}.csv",
            IDENTIFICATION_OUTPUT_DIR / f"x_mij__{sfx}.csv",
        ])
    paths.extend([
        IDENTIFICATION_OUTPUT_DIR / "a_mij__sentence_ctx.csv",
        IDENTIFICATION_OUTPUT_DIR / "x_mij__sentence_ctx.csv",
    ])
    return list(dict.fromkeys(paths))


def _candidate_sentence_paths(level: str) -> List[Path]:
    paths = []
    for sfx in _level_aliases(level):
        paths.extend([
            IDENTIFICATION_OUTPUT_DIR / f"sentences_scored_llm__{sfx}.csv",
            IDENTIFICATION_OUTPUT_DIR / f"sentences_scored_llm_{sfx}.csv",
            IDENTIFICATION_OUTPUT_DIR / f"sentences_scored_llm_{sfx.replace('_ctx', '')}_ctx.csv",
        ])
    paths.append(IDENTIFICATION_OUTPUT_DIR / "sentences_scored_llm_ctx.csv")
    return list(dict.fromkeys(paths))


def _candidate_f_ijz_paths(level: str) -> List[Path]:
    paths = []
    for sfx in _level_aliases(level):
        paths.extend([
            IDENTIFICATION_OUTPUT_DIR / f"f_ijz__{sfx}.csv",
            PREDICT_OUTPUT_DIR / f"fijz_logratio__{sfx}.csv",
        ])
    paths.extend([
        PREDICT_OUTPUT_DIR / "fijz_logratio.csv",
        PREDICT_OUTPUT_DIR / "logs" / "fijz_logratio.csv",
    ])
    return list(dict.fromkeys(paths))


def first_existing_path(paths: Iterable[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


# -----------------------------------------------------------------------------
# Company-name normalization for haxi mapping
# -----------------------------------------------------------------------------

def strip_haxi_status_text(value: object) -> str:
    """Remove FactSet status suffixes and identifier parentheticals from names."""
    text = str(value).strip()
    # FactSet scraper often returns: Name (CUSIP) - Private Company / Extinct.
    text = re.sub(r"\s+-\s+(Private Company|Public Company|Extinct|Subsidiary|Holding Company).*$", "", text, flags=re.I)
    text = re.sub(r"\([^)]*\)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def company_key(value: object, loose: bool = False, sort_tokens: bool = False) -> str:
    """Robust company-name key for deterministic haxi/text matching."""
    text = strip_haxi_status_text(value).upper()
    text = text.replace("&", " AND ")
    text = re.sub(r"\bTHE\b", " ", text)
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    tokens = [t for t in text.split() if t]
    stopwords = set(LEGAL_SUFFIXES_STRICT)
    if loose:
        stopwords |= LOOSE_EXTRA_STOPWORDS
    cleaned = []
    for t in tokens:
        if t in stopwords:
            continue
        # Remove standalone long numeric identifiers, usually CUSIP-like tokens.
        if re.fullmatch(r"\d{6,}[A-Z0-9]*", t):
            continue
        cleaned.append(t)
    if sort_tokens:
        cleaned = sorted(dict.fromkeys(cleaned))
    return " ".join(cleaned)


def add_company_keys(df: pd.DataFrame, source_col: str, prefix: str) -> pd.DataFrame:
    out = df.copy()
    out[f"{prefix}_key_strict"] = out[source_col].map(lambda x: company_key(x, loose=False, sort_tokens=False))
    out[f"{prefix}_key_strict_sorted"] = out[source_col].map(lambda x: company_key(x, loose=False, sort_tokens=True))
    out[f"{prefix}_key_loose"] = out[source_col].map(lambda x: company_key(x, loose=True, sort_tokens=False))
    out[f"{prefix}_key_loose_sorted"] = out[source_col].map(lambda x: company_key(x, loose=True, sort_tokens=True))
    return out


def _existing_haxi_paths() -> List[Path]:
    paths = [p for p in HAXI_MAPPING_CANDIDATES if p.exists()]
    # Also catch extension-less local files if the user saved the CSV without .csv.
    for p in HAXI_OUTPUT_DIR.glob("haxi_id_company_name_mapping*"):
        if p.is_file() and p not in paths and not p.name.endswith(".json"):
            paths.append(p)
    return paths


def _read_csv_flexible(path: Path) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def load_haxi_mapping() -> Tuple[pd.DataFrame | None, dict]:
    """Load and normalize the haxi ID-company-name mapping table."""
    paths = _existing_haxi_paths()
    if not paths:
        return None, {"haxi_mapping_used": False, "haxi_mapping_files": []}

    frames = []
    for priority, path in enumerate(paths):
        try:
            raw = _read_csv_flexible(path)
        except Exception as exc:
            print(f"[WARN] Could not read haxi mapping {path}: {exc}")
            continue
        cols = lower_col_map(raw)
        id_col = first_existing(cols, ["input_id", "finance_company_id", "model_a_company_id", "cusip", "ticker", "symbol", "company_id", "id"])
        name_col = first_existing(cols, ["resolved_company_name", "company_name", "resolved_header_text", "name", "conm"])
        if id_col is None or name_col is None:
            print(f"[WARN] Skip haxi mapping {path}: cannot find ID/name columns.")
            continue
        header_col = first_existing(cols, ["resolved_header_text", "header_text"])
        ticker_col = first_existing(cols, ["resolved_ticker_from_header", "ticker", "tic"])
        url_col = first_existing(cols, ["resolved_url", "url"])
        status_col = first_existing(cols, ["status", "recovery_status"])
        source_col = first_existing(cols, ["source_type", "type"])
        z_col = first_existing(cols, ["outcome_z", "z", "dlrsn", "y_true"])

        df = pd.DataFrame({
            "finance_company_id": raw[id_col].astype(str).str.strip(),
            "haxi_resolved_company_name": raw[name_col].astype(str).str.strip(),
            "haxi_mapping_file": str(path),
            "haxi_mapping_priority": priority,
        })
        df["haxi_resolved_header_text"] = raw[header_col].astype(str).str.strip() if header_col else df["haxi_resolved_company_name"]
        df["haxi_resolved_ticker_from_header"] = raw[ticker_col].astype(str).str.strip() if ticker_col else ""
        df["haxi_resolved_url"] = raw[url_col].astype(str).str.strip() if url_col else ""
        df["haxi_status"] = raw[status_col].astype(str).str.strip() if status_col else ""
        if source_col:
            df["source_type"] = raw[source_col].map(normalize_source_type)
        if z_col:
            df["outcome_z"] = pd.to_numeric(raw[z_col], errors="coerce").astype("Int64")
        frames.append(df)

    if not frames:
        return None, {"haxi_mapping_used": False, "haxi_mapping_files": [str(p) for p in paths]}

    haxi = pd.concat(frames, ignore_index=True)
    haxi = haxi.dropna(subset=["finance_company_id", "haxi_resolved_company_name"])
    haxi = haxi[(haxi["finance_company_id"].astype(str).str.len() > 0) & (haxi["haxi_resolved_company_name"].astype(str).str.len() > 0)]

    # Prefer successful/fixed rows when status exists. Otherwise keep all.
    if "haxi_status" in haxi.columns and haxi["haxi_status"].astype(str).str.len().gt(0).any():
        status = haxi["haxi_status"].astype(str).str.lower()
        haxi["__status_rank__"] = np.where(status.str.contains("success|fixed|recover", regex=True), 0, 1)
    else:
        haxi["__status_rank__"] = 0

    # If the same finance ID appears in multiple haxi files, keep the preferred row.
    haxi = haxi.sort_values(["finance_company_id", "__status_rank__", "haxi_mapping_priority"])
    haxi = haxi.drop_duplicates(subset=["finance_company_id"], keep="first").drop(columns=["__status_rank__"])
    haxi = add_company_keys(haxi, "haxi_resolved_company_name", "haxi")

    write_csv(haxi, HAXI_NORMALIZED_OUT)
    info = {
        "haxi_mapping_used": True,
        "haxi_mapping_files": [str(p) for p in paths],
        "haxi_mapping_rows": int(len(haxi)),
        "haxi_mapping_unique_finance_ids": int(haxi["finance_company_id"].nunique()),
        "haxi_normalized_output": str(HAXI_NORMALIZED_OUT),
    }
    return haxi, info


# -----------------------------------------------------------------------------
# Model A feature loading
# -----------------------------------------------------------------------------

def load_model_a_features(mode: str = "without_market", include_expanded: bool = True) -> pd.DataFrame:
    path = FINANCE_OUTPUT_DIR / "model_a_features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Model A feature file not found: {path}. Run "
            "python finance_identification/build_model_a_features.py first."
        )
    df = pd.read_csv(path)
    if "company_id" not in df.columns:
        raise ValueError(f"{path} must contain company_id.")

    df = df.copy()
    df["finance_company_id"] = df["company_id"].astype(str).str.strip()

    if mode == "without_market":
        df = bool_filter(df, "model_a_without_market_complete", True)
        feature_cols = MODEL_A_CURRENT_FEATURES
    elif mode == "core":
        df = bool_filter(df, "model_a_core_complete", True)
        feature_cols = MODEL_A_CORE_FEATURES
    elif mode == "all":
        feature_cols = MODEL_A_CURRENT_FEATURES + ["market_return_1y"]
    else:
        raise ValueError("mode must be one of: without_market, core, all")

    if include_expanded:
        feature_cols = feature_cols + MODEL_A_EXPANDED_FEATURES

    audit_cols = [
        "model_a_feature_set",
        "model_a_core_complete",
        "model_a_without_market_complete",
        "dd_method",
        "market_return_source",
        "distance_to_default_available",
        "tb3ms_available",
    ]
    keep = get_existing_columns(df, MODEL_A_ID_COLUMNS + ["finance_company_id"] + audit_cols + feature_cols)
    out = df[keep].copy()

    if "type" in out.columns:
        out["source_type"] = out["type"].map(normalize_source_type)
    elif "outcome_z" in out.columns:
        out["source_type"] = "Type_" + out["outcome_z"].astype(str)

    id_like = set(get_existing_columns(out, MODEL_A_ID_COLUMNS + ["finance_company_id", "source_type"] + audit_cols))
    fin_cols = [c for c in out.columns if c not in id_like]
    out = prefix_columns(out, fin_cols, "fin__")

    if "company_id" in out.columns:
        out = out.rename(columns={"company_id": "model_a_company_id"})
    if "sample_id" in out.columns:
        out = out.rename(columns={"sample_id": "model_a_sample_id"})
    return out


# -----------------------------------------------------------------------------
# Model B text feature construction
# -----------------------------------------------------------------------------

def reconstruct_a_mij_from_sentence_scores(level: str) -> Tuple[pd.DataFrame, Path]:
    path = first_existing_path(_candidate_sentence_paths(level))
    if path is None:
        raise FileNotFoundError(
            "No aggregated a_mij/x_mij file or sentence score file found. Expected one of: "
            + ", ".join(str(p) for p in _candidate_a_mij_paths(level) + _candidate_sentence_paths(level))
        )
    raw = pd.read_csv(path)
    cols = lower_col_map(raw)

    company_col = first_existing(cols, ["company_id", "firm_id", "ticker", "doc_id"])
    role_col = first_existing(cols, ["speaker_role", "role", "speaker_clean", "speaker"])
    source_col = first_existing(cols, ["source_type", "type"])
    if company_col is None or role_col is None:
        raise ValueError(f"{path} must contain company_id/doc_id and speaker_role/role columns.")

    prob_cols = [c for c in raw.columns if str(c).startswith("prob_risk_")]
    if not prob_cols:
        raise ValueError(f"{path} has no prob_risk_* columns, so a_mij cannot be reconstructed.")

    df = raw[[company_col, role_col] + ([source_col] if source_col else []) + prob_cols].copy()
    df = df.rename(columns={company_col: "text_company_id", role_col: "role"})
    if source_col:
        df = df.rename(columns={source_col: "source_type"})
    else:
        df["source_type"] = ""
    df["source_type"] = df["source_type"].map(normalize_source_type)
    df["role"] = df["role"].astype(str).map(safe_name)

    rows = []
    for (company, role, source_type), g in df.groupby(["text_company_id", "role", "source_type"], dropna=False):
        sums = g[prob_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=0)
        total = float(sums.sum())
        denom = total if total > 0 else 1.0
        for pc in prob_cols:
            risk = str(pc).replace("prob_", "")
            rows.append({
                "text_company_id": company,
                "role": role,
                "risk_bucket": risk,
                "sum_prob": float(sums[pc]),
                "N_sent": int(len(g)),
                "a_mij": float(sums[pc] / denom),
                "source_type": source_type,
            })
    return pd.DataFrame(rows), path


def load_a_mij_long(level: str) -> Tuple[pd.DataFrame, Path, str]:
    path = first_existing_path(_candidate_a_mij_paths(level))
    source_kind = "aggregated_a_mij"
    if path is None:
        df, path = reconstruct_a_mij_from_sentence_scores(level)
        source_kind = "reconstructed_from_sentence_scores"
    else:
        raw = pd.read_csv(path)
        cols = lower_col_map(raw)
        company_col = first_existing(cols, ["company_id", "text_company_id", "firm_id", "ticker", "doc_id"])
        role_col = first_existing(cols, ["role", "speaker_role", "speaker_clean", "speaker"])
        risk_col = first_existing(cols, ["risk_bucket", "risk", "risk_class", "llm_pred_bucket"])
        source_col = first_existing(cols, ["source_type", "type"])
        share_col = first_existing(cols, ["a_mij", "x_mij", "prop", "share", "ratio", "pct"])
        count_col = first_existing(cols, ["sum_prob", "count", "n", "n_sent", "freq"])
        missing = [name for name, col in {
            "company_id/text_company_id": company_col,
            "role": role_col,
            "risk_bucket": risk_col,
        }.items() if col is None]
        if missing:
            raise ValueError(f"{path} misses required columns: {missing}")

        df = pd.DataFrame({
            "text_company_id": raw[company_col].astype(str).str.strip(),
            "role": raw[role_col].astype(str).map(safe_name),
            "risk_bucket": raw[risk_col].astype(str).map(safe_name),
        })
        if source_col:
            df["source_type"] = raw[source_col].map(normalize_source_type)
        else:
            df["source_type"] = ""
        if share_col:
            df["a_mij"] = pd.to_numeric(raw[share_col], errors="coerce").fillna(0.0)
        else:
            count = pd.to_numeric(raw[count_col], errors="coerce").fillna(0.0) if count_col else pd.Series(1.0, index=raw.index)
            df["__count__"] = count
            denom = df.groupby(["text_company_id", "source_type", "role"], dropna=False)["__count__"].transform("sum").replace(0, np.nan)
            df["a_mij"] = (df["__count__"] / denom).fillna(0.0)

    df = df.copy()
    df["source_type"] = df["source_type"].map(normalize_source_type)
    df["outcome_z"] = df["source_type"].map(source_type_to_z)
    df["outcome_z"] = pd.to_numeric(df["outcome_z"], errors="coerce").astype("Int64")
    df["outcome_name"] = df["outcome_z"].map(Z_TO_OUTCOME_NAME)
    df["sample_id"] = df["source_type"].str.lower() + "::" + df["text_company_id"].map(safe_key)

    denom = df.groupby(["sample_id", "role"], dropna=False)["a_mij"].transform("sum").replace(0, np.nan)
    df["a_mij"] = (pd.to_numeric(df["a_mij"], errors="coerce").fillna(0.0) / denom).fillna(0.0)

    return df[["sample_id", "text_company_id", "source_type", "outcome_z", "outcome_name", "role", "risk_bucket", "a_mij"]], path, source_kind


def load_existing_f_ijz(level: str) -> Tuple[pd.DataFrame | None, Path | None]:
    path = first_existing_path(_candidate_f_ijz_paths(level))
    if path is None:
        return None, None
    raw = pd.read_csv(path)
    cols = lower_col_map(raw)
    role_col = first_existing(cols, ["role", "speaker_role", "speaker_clean", "speaker"])
    risk_col = first_existing(cols, ["risk_bucket", "risk", "risk_class"])
    z_col = first_existing(cols, ["z_label", "outcome_z", "z", "target", "y_true"])
    f_col = first_existing(cols, ["f_ijz", "log_ratio", "weight"])
    if any(c is None for c in [role_col, risk_col, z_col, f_col]):
        return None, None
    df = pd.DataFrame({
        "role": raw[role_col].astype(str).map(safe_name),
        "risk_bucket": raw[risk_col].astype(str).map(safe_name),
        "z_label": pd.to_numeric(raw[z_col], errors="coerce"),
        "f_ijz": pd.to_numeric(raw[f_col], errors="coerce").fillna(0.0),
    }).dropna(subset=["z_label"])
    df["z_label"] = df["z_label"].astype(int)
    return df, path


def estimate_f_ijz_from_a_mij(
    a_long: pd.DataFrame,
    outcome_classes: Iterable[int] = DEFAULT_OUTCOME_CLASSES,
    smoothing: float = 1e-6,
) -> pd.DataFrame:
    """
    Estimate empirical role-risk outcome weights from the current a_mij table.

    This full-sample estimate is useful for building the current feature table.
    In final out-of-sample validation, f_ijz should be re-estimated only on the
    training fold inside the prediction script to avoid label leakage.
    """
    base = a_long.dropna(subset=["outcome_z"]).copy()
    base["outcome_z"] = base["outcome_z"].astype(int)
    pairs = base[["role", "risk_bucket"]].drop_duplicates()
    rows = []
    for _, pair in pairs.iterrows():
        mask_pair = (base["role"] == pair["role"]) & (base["risk_bucket"] == pair["risk_bucket"])
        pair_df = base.loc[mask_pair]
        for z in outcome_classes:
            in_z = pair_df.loc[pair_df["outcome_z"] == int(z), "a_mij"]
            out_z = pair_df.loc[pair_df["outcome_z"] != int(z), "a_mij"]
            mean_in = float(in_z.mean()) if len(in_z) else 0.0
            mean_out = float(out_z.mean()) if len(out_z) else 0.0
            f = float(np.log((mean_in + smoothing) / (mean_out + smoothing)))
            rows.append({
                "role": pair["role"],
                "risk_bucket": pair["risk_bucket"],
                "z_label": int(z),
                "f_ijz": f,
                "mean_a_in_class": mean_in,
                "mean_a_out_class": mean_out,
                "estimation_source": "full_sample_a_mij_current_output",
            })
    return pd.DataFrame(rows)


def build_text_features(
    level: str,
    outcome_classes: Iterable[int] = DEFAULT_OUTCOME_CLASSES,
    prefer_existing_fijz: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    a_long, a_path, a_source_kind = load_a_mij_long(level)

    f_df = None
    f_path = None
    f_source = "estimated_from_current_a_mij"
    if prefer_existing_fijz:
        f_df, f_path = load_existing_f_ijz(level)
        if f_df is not None:
            f_source = str(f_path)
    if f_df is None:
        f_df = estimate_f_ijz_from_a_mij(a_long, outcome_classes=outcome_classes)
        f_path = OUTPUT_DIR / f"f_ijz__{level}.csv"
        write_csv(f_df, f_path)

    keys = ["sample_id", "text_company_id", "source_type", "outcome_z", "outcome_name"]
    xx = a_long.copy()
    xx["feature"] = "text__a__" + xx["role"].astype(str) + "__" + xx["risk_bucket"].astype(str)
    wide = xx.pivot_table(index=keys, columns="feature", values="a_mij", aggfunc="sum", fill_value=0.0).reset_index()
    wide.columns.name = None

    m = xx.merge(f_df[["role", "risk_bucket", "z_label", "f_ijz"]], on=["role", "risk_bucket"], how="left")
    m["f_ijz"] = pd.to_numeric(m["f_ijz"], errors="coerce").fillna(0.0)
    m["term"] = m["a_mij"] * m["f_ijz"]
    pri = m.pivot_table(index=keys, columns="z_label", values="term", aggfunc="sum", fill_value=0.0).reset_index()
    pri.columns.name = None
    pri = pri.rename(columns={c: f"prior_z{int(c)}" for c in pri.columns if c not in keys})
    wide = wide.merge(pri, on=keys, how="left")

    for z in outcome_classes:
        col = f"prior_z{int(z)}"
        if col not in wide.columns:
            wide[col] = 0.0

    text_cols = [c for c in wide.columns if c.startswith("text__a__")]
    prior_cols = [c for c in wide.columns if c.startswith("prior_z")]
    wide["text_feature_nonmissing_count"] = wide[text_cols + prior_cols].notna().sum(axis=1)
    wide["model_b_text_available"] = len(text_cols) > 0
    wide["level"] = level

    metadata = {
        "level": level,
        "a_mij_source": str(a_path),
        "a_mij_source_kind": a_source_kind,
        "f_ijz_source": f_source,
        "rows": int(len(wide)),
        "unique_text_companies": int(wide["text_company_id"].nunique()),
        "text_share_feature_count": int(len(text_cols)),
        "prior_feature_count": int(len(prior_cols)),
        "note": "prior_z columns are computed from the current a_mij/f_ijz. For strict final prediction, re-estimate f_ijz inside each training fold to avoid label leakage.",
    }
    return wide, f_df, metadata


# -----------------------------------------------------------------------------
# Mapping and merge
# -----------------------------------------------------------------------------

def load_manual_mapping() -> pd.DataFrame | None:
    if not MAPPING_FILE.exists():
        return None
    mp = pd.read_csv(MAPPING_FILE)
    cols = lower_col_map(mp)
    text_col = first_existing(cols, ["text_company_id", "text_company", "company_name", "model_b_company_id"])
    fin_col = first_existing(cols, ["finance_company_id", "model_a_company_id", "cusip", "ticker", "company_id"])
    if text_col is None or fin_col is None:
        raise ValueError(f"{MAPPING_FILE} must contain text_company_id and finance_company_id columns.")
    out = pd.DataFrame({
        "text_company_id": mp[text_col].astype(str).str.strip(),
        "finance_company_id": mp[fin_col].astype(str).str.strip(),
        "mapping_method": "manual_mapping_file",
    })
    source_col = first_existing(cols, ["source_type", "type"])
    z_col = first_existing(cols, ["outcome_z", "z", "y_true"])
    if source_col:
        out["source_type"] = mp[source_col].map(normalize_source_type)
    if z_col:
        out["outcome_z"] = pd.to_numeric(mp[z_col], errors="coerce").astype("Int64")
    out = out.dropna(subset=["text_company_id", "finance_company_id"]).drop_duplicates()
    out = out[(out["text_company_id"].astype(str).str.len() > 0) & (out["finance_company_id"].astype(str).str.len() > 0)]
    return out


def _apply_mapping_to_unmatched(
    base: pd.DataFrame,
    mapping: pd.DataFrame,
    left_keys: List[str],
    right_keys: List[str],
    method: str,
    extra_right_cols: List[str] | None = None,
) -> pd.DataFrame:
    """Attach mapping rows only to currently unmatched base rows."""
    extra_right_cols = extra_right_cols or []
    out = base.copy()
    if "finance_company_id" not in out.columns:
        out["finance_company_id"] = pd.NA
    unmatched_mask = out["finance_company_id"].isna()
    if not unmatched_mask.any() or len(mapping) == 0:
        return out

    right_cols = list(dict.fromkeys(right_keys + ["finance_company_id"] + extra_right_cols))
    m = mapping[right_cols].dropna(subset=["finance_company_id"]).drop_duplicates()
    left = out.loc[unmatched_mask].copy()
    merged = left.merge(m, left_on=left_keys, right_on=right_keys, how="left", suffixes=("", "_map"))
    hit = merged["finance_company_id_map"].notna() if "finance_company_id_map" in merged.columns else merged["finance_company_id"].notna()

    # Because finance_company_id already exists in left, pandas creates _map.
    fin_col = "finance_company_id_map" if "finance_company_id_map" in merged.columns else "finance_company_id"
    for idx, row in merged.loc[hit].iterrows():
        original_index = row.name
        # row.name after merge is positional. Use index values preserved from left.
    # Preserve original index explicitly to avoid ambiguity.
    left = out.loc[unmatched_mask].copy()
    left["__orig_index__"] = left.index
    merged = left.merge(m, left_on=left_keys, right_on=right_keys, how="left", suffixes=("", "_map"))
    fin_col = "finance_company_id_map" if "finance_company_id_map" in merged.columns else "finance_company_id"
    hit = merged[fin_col].notna()
    for _, row in merged.loc[hit].iterrows():
        oi = row["__orig_index__"]
        out.loc[oi, "finance_company_id"] = row[fin_col]
        out.loc[oi, "mapping_method"] = method
        for c in extra_right_cols:
            # Prefer the right-side mapping value. The base table already has
            # empty diagnostic columns with the same names, so pandas usually
            # stores the haxi value as <column>_map after the merge.
            if f"{c}_map" in merged.columns:
                out.loc[oi, c] = row[f"{c}_map"]
            elif c in merged.columns:
                out.loc[oi, c] = row[c]
    return out


def build_haxi_text_mapping(model_b: pd.DataFrame, haxi: pd.DataFrame) -> pd.DataFrame:
    """Map text company names to finance IDs using haxi resolved company names."""
    b = model_b[["text_company_id", "source_type", "outcome_z", "outcome_name"]].drop_duplicates().copy()
    b = add_company_keys(b, "text_company_id", "text")
    b["finance_company_id"] = pd.NA
    b["mapping_method"] = pd.NA
    for c in ["haxi_resolved_company_name", "haxi_resolved_header_text", "haxi_resolved_ticker_from_header", "haxi_resolved_url", "haxi_mapping_file"]:
        b[c] = pd.NA

    h = haxi.copy()
    h_extra = [
        "haxi_resolved_company_name", "haxi_resolved_header_text",
        "haxi_resolved_ticker_from_header", "haxi_resolved_url", "haxi_mapping_file",
    ]

    match_steps = [
        ("text_key_strict", "haxi_key_strict", "haxi_exact_strict_name"),
        ("text_key_strict_sorted", "haxi_key_strict_sorted", "haxi_sorted_strict_tokens"),
        ("text_key_loose", "haxi_key_loose", "haxi_exact_loose_name"),
        ("text_key_loose_sorted", "haxi_key_loose_sorted", "haxi_sorted_loose_tokens"),
    ]

    for left_key, right_key, method in match_steps:
        # Avoid ambiguous name-to-ID matches. Ambiguous candidates are left for
        # manual review rather than assigned automatically.
        valid = h[h[right_key].astype(str).str.len() > 0].copy()
        vc = valid[right_key].value_counts(dropna=False)
        unique = valid[valid[right_key].map(vc) == 1].copy()
        b = _apply_mapping_to_unmatched(
            b,
            unique,
            left_keys=[left_key],
            right_keys=[right_key],
            method=method,
            extra_right_cols=h_extra,
        )

    return b


def attach_mapping_or_exact_ids(model_b: pd.DataFrame, model_a: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Attach finance_company_id to Model B rows using manual, haxi, or exact-ID mapping."""
    b = model_b.copy()
    b["finance_company_id"] = pd.NA
    b["mapping_method"] = pd.NA
    mapping_info = {
        "manual_mapping_file": str(MAPPING_FILE) if MAPPING_FILE.exists() else None,
        "manual_mapping_used": False,
        "haxi_mapping_used": False,
        "haxi_mapping_files": [],
        "exact_id_fallback_used": False,
    }

    # 1) Manual mapping override, if provided.
    manual = load_manual_mapping()
    if manual is not None and len(manual) > 0:
        mapping_info["manual_mapping_used"] = True
        merge_keys = ["text_company_id"]
        if "source_type" in manual.columns:
            merge_keys.append("source_type")
        if "outcome_z" in manual.columns:
            merge_keys.append("outcome_z")
        before = b["finance_company_id"].notna().sum()
        m = manual.copy()
        m = m.rename(columns={"mapping_method": "manual_mapping_method"})
        b = b.merge(m[merge_keys + ["finance_company_id", "manual_mapping_method"]], on=merge_keys, how="left", suffixes=("", "_manual"))
        hit = b["finance_company_id_manual"].notna() if "finance_company_id_manual" in b.columns else b["finance_company_id"].notna()
        if "finance_company_id_manual" in b.columns:
            b.loc[hit, "finance_company_id"] = b.loc[hit, "finance_company_id_manual"]
            b.loc[hit, "mapping_method"] = b.loc[hit, "manual_mapping_method"]
            b = b.drop(columns=[c for c in ["finance_company_id_manual", "manual_mapping_method"] if c in b.columns])
        mapping_info["manual_mapped_rows"] = int(b["finance_company_id"].notna().sum() - before)

    # 2) Haxi scraper mapping for rows still not mapped.
    haxi, haxi_info = load_haxi_mapping()
    mapping_info.update(haxi_info)
    if haxi is not None and len(haxi) > 0:
        text_map = build_haxi_text_mapping(model_b, haxi)
        diag_out = HAXI_DIAGNOSTICS_PREFIX.with_name(HAXI_DIAGNOSTICS_PREFIX.name + f"__sentence_ctx.csv")
        # The caller may overwrite this with the level-specific file below.
        # Keep only one row per text company/type in diagnostics.
        write_csv(text_map, diag_out)

        text_map_keep = [
            "text_company_id", "source_type", "outcome_z", "finance_company_id", "mapping_method",
            "haxi_resolved_company_name", "haxi_resolved_header_text",
            "haxi_resolved_ticker_from_header", "haxi_resolved_url", "haxi_mapping_file",
        ]
        tmap = text_map[get_existing_columns(text_map, text_map_keep)].copy()
        tmap = tmap.rename(columns={
            "finance_company_id": "finance_company_id_haxi",
            "mapping_method": "mapping_method_haxi",
        })
        b = b.merge(tmap, on=["text_company_id", "source_type", "outcome_z"], how="left")
        hit = b["finance_company_id"].isna() & b["finance_company_id_haxi"].notna()
        for c in [
            "haxi_resolved_company_name", "haxi_resolved_header_text",
            "haxi_resolved_ticker_from_header", "haxi_resolved_url", "haxi_mapping_file",
        ]:
            if c not in b.columns:
                b[c] = pd.NA
        b.loc[hit, "finance_company_id"] = b.loc[hit, "finance_company_id_haxi"]
        b.loc[hit, "mapping_method"] = b.loc[hit, "mapping_method_haxi"]
        drop_cols = ["finance_company_id_haxi", "mapping_method_haxi"]
        b = b.drop(columns=[c for c in drop_cols if c in b.columns])

    # 3) Exact fallback for any remaining rows.
    finance_ids = set(model_a["finance_company_id"].astype(str)) if "finance_company_id" in model_a.columns else set()
    exact_hit = b["finance_company_id"].isna() & b["text_company_id"].astype(str).isin(finance_ids)
    if exact_hit.any():
        mapping_info["exact_id_fallback_used"] = True
        b.loc[exact_hit, "finance_company_id"] = b.loc[exact_hit, "text_company_id"].astype(str)
        b.loc[exact_hit, "mapping_method"] = "exact_id_overlap_fallback"

    mapped_rows = int(b["finance_company_id"].notna().sum())
    mapped_companies = int(b.loc[b["finance_company_id"].notna(), "text_company_id"].nunique())
    mapping_info.update({
        "mapping_file": str(MAPPING_FILE) if mapping_info.get("manual_mapping_used") else None,
        "mapping_used": bool(mapped_rows > 0),
        "mapped_text_rows": mapped_rows,
        "mapped_text_companies": mapped_companies,
        "mapped_by_method": b.loc[b["finance_company_id"].notna(), "mapping_method"].value_counts(dropna=False).to_dict(),
    })
    return b, mapping_info


def write_mapping_template(model_b: pd.DataFrame, model_a: pd.DataFrame) -> Path:
    left = model_b[["text_company_id", "source_type", "outcome_z", "outcome_name"]].drop_duplicates().copy()
    left["finance_company_id"] = ""
    left["notes"] = "fill finance_company_id from finance_identification/output/model_a_features.csv or verify haxi mapping"
    refs = model_a[["finance_company_id", "source_type", "outcome_z"]].drop_duplicates().copy()
    ref_map = refs.groupby("outcome_z")["finance_company_id"].apply(lambda s: "; ".join(s.astype(str).head(5))).to_dict()
    left["example_finance_ids_same_outcome"] = left["outcome_z"].map(ref_map)
    left = add_company_keys(left, "text_company_id", "text")
    write_csv(left.sort_values(["outcome_z", "text_company_id"]), MAPPING_TEMPLATE)
    return MAPPING_TEMPLATE


def merge_model_a_b(model_a: pd.DataFrame, model_b: pd.DataFrame, level: str) -> Tuple[pd.DataFrame, dict, pd.DataFrame]:
    b_mapped, mapping_info = attach_mapping_or_exact_ids(model_b, model_a)

    # Level-specific mapping diagnostics.
    diag_cols = get_existing_columns(b_mapped, [
        "text_company_id", "source_type", "outcome_z", "outcome_name", "sample_id",
        "finance_company_id", "mapping_method", "haxi_resolved_company_name",
        "haxi_resolved_header_text", "haxi_resolved_ticker_from_header", "haxi_resolved_url",
    ])
    diag = b_mapped[diag_cols].drop_duplicates().copy()
    write_csv(diag, OUTPUT_DIR / f"model_b_haxi_mapping_diagnostics__{level}.csv")

    b_ready = b_mapped[b_mapped["finance_company_id"].notna()].copy()
    if len(b_ready) == 0:
        template_path = write_mapping_template(model_b, model_a)
        empty = b_mapped.head(0).copy()
        info = {
            **mapping_info,
            "merge_keys": ["finance_company_id", "outcome_z"],
            "model_c_common_rows": 0,
            "mapping_template": str(template_path),
            "empty_common_sample_warning": "No Model C rows were produced. Check haxi/manual mapping and Model A availability.",
        }
        return empty, info, b_mapped

    merge_keys = ["finance_company_id"]
    if "outcome_z" in b_ready.columns and "outcome_z" in model_a.columns:
        merge_keys.append("outcome_z")

    model_c = b_ready.merge(model_a, on=merge_keys, how="inner", suffixes=("", "_model_a"))

    if "model_a_sample_id" in model_c.columns:
        model_c["sample_id_model_c"] = model_c["model_a_sample_id"].astype(str) + "::" + model_c["text_company_id"].map(safe_key)
    else:
        model_c["sample_id_model_c"] = model_c["source_type"].str.lower() + "::" + model_c["finance_company_id"].astype(str) + "::" + model_c["text_company_id"].map(safe_key)

    model_c["company_id"] = model_c["finance_company_id"].astype(str)
    model_c["model_c_common_sample"] = True

    info = {
        **mapping_info,
        "merge_keys": merge_keys,
        "model_c_common_rows": int(len(model_c)),
        "model_c_unique_text_companies": int(model_c["text_company_id"].nunique()) if len(model_c) else 0,
        "model_c_unique_finance_ids": int(model_c["finance_company_id"].nunique()) if len(model_c) else 0,
        "mapping_template": None,
        "empty_common_sample_warning": None if len(model_c) else "Mapped Model B rows did not overlap filtered Model A rows.",
    }
    return model_c, info, b_mapped


# -----------------------------------------------------------------------------
# Column ordering and orchestration
# -----------------------------------------------------------------------------

def order_columns_model_b(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = get_existing_columns(df, TEXT_ID_COLUMNS + ["level", "model_b_text_available"])
    prior_cols = sorted([c for c in df.columns if c.startswith("prior_z")])
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__")])
    rest = [c for c in df.columns if c not in id_cols + prior_cols + text_cols]
    return df[id_cols + prior_cols + text_cols + rest]


def order_columns_model_c(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = get_existing_columns(df, [
        "sample_id_model_c",
        "company_id",
        "finance_company_id",
        "model_a_company_id",
        "model_a_sample_id",
        "text_company_id",
        "sample_id",
        "source_type",
        "type",
        "outcome_z",
        "outcome_name",
        "level",
        "model_c_feature_set",
        "model_c_common_sample",
        "mapping_method",
        "haxi_resolved_company_name",
        "haxi_resolved_header_text",
        "haxi_resolved_ticker_from_header",
        "haxi_resolved_url",
        "model_a_feature_set",
        "model_a_core_complete",
        "model_a_without_market_complete",
        "dd_method",
        "market_return_source",
        "model_b_text_available",
    ])
    prior_cols = sorted([c for c in df.columns if c.startswith("prior_z")])
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__")])
    fin_cols = [c for c in df.columns if c.startswith("fin__")]
    rest = [c for c in df.columns if c not in id_cols + prior_cols + text_cols + fin_cols]
    return df[id_cols + prior_cols + text_cols + fin_cols + rest]


def build_model_c_for_level(
    level: str,
    model_a_mode: str = "without_market",
    include_expanded_model_a: bool = True,
    outcome_classes: Iterable[int] = DEFAULT_OUTCOME_CLASSES,
    prefer_existing_fijz: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    ensure_dirs()
    model_a = load_model_a_features(mode=model_a_mode, include_expanded=include_expanded_model_a)
    model_b, f_df, b_meta = build_text_features(level=level, outcome_classes=outcome_classes, prefer_existing_fijz=prefer_existing_fijz)

    model_b = order_columns_model_b(model_b)
    b_out = OUTPUT_DIR / f"model_b_features__{level}.csv"
    write_csv(model_b, b_out)

    model_c, merge_info, b_mapped = merge_model_a_b(model_a, model_b, level=level)
    if len(model_c) > 0:
        model_c["level"] = level
        model_c["model_c_feature_set"] = f"text_plus_model_a_{model_a_mode}"
        model_c = order_columns_model_c(model_c)
    c_out = OUTPUT_DIR / f"model_c_features__{level}.csv"
    write_csv(model_c, c_out)

    metadata_rows = []
    for c in [c for c in model_b.columns if c.startswith("prior_z")]:
        metadata_rows.append({"feature": c, "feature_family": "text_prior", "used_by_model_b": True, "used_by_model_c": True})
    for c in [c for c in model_b.columns if c.startswith("text__a__")]:
        metadata_rows.append({"feature": c, "feature_family": "text_role_risk_share", "used_by_model_b": True, "used_by_model_c": True})
    for c in [c for c in model_a.columns if c.startswith("fin__")]:
        metadata_rows.append({"feature": c, "feature_family": "model_a_financial_macro", "used_by_model_b": False, "used_by_model_c": True})
    write_csv(pd.DataFrame(metadata_rows), OUTPUT_DIR / f"model_c_feature_metadata__{level}.csv")

    text_unmapped = b_mapped[b_mapped["finance_company_id"].isna()].copy() if "finance_company_id" in b_mapped.columns else model_b.copy()
    write_csv(
        text_unmapped[get_existing_columns(text_unmapped, ["text_company_id", "source_type", "outcome_z", "outcome_name", "sample_id", "mapping_method"])].drop_duplicates(),
        OUTPUT_DIR / f"unmatched_text_companies__{level}.csv",
    )

    summary = {
        "level": level,
        "model_a_mode": model_a_mode,
        "include_expanded_model_a": bool(include_expanded_model_a),
        "model_a_rows_after_filter": int(len(model_a)),
        "model_b_rows": int(len(model_b)),
        "model_c_common_rows": int(len(model_c)),
        "model_b_output": str(b_out),
        "model_c_output": str(c_out),
        "f_ijz_output_or_source": str(OUTPUT_DIR / f"f_ijz__{level}.csv") if (OUTPUT_DIR / f"f_ijz__{level}.csv").exists() else b_meta.get("f_ijz_source"),
        "text_share_feature_count": int(len([c for c in model_b.columns if c.startswith("text__a__")])),
        "prior_feature_count": int(len([c for c in model_b.columns if c.startswith("prior_z")])),
        "finance_feature_count": int(len([c for c in model_a.columns if c.startswith("fin__")])),
        "model_a_identifier_type": "finance/security identifier, e.g., CUSIP or ticker",
        "model_b_identifier_type": "text company name from transcript doc_id",
        "haxi_mapping_expected_path": str(HAXI_OUTPUT_DIR / "haxi_id_company_name_mapping.csv"),
        **merge_info,
        **{f"model_b_{k}": v for k, v in b_meta.items()},
    }
    return model_b, model_c, summary


def build_all(
    levels: Iterable[str] = DEFAULT_LEVELS,
    model_a_mode: str = "without_market",
    include_expanded_model_a: bool = True,
    outcome_classes: Iterable[int] = DEFAULT_OUTCOME_CLASSES,
    prefer_existing_fijz: bool = False,
) -> dict:
    ensure_dirs()
    summaries = {}
    first_copied = False
    for level in levels:
        try:
            _, model_c, summary = build_model_c_for_level(
                level=level,
                model_a_mode=model_a_mode,
                include_expanded_model_a=include_expanded_model_a,
                outcome_classes=outcome_classes,
                prefer_existing_fijz=prefer_existing_fijz,
            )
            summaries[level] = summary
            if not first_copied:
                write_csv(model_c, OUTPUT_DIR / "model_c_features.csv")
                first_copied = True
        except Exception as e:
            summaries[level] = {"level": level, "status": "error", "message": repr(e)}
    write_json(summaries, OUTPUT_DIR / "model_c_build_summary.json")
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Model C combined financial-text feature tables.")
    parser.add_argument("--levels", nargs="+", default=DEFAULT_LEVELS, help="Text output levels to process. Default: sentence_ctx.")
    parser.add_argument("--model-a-mode", default="without_market", choices=["without_market", "core", "all"], help="Model A feature filter.")
    parser.add_argument("--no-expanded-model-a", action="store_true", help="Use only current/core Model A variables and exclude ratio controls.")
    parser.add_argument("--outcome-classes", nargs="+", type=int, default=DEFAULT_OUTCOME_CLASSES, help="Outcome classes for prior_z columns.")
    parser.add_argument("--prefer-existing-fijz", action="store_true", help="Use legacy f_ijz file if available instead of estimating from current a_mij.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = build_all(
        levels=args.levels,
        model_a_mode=args.model_a_mode,
        include_expanded_model_a=not args.no_expanded_model_a,
        outcome_classes=args.outcome_classes,
        prefer_existing_fijz=args.prefer_existing_fijz,
    )
    print("[Model C build summary]")
    for level, info in summary.items():
        print(level, info)
