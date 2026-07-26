# -*- coding: utf-8 -*-
"""Build fair common-sample inputs for Model A/B/C comparison.

This script constructs the main comparison sample using Model C common rows.
It writes three prediction-ready feature tables with exactly the same rows and
labels:

    Model A comparison table: finance features only
    Model B comparison table: text features only
    Model C comparison table: text + finance features

It also writes repeated stratified train/validation splits. These split files are
used by both tree-based and deep-learning prediction scripts, guaranteeing that
Model A, Model B, and Model C are evaluated on the same firms.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from common import (  # noqa: E402
    MODEL_C_SOURCE, PREPARED_FILES, COMMON_SAMPLE_FILE, FEATURE_MANIFEST_FILE,
    SPLITS_FILE, SPLIT_DIR, INPUT_DIR, OUTPUT_DIR, ID_COLS,
    ensure_dirs, write_csv, write_json,
)


def load_model_c() -> pd.DataFrame:
    if not MODEL_C_SOURCE.exists():
        raise FileNotFoundError(
            f"Model C feature file not found: {MODEL_C_SOURCE}. Run "
            "combine_identification/build_model_c_features.py first."
        )
    df = pd.read_csv(MODEL_C_SOURCE)
    if "outcome_z" not in df.columns:
        raise ValueError(f"{MODEL_C_SOURCE} must contain outcome_z.")
    if "sample_id_model_c" not in df.columns:
        df["sample_id_model_c"] = df.get("sample_id", pd.Series(range(len(df)))).astype(str)
    df["comparison_id"] = df["sample_id_model_c"].astype(str)
    df["outcome_z"] = pd.to_numeric(df["outcome_z"], errors="coerce").astype(int)
    return df


def construct_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fin_cols = sorted([c for c in df.columns if c.startswith("fin__")])
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__") or c.startswith("text__e__")])
    prior_cols = []
    id_cols = [c for c in ID_COLS if c in df.columns]
    if "comparison_id" not in id_cols:
        id_cols = ["comparison_id"] + id_cols
    id_cols = list(dict.fromkeys(id_cols))

    common_cols = id_cols.copy()
    common = df[common_cols].copy()
    if "outcome_z" not in common.columns:
        common["outcome_z"] = df["outcome_z"].values
    if "outcome_name" not in common.columns and "outcome_name" in df.columns:
        common["outcome_name"] = df["outcome_name"].values

    model_a = df[id_cols + fin_cols].copy()
    model_b = df[id_cols + prior_cols + text_cols].copy()
    model_c = df[id_cols + prior_cols + text_cols + fin_cols].copy()

    expected_fin = {
        "fin__firm_return_1y", "fin__market_dd_proxy", "fin__book_dd_proxy",
        "fin__market_dd_available", "fin__market_equity_m", "fin__roa",
        "fin__current_ratio", "fin__quick_ratio", "fin__cfo_current_liabilities",
        "fin__free_cash_flow_margin", "fin__total_debt_total_assets_pct",
        "fin__total_debt_equity_pct", "fin__lt_debt_total_assets",
        "fin__price_book", "fin__tb3ms_decimal",
    }
    if set(fin_cols) != expected_fin:
        raise AssertionError(f"Unexpected Model A schema: {sorted(fin_cols)}")
    forbidden = {"fin__distance_to_default", "fin__asset_default_gap_ratio", "fin__default_point_used"}
    if forbidden.intersection(fin_cols):
        raise AssertionError("Deprecated structural variables entered the prediction matrix")

    manifest_rows = []
    for model_name, cols in [
        ("Model_A", fin_cols),
        ("Model_B", prior_cols + text_cols),
        ("Model_C", prior_cols + text_cols + fin_cols),
    ]:
        for c in cols:
            if c.startswith("fin__"):
                family = "model_a_financial_macro"
            elif c.startswith("text__a__"):
                family = "model_b_text_role_risk_share"
            elif c.startswith("text__e__"):
                family = "model_b_text_sentence_aggregate_label_free"
            elif c.startswith("prior_z"):
                family = "model_b_text_prior_precomputed"
            else:
                family = "other"
            manifest_rows.append({"model_name": model_name, "feature": c, "feature_family": family})
    manifest = pd.DataFrame(manifest_rows)
    return common, model_a, model_b, model_c, manifest


def build_repeated_stratified_splits(common: pd.DataFrame, n_splits: int, val_size: float, random_seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = common[["comparison_id", "outcome_z"]].drop_duplicates().copy()
    y = work["outcome_z"].astype(int).values
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=val_size, random_state=random_seed)
    rows = []
    summary_rows = []
    for split_id, (train_idx, val_idx) in enumerate(splitter.split(work["comparison_id"], y), start=1):
        tr = work.iloc[train_idx].copy()
        va = work.iloc[val_idx].copy()
        for _, r in tr.iterrows():
            rows.append({"split_id": split_id, "split": "train", "comparison_id": r["comparison_id"], "outcome_z": int(r["outcome_z"])})
        for _, r in va.iterrows():
            rows.append({"split_id": split_id, "split": "val", "comparison_id": r["comparison_id"], "outcome_z": int(r["outcome_z"])})
        summary = {"split_id": split_id, "train_n": int(len(tr)), "val_n": int(len(va))}
        for z in sorted(work["outcome_z"].unique()):
            summary[f"train_z{int(z)}"] = int((tr["outcome_z"] == z).sum())
            summary[f"val_z{int(z)}"] = int((va["outcome_z"] == z).sum())
        summary_rows.append(summary)
    return pd.DataFrame(rows), pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build common-sample Model A/B/C comparison inputs.")
    parser.add_argument("--n-splits", type=int, default=30, help="Number of repeated stratified validation splits.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation share for each split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeated splits.")
    args = parser.parse_args()

    ensure_dirs()
    df = load_model_c()
    common, model_a, model_b, model_c, manifest = construct_tables(df)
    fin_a = sorted([c for c in model_a.columns if c.startswith("fin__")])
    fin_c = sorted([c for c in model_c.columns if c.startswith("fin__")])
    if fin_a != fin_c:
        raise AssertionError("Model A and Model C finance column names/order differ")
    if not model_a[fin_a].equals(model_c[fin_c]):
        raise AssertionError("Model A and Model C finance values differ")
    if "cutoff_date" in common.columns and common["cutoff_date"].isna().any():
        raise AssertionError("Common sample contains missing cutoff_date")
    splits, split_summary = build_repeated_stratified_splits(common, args.n_splits, args.val_size, args.seed)

    write_csv(common, COMMON_SAMPLE_FILE)
    write_csv(model_a, PREPARED_FILES["Model_A"])
    write_csv(model_b, PREPARED_FILES["Model_B"])
    write_csv(model_c, PREPARED_FILES["Model_C"])
    write_csv(manifest, FEATURE_MANIFEST_FILE)
    write_csv(splits, SPLITS_FILE)
    write_csv(split_summary, SPLIT_DIR / "split_summary.csv")

    summary = {
        "model_c_source": str(MODEL_C_SOURCE),
        "common_rows": int(len(common)),
        "outcome_counts": common["outcome_z"].value_counts().sort_index().to_dict(),
        "n_splits": int(args.n_splits),
        "val_size": float(args.val_size),
        "random_seed": int(args.seed),
        "model_a_feature_count": int(len([c for c in model_a.columns if c.startswith("fin__")])),
        "model_b_text_feature_count": int(len([c for c in model_b.columns if c.startswith("text__a__") or c.startswith("text__e__")])),
        "model_b_prior_feature_count_precomputed": int(len([c for c in model_b.columns if c.startswith("prior_z")])),
        "model_c_feature_count": int(len([c for c in model_c.columns if c.startswith("fin__") or c.startswith("text__a__") or c.startswith("text__e__") or c.startswith("prior_z")])),
        "model_a_model_c_finance_equal": True,
        "strict_prediction_note": "All missing finance values are imputed inside each training split. No outcome-derived text prior is included.",
        "outputs": {
            "common_sample": str(COMMON_SAMPLE_FILE),
            "model_a": str(PREPARED_FILES["Model_A"]),
            "model_b": str(PREPARED_FILES["Model_B"]),
            "model_c": str(PREPARED_FILES["Model_C"]),
            "splits": str(SPLITS_FILE),
        },
    }
    write_json(summary, INPUT_DIR / "comparison_input_summary.json")
    print("[Comparison input build summary]")
    print(summary)


if __name__ == "__main__":
    main()
