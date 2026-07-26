# -*- coding: utf-8 -*-
"""Shared utilities for fair Model A/B/C prediction comparison."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif

BASE_DIR = Path(__file__).resolve().parent
PROJ_ROOT = BASE_DIR.parent
INPUT_DIR = BASE_DIR / "output" / "prepared_inputs"
OUTPUT_DIR = BASE_DIR / "output"
SPLIT_DIR = OUTPUT_DIR / "splits"
TREE_OUT_DIR = OUTPUT_DIR / "tree_models"
DEEP_OUT_DIR = OUTPUT_DIR / "deep_models"

MODEL_NAMES = ["Model_A", "Model_B", "Model_C"]
CLASS_LABELS = [1, 2, 3]

MODEL_A_SOURCE = PROJ_ROOT / "finance_identification" / "output" / "model_a_features.csv"
MODEL_B_SOURCE = PROJ_ROOT / "combine_identification" / "output" / "model_b_features__sentence_ctx.csv"
MODEL_C_SOURCE = PROJ_ROOT / "combine_identification" / "output" / "model_c_features.csv"
if not MODEL_C_SOURCE.exists():
    MODEL_C_SOURCE = PROJ_ROOT / "combine_identification" / "output" / "model_c_features__sentence_ctx.csv"

PREPARED_FILES = {
    "Model_A": INPUT_DIR / "model_a_comparison.csv",
    "Model_B": INPUT_DIR / "model_b_comparison.csv",
    "Model_C": INPUT_DIR / "model_c_comparison.csv",
}
COMMON_SAMPLE_FILE = INPUT_DIR / "common_sample.csv"
FEATURE_MANIFEST_FILE = INPUT_DIR / "feature_manifest.csv"
SPLITS_FILE = SPLIT_DIR / "repeated_stratified_splits.csv"

ID_COLS = [
    "comparison_id", "sample_id_model_c", "company_id", "finance_company_id",
    "text_company_id", "source_type", "outcome_z", "outcome_name",
    "cutoff_date", "exact_event_date", "event_date_source",
]


def ensure_dirs() -> None:
    for d in [INPUT_DIR, OUTPUT_DIR, SPLIT_DIR, TREE_OUT_DIR, DEEP_OUT_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def write_json(obj: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def load_prepared_table(model_name: str) -> pd.DataFrame:
    if model_name not in PREPARED_FILES:
        raise ValueError(f"Unknown model_name={model_name}. Expected {MODEL_NAMES}.")
    path = PREPARED_FILES[model_name]
    if not path.exists():
        raise FileNotFoundError(f"Prepared table not found: {path}. Run compare_prediction/input/build_comparison_inputs.py first.")
    df = pd.read_csv(path)
    if "comparison_id" not in df.columns or "outcome_z" not in df.columns:
        raise ValueError(f"{path} must contain comparison_id and outcome_z.")
    df["comparison_id"] = df["comparison_id"].astype(str)
    df["outcome_z"] = pd.to_numeric(df["outcome_z"], errors="coerce").astype(int)
    return df


def get_feature_columns(df: pd.DataFrame, model_name: str, use_precomputed_prior: bool = False) -> List[str]:
    fin_cols = sorted([c for c in df.columns if c.startswith("fin__")])
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__") or c.startswith("text__e__")])
    prior_cols = sorted([c for c in df.columns if c.startswith("prior_z")])
    if model_name == "Model_A":
        cols = fin_cols
    elif model_name == "Model_B":
        cols = text_cols + (prior_cols if use_precomputed_prior else [])
    elif model_name == "Model_C":
        cols = text_cols + (prior_cols if use_precomputed_prior else []) + fin_cols
    else:
        raise ValueError(f"Unknown model_name={model_name}")
    return [c for c in cols if c in df.columns]


def load_splits(path: Path = SPLITS_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}. Run input builder first.")
    sp = pd.read_csv(path)
    sp["comparison_id"] = sp["comparison_id"].astype(str)
    sp["split_id"] = sp["split_id"].astype(int)
    return sp


def split_ids_for(sp: pd.DataFrame, split_id: int) -> Tuple[List[str], List[str]]:
    sub = sp[sp["split_id"] == int(split_id)].copy()
    train_ids = sub.loc[sub["split"] == "train", "comparison_id"].astype(str).tolist()
    val_ids = sub.loc[sub["split"] == "val", "comparison_id"].astype(str).tolist()
    return train_ids, val_ids


def compute_fold_priors(
    train_df: pd.DataFrame,
    apply_df: pd.DataFrame,
    text_cols: List[str],
    outcome_col: str = "outcome_z",
    classes: Iterable[int] = CLASS_LABELS,
    smoothing: float = 1e-6,
) -> pd.DataFrame:
    """Compute prior_z columns using training labels only and apply to any table."""
    if not text_cols:
        return pd.DataFrame({f"prior_z{z}": np.zeros(len(apply_df)) for z in classes}, index=apply_df.index)
    X_tr = train_df[text_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y_tr = pd.to_numeric(train_df[outcome_col], errors="coerce").astype(int)
    X_app = apply_df[text_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    priors = {}
    for z in classes:
        mask_in = y_tr == int(z)
        if mask_in.sum() == 0 or (~mask_in).sum() == 0:
            f_vec = np.zeros(len(text_cols), dtype=float)
        else:
            mean_in = X_tr.loc[mask_in].mean(axis=0).values
            mean_out = X_tr.loc[~mask_in].mean(axis=0).values
            f_vec = np.log((mean_in + smoothing) / (mean_out + smoothing))
        priors[f"prior_z{z}"] = X_app.values @ f_vec
    return pd.DataFrame(priors, index=apply_df.index)


def build_xy_for_split(
    df: pd.DataFrame,
    model_name: str,
    train_ids: List[str],
    val_ids: List[str],
    use_precomputed_prior: bool = False,
    add_fold_prior: bool = True,
    scale: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str], object, object]:
    df = df.copy()
    df["comparison_id"] = df["comparison_id"].astype(str)
    df = df.set_index("comparison_id", drop=False)
    train_df = df.loc[train_ids].copy()
    val_df = df.loc[val_ids].copy()
    y_train = train_df["outcome_z"].astype(int).values
    y_val = val_df["outcome_z"].astype(int).values

    feature_cols = get_feature_columns(df, model_name, use_precomputed_prior=use_precomputed_prior)
    # Priors retain the paper's a_mij definition; enhanced sentence aggregates
    # enter the predictor directly and are never multiplied by outcome labels.
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__")])

    if add_fold_prior and model_name in ["Model_B", "Model_C"] and not use_precomputed_prior:
        fold_train_pri = compute_fold_priors(train_df, train_df, text_cols)
        fold_val_pri = compute_fold_priors(train_df, val_df, text_cols)
        for c in fold_train_pri.columns:
            train_df[f"fold_{c}"] = fold_train_pri[c].values
            val_df[f"fold_{c}"] = fold_val_pri[c].values
        feature_cols = get_feature_columns(df, model_name, use_precomputed_prior=False)
        feature_cols += [f"fold_prior_z{z}" for z in CLASS_LABELS]

    valid_cols = []
    for c in feature_cols:
        if c in train_df.columns and pd.to_numeric(train_df[c], errors="coerce").notna().any():
            valid_cols.append(c)
    if not valid_cols:
        raise ValueError(f"No valid feature columns for {model_name}.")

    # The enhanced block is intentionally wide relative to 120 training firms.
    # Select it using outer-training observations only, with a pre-specified
    # capacity ceiling of n_train/2. Raw a_mij, fold priors and finance controls
    # are always retained. This avoids both test-fold selection and arbitrary
    # post-hoc feature cherry-picking.
    enhanced = [c for c in valid_cols if c.startswith("text__e__")]
    protected = [c for c in valid_cols if c not in enhanced]
    k_enhanced = min(len(enhanced), max(10, len(train_df) // 2))
    if enhanced and len(enhanced) > k_enhanced:
        raw_enh = train_df[enhanced].apply(pd.to_numeric, errors="coerce")
        imp_enh = SimpleImputer(strategy="median").fit_transform(raw_enh)
        scores = mutual_info_classif(imp_enh, y_train, discrete_features=False, random_state=42)
        selected = [enhanced[i] for i in np.argsort(scores)[-k_enhanced:]]
        valid_cols = protected + sorted(selected)

    X_train_raw = train_df[valid_cols].apply(pd.to_numeric, errors="coerce")
    X_val_raw = val_df[valid_cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train_arr = scaler.fit_transform(X_train_imp)
        X_val_arr = scaler.transform(X_val_imp)
    else:
        X_train_arr, X_val_arr = X_train_imp, X_val_imp
    X_train = pd.DataFrame(X_train_arr, index=train_ids, columns=valid_cols)
    X_val = pd.DataFrame(X_val_arr, index=val_ids, columns=valid_cols)
    return X_train, X_val, y_train, y_val, valid_cols, imputer, scaler


def optimize_thresholds(y_true: np.ndarray, proba: np.ndarray, grid: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, float]:
    if grid is None:
        grid = np.linspace(0.2, 0.8, 7)
    best_f1 = -1.0
    best_t = np.array([1/3, 1/3, 1/3], dtype=float)
    best_pred = proba.argmax(axis=1) + 1
    for t1 in grid:
        for t2 in grid:
            for t3 in grid:
                t = np.array([t1, t2, t3], dtype=float)
                pred = []
                for row in proba:
                    eligible = np.where(row >= t)[0]
                    if len(eligible):
                        pred.append(int(eligible[np.argmax(row[eligible])] + 1))
                    else:
                        pred.append(int(np.argmax(row) + 1))
                pred = np.array(pred, dtype=int)
                score = f1_score(y_true, pred, average="macro", labels=CLASS_LABELS, zero_division=0)
                if score > best_f1:
                    best_f1 = float(score)
                    best_t = t
                    best_pred = pred
    return best_t, best_pred, best_f1


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    proba = np.asarray(proba, dtype=float)
    row_sum = proba.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    proba = proba / row_sum
    out: Dict[str, float] = {}
    p = prefix
    out[p + "accuracy"] = float(accuracy_score(y_true, y_pred))
    out[p + "macro_f1"] = float(f1_score(y_true, y_pred, average="macro", labels=CLASS_LABELS, zero_division=0))
    out[p + "weighted_f1"] = float(f1_score(y_true, y_pred, average="weighted", labels=CLASS_LABELS, zero_division=0))
    out[p + "macro_precision"] = float(precision_score(y_true, y_pred, average="macro", labels=CLASS_LABELS, zero_division=0))
    out[p + "macro_recall"] = float(recall_score(y_true, y_pred, average="macro", labels=CLASS_LABELS, zero_division=0))
    for z in CLASS_LABELS:
        out[p + f"recall_z{z}"] = float(recall_score(y_true == z, y_pred == z, zero_division=0))
        out[p + f"precision_z{z}"] = float(precision_score(y_true == z, y_pred == z, zero_division=0))
        out[p + f"f1_z{z}"] = float(f1_score(y_true == z, y_pred == z, zero_division=0))
        try:
            out[p + f"auprc_z{z}"] = float(average_precision_score((y_true == z).astype(int), proba[:, z - 1]))
        except Exception:
            out[p + f"auprc_z{z}"] = np.nan
        try:
            out[p + f"auc_z{z}"] = float(roc_auc_score((y_true == z).astype(int), proba[:, z - 1]))
        except Exception:
            out[p + f"auc_z{z}"] = np.nan
        try:
            out[p + f"brier_z{z}"] = float(brier_score_loss((y_true == z).astype(int), proba[:, z - 1]))
        except Exception:
            out[p + f"brier_z{z}"] = np.nan
    auprcs = [out[p + f"auprc_z{z}"] for z in CLASS_LABELS if not pd.isna(out[p + f"auprc_z{z}"])]
    aucs = [out[p + f"auc_z{z}"] for z in CLASS_LABELS if not pd.isna(out[p + f"auc_z{z}"])]
    briers = [out[p + f"brier_z{z}"] for z in CLASS_LABELS if not pd.isna(out[p + f"brier_z{z}"])]
    out[p + "macro_auprc"] = float(np.mean(auprcs)) if auprcs else np.nan
    out[p + "min_auprc"] = float(np.min(auprcs)) if auprcs else np.nan
    out[p + "macro_auc"] = float(np.mean(aucs)) if aucs else np.nan
    out[p + "mean_brier"] = float(np.mean(briers)) if briers else np.nan
    out[p + "calibration_goodness_1_minus_brier"] = float(1.0 - np.mean(briers)) if briers else np.nan
    return out


def summarize_metrics(metrics_df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    numeric = [c for c in metrics_df.columns if pd.api.types.is_numeric_dtype(metrics_df[c]) and c not in ["split_id"]]
    rows = []
    for keys, g in metrics_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        base["n_splits"] = int(g["split_id"].nunique()) if "split_id" in g.columns else int(len(g))
        for c in numeric:
            base[c + "_mean"] = float(g[c].mean())
            base[c + "_std"] = float(g[c].std(ddof=1)) if len(g) > 1 else 0.0
        rows.append(base)
    return pd.DataFrame(rows)


def prediction_frame(comparison_ids: List[str], y_true: np.ndarray, proba: np.ndarray, y_pred_nominal: np.ndarray, y_pred_thresh: np.ndarray, split_id: int, feature_set: str, learner: str) -> pd.DataFrame:
    return pd.DataFrame({
        "split_id": split_id,
        "feature_set": feature_set,
        "learner": learner,
        "comparison_id": comparison_ids,
        "y_true": y_true.astype(int),
        "y_pred_nominal": y_pred_nominal.astype(int),
        "y_pred_thresh": y_pred_thresh.astype(int),
        "prob_z1": proba[:, 0],
        "prob_z2": proba[:, 1],
        "prob_z3": proba[:, 2],
    })


def confusion_rows(y_true: np.ndarray, y_pred: np.ndarray, split_id: int, feature_set: str, learner: str, pred_type: str) -> List[dict]:
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    rows = []
    for i, actual in enumerate(CLASS_LABELS):
        for j, predicted in enumerate(CLASS_LABELS):
            rows.append({
                "split_id": split_id,
                "feature_set": feature_set,
                "learner": learner,
                "prediction_type": pred_type,
                "actual": actual,
                "predicted": predicted,
                "count": int(cm[i, j]),
            })
    return rows
