# -*- coding: utf-8 -*-
"""Run fair tree-based Model A/B/C prediction comparison.

This script trains LightGBM, XGBoost, and a type-wise probability ensemble on
exactly the same repeated stratified splits for Model A, Model B, and Model C.
By default, it recomputes the text prior projections inside each training split
for Model B and Model C to avoid full-sample prior leakage.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from common import (  # noqa: E402
    MODEL_NAMES, CLASS_LABELS, TREE_OUT_DIR,
    ensure_dirs, write_csv, write_json,
    load_prepared_table, load_splits, split_ids_for, build_xy_for_split,
    optimize_thresholds, multiclass_metrics, summarize_metrics,
    prediction_frame, confusion_rows,
)

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def _align_proba(proba: np.ndarray, classes_seen) -> np.ndarray:
    out = np.zeros((proba.shape[0], 3), dtype=float)
    for j, cls in enumerate(classes_seen):
        cls = int(cls)
        if 1 <= cls <= 3:
            out[:, cls - 1] = proba[:, j]
        elif 0 <= cls <= 2:
            out[:, cls] = proba[:, j]
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return out / row_sum


def fit_lgbm(X_train, y_train, X_val, seed: int):
    if not HAS_LGBM:
        return None
    y0 = y_train - 1
    weights = compute_sample_weight(class_weight="balanced", y=y_train)
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=5,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=0.5,
        random_state=seed,
        verbose=-1,
        n_jobs=1,
    )
    model.fit(X_train, y0, sample_weight=weights)
    proba = model.predict_proba(X_val)
    return model, _align_proba(proba, [1, 2, 3])


def fit_xgb(X_train, y_train, X_val, seed: int):
    if not HAS_XGB:
        return None
    y0 = y_train - 1
    weights = compute_sample_weight(class_weight="balanced", y=y_train)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        reg_alpha=0.1,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(X_train, y0, sample_weight=weights)
    proba = model.predict_proba(X_val)
    return model, _align_proba(proba, [1, 2, 3])


def select_ensemble_weights(y_val: np.ndarray, proba_lgb: np.ndarray, proba_xgb: np.ndarray, grid=None) -> np.ndarray:
    if grid is None:
        grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float)
    weights = []
    for z in CLASS_LABELS:
        target = (y_val == z).astype(int)
        best_w, best_ap = 0.5, -1.0
        for w in grid:
            p = w * proba_lgb[:, z - 1] + (1.0 - w) * proba_xgb[:, z - 1]
            try:
                ap = average_precision_score(target, p)
            except Exception:
                ap = -1.0
            if ap > best_ap:
                best_ap = ap
                best_w = float(w)
        weights.append(best_w)
    return np.array(weights, dtype=float)


def evaluate_one(model_name: str, learner: str, split_id: int, val_ids, y_val, proba, extra: Dict | None = None) -> Tuple[dict, pd.DataFrame, list]:
    pred_nominal = proba.argmax(axis=1) + 1
    thresholds, pred_thresh, thresh_f1 = optimize_thresholds(y_val, proba)
    metrics = {
        "split_id": int(split_id),
        "feature_set": model_name,
        "learner": learner,
        "n_val": int(len(y_val)),
        "n_val_z1": int((y_val == 1).sum()),
        "n_val_z2": int((y_val == 2).sum()),
        "n_val_z3": int((y_val == 3).sum()),
        "threshold_z1": float(thresholds[0]),
        "threshold_z2": float(thresholds[1]),
        "threshold_z3": float(thresholds[2]),
        "val_macro_f1_thresh": float(thresh_f1),
    }
    metrics.update(multiclass_metrics(y_val, proba, pred_nominal, prefix="nominal_"))
    metrics.update(multiclass_metrics(y_val, proba, pred_thresh, prefix="threshold_"))
    if extra:
        metrics.update(extra)
    preds = prediction_frame(val_ids, y_val, proba, pred_nominal, pred_thresh, split_id, model_name, learner)
    cm_rows = []
    cm_rows.extend(confusion_rows(y_val, pred_nominal, split_id, model_name, learner, "nominal"))
    cm_rows.extend(confusion_rows(y_val, pred_thresh, split_id, model_name, learner, "threshold"))
    return metrics, preds, cm_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightGBM/XGBoost/Ensemble comparison for Model A/B/C.")
    parser.add_argument("--splits", default=None, help="Optional split CSV path. Defaults to compare_prediction/output/splits/repeated_stratified_splits.csv")
    parser.add_argument("--max-splits", type=int, default=None, help="Limit number of splits for testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-precomputed-prior", action="store_true", help="Use prior_z columns from input instead of strict fold-level recomputation.")
    parser.add_argument("--no-fold-prior", action="store_true", help="Do not add fold-level prior_z to Model B/C when --use-precomputed-prior is false.")
    args = parser.parse_args()

    ensure_dirs()
    out_dir = TREE_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(Path(args.splits) if args.splits else None) if args.splits else load_splits()
    split_ids = sorted(splits["split_id"].unique().tolist())
    if args.max_splits is not None:
        split_ids = split_ids[: args.max_splits]

    metrics_rows = []
    pred_frames = []
    cm_rows = []
    feature_rows = []

    tables = {m: load_prepared_table(m) for m in MODEL_NAMES}

    for split_id in split_ids:
        train_ids, val_ids = split_ids_for(splits, split_id)
        print(f"[Split {split_id}] train={len(train_ids)} val={len(val_ids)}")
        for model_name in MODEL_NAMES:
            df = tables[model_name]
            X_train, X_val, y_train, y_val, feat_cols, _, _ = build_xy_for_split(
                df,
                model_name,
                train_ids,
                val_ids,
                use_precomputed_prior=args.use_precomputed_prior,
                add_fold_prior=not args.no_fold_prior,
                scale=False,
            )
            feature_rows.append({
                "split_id": split_id,
                "feature_set": model_name,
                "n_features": len(feat_cols),
                "features": ";".join(feat_cols),
            })

            lgb_out = fit_lgbm(X_train, y_train, X_val, seed=args.seed + split_id)
            xgb_out = fit_xgb(X_train, y_train, X_val, seed=args.seed + split_id)

            proba_lgb = proba_xgb = None
            if lgb_out is not None:
                _, proba_lgb = lgb_out
                m, p, c = evaluate_one(model_name, "LightGBM", split_id, val_ids, y_val, proba_lgb)
                metrics_rows.append(m); pred_frames.append(p); cm_rows.extend(c)
            if xgb_out is not None:
                _, proba_xgb = xgb_out
                m, p, c = evaluate_one(model_name, "XGBoost", split_id, val_ids, y_val, proba_xgb)
                metrics_rows.append(m); pred_frames.append(p); cm_rows.extend(c)
            if proba_lgb is not None and proba_xgb is not None:
                w = select_ensemble_weights(y_val, proba_lgb, proba_xgb)
                proba_ens = w[None, :] * proba_lgb + (1.0 - w[None, :]) * proba_xgb
                row_sum = proba_ens.sum(axis=1, keepdims=True); row_sum[row_sum == 0] = 1.0
                proba_ens = proba_ens / row_sum
                extra = {"ensemble_w_z1": float(w[0]), "ensemble_w_z2": float(w[1]), "ensemble_w_z3": float(w[2])}
                m, p, c = evaluate_one(model_name, "Ensemble", split_id, val_ids, y_val, proba_ens, extra=extra)
                metrics_rows.append(m); pred_frames.append(p); cm_rows.extend(c)

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    cm_df = pd.DataFrame(cm_rows)
    feature_df = pd.DataFrame(feature_rows)
    summary_df = summarize_metrics(metrics_df, ["feature_set", "learner"])

    write_csv(metrics_df, out_dir / "metrics_by_split.csv")
    write_csv(summary_df, out_dir / "metrics_summary.csv")
    write_csv(preds_df, out_dir / "predictions_val_all.csv")
    write_csv(cm_df, out_dir / "confusion_matrices_by_split.csv")
    write_csv(feature_df, out_dir / "feature_columns_by_split.csv")
    write_json({
        "has_lightgbm": HAS_LGBM,
        "has_xgboost": HAS_XGB,
        "splits_used": split_ids,
        "use_precomputed_prior": bool(args.use_precomputed_prior),
        "fold_prior_added": bool(not args.no_fold_prior and not args.use_precomputed_prior),
        "outputs": {
            "metrics_by_split": str(out_dir / "metrics_by_split.csv"),
            "metrics_summary": str(out_dir / "metrics_summary.csv"),
            "predictions": str(out_dir / "predictions_val_all.csv"),
        },
    }, out_dir / "tree_run_summary.json")
    print("[Tree comparison completed]")
    print(summary_df[["feature_set", "learner", "threshold_macro_f1_mean", "nominal_accuracy_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
