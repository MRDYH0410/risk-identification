# -*- coding: utf-8 -*-
"""Run deep-learning Model A/B/C prediction comparison.

This script evaluates MLP and/or FT-Transformer classifiers on the same prepared
Model A/B/C comparison inputs and the same repeated stratified splits used by the
tree-based comparison. By default, fold-level text priors are recomputed inside
each training split for Model B/C.
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from common import (  # noqa: E402
    MODEL_NAMES, CLASS_LABELS, DEEP_OUT_DIR,
    ensure_dirs, write_csv, write_json,
    load_prepared_table, load_splits, split_ids_for, build_xy_for_split,
    optimize_thresholds, multiclass_metrics, summarize_metrics,
    prediction_frame, confusion_rows,
)

torch.set_num_threads(1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class DeepConfig:
    hidden: int = 64
    dropout: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    max_epochs: int = 180
    patience: int = 25
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    ff_mult: int = 2


class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y - 1, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLPClassifier(nn.Module):
    def __init__(self, n_features: int, cfg: DeepConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, cfg.hidden),
            nn.BatchNorm1d(cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 3),
        )

    def forward(self, x):
        return self.net(x)


class ContinuousFeatureTokenizer(nn.Module):
    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.feature_embed = nn.Parameter(torch.empty(n_features, d_model))
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.feature_embed)

    def forward(self, x):
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0) + self.feature_embed.unsqueeze(0)


class FTTransformerClassifier(nn.Module):
    def __init__(self, n_features: int, cfg: DeepConfig):
        super().__init__()
        self.tokenizer = ContinuousFeatureTokenizer(n_features, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * cfg.ff_mult,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 3),
        )

    def forward(self, x):
        tok = self.tokenizer(x)
        enc = self.encoder(tok)
        pooled = enc.mean(dim=1)
        return self.head(pooled)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(X_train, y_train, X_val, y_val, cfg: DeepConfig):
    tr = TabularDataset(X_train.astype(np.float32), y_train.astype(int))
    va = TabularDataset(X_val.astype(np.float32), y_val.astype(int))
    tr_loader = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True)
    va_loader = DataLoader(va, batch_size=cfg.batch_size, shuffle=False)
    return tr_loader, va_loader


def class_weight_tensor(y_train: np.ndarray) -> torch.Tensor:
    present = np.unique(y_train)
    weights = np.ones(3, dtype=np.float32)
    cw = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
    for cls, w in zip(present, cw):
        weights[int(cls) - 1] = float(w)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start:start + batch_size], dtype=torch.float32, device=DEVICE)
            logits = model(xb)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs)


def fit_deep_model(model_kind: str, X_train, y_train, X_val, y_val, seed: int, cfg: DeepConfig):
    set_seed(seed)
    n_features = X_train.shape[1]
    if model_kind == "MLP":
        model = MLPClassifier(n_features, cfg).to(DEVICE)
    elif model_kind == "FTTransformer":
        model = FTTransformerClassifier(n_features, cfg).to(DEVICE)
    else:
        raise ValueError("model_kind must be MLP or FTTransformer")

    tr_loader, va_loader = make_loaders(X_train, y_train, X_val, y_val, cfg)
    weights = class_weight_tensor(y_train)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        proba_val = predict_proba(model, X_val, cfg.batch_size)
        pred = proba_val.argmax(axis=1) + 1
        from sklearn.metrics import f1_score
        f1 = f1_score(y_val, pred, average="macro", labels=CLASS_LABELS, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_macro_f1_nominal": best_f1}


def evaluate_deep(model_name: str, learner: str, split_id: int, val_ids, y_val, proba, extra=None):
    pred_nominal = proba.argmax(axis=1) + 1
    thresholds, pred_thresh, thresh_f1 = optimize_thresholds(y_val, proba)
    metrics = {
        "split_id": int(split_id),
        "feature_set": model_name,
        "learner": learner,
        "n_val": int(len(y_val)),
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
    parser = argparse.ArgumentParser(description="Run MLP/FT-Transformer comparison for Model A/B/C.")
    parser.add_argument("--model", choices=["mlp", "ft_transformer", "both"], default="mlp", help="Deep learner to run. Default: mlp for speed.")
    parser.add_argument("--max-splits", type=int, default=None, help="Limit number of splits for testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-precomputed-prior", action="store_true", help="Use prior_z columns from input instead of strict fold-level recomputation.")
    parser.add_argument("--no-fold-prior", action="store_true", help="Do not add fold-level prior_z to Model B/C when --use-precomputed-prior is false.")
    parser.add_argument("--epochs", type=int, default=180)
    args = parser.parse_args()

    ensure_dirs()
    out_dir = DEEP_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = DeepConfig(max_epochs=args.epochs)
    splits = load_splits()
    split_ids = sorted(splits["split_id"].unique().tolist())
    if args.max_splits is not None:
        split_ids = split_ids[: args.max_splits]
    learners = []
    if args.model in ["mlp", "both"]:
        learners.append("MLP")
    if args.model in ["ft_transformer", "both"]:
        learners.append("FTTransformer")

    tables = {m: load_prepared_table(m) for m in MODEL_NAMES}
    metrics_rows, pred_frames, cm_rows, feature_rows = [], [], [], []

    print(f"[Device] {DEVICE}")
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
                scale=True,
            )
            feature_rows.append({
                "split_id": split_id,
                "feature_set": model_name,
                "n_features": len(feat_cols),
                "features": ";".join(feat_cols),
            })
            for learner in learners:
                model, fit_info = fit_deep_model(
                    learner,
                    X_train.values.astype(np.float32),
                    y_train,
                    X_val.values.astype(np.float32),
                    y_val,
                    seed=args.seed + split_id,
                    cfg=cfg,
                )
                proba = predict_proba(model, X_val.values.astype(np.float32), cfg.batch_size)
                m, p, c = evaluate_deep(model_name, learner, split_id, val_ids, y_val, proba, extra=fit_info)
                metrics_rows.append(m); pred_frames.append(p); cm_rows.extend(c)

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    cm_df = pd.DataFrame(cm_rows)
    feature_df = pd.DataFrame(feature_rows)
    summary_df = summarize_metrics(metrics_df, ["feature_set", "learner"])

    suffix = args.model
    write_csv(metrics_df, out_dir / f"metrics_by_split_{suffix}.csv")
    write_csv(summary_df, out_dir / f"metrics_summary_{suffix}.csv")
    write_csv(preds_df, out_dir / f"predictions_val_all_{suffix}.csv")
    write_csv(cm_df, out_dir / f"confusion_matrices_by_split_{suffix}.csv")
    write_csv(feature_df, out_dir / f"feature_columns_by_split_{suffix}.csv")
    write_json({
        "device": DEVICE,
        "learners": learners,
        "splits_used": split_ids,
        "use_precomputed_prior": bool(args.use_precomputed_prior),
        "fold_prior_added": bool(not args.no_fold_prior and not args.use_precomputed_prior),
        "outputs": {
            "metrics_by_split": str(out_dir / f"metrics_by_split_{suffix}.csv"),
            "metrics_summary": str(out_dir / f"metrics_summary_{suffix}.csv"),
        },
    }, out_dir / f"deep_run_summary_{suffix}.json")
    print("[Deep comparison completed]")
    print(summary_df[["feature_set", "learner", "threshold_macro_f1_mean", "nominal_accuracy_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
