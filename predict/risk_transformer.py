# -*- coding: utf-8 -*-


"""
risk_predictor_transformer.py

与 risk_predictor.py 同级的 transformer-based 公司级三分类脚本。
定位：在完全复用现有公司级输入口径的前提下，提供一个更清晰的深度学习对照模型，
用于与 LightGBM / XGBoost / Ensemble 做横向比较。

核心思想
--------
1) 保持上游流水线不变：
   - identification/output/a_mij__sentence_ctx.csv
   - identification/output/sentences_scored_llm_ctx.csv
2) 保持特征工程不变：
   - role-by-risk shares
   - 三个 prior projections
   - sparse-compatible standardization
3) 仅将 4.2 的公司级分类器改为 FT-Transformer（连续特征 token 化的 tabular transformer）。
4) 保持与 risk_predictor.py 可比的验证口径：
   - firm-level stratified split
   - macro-F1 early stopping
   - type-specific threshold tuning
   - 多个 seed 重复训练

输出
----
predict/output/verification/
  - preds_train_ftt.csv
  - preds_val_ftt.csv
  - metrics_ftt.json
  - best_thresholds_ftt.json
  - ftt_seed_summary.csv
  - confusion_matrix_val_ftt.csv
  - classification_report_val_ftt.txt

predict/output/
  - coef_multinomial_long_ftt.csv
  - preds_multinomial_ftt.csv

依赖
----
- torch
- scikit-learn
- pandas
- numpy
"""

import os
import re
import json
import copy
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    roc_curve, auc, average_precision_score, brier_score_loss
)
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state
from sklearn.linear_model import LogisticRegression


# -------------------- 路径 --------------------
BASE_DIR = os.path.dirname(__file__)                    # .../predict
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

IN_DIR = os.path.join(PROJ_ROOT, "identification", "output")
OUT_DIR = os.path.join(BASE_DIR, "transformer_output")
LOG_DIR = os.path.join(OUT_DIR, "logs")
VERIF_DIR = os.path.join(OUT_DIR, "verification")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(VERIF_DIR, exist_ok=True)

A_MIJ_CSV = os.path.join(IN_DIR, "a_mij__sentence_ctx.csv")
SENT_CSV = os.path.join(IN_DIR, "sentences_scored_llm_ctx.csv")


# -------------------- 常量 --------------------
ALPHA_SMOOTH = 1.0
MIN_SENT_FOR_F = 5
TAU = 1.5
RANDOM_SEED = 42
THRESH_GRID = np.linspace(0.2, 0.8, 13)
CANON_KEYS = ["risk_uncertainty", "risk_legal", "risk_constraint", "risk_external"]
PROB_COLS = [
    "prob_risk_uncertainty", "prob_risk_legal",
    "prob_risk_constraint", "prob_risk_external"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]


@dataclass
class TrainConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    ff_mult: int = 2
    dropout: float = 0.20
    head_hidden: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    max_epochs: int = 250
    patience: int = 35
    label_smoothing: float = 0.05
    grad_clip: float = 1.0


# -------------------- 工具函数 --------------------
def _canon_risk_bucket(x: str) -> str:
    if not isinstance(x, str):
        return ""
    t = re.sub(r"[^a-z0-9]+", "", x.lower())
    if "uncertain" in t or "q1" in t:
        return "risk_uncertainty"
    if "legal" in t or "q2" in t:
        return "risk_legal"
    if "constraint" in t or "operational" in t or "q3" in t:
        return "risk_constraint"
    if "external" in t or "macro" in t or "q4" in t:
        return "risk_external"
    return ""


def _canon_role(x) -> str:
    return (str(x) if pd.notna(x) else "").strip()


def _canon_company(x) -> str:
    s = str(x) if pd.notna(x) else ""
    return re.sub(r"\s+", " ", s).strip()


def _extract_z_from_source_type(v: str):
    if not isinstance(v, str):
        return np.nan
    m = re.search(r"Type_([123])", v, flags=re.IGNORECASE)
    return int(m.group(1)) if m else np.nan


def _np_to_py(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: _np_to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_np_to_py(v) for v in o]
    return o


def save_json(obj, name: str, folder: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_np_to_py(obj), f, ensure_ascii=False, indent=2)
    print(f"[JSON]  {path}")
    return path


def write_df(df: pd.DataFrame, name: str, folder: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    df.to_csv(path, index=False)
    print(f"[WRITE] {path} rows={len(df)}")
    return path


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def DataFrameSafe(values, index, columns):
    try:
        return pd.DataFrame(values, index=index, columns=columns)
    except Exception:
        return pd.DataFrame(values.toarray(), index=index, columns=columns)


# -------------------- 与 risk_predictor.py 保持一致的数据读取/特征构造 --------------------
def self_check_inputs(a_path: str, s_path: str):
    report = {}
    a = pd.read_csv(a_path, usecols=None)
    a_companies = set(_canon_company(x) for x in (a["company_id"] if "company_id" in a.columns else a[a.columns[0]]))
    report["a_mij_company_count"] = len(a_companies)

    usecols = ["company_id", "speaker_role", "source_type"]
    head = pd.read_csv(s_path, nrows=0).columns.tolist()
    for c in PROB_COLS:
        if c in head and c not in usecols:
            usecols.append(c)

    s = pd.read_csv(s_path, usecols=[c for c in usecols if c in head])
    s["company_id"] = s["company_id"].map(_canon_company)
    s["z_label"] = s["source_type"].map(_extract_z_from_source_type)
    s = s[s["z_label"].notna()].copy()
    s["z_label"] = s["z_label"].astype(int)

    s_companies = set(s["company_id"].unique())
    report["sentences_company_count_total"] = len(s_companies)
    report["sentences_company_count_by_z"] = s.groupby("z_label")["company_id"].nunique().to_dict()
    report["companies_intersection"] = len(a_companies & s_companies)
    report["companies_union"] = len(a_companies | s_companies)

    save_json(report, "selfcheck_inputs_ftt.json", LOG_DIR)
    return report


def load_a_mij(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    c_company = cols.get("company_id") or cols.get("doc_id") or cols.get("firm_id") or cols.get("ticker")
    c_role = cols.get("role") or cols.get("speaker_role") or cols.get("speaker")
    c_risk = cols.get("risk_bucket") or cols.get("risk") or cols.get("risk_class")
    c_amij = cols.get("a_mij") or cols.get("prop") or cols.get("ratio") or cols.get("share") or cols.get("pct")
    if not (c_company and c_role and c_risk and c_amij):
        raise ValueError(f"[a_mij] 缺少必要列，看到的列：{list(df.columns)}")

    out = (df[[c_company, c_role, c_risk, c_amij]].copy()
           .rename(columns={c_company: "company_id", c_role: "role", c_risk: "risk_bucket", c_amij: "a_mij"}))
    out["company_id"] = out["company_id"].map(_canon_company)
    out["role"] = out["role"].map(_canon_role)
    out["risk_bucket"] = out["risk_bucket"].map(_canon_risk_bucket)
    out["a_mij"] = pd.to_numeric(out["a_mij"], errors="coerce").fillna(0.0)
    out = out[out["risk_bucket"].isin(CANON_KEYS)].copy()
    out.reset_index(drop=True, inplace=True)
    return out


def load_sentences(path: str):
    df_head = pd.read_csv(path, nrows=0)
    base_cols = ["company_id", "speaker_role", "source_type"]
    if "doc_id" in df_head.columns:
        base_cols.append("doc_id")
    need = base_cols + [c for c in PROB_COLS if c in df_head.columns]
    df = pd.read_csv(path, usecols=need)

    df["company_id"] = df["company_id"].map(_canon_company)
    if "doc_id" not in df.columns:
        df["doc_id"] = df["company_id"]
    df["role"] = df["speaker_role"].map(_canon_role)
    df["z_label"] = df["source_type"].map(_extract_z_from_source_type)
    df = df[df["z_label"].notna()].copy()
    df["z_label"] = df["z_label"].astype(int)

    long = df[["company_id", "doc_id", "role", "z_label"] + [c for c in PROB_COLS if c in df.columns]].melt(
        id_vars=["company_id", "doc_id", "role", "z_label"],
        value_vars=[c for c in PROB_COLS if c in df.columns],
        var_name="prob_key", value_name="s_val"
    )
    key2bucket = {}
    for k in PROB_COLS:
        for std in CANON_KEYS:
            if std in k:
                key2bucket[k] = std
    long["risk_bucket"] = long["prob_key"].map(key2bucket).fillna("")
    long = long[long["risk_bucket"].isin(CANON_KEYS)].copy()
    long["s_val"] = pd.to_numeric(long["s_val"], errors="coerce").fillna(0.0)

    pool = (long.groupby(["role", "risk_bucket", "z_label"], as_index=False)
            .agg(sum_s=("s_val", "sum"), mean_s=("s_val", "mean"), N_sent=("s_val", "size")))
    per_m = (long.groupby(["company_id", "doc_id", "role", "risk_bucket", "z_label"], as_index=False)
             .agg(sum_s=("s_val", "sum"), mean_s=("s_val", "mean"), N_sent=("s_val", "size")))
    y_by_m = (df.groupby("company_id")["z_label"]
              .agg(lambda s: s.value_counts().idxmax())
              .rename("y_true").reset_index())
    return pool, per_m, y_by_m


def estimate_fijz(pool_df: pd.DataFrame, alpha: float = 1.0, min_sent: int = 5) -> pd.DataFrame:
    totals = (pool_df.groupby(["role", "risk_bucket"], as_index=False)
              .agg(total_s=("sum_s", "sum"), total_n=("N_sent", "sum")))
    m = pd.merge(pool_df, totals, on=["role", "risk_bucket"], how="left")
    m["other_s"] = (m["total_s"] - m["sum_s"]).clip(lower=0.0)
    m["other_n"] = (m["total_n"] - m["N_sent"]).clip(lower=0)
    adj_alpha = alpha * (1.0 + (min_sent / (m["N_sent"].replace(0, 1))).clip(upper=10.0))
    num = m["sum_s"] + adj_alpha
    den = m["other_s"] + adj_alpha
    m["f_ijz"] = np.log(num / den)
    out = m[["role", "risk_bucket", "z_label", "f_ijz", "sum_s", "N_sent"]].copy()
    out = out.sort_values(["role", "risk_bucket", "z_label"]).reset_index(drop=True)
    return out


def make_company_features(a_mij: pd.DataFrame, fijz: pd.DataFrame):
    a_mij = a_mij.copy()
    a_mij["role_risk"] = a_mij["role"].astype(str) + "|" + a_mij["risk_bucket"].astype(str)
    X_base = a_mij.pivot_table(
        index="company_id",
        columns="role_risk",
        values="a_mij",
        aggfunc="sum"
    ).fillna(0.0)

    priors = {}
    for z in [1, 2, 3]:
        fz = fijz[fijz["z_label"] == z][["role", "risk_bucket", "f_ijz", "N_sent"]].copy()
        if fz.empty:
            priors[f"prior_z{z}"] = pd.Series(0.0, index=X_base.index)
            continue
        fz["role_risk"] = fz["role"].astype(str) + "|" + fz["risk_bucket"].astype(str)
        w = np.log1p(fz["N_sent"].clip(lower=1))
        f_vec = (fz["f_ijz"] / TAU) * (w / (w.max() + 1e-6))
        f_vec = f_vec.groupby(fz["role_risk"]).sum()
        f_aligned = f_vec.reindex(X_base.columns).fillna(0.0).values
        priors[f"prior_z{z}"] = pd.Series((X_base.values @ f_aligned), index=X_base.index)

    prior_df = pd.concat(priors, axis=1)
    features = pd.concat([X_base, prior_df], axis=1).fillna(0.0)

    scaler = StandardScaler(with_mean=False)
    features_scaled = DataFrameSafe(
        scaler.fit_transform(features),
        index=features.index,
        columns=features.columns
    )
    return features_scaled, X_base, prior_df


def stratified_group_split(y_df: pd.DataFrame, val_size=0.2, seed=42):
    rng = check_random_state(seed)
    y_df = y_df.copy()
    y_df["company_id"] = y_df["company_id"].astype(str)
    val_companies = []
    for z, g in y_df.groupby("y_true"):
        comps = g["company_id"].unique().tolist()
        n_val = max(1, int(round(len(comps) * val_size)))
        rng.shuffle(comps)
        val_companies += comps[:n_val]
    val_set = set(val_companies)
    train_companies = [c for c in y_df["company_id"].unique().tolist() if c not in val_set]
    return train_companies, val_companies


# -------------------- 指标与阈值 --------------------
def optimize_thresholds(y_true, proba, grid=THRESH_GRID):
    y_true = np.asarray(y_true).astype(int)
    P = np.asarray(proba, dtype=float)
    best = (-1.0, (0.5, 0.5, 0.5), None)
    cls_idx = np.array([1, 2, 3], dtype=int)

    for t1 in grid:
        for t2 in grid:
            for t3 in grid:
                th = np.array([t1, t2, t3])[None, :]
                over = (P >= th)
                cls_over = (over * cls_idx[None, :]).max(axis=1)
                argmax = P.argmax(axis=1) + 1
                has_any = over.any(axis=1)
                preds = np.where(has_any, cls_over, argmax)
                f1 = f1_score(y_true, preds, average="macro")
                if f1 > best[0]:
                    best = (f1, (float(t1), float(t2), float(t3)), preds)
    return np.array(best[1]), best[2], float(best[0])


def compute_auprc_auc_per_class(y_true, proba):
    y_true = np.asarray(y_true).astype(int)
    P = np.asarray(proba, dtype=float)
    ap_list, auc_list = [], []
    for z in [1, 2, 3]:
        yb = (y_true == z).astype(int)
        pz = P[:, z - 1]
        fpr, tpr, _ = roc_curve(yb, pz)
        ap_list.append(average_precision_score(yb, pz))
        auc_list.append(auc(fpr, tpr))
    return {
        "ap_z1": ap_list[0], "ap_z2": ap_list[1], "ap_z3": ap_list[2],
        "auc_z1": auc_list[0], "auc_z2": auc_list[1], "auc_z3": auc_list[2],
        "macro_auprc": float(np.mean(ap_list)),
        "macro_auc": float(np.mean(auc_list)),
        "min_auprc": float(np.min(ap_list))
    }


def compute_brier_macro(y_true, proba):
    y_true = np.asarray(y_true).astype(int)
    P = np.asarray(proba, dtype=float)
    scores = []
    for z in [1, 2, 3]:
        yb = (y_true == z).astype(int)
        scores.append(brier_score_loss(yb, P[:, z - 1]))
    return float(np.mean(scores))


def recalls_per_class(y_true, preds):
    y_true = np.asarray(y_true).astype(int)
    preds = np.asarray(preds).astype(int)
    recs = []
    for z in [1, 2, 3]:
        mask = (y_true == z)
        recs.append(float((preds[mask] == z).sum() / mask.sum()) if mask.sum() else 0.0)
    return {"recall_z1": recs[0], "recall_z2": recs[1], "recall_z3": recs[2]}


def enrich_discriminative_metrics(metrics_dict, y_true, proba, preds_thresh):
    extra = compute_auprc_auc_per_class(y_true, proba)
    brier = compute_brier_macro(y_true, proba)
    recs = recalls_per_class(y_true, preds_thresh)
    metrics_dict.update(extra)
    metrics_dict["brier_macro"] = float(brier)
    metrics_dict["one_minus_brier"] = float(1.0 - brier)
    metrics_dict.update(recs)
    return metrics_dict


# -------------------- 数据集 --------------------
class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -------------------- FT-Transformer 模型 --------------------
class ContinuousFeatureTokenizer(nn.Module):
    """将每个连续特征映射成一个 token。"""
    def __init__(self, n_features: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_model))
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.feature_embed = nn.Parameter(torch.empty(n_features, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.feature_embed)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D]
        tok = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0) + self.feature_embed.unsqueeze(0)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat([cls, tok], dim=1)


class FTTransformerClassifier(nn.Module):
    def __init__(self, n_features: int, num_classes: int = 3, cfg: TrainConfig = TrainConfig()):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = ContinuousFeatureTokenizer(n_features, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * cfg.ff_mult,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokenizer(x)
        h = self.encoder(h)
        cls = self.norm(h[:, 0, :])
        logits = self.head(cls)
        return logits


# -------------------- 损失函数 --------------------
def weighted_ce_with_label_smoothing(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    smoothing: float = 0.05,
) -> torch.Tensor:
    n_class = logits.size(1)
    log_prob = torch.log_softmax(logits, dim=1)
    with torch.no_grad():
        true_dist = torch.zeros_like(log_prob)
        true_dist.fill_(smoothing / n_class)
        true_dist.scatter_(1, target.unsqueeze(1), 1.0 - smoothing + smoothing / n_class)
    per_sample = -(true_dist * log_prob).sum(dim=1)
    sample_w = class_weights[target]
    return (per_sample * sample_w).mean()


# -------------------- 训练与推断 --------------------
def build_class_weights(y_train: np.ndarray) -> np.ndarray:
    counts = pd.Series(y_train).value_counts().to_dict()
    total = len(y_train)
    weights = np.ones(3, dtype=np.float32)
    for z in [1, 2, 3]:
        weights[z - 1] = total / (3.0 * counts.get(z, 1))
    return weights


def run_epoch(model, loader, optimizer, class_weights, cfg: TrainConfig, train: bool = True):
    model.train(train)
    losses = []
    all_prob, all_true = [], []

    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        yb0 = yb - 1

        if train:
            optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = weighted_ce_with_label_smoothing(
            logits, yb0,
            class_weights=class_weights,
            smoothing=cfg.label_smoothing,
        )

        if train:
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        losses.append(float(loss.item()))
        prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
        all_prob.append(prob)
        all_true.append(yb.detach().cpu().numpy())

    all_prob = np.vstack(all_prob)
    all_true = np.concatenate(all_true)
    pred = all_prob.argmax(axis=1) + 1
    macro_f1 = f1_score(all_true, pred, average="macro")
    acc = accuracy_score(all_true, pred)
    return {
        "loss": float(np.mean(losses)),
        "macro_f1": float(macro_f1),
        "acc": float(acc),
        "prob": all_prob,
        "pred": pred,
        "y_true": all_true,
    }


def fit_one_seed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    cfg: TrainConfig,
):
    set_seed(seed)

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=max(cfg.batch_size, 64), shuffle=False, drop_last=False)

    model = FTTransformerClassifier(n_features=X_train.shape[1], num_classes=3, cfg=cfg).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8, min_lr=1e-5
    )

    class_weights = torch.tensor(build_class_weights(y_train), dtype=torch.float32, device=DEVICE)

    best_state = None
    best_metric = -1.0
    best_epoch = -1
    patience_left = cfg.patience
    history = []

    for epoch in range(1, cfg.max_epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, class_weights, cfg, train=True)
        va = run_epoch(model, val_loader, optimizer, class_weights, cfg, train=False)
        scheduler.step(va["macro_f1"])

        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_f1": va["macro_f1"],
        })

        if va["macro_f1"] > best_metric:
            best_metric = va["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    tr_best = run_epoch(model, train_loader, optimizer=None, class_weights=class_weights, cfg=cfg, train=False)
    va_best = run_epoch(model, val_loader, optimizer=None, class_weights=class_weights, cfg=cfg, train=False)

    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_f1": float(best_metric),
        "train": tr_best,
        "val": va_best,
        "history": history,
    }


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    ds = TabularDataset(X, np.ones(len(X), dtype=int))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    all_prob = []
    model.eval()
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            all_prob.append(prob)
    return np.vstack(all_prob)


def _export_cm_and_report(y_true, y_pred, suffix: str):
    labels = [1, 2, 3]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    write_df(pd.DataFrame(cm, index=[f"true_{z}" for z in labels],
                          columns=[f"pred_{z}" for z in labels]),
             f"confusion_matrix_val_{suffix}.csv", VERIF_DIR)
    with open(os.path.join(VERIF_DIR, f"classification_report_val_{suffix}.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, labels=labels))


def fit_surrogate_multinomial(X_lin: pd.DataFrame, company_ids: List[str], z_star: np.ndarray):
    X_used = X_lin.reindex(company_ids).fillna(0.0)
    y_hat = z_star.astype(int)

    class_counts = pd.Series(y_hat).value_counts().to_dict()
    total = len(y_hat)
    cls_w = {int(c): total / (len(class_counts) * class_counts[c]) for c in class_counts}

    lr = LogisticRegression(solver="lbfgs", max_iter=2000, class_weight=cls_w)
    lr.fit(X_used.values, y_hat)

    prob_raw = lr.predict_proba(X_used.values)
    prob_all = np.zeros((len(y_hat), 3), dtype=float)
    for j, cls in enumerate(lr.classes_):
        cls = int(cls)
        if 1 <= cls <= 3:
            prob_all[:, cls - 1] = prob_raw[:, j]

    rows = []
    feat_names = X_used.columns.tolist()
    for k, cls in enumerate(lr.classes_):
        cls = int(cls)
        coefs = lr.coef_[k]
        for feat, c in zip(feat_names, coefs):
            rows.append({"z_label": cls, "feature": str(feat), "coef": float(c)})
    coef_df = pd.DataFrame(rows)
    return coef_df, prob_all


# -------------------- 主流程 --------------------
def main():
    print("[Model] FT-Transformer company classifier")
    print("[Device]", DEVICE)
    print("[Input] ", A_MIJ_CSV)
    print("[Input] ", SENT_CSV)

    cfg = TrainConfig()

    # 0) 输入自检
    input_report = self_check_inputs(A_MIJ_CSV, SENT_CSV)

    # 1) load
    a_mij = load_a_mij(A_MIJ_CSV)
    s_pool, s_m, y_df = load_sentences(SENT_CSV)

    write_df(a_mij, "a_mij_clean_ftt.csv", LOG_DIR)
    write_df(s_pool, "s_ijz_pool_ftt.csv", LOG_DIR)
    write_df(s_m, "s_m_ijz_agg_ftt.csv", LOG_DIR)
    write_df(y_df, "labels_y_ftt.csv", LOG_DIR)

    # 2) empirical prior
    fijz = estimate_fijz(s_pool, alpha=ALPHA_SMOOTH, min_sent=MIN_SENT_FOR_F)
    write_df(fijz, "fijz_logratio_ftt.csv", LOG_DIR)

    # 3) features（严格对齐 risk_predictor.py）
    X, X_base, pri = make_company_features(a_mij, fijz)
    X_lin = pd.concat([X_base, pri], axis=1).fillna(0.0)
    X_lin.index = X_lin.index.astype(str)

    write_df(X_base.reset_index().rename(columns={"index": "company_id"}), "features_X_base_ftt.csv", LOG_DIR)
    write_df(pri.reset_index().rename(columns={"index": "company_id"}), "features_prior_ftt.csv", LOG_DIR)
    write_df(X.reset_index().rename(columns={"index": "company_id"}), "features_full_ftt.csv", LOG_DIR)

    # 4) split（与树模型相同风格）
    train_ids, val_ids = stratified_group_split(y_df, val_size=0.2, seed=RANDOM_SEED)
    save_json({"train_companies": train_ids, "val_companies": val_ids}, "split_meta_ftt.json", LOG_DIR)
    print(f"[SPLIT] train={len(train_ids)} companies, val={len(val_ids)} companies")

    y_map = y_df.set_index("company_id")["y_true"].astype(int)
    X_train = X.loc[train_ids].values.astype(np.float32)
    X_val = X.loc[val_ids].values.astype(np.float32)
    y_train = y_map.reindex(train_ids).values.astype(int)
    y_val = y_map.reindex(val_ids).values.astype(int)

    # 5) multi-seed training
    seed_rows = []
    seed_models = []
    for seed in SEEDS:
        print(f"\n[Seed] {seed}")
        out = fit_one_seed(X_train, y_train, X_val, y_val, seed=seed, cfg=cfg)
        val_prob = out["val"]["prob"]
        th, pred_th, f1_th = optimize_thresholds(y_val, val_prob, grid=THRESH_GRID)
        seed_rows.append({
            "seed": seed,
            "best_epoch": out["best_epoch"],
            "val_f1_nominal": out["val"]["macro_f1"],
            "val_acc_nominal": out["val"]["acc"],
            "val_f1_thresh": f1_th,
            "t1": float(th[0]), "t2": float(th[1]), "t3": float(th[2]),
        })
        seed_models.append((seed, out, th, pred_th, f1_th))

    seed_df = pd.DataFrame(seed_rows).sort_values(["val_f1_thresh", "val_f1_nominal"], ascending=False)
    write_df(seed_df, "ftt_seed_summary.csv", VERIF_DIR)

    best_seed, best_out, best_th, best_pred_th, best_f1_th = max(
        seed_models, key=lambda x: (x[4], x[1]["val"]["macro_f1"])
    )
    best_model = best_out["model"]
    print(f"[BEST] seed={best_seed}, val_f1_thresh={best_f1_th:.4f}, val_f1_nominal={best_out['val']['macro_f1']:.4f}")

    # 6) predictions
    prob_tr = predict_proba(best_model, X_train)
    prob_va = predict_proba(best_model, X_val)
    pred_tr = prob_tr.argmax(axis=1) + 1
    pred_va = prob_va.argmax(axis=1) + 1
    th_best, pred_va_th, f1_th_best = optimize_thresholds(y_val, prob_va, grid=THRESH_GRID)

    metrics_ftt = {
        "seed": int(best_seed),
        "best_epoch": int(best_out["best_epoch"]),
        "train_acc": float(accuracy_score(y_train, pred_tr)),
        "train_f1": float(f1_score(y_train, pred_tr, average="macro")),
        "val_acc": float(accuracy_score(y_val, pred_va)),
        "val_f1": float(f1_score(y_val, pred_va, average="macro")),
        "val_acc_thresh": float(accuracy_score(y_val, pred_va_th)),
        "val_f1_thresh": float(f1_th_best),
    }
    metrics_ftt = enrich_discriminative_metrics(metrics_ftt, y_val, prob_va, pred_va_th)

    save_json(metrics_ftt, "metrics_ftt.json", VERIF_DIR)
    save_json({"best_thresholds": th_best, "val_macro_f1_thresh": f1_th_best}, "best_thresholds_ftt.json", VERIF_DIR)

    df_tr = pd.DataFrame({
        "company_id": train_ids,
        "y_true": y_train,
        "y_pred_nominal": pred_tr,
        "prob_z1": prob_tr[:, 0], "prob_z2": prob_tr[:, 1], "prob_z3": prob_tr[:, 2],
    })
    write_df(df_tr, "preds_train_ftt.csv", VERIF_DIR)

    df_va = pd.DataFrame({
        "company_id": val_ids,
        "y_true": y_val,
        "y_pred_nominal": pred_va,
        "y_pred_thresh": pred_va_th,
        "prob_z1": prob_va[:, 0], "prob_z2": prob_va[:, 1], "prob_z3": prob_va[:, 2],
    })
    write_df(df_va, "preds_val_ftt.csv", VERIF_DIR)

    _export_cm_and_report(y_val, pred_va_th, "ftt")

    # 7) surrogate multinomial for downstream interpretability
    all_ids = [str(c) for c in train_ids] + [str(c) for c in val_ids]
    X_all = X.loc[all_ids].values.astype(np.float32)
    prob_all = predict_proba(best_model, X_all)
    z_star = prob_all.argmax(axis=1) + 1

    coef_df, prob_sur = fit_surrogate_multinomial(X_lin, all_ids, z_star)
    write_df(coef_df, "coef_multinomial_long_ftt.csv", OUT_DIR)

    y_true_all = y_map.reindex(all_ids).values
    preds_multi = pd.DataFrame({
        "company_id": all_ids,
        "y_true": y_true_all,
        "y_pred": z_star,
        "prob_z1": prob_sur[:, 0],
        "prob_z2": prob_sur[:, 1],
        "prob_z3": prob_sur[:, 2],
        "z_star": z_star,
    })
    write_df(preds_multi, "preds_multinomial_ftt.csv", OUT_DIR)

    # 8) self-check
    selfcheck = {
        "preds_company_count": int(preds_multi["company_id"].nunique()),
        "preds_by_z_star": preds_multi["z_star"].value_counts().sort_index().to_dict(),
        "input_sentences_company_total": input_report.get("sentences_company_count_total", None),
        "input_a_mij_company_total": input_report.get("a_mij_company_count", None),
    }
    save_json(selfcheck, "selfcheck_inputs_vs_preds_ftt.json", LOG_DIR)

    print("\n[Done] FT-Transformer 对照模型已导出。")
    print("- 验证集文件: transformer_output/verification/preds_val_ftt.csv")
    print("- 指标文件:   transformer_output/verification/metrics_ftt.json")
    print("- 解释层文件: transformer_output/coef_multinomial_long_ftt.csv")


if __name__ == "__main__":
    main()