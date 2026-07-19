# -*- coding: utf-8 -*-
"""
risk_predictor.py —— LGBM / XGB / Ensemble（按类偏好权重搜索 + 阈值优化 + 调参趋势图 + 强对比可视化）
+ NEW: 在 Ensemble 上训练“解释层”多项逻辑回归（surrogate），并输出：
    - output/coef_multinomial_long.csv
    - output/preds_multinomial.csv
用于 attribution.py 的 a_mij -> y_mz 归因（基于 Ensemble 决策）。

新增&调整要点（使三模型差异更显著）：
1) 评估指标扩展：macro_AUPRC、min_AUPRC（最弱类）、macro_AUC、(1-Brier) 校准优度、
   per-class recall（重点显示 z=2 / z=3）、阈值优化后 macro_F1。
2) “增强对比图”：对上述6项指标做逐指标 min-max 归一化，画 grouped bar，
   文件：output/model_perf_compare_enhanced.png 与 output/verification/model_perf_compare_enhanced.csv
3) 仍输出原版简单柱状图 model_perf_compare.png 作为补充。
4) 仍输出 ensemble 调参轨迹（ensemble_tuning_trend.png / .csv）。

注意：
- attribution.py 读取 predict/output/ 下的：
  a_mij_clean.csv, fijz_logratio.csv, features_X_base.csv,
  coef_multinomial_long.csv, preds_multinomial.csv
  本脚本会把这些关键文件同时写到 output/ 下（以及 logs/ 下保留调试版）。
"""

import os
import re
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    roc_curve, auc, average_precision_score, precision_recall_curve,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_random_state
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# ============ 可选：LightGBM ============
try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

# ============ 可选：XGBoost ============
HAS_XGB = False
XGB_HAS_EARLYSTOP_CB = False
try:
    import xgboost as xgb
    from xgboost import XGBClassifier
    HAS_XGB = True
    try:
        _ = xgb.callback.EarlyStopping
        XGB_HAS_EARLYSTOP_CB = True
    except Exception:
        XGB_HAS_EARLYSTOP_CB = False
except Exception:
    HAS_XGB = False


# -------------------- 路径 --------------------
BASE_DIR  = os.path.dirname(__file__)                    # .../predict
PROJ_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

IN_DIR     = os.path.join(PROJ_ROOT, "identification", "output")
OUT_DIR    = os.path.join(BASE_DIR, "output")
LOG_DIR    = os.path.join(OUT_DIR, "logs")
VERIF_DIR  = os.path.join(OUT_DIR, "verification")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(VERIF_DIR, exist_ok=True)

A_MIJ_CSV = os.path.join(IN_DIR, "a_mij__sentence_ctx.csv")
SENT_CSV  = os.path.join(IN_DIR, "sentences_scored_llm_ctx.csv")


# -------------------- 常量/超参 --------------------
ALPHA_SMOOTH   = 1.0
MIN_SENT_FOR_F = 5
TAU            = 1.5
RANDOM_SEED    = 42

THRESH_GRID = np.linspace(0.2, 0.8, 13)

# —— 融合权重网格（按类偏好）——
# 记：P_ens[:,z] = w_z * P_lgb[:,z] + (1 - w_z) * P_xgb[:,z]
BLEND_WEIGHT_GRID_BY_CLASS = {
    1: np.array([0.00, 0.10, 0.25], dtype=float),  # 更靠 XGB
    2: np.array([0.75, 0.90, 1.00], dtype=float),  # 更靠 LGB
    3: np.array([0.25, 0.50, 0.75], dtype=float)   # 中性
}
BLEND_SELECT_STRATEGY = "ap"

CANON_KEYS = ["risk_uncertainty", "risk_legal", "risk_constraint", "risk_external"]
PROB_COLS  = [
    "prob_risk_uncertainty", "prob_risk_legal",
    "prob_risk_constraint",  "prob_risk_external"
]


# -------------------- 实用函数 --------------------
def _canon_risk_bucket(x: str) -> str:
    if not isinstance(x, str): return ""
    t = re.sub(r"[^a-z0-9]+", "", x.lower())
    if "uncertain" in t or "q1" in t:  return "risk_uncertainty"
    if "legal" in t or "q2" in t:      return "risk_legal"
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
    if not isinstance(v, str): return np.nan
    m = re.search(r"Type_([123])", v, flags=re.IGNORECASE)
    return int(m.group(1)) if m else np.nan

def _np_to_py(o):
    import numpy as _np
    if isinstance(o, (_np.integer, _np.floating)): return o.item()
    if isinstance(o, _np.ndarray): return o.tolist()
    if isinstance(o, dict): return {k: _np_to_py(v) for k,v in o.items()}
    if isinstance(o, (list, tuple)): return [_np_to_py(v) for v in o]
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

def save_fig(fig, name: str, folder: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[PLOT]  {path}")
    return path

def DataFrameSafe(values, index, columns):
    try:
        return pd.DataFrame(values, index=index, columns=columns)
    except Exception:
        return pd.DataFrame(values.toarray(), index=index, columns=columns)


# -------------------- 数据读取/先验/特征 --------------------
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

    save_json(report, "selfcheck_inputs.json", LOG_DIR)
    with open(os.path.join(LOG_DIR, "selfcheck_inputs.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False, indent=2))
    print("[SELF-CHECK][inputs]", report)
    return report

def load_a_mij(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    c_company = cols.get("company_id") or cols.get("doc_id") or cols.get("firm_id") or cols.get("ticker")
    c_role    = cols.get("role") or cols.get("speaker_role") or cols.get("speaker")
    c_risk    = cols.get("risk_bucket") or cols.get("risk") or cols.get("risk_class")
    c_amij    = cols.get("a_mij") or cols.get("prop") or cols.get("ratio") or cols.get("share") or cols.get("pct")
    if not (c_company and c_role and c_risk and c_amij):
        raise ValueError(f"[a_mij] 缺少必要列，看到的列：{list(df.columns)}")

    out = (df[[c_company, c_role, c_risk, c_amij]].copy()
             .rename(columns={c_company:"company_id", c_role:"role",
                              c_risk:"risk_bucket", c_amij:"a_mij"}))
    out["company_id"] = out["company_id"].map(_canon_company)
    out["role"]       = out["role"].map(_canon_role)
    out["risk_bucket"]= out["risk_bucket"].map(_canon_risk_bucket)
    out["a_mij"]      = pd.to_numeric(out["a_mij"], errors="coerce").fillna(0.0)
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
    df["role"]    = df["speaker_role"].map(_canon_role)
    df["z_label"] = df["source_type"].map(_extract_z_from_source_type)
    df = df[df["z_label"].notna()].copy()
    df["z_label"] = df["z_label"].astype(int)

    long = df[["company_id","doc_id","role","z_label"] + [c for c in PROB_COLS if c in df.columns]].melt(
        id_vars=["company_id","doc_id","role","z_label"],
        value_vars=[c for c in PROB_COLS if c in df.columns],
        var_name="prob_key", value_name="s_val"
    )
    key2bucket = {}
    for k in PROB_COLS:
        for std in CANON_KEYS:
            if std in k: key2bucket[k] = std
    long["risk_bucket"] = long["prob_key"].map(key2bucket).fillna("")
    long = long[long["risk_bucket"].isin(CANON_KEYS)].copy()
    long["s_val"] = pd.to_numeric(long["s_val"], errors="coerce").fillna(0.0)

    pool = (long.groupby(["role","risk_bucket","z_label"], as_index=False)
                 .agg(sum_s=("s_val","sum"),
                      mean_s=("s_val","mean"),
                      N_sent=("s_val","size")))
    per_m = (long.groupby(["company_id","doc_id","role","risk_bucket","z_label"], as_index=False)
                  .agg(sum_s=("s_val","sum"),
                       mean_s=("s_val","mean"),
                       N_sent=("s_val","size")))
    y_by_m = (df.groupby("company_id")["z_label"]
                .agg(lambda s: s.value_counts().idxmax())
                .rename("y_true").reset_index())
    return pool, per_m, y_by_m

def estimate_fijz(pool_df: pd.DataFrame, alpha: float = 1.0, min_sent: int = 5) -> pd.DataFrame:
    totals = (pool_df.groupby(["role","risk_bucket"], as_index=False)
                    .agg(total_s=("sum_s","sum"),
                         total_n=("N_sent","sum")))
    m = pd.merge(pool_df, totals, on=["role","risk_bucket"], how="left")
    m["other_s"] = (m["total_s"] - m["sum_s"]).clip(lower=0.0)
    m["other_n"] = (m["total_n"] - m["N_sent"]).clip(lower=0)
    adj_alpha = alpha * (1.0 + (min_sent / (m["N_sent"].replace(0,1))).clip(upper=10.0))
    num = m["sum_s"]   + adj_alpha
    den = m["other_s"] + adj_alpha
    m["f_ijz"] = np.log(num / den)
    out = m[["role","risk_bucket","z_label","f_ijz","sum_s","N_sent"]].copy()
    out = out.sort_values(["role","risk_bucket","z_label"]).reset_index(drop=True)
    return out

def make_company_features(a_mij: pd.DataFrame, fijz: pd.DataFrame):
    a_mij = a_mij.copy()
    a_mij["role_risk"] = a_mij["role"].astype(str) + "|" + a_mij["risk_bucket"].astype(str)
    X_base = a_mij.pivot_table(index="company_id",
                               columns="role_risk",
                               values="a_mij", aggfunc="sum").fillna(0.0)

    priors = {}
    for z in [1,2,3]:
        fz = fijz[fijz["z_label"] == z][["role","risk_bucket","f_ijz","N_sent"]].copy()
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
    features_scaled = DataFrameSafe(scaler.fit_transform(features),
                                    index=features.index, columns=features.columns)
    return features_scaled, X_base, prior_df


# -------------------- LightGBM / XGBoost 训练 --------------------
def _lgb_early_stopping_cb(stopping_rounds=120):
    try:
        return lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)
    except Exception:
        return lgb.early_stopping(stopping_rounds=stopping_rounds)

def fit_lgbm_multiclass(X, y, train_ids, val_ids):
    if not HAS_LGBM:
        raise RuntimeError("LightGBM 未安装。")

    y_map = y.set_index("company_id")["y_true"].astype(int)
    X_tr, X_va = X.loc[train_ids], X.loc[val_ids]
    y_tr, y_va = y_map.reindex(train_ids).values, y_map.reindex(val_ids).values

    class_counts = pd.Series(y_tr).value_counts().to_dict()
    total = len(y_tr)
    cls_w = {c: total/(len(class_counts)*class_counts[c]) for c in class_counts}
    w_tr = np.array([cls_w.get(int(c),1.0) for c in y_tr])

    params = dict(
        objective="multiclass",
        num_class=3,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_data_in_leaf=10,
        metric="None",
        verbose=-1,
        seed=RANDOM_SEED
    )
    dtr = lgb.Dataset(X_tr.values, label=y_tr-1, weight=w_tr)
    dva = lgb.Dataset(X_va.values, label=y_va-1, reference=dtr)

    def feval_macro_f1(y_pred, dset):
        yt = dset.get_label().astype(int)
        ph = y_pred.reshape(-1,3).argmax(1)
        return "macro_f1", f1_score(yt, ph, average="macro"), True

    callbacks = [_lgb_early_stopping_cb(120)]
    try:
        model = lgb.train(
            params, dtr,
            valid_sets=[dtr, dva], valid_names=["train","val"],
            num_boost_round=2000, feval=feval_macro_f1,
            callbacks=callbacks
        )
    except TypeError:
        model = lgb.train(
            params, dtr,
            valid_sets=[dtr, dva], valid_names=["train","val"],
            num_boost_round=500, feval=feval_macro_f1
        )

    best_iter = getattr(model, "best_iteration", None)
    if best_iter is None or best_iter == 0:
        best_iter = getattr(model, "current_iteration", None) or 0

    prob_tr = model.predict(X_tr.values, num_iteration=best_iter if best_iter else None)
    prob_va = model.predict(X_va.values, num_iteration=best_iter if best_iter else None)
    pred_tr = prob_tr.argmax(1) + 1
    pred_va = prob_va.argmax(1) + 1

    metrics = {
        "train_acc": accuracy_score(y_tr, pred_tr),
        "train_f1":  f1_score(y_tr, pred_tr, average="macro"),
        "val_acc":   accuracy_score(y_va, pred_va),
        "val_f1":    f1_score(y_va, pred_va, average="macro"),
        "best_iter": int(best_iter or 0)
    }
    return model, (y_tr, pred_tr, prob_tr), (y_va, pred_va, prob_va), metrics

def _xgb_get_best_iter(model):
    for attr in ["best_iteration", "best_iteration_", "best_ntree_limit"]:
        if hasattr(model, attr) and getattr(model, attr):
            return int(getattr(model, attr))
    try:
        bst = model.get_booster()
        if hasattr(bst, "best_iteration") and bst.best_iteration is not None:
            return int(bst.best_iteration)
        if hasattr(bst, "best_ntree_limit") and bst.best_ntree_limit is not None:
            return int(bst.best_ntree_limit)
    except Exception:
        pass
    return 0

def fit_xgb_multiclass(X, y, train_ids, val_ids):
    if not HAS_XGB:
        raise RuntimeError("XGBoost 未安装。")

    y_map = y.set_index("company_id")["y_true"].astype(int)
    X_tr_full, X_va = X.loc[train_ids], X.loc[val_ids]
    y_tr_full, y_va = y_map.reindex(train_ids).values, y_map.reindex(val_ids).values

    X_tr, X_es, y_tr, y_es = train_test_split(
        X_tr_full.values, y_tr_full, test_size=0.1, random_state=RANDOM_SEED, stratify=y_tr_full
    )

    class_counts = pd.Series(y_tr).value_counts().to_dict()
    total = len(y_tr)
    cls_w = {c: total/(len(class_counts)*class_counts[c]) for c in class_counts}
    w_tr = np.array([cls_w.get(int(c),1.0) for c in y_tr])

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.8,
        n_estimators=3000,
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    base_fit = dict(
        X=X_tr, y=y_tr-1,
        sample_weight=w_tr,
        eval_set=[(X_tr, y_tr-1), (X_es, y_es-1)],
        verbose=False
    )
    used_callback = False

    if XGB_HAS_EARLYSTOP_CB:
        try:
            es_cb = xgb.callback.EarlyStopping(rounds=120, save_best=True, maximize=False)
            model.fit(**base_fit, callbacks=[es_cb])
            used_callback = True
        except TypeError:
            used_callback = False

    if not used_callback:
        try:
            model.fit(**base_fit, early_stopping_rounds=120)
        except TypeError:
            model.fit(**base_fit)

    prob_tr = model.predict_proba(X_tr_full.values)
    prob_va = model.predict_proba(X_va.values)
    pred_tr = prob_tr.argmax(1) + 1
    pred_va = prob_va.argmax(1) + 1

    best_iter = _xgb_get_best_iter(model)
    metrics = {
        "train_acc": accuracy_score(y_tr_full, pred_tr),
        "train_f1":  f1_score(y_tr_full, pred_tr, average="macro"),
        "val_acc":   accuracy_score(y_va, pred_va),
        "val_f1":    f1_score(y_va, pred_va, average="macro"),
        "best_iter": int(best_iter or 0)
    }
    return model, (y_tr_full, pred_tr, prob_tr), (y_va, pred_va, prob_va), metrics


# -------------------- 阈值优化（逐类） --------------------
def optimize_thresholds(y_true, proba, grid=THRESH_GRID):
    y_true = np.asarray(y_true).astype(int)
    P = np.asarray(proba)
    best = (-1.0, (0.5,0.5,0.5), None)
    cls_idx = np.array([1,2,3], dtype=int)
    for t1 in grid:
        for t2 in grid:
            for t3 in grid:
                th = np.array([t1,t2,t3])[None,:]
                over = (P >= th)
                cls_over = (over * cls_idx[None,:]).max(axis=1)
                argmax = P.argmax(axis=1) + 1
                has_any = over.any(axis=1)
                preds = np.where(has_any, cls_over, argmax)
                f1 = f1_score(y_true, preds, average="macro")
                if f1 > best[0]:
                    best = (f1, (float(t1),float(t2),float(t3)), preds)
    return np.array(best[1]), best[2], float(best[0])


# -------------------- 评估：更能拉开差异的指标 --------------------
def compute_auprc_auc_per_class(y_true, proba):
    """返回 per-class AUPRC, AUC 以及 macro 值和 min(AUPRC)。"""
    y_true = np.asarray(y_true).astype(int)
    P = np.asarray(proba, dtype=float)
    ap_list, auc_list = [], []
    for z in [1,2,3]:
        yb = (y_true == z).astype(int)
        pz = P[:, z-1]
        pre, rec, _ = precision_recall_curve(yb, pz)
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
    for z in [1,2,3]:
        yb = (y_true == z).astype(int)
        pz = P[:, z-1]
        scores.append(brier_score_loss(yb, pz))
    return float(np.mean(scores))  # 越小越好

def recalls_per_class(y_true, preds):
    y_true = np.asarray(y_true).astype(int)
    preds  = np.asarray(preds).astype(int)
    recs = []
    for z in [1, 2, 3]:
        mask = (y_true == z)
        if mask.sum() == 0:
            recs.append(0.0)
        else:
            recs.append((preds[mask] == z).sum() / mask.sum())
    return {"recall_z1": recs[0], "recall_z2": recs[1], "recall_z3": recs[2]}

def enrich_discriminative_metrics(metrics_dict, y_true, proba, preds_thresh):
    """把更“拉差”的指标写进 metrics_dict（就地更新并返回）"""
    extra = compute_auprc_auc_per_class(y_true, proba)
    brier = compute_brier_macro(y_true, proba)
    recs  = recalls_per_class(y_true, preds_thresh)
    metrics_dict.update(extra)
    metrics_dict["brier_macro"] = brier
    metrics_dict["one_minus_brier"] = 1.0 - brier  # 统一“高=好”
    metrics_dict.update(recs)
    return metrics_dict


# -------------------- 按类加权融合（带类别偏好 + 调参轨迹） --------------------
def fast_search_blend_weights(
        y_true, proba_lgb, proba_xgb,
        weight_grid_by_class=BLEND_WEIGHT_GRID_BY_CLASS,
        thresh_grid=THRESH_GRID,
        strategy=BLEND_SELECT_STRATEGY
    ):
    """
    为每个类别 z ∈ {1,2,3} 独立搜索融合权重 w_z（按类偏好网格）：
      - z=1 → 偏 XGB（w_lgb 小）
      - z=2 → 偏 LGB（w_lgb 大）
      - z=3 → 中性
    评分策略: strategy='ap' 用 AUPRC（AP）；否则用 ROC AUC。
    记录搜索轨迹 history: 每一步的 (step, w1,w2,w3, macro_f1)。

    返回：
      best_w (len=3)、best_th (len=3)、best_pred、best_f1、P_ens (N×3)、history(list of dict)
    """
    y_true = np.asarray(y_true).astype(int)
    L = np.asarray(proba_lgb, dtype=float)
    X = np.asarray(proba_xgb, dtype=float)

    if L.shape != X.shape or L.ndim != 2 or L.shape[1] != 3:
        raise ValueError(f"[Ensemble] prob shape mismatch: L{L.shape} vs X{X.shape}")

    grids = {
        1: np.asarray(weight_grid_by_class.get(1, [0.25]), dtype=float),
        2: np.asarray(weight_grid_by_class.get(2, [0.75]), dtype=float),
        3: np.asarray(weight_grid_by_class.get(3, [0.50]), dtype=float),
    }

    best_w = np.zeros(3, dtype=float)
    for z in [1, 2, 3]:
        g = grids[z]
        best_w[z-1] = float(g[len(g)//2])

    history = []

    def eval_with_thresholds(w_vec):
        P = w_vec[None, :] * L + (1.0 - w_vec[None, :]) * X
        _, _, f1_macro = optimize_thresholds(y_true, P, grid=thresh_grid)
        return float(f1_macro), P

    step = 0
    for z in [1, 2, 3]:
        y_bin = (y_true == z).astype(int)
        cand_grid = grids[z]

        cur_best_local = -np.inf
        cur_best_w = best_w[z-1]

        for w in cand_grid:
            pz = (w * L[:, z-1]) + ((1.0 - w) * X[:, z-1])
            if strategy == "ap":
                local_score = average_precision_score(y_bin, pz)
            else:
                fpr, tpr, _ = roc_curve(y_bin, pz)
                local_score = auc(fpr, tpr)

            tmp_w = best_w.copy()
            tmp_w[z-1] = float(w)
            tmp_f1, _ = eval_with_thresholds(tmp_w)

            step += 1
            history.append({
                "step": step, "w1": tmp_w[0], "w2": tmp_w[1], "w3": tmp_w[2],
                "macro_f1": tmp_f1
            })

            if local_score > cur_best_local:
                cur_best_local = local_score
                cur_best_w = float(w)

        best_w[z-1] = cur_best_w
        tmp_f1, _ = eval_with_thresholds(best_w)
        step += 1
        history.append({
            "step": step, "w1": best_w[0], "w2": best_w[1], "w3": best_w[2],
            "macro_f1": tmp_f1
        })

    P_ens = best_w[None, :] * L + (1.0 - best_w[None, :]) * X
    th, preds, f1 = optimize_thresholds(y_true, P_ens, grid=thresh_grid)
    return best_w, th, preds, float(f1), P_ens, history


# -------------------- 可视化（按模型名输出） --------------------
def plot_confusion(cm, labels, out_folder, name, model_name: str):
    fig, ax = plt.subplots(figsize=(5.8,5.2))
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(f"Confusion Matrix — {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i,j]), ha="center", va="center")
    save_fig(fig, name, out_folder)

def plot_roc_pr(y_true, proba, out_folder, suffix, model_name: str):
    y_true = np.asarray(y_true)
    fig1, ax1 = plt.subplots(figsize=(7,5))
    fig2, ax2 = plt.subplots(figsize=(7,5))
    for z in [1,2,3]:
        y_bin = (y_true==z).astype(int)
        pz = proba[:, z-1]
        fpr, tpr, _ = roc_curve(y_bin, pz)
        pre, rec, _ = precision_recall_curve(y_bin, pz)
        ax1.plot(fpr, tpr, label=f"z={z} AUC={auc(fpr,tpr):.3f}")
        ax2.plot(rec, pre, label=f"z={z} AP={average_precision_score(y_bin,pz):.3f}")
    ax1.plot([0,1],[0,1],'--',lw=1)
    ax1.set_title(f"ROC (OvR) — validation — {model_name}")
    ax1.set_xlabel("FPR"); ax1.set_ylabel("TPR"); ax1.legend()
    ax2.set_title(f"PR (OvR) — validation — {model_name}")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.legend()
    save_fig(fig1, f"roc_ovr_val_{suffix}.png", out_folder)
    save_fig(fig2, f"pr_ovr_val_{suffix}.png",  out_folder)

def plot_calibration_and_brier(y_true, proba, out_folder, suffix, model_name: str):
    y_true = np.asarray(y_true)
    rows = []
    for z in [1,2,3]:
        y_bin = (y_true==z).astype(int)
        pz = proba[:, z-1]
        prob_true, prob_pred = calibration_curve(y_bin, pz, n_bins=10, strategy="quantile")
        fig, ax = plt.subplots(figsize=(5.5,5))
        ax.plot(prob_pred, prob_true, marker="o")
        ax.plot([0,1],[0,1],"--",lw=1)
        ax.set_title(f"Calibration (z={z}) — {model_name}")
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical frequency")
        save_fig(fig, f"calibration_z{z}_val_{suffix}.png", out_folder)
        rows.append({"class": z, "brier": brier_score_loss(y_bin, pz)})
    pd.DataFrame(rows).to_csv(os.path.join(out_folder, f"brier_scores_val_{suffix}.csv"), index=False)

def plot_prob_diagnostics(y_true, proba, out_folder, suffix, model_name: str):
    y_true = np.asarray(y_true); p_true = proba[np.arange(len(y_true)), y_true-1]
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(p_true, bins=20)
    ax.set_title(f"Histogram of p(true class) — {model_name}")
    ax.set_xlabel("p(z_true)"); ax.set_ylabel("Count")
    save_fig(fig, f"p_true_hist_val_{suffix}.png", out_folder)
    data = [proba[y_true==z, z-1] for z in [1,2,3]]
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.violinplot(data, showmeans=True, showextrema=False)
    ax2.set_xticks([1,2,3]); ax2.set_xticklabels(["z=1","z=2","z=3"])
    ax2.set_title(f"p(true class) by true label — {model_name}")
    ax2.set_ylabel("p(z_true)")
    save_fig(fig2, f"p_true_violin_by_class_val_{suffix}.png", out_folder)

def export_eval_bundle(y_true, proba, preds, out_dir, verif_dir, suffix, model_name: str):
    labels = [1,2,3]
    cm = confusion_matrix(y_true, preds, labels=labels)
    write_df(pd.DataFrame(cm, index=[f"true_{z}" for z in labels],
                              columns=[f"pred_{z}" for z in labels]),
             f"confusion_matrix_val_{suffix}.csv", verif_dir)
    with open(os.path.join(verif_dir, f"classification_report_val_{suffix}.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, preds, labels=labels))
    plot_confusion(cm, [str(z) for z in labels], out_dir, f"confusion_matrix_val_{suffix}.png", model_name)
    plot_roc_pr(y_true, proba, out_dir, suffix, model_name)
    plot_calibration_and_brier(y_true, proba, out_dir, suffix, model_name)
    plot_prob_diagnostics(y_true, proba, out_dir, suffix, model_name)

def duplicate_as_legacy(from_suffix: str):
    mapping = [
        (f"confusion_matrix_val_{from_suffix}.png", "confusion_matrix_val.png"),
        (f"roc_ovr_val_{from_suffix}.png",          "roc_ovr_val.png"),
        (f"pr_ovr_val_{from_suffix}.png",           "pr_ovr_val.png"),
        (f"p_true_hist_val_{from_suffix}.png",      "p_true_hist_val.png"),
        (f"p_true_violin_by_class_val_{from_suffix}.png", "p_true_violin_by_class_val.png"),
    ]
    for src, dst in mapping:
        s, d = os.path.join(OUT_DIR, src), os.path.join(OUT_DIR, dst)
        if os.path.exists(s):
            shutil.copyfile(s, d)
            print(f"[COPY] {src} -> {dst}")

def plot_model_compare_basic(metrics_lgbm: dict=None, metrics_xgb: dict=None, metrics_ens: dict=None):
    """保留原来的简单柱状图"""
    labels, vals = [], []
    if metrics_lgbm:
        labels += ["LGBM val_acc", "LGBM val_f1"]
        vals   += [metrics_lgbm.get("val_acc",0), metrics_lgbm.get("val_f1",0)]
        if "val_f1_thresh" in metrics_lgbm:
            labels.append("LGBM val_f1_thresh"); vals.append(metrics_lgbm["val_f1_thresh"])
    if metrics_xgb:
        labels += ["XGB val_acc", "XGB val_f1"]
        vals   += [metrics_xgb.get("val_acc",0), metrics_xgb.get("val_f1",0)]
        if "val_f1_thresh" in metrics_xgb:
            labels.append("XGB val_f1_thresh"); vals.append(metrics_xgb["val_f1_thresh"])
    if metrics_ens:
        if "val_acc" in metrics_ens:
            labels.append("ENS val_acc"); vals.append(metrics_ens["val_acc"])
        if "val_f1" in metrics_ens:
            labels.append("ENS val_f1"); vals.append(metrics_ens["val_f1"])
        if "val_f1_thresh" in metrics_ens:
            labels.append("ENS val_f1_thresh"); vals.append(metrics_ens["val_f1_thresh"])

    if not labels: return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_title("Model performance comparison (validation)")
    ax.set_ylabel("Score")
    save_fig(fig, "model_perf_compare.png", OUT_DIR)

def plot_model_compare_enhanced(metrics_lgbm: dict, metrics_xgb: dict, metrics_ens: dict):
    """
    拉大差异的“增强对比图”：
    选取 6 个最能区分的指标（高=好），逐指标做 min-max 归一化后绘制 grouped bar。
    """
    if metrics_lgbm is None or metrics_xgb is None or metrics_ens is None:
        return

    rows = []
    for name, m in [("LGBM", metrics_lgbm), ("XGB", metrics_xgb), ("ENS", metrics_ens)]:
        rows.append({
            "model": name,
            "macro_auprc":       m.get("macro_auprc", 0.0),
            "min_auprc":         m.get("min_auprc", 0.0),
            "macro_auc":         m.get("macro_auc", 0.0),
            "one_minus_brier":   m.get("one_minus_brier", 0.0),
            "recall_z2":         m.get("recall_z2", 0.0),
            "recall_z3":         m.get("recall_z3", 0.0),
        })
    df = pd.DataFrame(rows).set_index("model")
    write_df(df.reset_index(), "model_perf_compare_enhanced_raw.csv", VERIF_DIR)

    def minmax(col):
        v = df[col].values
        rng = (v.max() - v.min())
        if rng <= 1e-9:
            return np.ones_like(v)*0.5
        return (v - v.min()) / rng

    norm = pd.DataFrame({c: minmax(c) for c in df.columns}, index=df.index)
    write_df(norm.reset_index(), "model_perf_compare_enhanced.csv", VERIF_DIR)

    fig, ax = plt.subplots(figsize=(12, 6))
    metrics = list(norm.columns)
    x = np.arange(len(metrics))
    w = 0.26
    ax.bar(x - w, norm.loc["LGBM"].values, width=w, label="LightGBM")
    ax.bar(x,      norm.loc["XGB"].values,  width=w, label="XGBoost")
    ax.bar(x + w,  norm.loc["ENS"].values,  width=w, label="Ensemble")

    ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Normalized score (higher = better)")
    ax.set_title("Enhanced model comparison — normalized per metric (validation)")
    ax.legend()
    save_fig(fig, "model_perf_compare_enhanced.png", OUT_DIR)


def plot_ensemble_tuning_trend(history, out_folder, verif_folder):
    if not history:
        return
    hist = pd.DataFrame(history)
    write_df(hist, "ensemble_tuning_trend.csv", verif_folder)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(hist["step"], hist["w1"], label="w_lgb (z=1)")
    ax1.plot(hist["step"], hist["w2"], label="w_lgb (z=2)")
    ax1.plot(hist["step"], hist["w3"], label="w_lgb (z=3)")
    ax1.set_xlabel("Search step")
    ax1.set_ylabel("w_lgb (class-wise)")
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(hist["step"], hist["macro_f1"], linestyle="--", alpha=0.7, label="macro-F1")
    ax2.set_ylabel("macro-F1")
    ax2.set_ylim(0.0, 1.0)

    fig.suptitle("Ensemble tuning trajectory (weights & performance)")
    fig.tight_layout()
    save_fig(fig, "ensemble_tuning_trend.png", out_folder)


# -------------------- 训练/评估主流程 --------------------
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

def self_check_preds(preds_all: pd.DataFrame, input_report: dict):
    out = {}
    out["preds_company_count"] = preds_all["company_id"].nunique()
    out["preds_by_z_star"] = preds_all["z_star"].value_counts().sort_index().to_dict()
    out["input_sentences_company_total"] = input_report.get("sentences_company_count_total", None)
    out["input_a_mij_company_total"]     = input_report.get("a_mij_company_count", None)
    save_json(out, "selfcheck_inputs_vs_preds.json", LOG_DIR)
    with open(os.path.join(LOG_DIR, "selfcheck_inputs_vs_preds.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=2))
    print("[SELF-CHECK][inputs vs preds]", out)
    return out


def main():
    print("[Paths]")
    print("  IN_DIR :", IN_DIR)
    print("  OUT_DIR:", OUT_DIR)
    print("  LOG_DIR:", LOG_DIR)
    print("  VERIF  :", VERIF_DIR)
    print("  A_MIJ  :", A_MIJ_CSV)
    print("  SENT   :", SENT_CSV)

    # 0) 自检输入
    input_report = self_check_inputs(A_MIJ_CSV, SENT_CSV)

    # 1) load
    a_mij = load_a_mij(A_MIJ_CSV)
    write_df(a_mij, "a_mij_clean.csv", LOG_DIR)
    write_df(a_mij, "a_mij_clean.csv", OUT_DIR)  # 给 attribution.py

    s_pool, s_m, y_df = load_sentences(SENT_CSV)
    write_df(s_pool, "s_ijz_pool.csv", LOG_DIR)
    write_df(s_m,    "s_m_ijz_agg.csv", LOG_DIR)
    write_df(y_df,   "labels_y.csv", LOG_DIR)

    # 2) f_ijz
    fijz = estimate_fijz(s_pool, alpha=ALPHA_SMOOTH, min_sent=MIN_SENT_FOR_F)
    write_df(fijz, "fijz_logratio.csv", LOG_DIR)
    write_df(fijz, "fijz_logratio.csv", OUT_DIR)  # 给 attribution.py

    # 3) features
    X, X_base, pri = make_company_features(a_mij, fijz)

    write_df(X_base.reset_index().rename(columns={"index":"company_id"}), "features_X_base.csv", LOG_DIR)
    write_df(pri.reset_index().rename(columns={"index":"company_id"}),     "features_prior.csv", LOG_DIR)
    write_df(X.reset_index().rename(columns={"index":"company_id"}),       "features_full.csv", LOG_DIR)

    # 同步到 OUT_DIR，供 attribution.py sanity / 对齐使用
    write_df(X_base.reset_index().rename(columns={"index":"company_id"}), "features_X_base.csv", OUT_DIR)

    # 解释层用未标准化特征（role|risk + prior_z*）
    X_lin = pd.concat([X_base, pri], axis=1).fillna(0.0)
    X_lin.index = X_lin.index.astype(str)

    # 4) split
    train_ids, val_ids = stratified_group_split(y_df, val_size=0.2, seed=RANDOM_SEED)
    save_json({"train_companies": train_ids, "val_companies": val_ids}, "split_meta.json", LOG_DIR)
    print(f"[SPLIT] train={len(train_ids)} companies, val={len(val_ids)} companies")

    metrics_summary = {}
    legacy_done = False

    # ===== LightGBM =====
    if HAS_LGBM:
        model_lgb, (y_tr, pred_tr, prob_tr), (y_va, pred_va, prob_va), metrics_lgb = \
            fit_lgbm_multiclass(X, y_df, train_ids, val_ids)

        df_tr = pd.DataFrame({
            "company_id": train_ids,
            "y_true": y_tr, "y_pred": pred_tr,
            "prob_z1": prob_tr[:,0], "prob_z2": prob_tr[:,1], "prob_z3": prob_tr[:,2]
        })
        write_df(df_tr, "preds_train_lgbm.csv", VERIF_DIR)
        df_va = pd.DataFrame({
            "company_id": val_ids,
            "y_true": y_va, "y_pred": pred_va,
            "prob_z1": prob_va[:,0], "prob_z2": prob_va[:,1], "prob_z3": prob_va[:,2]
        })
        write_df(df_va, "preds_val_lgbm.csv", VERIF_DIR)

        th_lgb, pred_va_th, f1_th_lgb = optimize_thresholds(y_va, prob_va)
        metrics_lgb["val_f1_thresh"] = float(f1_th_lgb)
        save_json({"best_thresholds": th_lgb, "val_macro_f1_thresh": f1_th_lgb}, "best_thresholds_lgbm.json", VERIF_DIR)

        metrics_lgb = enrich_discriminative_metrics(metrics_lgb, y_va, prob_va, pred_va_th)

        export_eval_bundle(y_va, prob_va, pred_va_th, OUT_DIR, VERIF_DIR, suffix="lgbm", model_name="LightGBM")
        duplicate_as_legacy("lgbm"); legacy_done = True

        metrics_summary["LGBM"] = metrics_lgb
        save_json(metrics_lgb, "metrics_lgbm.json", VERIF_DIR)
    else:
        print("[INFO] LightGBM 未安装，跳过 LGBM。")

    # ===== XGBoost =====
    if HAS_XGB:
        model_xgb, (y_tr_b, pred_tr_b, prob_tr_b), (y_va_b, pred_va_b, prob_va_b), metrics_xgb = \
            fit_xgb_multiclass(X, y_df, train_ids, val_ids)

        df_tr_b = pd.DataFrame({
            "company_id": train_ids,
            "y_true": y_tr_b, "y_pred": pred_tr_b,
            "prob_z1": prob_tr_b[:,0], "prob_z2": prob_tr_b[:,1], "prob_z3": prob_tr_b[:,2]
        })
        write_df(df_tr_b, "preds_train_xgb.csv", VERIF_DIR)
        df_va_b = pd.DataFrame({
            "company_id": val_ids,
            "y_true": y_va_b, "y_pred": pred_va_b,
            "prob_z1": prob_va_b[:,0], "prob_z2": prob_va_b[:,1], "prob_z3": prob_va_b[:,2]
        })
        write_df(df_va_b, "preds_val_xgb.csv", VERIF_DIR)

        th_xgb, pred_va_th_b, f1_th_xgb = optimize_thresholds(y_va_b, prob_va_b)
        metrics_xgb["val_f1_thresh"] = float(f1_th_xgb)
        save_json({"best_thresholds": th_xgb, "val_macro_f1_thresh": f1_th_xgb}, "best_thresholds_xgb.json", VERIF_DIR)

        metrics_xgb = enrich_discriminative_metrics(metrics_xgb, y_va_b, prob_va_b, pred_va_th_b)

        export_eval_bundle(y_va_b, prob_va_b, pred_va_th_b, OUT_DIR, VERIF_DIR, suffix="xgb", model_name="XGBoost")

        metrics_summary["XGB"] = metrics_xgb
        save_json(metrics_xgb, "metrics_xgb.json", VERIF_DIR)

        if not legacy_done:
            duplicate_as_legacy("xgb")
    else:
        print("[INFO] XGBoost 未安装，跳过 XGB。")

    # ===== Ensemble（两模型均可用） + 解释层 Surrogate LR =====
    metrics_ens = None
    preds_multinomial_written = False

    if ("LGBM" in metrics_summary) and ("XGB" in metrics_summary):
        # 1) val 上搜索按类权重 + 阈值
        w_best, th_best, pred_best, f1_best, P_ens_va, history = fast_search_blend_weights(
            y_true=y_va,
            proba_lgb=prob_va,
            proba_xgb=prob_va_b,
            weight_grid_by_class=BLEND_WEIGHT_GRID_BY_CLASS,
            thresh_grid=THRESH_GRID,
            strategy=BLEND_SELECT_STRATEGY
        )

        plot_ensemble_tuning_trend(history, OUT_DIR, VERIF_DIR)

        acc_nominal = accuracy_score(y_va, (P_ens_va.argmax(1) + 1))
        f1_nominal  = f1_score(y_va, (P_ens_va.argmax(1) + 1), average="macro")
        acc_thresh  = accuracy_score(y_va, pred_best)

        metrics_ens = {
            "best_w": w_best.tolist(),
            "val_acc": float(acc_nominal),
            "val_f1":  float(f1_nominal),
            "val_acc_thresh": float(acc_thresh),
            "val_f1_thresh": float(f1_best)
        }
        metrics_ens = enrich_discriminative_metrics(metrics_ens, y_va, P_ens_va, pred_best)

        save_json({
            "best_w": w_best,
            "best_thresholds": th_best,
            "val_macro_f1_thresh": f1_best,
            "val_acc_nominal": acc_nominal,
            "val_f1_nominal": f1_nominal,
            "val_acc_thresh": acc_thresh
        }, "metrics_ens.json", VERIF_DIR)

        df_va_ens = pd.DataFrame({
            "company_id": val_ids, "y_true": y_va, "y_pred": pred_best,
            "prob_z1": P_ens_va[:,0], "prob_z2": P_ens_va[:,1], "prob_z3": P_ens_va[:,2]
        })
        write_df(df_va_ens, "preds_val_ens.csv", VERIF_DIR)

        export_eval_bundle(y_va, P_ens_va, pred_best, OUT_DIR, VERIF_DIR, suffix="ens", model_name="Ensemble")

        # 2) 计算 train + val 的 Ensemble 概率（用于 surrogate）
        P_ens_tr = w_best[None, :] * prob_tr + (1.0 - w_best[None, :]) * prob_tr_b
        P_ens_all = np.vstack([P_ens_tr, P_ens_va])

        train_ids_str = [str(c) for c in train_ids]
        val_ids_str   = [str(c) for c in val_ids]
        companies_all = train_ids_str + val_ids_str

        z_star_ens = P_ens_all.argmax(axis=1) + 1  # Ensemble 的最终类别

        # 3) Surrogate multinomial LR: 拟合 Ensemble 的决策
        X_all_lin = X_lin.reindex(companies_all).fillna(0.0)
        y_hat = z_star_ens.astype(int)  # 1/2/3

        # class_weight 按 y_hat(1/2/3) 计算
        class_counts = pd.Series(y_hat).value_counts().to_dict()
        total = len(y_hat)
        cls_w = {int(c): total/(len(class_counts)*class_counts[c]) for c in class_counts}

        lr = LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            class_weight=cls_w
        )
        # !!! 关键修复：不做 y_hat-1
        lr.fit(X_all_lin.values, y_hat)

        # predict_proba 的列顺序由 lr.classes_ 决定，回填到固定的 z1/z2/z3
        prob_lr_raw = lr.predict_proba(X_all_lin.values)  # (N, n_classes_present)
        prob_all_lr = np.zeros((len(y_hat), 3), dtype=float)
        for j, cls in enumerate(lr.classes_):
            cls = int(cls)  # 1/2/3
            if 1 <= cls <= 3:
                prob_all_lr[:, cls-1] = prob_lr_raw[:, j]

        pred_all_lr = lr.predict(X_all_lin.values).astype(int)

        # 3.1) coef_multinomial_long.csv（按 lr.classes_ 对应 z）
        rows = []
        feat_names = X_all_lin.columns.tolist()
        for k, cls in enumerate(lr.classes_):
            cls = int(cls)
            coefs = lr.coef_[k]
            for feat, c in zip(feat_names, coefs):
                rows.append({"z_label": cls, "feature": str(feat), "coef": float(c)})
        coef_df = pd.DataFrame(rows)
        write_df(coef_df, "coef_multinomial_long.csv", OUT_DIR)

        # 3.2) preds_multinomial.csv（y_pred / z_star 用 Ensemble；概率用 surrogate）
        y_map_true = y_df.set_index("company_id")["y_true"].astype(int)
        y_true_all = y_map_true.reindex(companies_all).values

        preds_multi = pd.DataFrame({
            "company_id": companies_all,
            "y_true": y_true_all,
            "y_pred": z_star_ens,            # Ensemble 决策
            "prob_z1": prob_all_lr[:, 0],    # surrogate 概率
            "prob_z2": prob_all_lr[:, 1],
            "prob_z3": prob_all_lr[:, 2],
            "z_star":  z_star_ens
        })
        write_df(preds_multi, "preds_multinomial.csv", OUT_DIR)
        preds_multinomial_written = True

        # 3.3) surrogate 逼近 Ensemble 程度
        acc_match = accuracy_score(z_star_ens, pred_all_lr)
        save_json({"surrogate_vs_ensemble_acc": float(acc_match)},
                  "metrics_logit_surrogate.json", VERIF_DIR)

        self_check_preds(preds_multi, input_report)

    # ===== 模型对比图 =====
    plot_model_compare_basic(metrics_summary.get("LGBM"), metrics_summary.get("XGB"), metrics_ens)
    plot_model_compare_enhanced(metrics_summary.get("LGBM"), metrics_summary.get("XGB"), metrics_ens)

    # 汇总
    if metrics_ens is not None:
        metrics_summary["ENSEMBLE"] = metrics_ens
    save_json(metrics_summary, "metrics_summary.json", VERIF_DIR)

    # （可选兜底）若没有 Ensemble，但仍希望 attribution 可跑：输出 LGBM 的 preds_multinomial
    if (not preds_multinomial_written) and ("LGBM" in metrics_summary):
        print("[WARN] Ensemble 未生成，回退输出 LGBM preds_multinomial.csv（仅为保证流水线可跑）")
        preds_all_fb = pd.concat([df_tr, df_va], axis=0, ignore_index=True)
        preds_all_fb["z_star"] = preds_all_fb[["prob_z1","prob_z2","prob_z3"]].values.argmax(axis=1) + 1
        write_df(preds_all_fb, "preds_multinomial.csv", OUT_DIR)
        self_check_preds(preds_all_fb, input_report)

    print("\n[Done] ✓ logs→output/logs, verification→output/verification, figures→output/")
    print("         preds_multinomial.csv → output/  (默认使用 Ensemble→Surrogate 概率)")
    print("         coef_multinomial_long.csv → output/ (Ensemble surrogate LR 系数)")
    print("         model_perf_compare_enhanced.png → output/")
    print("         model_perf_compare.png → output/  (简版对照)")
    return


if __name__ == "__main__":
    main()
