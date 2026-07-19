# -*- coding: utf-8 -*-
"""Shared utilities for Model C conditional textual attribution.

The attribution implemented here is deliberately tied to the combined Model C
prediction function.  A group contribution is defined by a grouped
counterfactual probability difference

    Delta_G(m, z) = P_C(z | X_m) - P_C(z | X_m^(-G)),

where X_m^(-G) removes or neutralises one information group while retaining all
other Model C inputs.  Text-prior projections are always recomputed after a
textual counterfactual, using associations estimated from the training firms
only.  The resulting quantities are predictive attributions, not causal effects.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:  # pragma: no cover - environment dependent
    lgb = None
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover - environment dependent
    XGBClassifier = None
    HAS_XGB = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPARE_DIR = PROJECT_ROOT / "compare_prediction"
PREPARED_DIR = COMPARE_DIR / "output" / "prepared_inputs"
SPLIT_DIR = COMPARE_DIR / "output" / "splits"
DEFAULT_OUT_DIR = COMPARE_DIR / "output" / "explain"
MODEL_C_FILE = PREPARED_DIR / "model_c_comparison.csv"
SPLITS_FILE = SPLIT_DIR / "repeated_stratified_splits.csv"

CLASS_IDS = [1, 2, 3]
CLASS_NAMES = {
    1: "Type 1: Acquisition or merger",
    2: "Type 2: Bankruptcy",
    3: "Type 3: Liquidation",
}
RISK_ORDER = [
    "risk_uncertainty",
    "risk_legal",
    "risk_constraint",
    "risk_external",
]
RISK_LABELS = {
    "risk_uncertainty": "Uncertainty",
    "risk_legal": "Legal / regulatory",
    "risk_constraint": "Internal constraint",
    "risk_external": "External shock",
}
ROLE_ORDER = [
    "CEO", "Analyst", "CFO", "Operator", "IR", "President", "COO",
    "CTO", "Chair", "Head", "CIO", "VP", "SVP", "EVP",
]


@dataclass
class SplitData:
    """Prepared Model C matrices and fold-specific text-prior mapping."""

    split_id: int
    train_ids: List[str]
    val_ids: List[str]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    text_cols: List[str]
    fin_cols: List[str]
    prior_cols: List[str]
    feature_cols: List[str]
    role_to_cols: Dict[str, List[str]]
    risk_to_cols: Dict[str, List[str]]
    pair_to_col: Dict[Tuple[str, str], str]
    prior_map: pd.DataFrame
    role_present_baseline: Dict[str, np.ndarray]
    finance_baseline: pd.Series
    imputer: SimpleImputer
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray


@dataclass
class FittedPredictor:
    """A common prediction interface for LightGBM, XGBoost, or their ensemble."""

    learner: str
    lgb_model: object | None = None
    xgb_model: object | None = None
    ensemble_weights: np.ndarray | None = None

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.learner == "LightGBM":
            return _predict_proba_lgb(self.lgb_model, X)
        if self.learner == "XGBoost":
            return _predict_proba_xgb(self.xgb_model, X)
        if self.learner == "Ensemble":
            p_lgb = _predict_proba_lgb(self.lgb_model, X)
            p_xgb = _predict_proba_xgb(self.xgb_model, X)
            weights = np.asarray(self.ensemble_weights, dtype=float)
            out = weights[None, :] * p_lgb + (1.0 - weights[None, :]) * p_xgb
            return normalize_proba(out)
        raise ValueError(f"Unknown learner: {self.learner}")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def write_json(obj: Mapping, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(obj), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def load_inputs(model_c_file: Path = MODEL_C_FILE, splits_file: Path = SPLITS_FILE) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not model_c_file.exists():
        raise FileNotFoundError(f"Missing Model C table: {model_c_file}")
    if not splits_file.exists():
        raise FileNotFoundError(f"Missing repeated split table: {splits_file}")

    df = pd.read_csv(model_c_file)
    splits = pd.read_csv(splits_file)
    required_df = {"comparison_id", "outcome_z"}
    required_sp = {"comparison_id", "split_id", "split"}
    if not required_df.issubset(df.columns):
        raise ValueError(f"Model C table must contain {sorted(required_df)}")
    if not required_sp.issubset(splits.columns):
        raise ValueError(f"Split table must contain {sorted(required_sp)}")

    df["comparison_id"] = df["comparison_id"].astype(str)
    df["outcome_z"] = pd.to_numeric(df["outcome_z"], errors="raise").astype(int)
    splits["comparison_id"] = splits["comparison_id"].astype(str)
    splits["split_id"] = pd.to_numeric(splits["split_id"], errors="raise").astype(int)
    return df, splits


def parse_text_features(text_cols: Sequence[str]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], Dict[Tuple[str, str], str]]:
    role_to_cols: Dict[str, List[str]] = {}
    risk_to_cols: Dict[str, List[str]] = {}
    pair_to_col: Dict[Tuple[str, str], str] = {}
    prefix = "text__a__"
    for col in text_cols:
        if not col.startswith(prefix):
            continue
        tail = col[len(prefix):]
        if "__" not in tail:
            raise ValueError(f"Unexpected text feature name: {col}")
        role, risk = tail.rsplit("__", 1)
        role_to_cols.setdefault(role, []).append(col)
        risk_to_cols.setdefault(risk, []).append(col)
        pair_to_col[(role, risk)] = col

    for role, cols in role_to_cols.items():
        role_to_cols[role] = sorted(cols, key=lambda c: RISK_ORDER.index(c.rsplit("__", 1)[1]) if c.rsplit("__", 1)[1] in RISK_ORDER else 99)
    for risk, cols in risk_to_cols.items():
        risk_to_cols[risk] = sorted(cols)
    return role_to_cols, risk_to_cols, pair_to_col


def _numeric_zero(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    return df.loc[:, cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)


def estimate_prior_map(
    train_df: pd.DataFrame,
    text_cols: Sequence[str],
    outcome_col: str = "outcome_z",
    smoothing: float = 1e-6,
) -> pd.DataFrame:
    """Estimate f_ijz from training firms only.

    The output has text features as rows and fold_prior_z1..z3 as columns.
    """
    X = _numeric_zero(train_df, text_cols)
    y = pd.to_numeric(train_df[outcome_col], errors="raise").astype(int)
    mapping: Dict[str, np.ndarray] = {}
    for z in CLASS_IDS:
        inside = y == z
        if inside.sum() == 0 or (~inside).sum() == 0:
            f_vec = np.zeros(len(text_cols), dtype=float)
        else:
            mean_in = X.loc[inside].mean(axis=0).to_numpy(dtype=float)
            mean_out = X.loc[~inside].mean(axis=0).to_numpy(dtype=float)
            f_vec = np.log((mean_in + smoothing) / (mean_out + smoothing))
        mapping[f"fold_prior_z{z}"] = f_vec
    return pd.DataFrame(mapping, index=list(text_cols))


def apply_prior_map(df: pd.DataFrame, text_cols: Sequence[str], prior_map: pd.DataFrame) -> pd.DataFrame:
    X = _numeric_zero(df, text_cols)
    values = X.to_numpy(dtype=float) @ prior_map.loc[list(text_cols)].to_numpy(dtype=float)
    return pd.DataFrame(values, index=df.index, columns=prior_map.columns)


def _role_present_baselines(train_df: pd.DataFrame, role_to_cols: Mapping[str, Sequence[str]]) -> Dict[str, np.ndarray]:
    baselines: Dict[str, np.ndarray] = {}
    for role, cols in role_to_cols.items():
        x = _numeric_zero(train_df, cols)
        present = x.sum(axis=1) > 1e-12
        if present.any():
            b = x.loc[present].mean(axis=0).to_numpy(dtype=float)
            total = b.sum()
            if total > 0:
                b = b / total
            else:
                b = np.repeat(1.0 / max(len(cols), 1), len(cols))
        else:
            b = np.repeat(1.0 / max(len(cols), 1), len(cols))
        baselines[role] = b
    return baselines


def prepare_split_data(df: pd.DataFrame, splits: pd.DataFrame, split_id: int) -> SplitData:
    split_rows = splits[splits["split_id"] == int(split_id)]
    train_ids = split_rows.loc[split_rows["split"] == "train", "comparison_id"].astype(str).tolist()
    val_ids = split_rows.loc[split_rows["split"] == "val", "comparison_id"].astype(str).tolist()
    if not train_ids or not val_ids:
        raise ValueError(f"Split {split_id} lacks train or validation rows")

    indexed = df.set_index("comparison_id", drop=False)
    train_df = indexed.loc[train_ids].copy()
    val_df = indexed.loc[val_ids].copy()
    text_cols = sorted([c for c in df.columns if c.startswith("text__a__")])
    fin_cols = sorted([c for c in df.columns if c.startswith("fin__")])
    role_to_cols, risk_to_cols, pair_to_col = parse_text_features(text_cols)

    prior_map = estimate_prior_map(train_df, text_cols)
    train_prior = apply_prior_map(train_df, text_cols, prior_map)
    val_prior = apply_prior_map(val_df, text_cols, prior_map)
    prior_cols = list(prior_map.columns)
    for col in prior_cols:
        train_df[col] = train_prior[col].to_numpy()
        val_df[col] = val_prior[col].to_numpy()

    feature_cols = text_cols + prior_cols + fin_cols
    train_raw = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    val_raw = val_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_train_arr = imputer.fit_transform(train_raw)
    X_val_arr = imputer.transform(val_raw)
    X_train = pd.DataFrame(X_train_arr, index=train_ids, columns=feature_cols)
    X_val = pd.DataFrame(X_val_arr, index=val_ids, columns=feature_cols)

    finance_baseline = train_raw[fin_cols].median(axis=0) if fin_cols else pd.Series(dtype=float)
    return SplitData(
        split_id=int(split_id),
        train_ids=train_ids,
        val_ids=val_ids,
        train_df=train_df,
        val_df=val_df,
        text_cols=text_cols,
        fin_cols=fin_cols,
        prior_cols=prior_cols,
        feature_cols=feature_cols,
        role_to_cols=role_to_cols,
        risk_to_cols=risk_to_cols,
        pair_to_col=pair_to_col,
        prior_map=prior_map,
        role_present_baseline=_role_present_baselines(train_df, role_to_cols),
        finance_baseline=finance_baseline,
        imputer=imputer,
        X_train=X_train,
        X_val=X_val,
        y_train=train_df["outcome_z"].astype(int).to_numpy(),
        y_val=val_df["outcome_z"].astype(int).to_numpy(),
    )


def transform_raw(split: SplitData, cf_df: pd.DataFrame) -> pd.DataFrame:
    """Transform a counterfactual validation table with the split imputer."""
    raw = cf_df[split.feature_cols].apply(pd.to_numeric, errors="coerce")
    arr = split.imputer.transform(raw)
    return pd.DataFrame(arr, index=cf_df.index, columns=split.feature_cols)


def recompute_priors_inplace(split: SplitData, df: pd.DataFrame) -> None:
    priors = apply_prior_map(df, split.text_cols, split.prior_map)
    for col in split.prior_cols:
        df[col] = priors[col].to_numpy()


def make_text_block_counterfactual(split: SplitData) -> pd.DataFrame:
    cf = split.val_df.copy()
    cf.loc[:, split.text_cols] = 0.0
    recompute_priors_inplace(split, cf)
    return transform_raw(split, cf)


def make_finance_block_counterfactual(split: SplitData) -> pd.DataFrame:
    cf = split.val_df.copy()
    for col in split.fin_cols:
        cf[col] = float(split.finance_baseline.get(col, 0.0))
    return transform_raw(split, cf)


def make_role_counterfactual(split: SplitData, role: str) -> pd.DataFrame:
    """Remove one speaker role by setting its four role-risk shares to zero."""
    if role not in split.role_to_cols:
        raise KeyError(f"Unknown role: {role}")
    cf = split.val_df.copy()
    cf.loc[:, split.role_to_cols[role]] = 0.0
    recompute_priors_inplace(split, cf)
    return transform_raw(split, cf)


def _remove_component_and_renormalize(
    frame: pd.DataFrame,
    cols: Sequence[str],
    removed_col: str,
    fallback: np.ndarray,
    eps: float = 1e-12,
) -> None:
    """Remove one component of a role composition and preserve its total mass."""
    x = _numeric_zero(frame, cols).to_numpy(dtype=float)
    j = list(cols).index(removed_col)
    totals = x.sum(axis=1)
    remaining = x.copy()
    remaining[:, j] = 0.0
    rem_sum = remaining.sum(axis=1)

    # Standard case: distribute the original total over the observed remaining mix.
    valid = rem_sum > eps
    remaining[valid] *= (totals[valid] / rem_sum[valid])[:, None]

    # Degenerate case: the removed theme held all mass. Use the training role mix
    # over the other themes, while retaining zero total for an absent role.
    deg = (~valid) & (totals > eps)
    if deg.any():
        fb = np.asarray(fallback, dtype=float).copy()
        fb[j] = 0.0
        if fb.sum() <= eps:
            fb = np.ones(len(cols), dtype=float)
            fb[j] = 0.0
        fb = fb / fb.sum()
        remaining[deg] = totals[deg, None] * fb[None, :]

    remaining[:, j] = 0.0
    frame.loc[:, list(cols)] = remaining


def make_risk_counterfactual(split: SplitData, risk: str) -> pd.DataFrame:
    """Remove a risk theme from every role and renormalise each role composition."""
    if risk not in split.risk_to_cols:
        raise KeyError(f"Unknown risk theme: {risk}")
    cf = split.val_df.copy()
    for role, cols in split.role_to_cols.items():
        target = split.pair_to_col.get((role, risk))
        if target is None:
            continue
        _remove_component_and_renormalize(
            cf,
            cols=cols,
            removed_col=target,
            fallback=split.role_present_baseline[role],
        )
    recompute_priors_inplace(split, cf)
    return transform_raw(split, cf)


def make_pair_counterfactual(split: SplitData, role: str, risk: str) -> pd.DataFrame:
    """Remove one role-risk cell and renormalise the remaining themes for that role."""
    target = split.pair_to_col.get((role, risk))
    if target is None:
        raise KeyError(f"Unknown role-risk pair: {(role, risk)}")
    cf = split.val_df.copy()
    _remove_component_and_renormalize(
        cf,
        cols=split.role_to_cols[role],
        removed_col=target,
        fallback=split.role_present_baseline[role],
    )
    recompute_priors_inplace(split, cf)
    return transform_raw(split, cf)


def normalize_proba(proba: np.ndarray) -> np.ndarray:
    p = np.asarray(proba, dtype=float)
    p = np.clip(p, 0.0, np.inf)
    row_sum = p.sum(axis=1, keepdims=True)
    row_sum[row_sum <= 0] = 1.0
    return p / row_sum


def _fit_lgb(X: pd.DataFrame | np.ndarray, y: np.ndarray, seed: int):
    if not HAS_LGBM:
        raise ImportError("lightgbm is required for this learner")
    y0 = np.asarray(y, dtype=int) - 1
    weights = compute_sample_weight(class_weight="balanced", y=y)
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
    model.fit(X, y0, sample_weight=weights)
    return model


def _fit_xgb(X: pd.DataFrame | np.ndarray, y: np.ndarray, seed: int):
    if not HAS_XGB:
        raise ImportError("xgboost is required for this learner")
    y0 = np.asarray(y, dtype=int) - 1
    weights = compute_sample_weight(class_weight="balanced", y=y)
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
    model.fit(X, y0, sample_weight=weights)
    return model


def _align_zero_based_proba(proba: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    out = np.zeros((len(proba), 3), dtype=float)
    for j, cls in enumerate(classes):
        idx = int(cls)
        if 0 <= idx <= 2:
            out[:, idx] = proba[:, j]
    return normalize_proba(out)


def _predict_proba_lgb(model, X) -> np.ndarray:
    p = model.predict_proba(X)
    return _align_zero_based_proba(p, model.classes_)


def _predict_proba_xgb(model, X) -> np.ndarray:
    p = model.predict_proba(X)
    return _align_zero_based_proba(p, model.classes_)


def select_ensemble_weights(
    y_true: np.ndarray,
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    if grid is None:
        grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float)
    weights: List[float] = []
    for z in CLASS_IDS:
        target = (np.asarray(y_true) == z).astype(int)
        best_w, best_ap = 0.5, -np.inf
        for w in grid:
            p = w * p_lgb[:, z - 1] + (1.0 - w) * p_xgb[:, z - 1]
            try:
                ap = float(average_precision_score(target, p))
            except Exception:
                ap = -np.inf
            if ap > best_ap + 1e-12:
                best_w, best_ap = float(w), ap
        weights.append(best_w)
    return np.asarray(weights, dtype=float)


def inner_cv_ensemble_weights(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
    n_splits: int = 3,
) -> np.ndarray:
    """Choose ensemble weights using training-only out-of-fold predictions."""
    y = np.asarray(y, dtype=int)
    min_class = int(pd.Series(y).value_counts().min())
    n_splits = max(2, min(int(n_splits), min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_lgb = np.zeros((len(y), 3), dtype=float)
    p_xgb = np.zeros((len(y), 3), dtype=float)
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        lgb_model = _fit_lgb(X.iloc[tr], y[tr], seed + 101 * fold)
        xgb_model = _fit_xgb(X.iloc[tr], y[tr], seed + 211 * fold)
        p_lgb[va] = _predict_proba_lgb(lgb_model, X.iloc[va])
        p_xgb[va] = _predict_proba_xgb(xgb_model, X.iloc[va])
    return select_ensemble_weights(y, p_lgb, p_xgb)


def fit_predictor(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    learner: str = "Ensemble",
    seed: int = 42,
    inner_folds: int = 3,
) -> FittedPredictor:
    learner = str(learner)
    if learner == "LightGBM":
        return FittedPredictor(learner=learner, lgb_model=_fit_lgb(X_train, y_train, seed))
    if learner == "XGBoost":
        return FittedPredictor(learner=learner, xgb_model=_fit_xgb(X_train, y_train, seed))
    if learner == "Ensemble":
        if not (HAS_LGBM and HAS_XGB):
            raise ImportError("Ensemble attribution requires both lightgbm and xgboost")
        weights = inner_cv_ensemble_weights(X_train, y_train, seed=seed, n_splits=inner_folds)
        return FittedPredictor(
            learner=learner,
            lgb_model=_fit_lgb(X_train, y_train, seed + 17),
            xgb_model=_fit_xgb(X_train, y_train, seed + 29),
            ensemble_weights=weights,
        )
    raise ValueError("learner must be one of: Ensemble, LightGBM, XGBoost")


def wilson_interval(count: int, total: int, z_value: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return np.nan, np.nan
    p = count / total
    den = 1.0 + z_value * z_value / total
    center = (p + z_value * z_value / (2.0 * total)) / den
    half = z_value * math.sqrt((p * (1.0 - p) / total) + z_value * z_value / (4.0 * total * total)) / den
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_mean_ci(values: Sequence[float], seed: int = 42, n_boot: int = 2000) -> Tuple[float, float, float]:
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if len(x) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(int(n_boot), len(x)))
    boot = x[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return mean, float(lo), float(hi)
