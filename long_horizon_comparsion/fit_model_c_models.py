"""Fit the active 30-split dynamic Model A/B/C comparison.

This module is intentionally limited to base-model estimation.  It reuses the
shared RQ1 company splits, keeps every company wholly held out, applies
fold-local preprocessing, and treats Models A, B, and C symmetrically.  The
learner-consensus rule and paired inference live in
``evaluate_model_c_advantage``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .build_coverage_aware_panel import (
    COVERAGE_ROOT,
    COVERAGE_TABLE_FILE,
    FIRM_BAND_PANEL_FILE,
    build_coverage_aware_panel,
)
from .config import OUTPUT_DIR, PROJECT_ROOT, RANDOM_SEED, ensure_dirs
from .utils import write_json


RQ1_SPLITS_FILE = (
    PROJECT_ROOT
    / "compare_prediction"
    / "output"
    / "splits"
    / "repeated_stratified_splits.csv"
)
FEATURE_METADATA_FILE = COVERAGE_ROOT / "feature_sets.json"
MODEL_C_ROOT = OUTPUT_DIR / "model_c_primary"
PREDICTIONS_FILE = MODEL_C_ROOT / "base_predictions_30split.csv.gz"
METRICS_FILE = MODEL_C_ROOT / "base_metrics_by_split.csv"
RUN_FILE = MODEL_C_ROOT / "base_model_run.json"

MODELS = ("Model_A", "Model_B", "Model_C")
LEARNERS = ("Logistic", "LightGBM", "XGBoost")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cached_run() -> dict[str, object] | None:
    """Return cached run metadata only when every frozen input still matches."""
    required_outputs = (PREDICTIONS_FILE, METRICS_FILE, RUN_FILE)
    required_inputs = {
        "panel": FIRM_BAND_PANEL_FILE,
        "feature_metadata": FEATURE_METADATA_FILE,
        "rq1_splits": RQ1_SPLITS_FILE,
    }
    if (
        not all(path.exists() for path in required_outputs)
        or not all(path.exists() for path in required_inputs.values())
    ):
        return None
    try:
        run = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    recorded_inputs = run.get("inputs")
    if not isinstance(recorded_inputs, dict):
        return None
    for name, path in required_inputs.items():
        if recorded_inputs.get(f"{name}_sha256") != _sha256(path):
            return None
    if (
        run.get("shared_rq1_splits") != 30
        or run.get("models") != list(MODELS)
        or run.get("learners") != list(LEARNERS)
    ):
        return None
    return run


def _feature_sets() -> dict[str, list[str]]:
    metadata = json.loads(
        FEATURE_METADATA_FILE.read_text(encoding="utf-8")
    )
    finance = (
        list(metadata["financial_current_features"])
        + list(metadata["financial_history_features"])
    )
    text = (
        list(metadata["text_current_features"])
        + list(metadata["text_history_features"])
    )
    if len(finance) != len(set(finance)):
        raise AssertionError("Duplicate Model A feature names")
    if len(text) != len(set(text)):
        raise AssertionError("Duplicate Model B feature names")
    overlap = sorted(set(finance) & set(text))
    if overlap:
        raise AssertionError(f"A/B feature names overlap: {overlap}")
    return {
        "Model_A": finance,
        "Model_B": text,
        "Model_C": [*finance, *text],
    }


def _load_rq1_splits() -> pd.DataFrame:
    split = pd.read_csv(RQ1_SPLITS_FILE, dtype=str)
    required = {"split_id", "split", "comparison_id"}
    if not required <= set(split.columns):
        raise ValueError(
            f"RQ1 split file lacks {sorted(required - set(split.columns))}"
        )
    split["finance_company_id"] = (
        split["comparison_id"].str.split("::").str[1]
    )
    split["split_id"] = pd.to_numeric(
        split["split_id"], errors="raise"
    ).astype(int)
    if split["split_id"].nunique() != 30:
        raise AssertionError("The active RQ2 must reuse all 30 RQ1 splits")
    if not set(split["split"]).issubset({"train", "val"}):
        raise AssertionError("RQ1 split labels must be train/val")
    if split.duplicated(["split_id", "finance_company_id"]).any():
        raise AssertionError("A firm appears twice within an RQ1 split")
    if split["finance_company_id"].isna().any():
        raise AssertionError("Could not parse a finance company ID")
    return split


def _prepare(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_raw = imputer.fit_transform(training[columns])
    validation_raw = imputer.transform(validation[columns])
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    validation_scaled = scaler.transform(validation_raw)
    return train_raw, validation_raw, train_scaled, validation_scaled


def _predict(
    learner: str,
    train_raw: np.ndarray,
    validation_raw: np.ndarray,
    train_scaled: np.ndarray,
    validation_scaled: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    seed: int,
) -> np.ndarray:
    if learner == "Logistic":
        model = LogisticRegression(
            C=0.5,
            penalty="l2",
            solver="liblinear",
            max_iter=3000,
            random_state=seed,
        )
        model.fit(
            train_scaled, y_train, sample_weight=sample_weight
        )
        return model.predict_proba(validation_scaled)[:, 1]
    if learner == "LightGBM":
        model = LGBMClassifier(
            objective="binary",
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=7,
            max_depth=3,
            min_child_samples=8,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            verbosity=-1,
            random_state=seed,
            n_jobs=1,
        )
    elif learner == "XGBoost":
        model = XGBClassifier(
            objective="binary:logistic",
            n_estimators=120,
            learning_rate=0.04,
            max_depth=2,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.2,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
    else:
        raise ValueError(f"Unknown learner: {learner}")
    model.fit(train_raw, y_train, sample_weight=sample_weight)
    return model.predict_proba(validation_raw)[:, 1]


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(np.unique(y)) < 2:
        return {"roc_auc": np.nan, "pr_auc": np.nan}
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def run_model_c_models(
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit all base models and save held-out predictions."""
    ensure_dirs()
    MODEL_C_ROOT.mkdir(parents=True, exist_ok=True)
    cached_run = None if rebuild else _cached_run()
    if cached_run is not None:
        return (
            pd.read_csv(METRICS_FILE),
            pd.read_csv(
                PREDICTIONS_FILE,
                compression="gzip",
                dtype={"finance_company_id": str},
            ),
            cached_run,
        )

    if (
        not FIRM_BAND_PANEL_FILE.exists()
        or not FEATURE_METADATA_FILE.exists()
        or not COVERAGE_TABLE_FILE.exists()
    ):
        # A partial cached panel is not a valid build.  Reconstruct all panel
        # artifacts so feature metadata and coverage selection cannot silently
        # drift apart.
        build_coverage_aware_panel(rebuild=True)
    panel = pd.read_csv(
        FIRM_BAND_PANEL_FILE,
        compression="gzip",
        parse_dates=["call_date", "endpoint_date"],
        dtype={"finance_company_id": str},
    )
    coverage = pd.read_csv(COVERAGE_TABLE_FILE)
    stable_bands = set(
        coverage.loc[
            coverage["prespecified_stable"].astype(bool)
            & coverage["empirically_stable"].astype(bool),
            "event_time_band",
        ].astype(str)
    )
    panel = panel.loc[
        panel["event_time_band"].astype(str).isin(stable_bands)
    ].copy()
    if panel.duplicated(
        ["finance_company_id", "event_time_band"]
    ).any():
        raise AssertionError("The active panel requires one firm-band row")
    if panel["call_date"].ge(panel["endpoint_date"]).any():
        raise AssertionError("Post-endpoint information reached the panel")

    splits = _load_rq1_splits()
    feature_sets = _feature_sets()
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for split_id in sorted(splits["split_id"].unique()):
        train_ids = set(
            splits.loc[
                splits["split_id"].eq(split_id)
                & splits["split"].eq("train"),
                "finance_company_id",
            ].astype(str)
        )
        validation_ids = set(
            splits.loc[
                splits["split_id"].eq(split_id)
                & splits["split"].eq("val"),
                "finance_company_id",
            ].astype(str)
        )
        if train_ids & validation_ids:
            raise AssertionError(f"Company leakage in split {split_id}")

        for band, band_data in panel.groupby(
            "event_time_band", observed=True, sort=False
        ):
            training = band_data.loc[
                band_data["finance_company_id"].isin(train_ids)
            ].copy()
            validation = band_data.loc[
                band_data["finance_company_id"].isin(validation_ids)
            ].copy()
            if training["is_bankruptcy"].nunique() < 2:
                raise AssertionError(
                    f"Training split {split_id}/{band} lacks an outcome class"
                )
            if validation.empty:
                continue
            y_train = training["is_bankruptcy"].to_numpy(int)
            weights = compute_sample_weight("balanced", y_train)
            weights = weights / weights.mean()

            for feature_set, columns in feature_sets.items():
                (
                    train_raw,
                    validation_raw,
                    train_scaled,
                    validation_scaled,
                ) = _prepare(training, validation, columns)
                for learner in LEARNERS:
                    seed = (
                        RANDOM_SEED
                        + 10_000 * int(split_id)
                        + int(
                            float(
                                band_data["target_lead_q"].iloc[0]
                            )
                            * 100
                        )
                        + 100 * MODELS.index(feature_set)
                        + 10 * LEARNERS.index(learner)
                    )
                    probability = _predict(
                        learner=learner,
                        train_raw=train_raw,
                        validation_raw=validation_raw,
                        train_scaled=train_scaled,
                        validation_scaled=validation_scaled,
                        y_train=y_train,
                        sample_weight=weights,
                        seed=seed,
                    )
                    record: dict[str, object] = {
                        "split_id": int(split_id),
                        "event_time_band": str(band),
                        "target_lead_q": float(
                            band_data["target_lead_q"].iloc[0]
                        ),
                        "feature_set": feature_set,
                        "learner": learner,
                        "train_companies": int(
                            training["finance_company_id"].nunique()
                        ),
                        "validation_companies": int(
                            validation["finance_company_id"].nunique()
                        ),
                        "train_positive": int(y_train.sum()),
                        "validation_positive": int(
                            validation["is_bankruptcy"].sum()
                        ),
                    }
                    record.update(
                        _metrics(
                            validation["is_bankruptcy"].to_numpy(int),
                            probability,
                        )
                    )
                    metric_rows.append(record)
                    for row, score in zip(
                        validation.itertuples(index=False), probability
                    ):
                        prediction_rows.append({
                            "split_id": int(split_id),
                            "event_time_band": str(band),
                            "target_lead_q": float(row.target_lead_q),
                            "feature_set": feature_set,
                            "learner": learner,
                            "finance_company_id": str(
                                row.finance_company_id
                            ),
                            "text_company_id": str(row.text_company_id),
                            "call_id": str(row.call_id),
                            "call_date": row.call_date,
                            "endpoint_date": row.endpoint_date,
                            "event_date_source": str(
                                row.event_date_source
                            ),
                            "quarters_to_endpoint": float(
                                row.quarters_to_endpoint
                            ),
                            "is_bankruptcy": int(row.is_bankruptcy),
                            "y_prob": float(score),
                        })
        print(
            f"active Model C outer split {split_id}/30 complete",
            flush=True,
        )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        raise RuntimeError("No held-out predictions were generated")
    if predictions.duplicated(
        [
            "split_id",
            "event_time_band",
            "feature_set",
            "learner",
            "finance_company_id",
        ]
    ).any():
        raise AssertionError("Duplicate active RQ2 prediction rows")
    metrics.to_csv(METRICS_FILE, index=False, encoding="utf-8-sig")
    predictions.to_csv(
        PREDICTIONS_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    run: dict[str, object] = {
        "analysis": "active_rq2_model_c_base_models",
        "shared_rq1_splits": 30,
        "training_rule": (
            "Full outer-training band subset; no inner calibration holdout "
            "because ROC AUC is the primary threshold-free estimand."
        ),
        "models": list(MODELS),
        "learners": list(LEARNERS),
        "stable_bands": sorted(stable_bands),
        "feature_counts": {
            key: len(value) for key, value in feature_sets.items()
        },
        "panel_rows": int(len(panel)),
        "panel_companies": int(
            panel["finance_company_id"].nunique()
        ),
        "prediction_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "elapsed_seconds": float(elapsed),
        "inputs": {
            "panel": str(FIRM_BAND_PANEL_FILE),
            "panel_sha256": _sha256(FIRM_BAND_PANEL_FILE),
            "feature_metadata": str(FEATURE_METADATA_FILE),
            "feature_metadata_sha256": _sha256(
                FEATURE_METADATA_FILE
            ),
            "rq1_splits": str(RQ1_SPLITS_FILE),
            "rq1_splits_sha256": _sha256(RQ1_SPLITS_FILE),
        },
        "fold_local_preprocessing": True,
        "outcome_used_in_feature_construction": False,
    }
    write_json(run, RUN_FILE)
    return metrics, predictions, run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    metrics, predictions, run = run_model_c_models(
        rebuild=args.rebuild
    )
    print(
        f"Saved {len(predictions):,} held-out predictions and "
        f"{len(metrics):,} metric rows"
    )
    print(json.dumps(run, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
