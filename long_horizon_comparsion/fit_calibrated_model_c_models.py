"""Developmental early-warning sensitivity with an inner calibration cohort.

Unlike the threshold-free frozen primary AUC analysis, an operational warning
rule must reserve training companies to estimate the alarm threshold.  This
module applies that requirement symmetrically to A, B, and C on all 30 shared
RQ1 outer splits.  Its results are secondary and cannot overwrite the failed
full-training primary test.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight

from .build_coverage_aware_panel import (
    COVERAGE_TABLE_FILE,
    FIRM_BAND_PANEL_FILE,
)
from .config import FIXED_FPR, OUTPUT_DIR, RANDOM_SEED
from .fit_model_c_models import (
    LEARNERS,
    MODELS,
    _feature_sets,
    _load_rq1_splits,
    _predict,
    _prepare,
)
from .utils import write_json


MODEL_C_ROOT = OUTPUT_DIR / "model_c_primary"
PREDICTIONS_FILE = (
    MODEL_C_ROOT / "calibrated_predictions_30split.csv.gz"
)
RUN_FILE = MODEL_C_ROOT / "calibrated_model_run.json"
CALIBRATION_SHARE = 0.25


def _partition_training(
    training: pd.DataFrame,
    split_id: int,
    target_lead_q: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    firms = training[
        ["finance_company_id", "is_bankruptcy"]
    ].drop_duplicates("finance_company_id")
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=CALIBRATION_SHARE,
        random_state=(
            RANDOM_SEED
            + 1000 * int(split_id)
            + int(float(target_lead_q) * 10)
        ),
    )
    fit_index, calibration_index = next(
        splitter.split(
            firms["finance_company_id"], firms["is_bankruptcy"]
        )
    )
    fit_ids = set(
        firms.iloc[fit_index]["finance_company_id"].astype(str)
    )
    calibration_ids = set(
        firms.iloc[calibration_index]["finance_company_id"].astype(str)
    )
    return (
        training.loc[
            training["finance_company_id"].isin(fit_ids)
        ].copy(),
        training.loc[
            training["finance_company_id"].isin(calibration_ids)
        ].copy(),
    )


def _threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    """Return a conservative threshold with empirical calibration FPR <= target.

    With fewer than 20 calibration negatives a non-zero 5% empirical false
    positive rate is not attainable.  Moving just above the selected negative
    quantile implements a strict ``probability > quantile`` rule and therefore
    remains conservative in small calibration cohorts.
    """
    negatives = np.asarray(probability, dtype=float)[
        np.asarray(y_true, dtype=int) == 0
    ]
    if len(negatives) == 0:
        return float("inf")
    quantile = float(
        np.quantile(negatives, 1.0 - FIXED_FPR, method="higher")
    )
    return float(np.nextafter(quantile, np.inf))


def run_calibrated_model_c_models(
    rebuild: bool = False,
) -> tuple[pd.DataFrame, dict]:
    if PREDICTIONS_FILE.exists() and RUN_FILE.exists() and not rebuild:
        return (
            pd.read_csv(
                PREDICTIONS_FILE,
                compression="gzip",
                dtype={"finance_company_id": str},
            ),
            json.loads(RUN_FILE.read_text(encoding="utf-8")),
        )
    panel = pd.read_csv(
        FIRM_BAND_PANEL_FILE,
        compression="gzip",
        parse_dates=["call_date", "endpoint_date"],
        dtype={"finance_company_id": str},
    )
    coverage = pd.read_csv(COVERAGE_TABLE_FILE)
    stable = set(
        coverage.loc[
            coverage["prespecified_stable"].astype(bool)
            & coverage["empirically_stable"].astype(bool),
            "event_time_band",
        ].astype(str)
    )
    panel = panel.loc[
        panel["event_time_band"].astype(str).isin(stable)
    ].copy()
    splits = _load_rq1_splits()
    feature_sets = _feature_sets()
    rows: list[dict[str, object]] = []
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
        for band, band_data in panel.groupby(
            "event_time_band", observed=True, sort=False
        ):
            outer_training = band_data.loc[
                band_data["finance_company_id"].isin(train_ids)
            ].copy()
            validation = band_data.loc[
                band_data["finance_company_id"].isin(validation_ids)
            ].copy()
            if validation.empty:
                continue
            target = float(band_data["target_lead_q"].iloc[0])
            fit, calibration = _partition_training(
                outer_training, split_id, target
            )
            y_fit = fit["is_bankruptcy"].to_numpy(int)
            y_calibration = calibration["is_bankruptcy"].to_numpy(int)
            weights = compute_sample_weight("balanced", y_fit)
            weights = weights / weights.mean()
            for feature_set, columns in feature_sets.items():
                raw_fit, raw_cal, scaled_fit, scaled_cal = _prepare(
                    fit, calibration, columns
                )
                # Apply transformations fitted on the fit cohort to the
                # held-out outer validation cohort.  _prepare cannot do three
                # frames, so the transform is reconstructed explicitly below.
                from sklearn.impute import SimpleImputer
                from sklearn.preprocessing import StandardScaler

                imputer = SimpleImputer(
                    strategy="median", keep_empty_features=True
                )
                fit_raw = imputer.fit_transform(fit[columns])
                calibration_raw = imputer.transform(
                    calibration[columns]
                )
                validation_raw = imputer.transform(validation[columns])
                scaler = StandardScaler()
                fit_scaled = scaler.fit_transform(fit_raw)
                calibration_scaled = scaler.transform(calibration_raw)
                validation_scaled = scaler.transform(validation_raw)
                # The first _prepare call above is retained as an invariant
                # check that the shared preprocessing helper gives the same
                # fit/calibration matrices.
                if not (
                    np.allclose(raw_fit, fit_raw, equal_nan=True)
                    and np.allclose(raw_cal, calibration_raw, equal_nan=True)
                    and np.allclose(scaled_fit, fit_scaled, equal_nan=True)
                    and np.allclose(
                        scaled_cal, calibration_scaled, equal_nan=True
                    )
                ):
                    raise AssertionError("Preprocessing helper mismatch")
                for learner in LEARNERS:
                    seed = (
                        RANDOM_SEED
                        + 10_000 * int(split_id)
                        + int(target * 100)
                        + 100 * MODELS.index(feature_set)
                        + 10 * LEARNERS.index(learner)
                        + 13
                    )
                    calibration_probability = _predict(
                        learner,
                        fit_raw,
                        calibration_raw,
                        fit_scaled,
                        calibration_scaled,
                        y_fit,
                        weights,
                        seed,
                    )
                    validation_probability = _predict(
                        learner,
                        fit_raw,
                        validation_raw,
                        fit_scaled,
                        validation_scaled,
                        y_fit,
                        weights,
                        seed,
                    )
                    threshold = _threshold(
                        y_calibration, calibration_probability
                    )
                    calibration_scores = np.asarray(
                        calibration_probability,
                        dtype=np.float64,
                    )
                    calibration_negatives = (
                        y_calibration == 0
                    )
                    calibration_false_positive_rate = float(
                        np.mean(
                            calibration_scores[
                                calibration_negatives
                            ]
                            >= threshold
                        )
                    )
                    if (
                        calibration_false_positive_rate
                        > FIXED_FPR + 1e-12
                    ):
                        raise AssertionError(
                            "Calibration FPR exceeds target: "
                            f"split={split_id}, band={band}, "
                            f"model={feature_set}, learner={learner}, "
                            f"negatives={int(calibration_negatives.sum())}, "
                            f"threshold={threshold:.17g}, "
                            "max_negative="
                            f"{float(np.max(calibration_scores[calibration_negatives])):.17g}, "
                            f"fpr={calibration_false_positive_rate:.6f}"
                        )
                    for row, probability in zip(
                        validation.itertuples(index=False),
                        validation_probability,
                    ):
                        rows.append({
                            "split_id": int(split_id),
                            "event_time_band": str(band),
                            "target_lead_q": target,
                            "feature_set": feature_set,
                            "learner": learner,
                            "finance_company_id": str(
                                row.finance_company_id
                            ),
                            "is_bankruptcy": int(row.is_bankruptcy),
                            "y_prob": float(probability),
                            "threshold": float(threshold),
                            "alarm": int(
                                float(probability) >= threshold
                            ),
                            "calibration_negative_companies": int(
                                calibration_negatives.sum()
                            ),
                            "calibration_empirical_fpr": (
                                calibration_false_positive_rate
                            ),
                            "fit_companies": int(
                                fit["finance_company_id"].nunique()
                            ),
                            "calibration_companies": int(
                                calibration[
                                    "finance_company_id"
                                ].nunique()
                            ),
                        })
        print(
            f"calibrated Model C split {split_id}/30 complete",
            flush=True,
        )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(
        PREDICTIONS_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    run = {
        "status": "DEVELOPMENTAL_CALIBRATED_SENSITIVITY",
        "outer_splits": 30,
        "calibration_share": CALIBRATION_SHARE,
        "target_fpr": FIXED_FPR,
        "threshold_rule": (
            "Strictly above the higher empirical negative-score quantile; "
            "guarantees calibration empirical FPR <= target and is often "
            "zero when fewer than 20 calibration negatives are available."
        ),
        "models": list(MODELS),
        "learners": list(LEARNERS),
        "prediction_rows": int(len(predictions)),
        "primary_history_result_replaced": False,
    }
    write_json(run, RUN_FILE)
    return predictions, run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    predictions, run = run_calibrated_model_c_models(
        rebuild=args.rebuild
    )
    print(f"Saved {len(predictions):,} calibrated predictions")
    print(json.dumps(run, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
