"""Locked secondary Model C analyses.

The primary history-block analysis is never replaced by this module.  It fits
the prespecified current-only information sets on the same 30 shared company
splits and evaluates transparent early, late, and hybrid Model C variants as
developmental sensitivities.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from .build_coverage_aware_panel import (
    COVERAGE_ROOT,
    COVERAGE_TABLE_FILE,
    FIRM_BAND_PANEL_FILE,
)
from .config import OUTPUT_DIR, RANDOM_SEED
from .evaluate_model_c_advantage import (
    BOOTSTRAP_CHUNK,
    LEARNERS,
    PRIMARY_BAND,
    PRIMARY_TARGET_Q,
    _paired_permutation_p,
)
from .fit_model_c_models import (
    MODELS,
    _load_rq1_splits,
    _metrics,
    _predict,
    _prepare,
)
from .utils import write_json


MODEL_C_ROOT = OUTPUT_DIR / "model_c_primary"
CURRENT_PREDICTIONS_FILE = (
    MODEL_C_ROOT / "current_only_predictions_30split.csv.gz"
)
SENSITIVITY_TABLE_FILE = (
    MODEL_C_ROOT / "tables" / "model_c_sensitivity_results.csv"
)
SENSITIVITY_LEARNER_TABLE_FILE = (
    MODEL_C_ROOT / "tables"
    / "model_c_sensitivity_results_by_learner.csv"
)
SENSITIVITY_INFERENCE_FILE = (
    MODEL_C_ROOT / "tables" / "model_c_sensitivity_inference.csv"
)
SENSITIVITY_CONCLUSION_FILE = (
    MODEL_C_ROOT / "model_c_sensitivity_conclusion.json"
)
FEATURE_METADATA_FILE = COVERAGE_ROOT / "feature_sets.json"
BOOTSTRAP_ITERATIONS = 20_000


def _current_feature_sets() -> dict[str, list[str]]:
    metadata = json.loads(
        FEATURE_METADATA_FILE.read_text(encoding="utf-8")
    )
    finance = list(metadata["financial_current_features"])
    text = list(metadata["text_current_features"])
    return {
        "Model_A": finance,
        "Model_B": text,
        "Model_C": [*finance, *text],
    }


def _fit_current_predictions(rebuild: bool) -> pd.DataFrame:
    if CURRENT_PREDICTIONS_FILE.exists() and not rebuild:
        return pd.read_csv(
            CURRENT_PREDICTIONS_FILE,
            compression="gzip",
            dtype={"finance_company_id": str},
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
    split = _load_rq1_splits()
    feature_sets = _current_feature_sets()
    rows: list[dict[str, object]] = []
    for split_id in sorted(split["split_id"].unique()):
        train_ids = set(
            split.loc[
                split["split_id"].eq(split_id)
                & split["split"].eq("train"),
                "finance_company_id",
            ].astype(str)
        )
        validation_ids = set(
            split.loc[
                split["split_id"].eq(split_id)
                & split["split"].eq("val"),
                "finance_company_id",
            ].astype(str)
        )
        for band, band_data in panel.groupby(
            "event_time_band", observed=True, sort=False
        ):
            training = band_data.loc[
                band_data["finance_company_id"].isin(train_ids)
            ]
            validation = band_data.loc[
                band_data["finance_company_id"].isin(validation_ids)
            ]
            if validation.empty:
                continue
            y_train = training["is_bankruptcy"].to_numpy(int)
            weights = compute_sample_weight("balanced", y_train)
            weights = weights / weights.mean()
            for model, columns in feature_sets.items():
                raw_train, raw_val, scaled_train, scaled_val = _prepare(
                    training, validation, columns
                )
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
                        + 100 * MODELS.index(model)
                        + 10 * LEARNERS.index(learner)
                        + 7
                    )
                    probability = _predict(
                        learner,
                        raw_train,
                        raw_val,
                        scaled_train,
                        scaled_val,
                        y_train,
                        weights,
                        seed,
                    )
                    for row, score in zip(
                        validation.itertuples(index=False), probability
                    ):
                        rows.append({
                            "split_id": int(split_id),
                            "event_time_band": str(band),
                            "target_lead_q": float(row.target_lead_q),
                            "feature_set": model,
                            "learner": learner,
                            "finance_company_id": str(
                                row.finance_company_id
                            ),
                            "is_bankruptcy": int(row.is_bankruptcy),
                            "y_prob": float(score),
                        })
        print(
            f"current-only sensitivity split {split_id}/30 complete",
            flush=True,
        )
    output = pd.DataFrame(rows)
    output.to_csv(
        CURRENT_PREDICTIONS_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    return output


def _consensus_variants(predictions: pd.DataFrame) -> pd.DataFrame:
    learner = predictions.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    )["y_prob"].mean()
    learner["risk_rank"] = learner.groupby(
        ["event_time_band", "feature_set", "learner"]
    )["y_prob"].rank(method="average", pct=True)
    model = learner.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    )["risk_rank"].mean()
    pivot = model.pivot(
        index=[
            "event_time_band",
            "target_lead_q",
            "finance_company_id",
            "is_bankruptcy",
        ],
        columns="feature_set",
        values="risk_rank",
    ).reset_index()
    pivot["Model_C_Late"] = 0.5 * (
        pivot["Model_A"] + pivot["Model_B"]
    )
    pivot["Model_C_Hybrid"] = 0.5 * (
        pivot["Model_C"] + pivot["Model_C_Late"]
    )
    return pivot


def _metric_table(consensus: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    methods = [
        "Model_A",
        "Model_B",
        "Model_C",
        "Model_C_Late",
        "Model_C_Hybrid",
    ]
    for (band, target), block in consensus.groupby(
        ["event_time_band", "target_lead_q"]
    ):
        for method in methods:
            rows.append({
                "event_time_band": str(band),
                "target_lead_q": float(target),
                "method": method,
                "information_scope": "current_only",
                "companies": int(len(block)),
                "bankruptcy_companies": int(
                    block["is_bankruptcy"].sum()
                ),
                "roc_auc": float(
                    roc_auc_score(block["is_bankruptcy"], block[method])
                ),
                "pr_auc": float(
                    average_precision_score(
                        block["is_bankruptcy"], block[method]
                    )
                ),
            })
    table = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "method"]
    )
    table.to_csv(
        SENSITIVITY_TABLE_FILE, index=False, encoding="utf-8-sig"
    )
    return table


def _learner_metric_table(predictions: pd.DataFrame) -> pd.DataFrame:
    consensus = predictions.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    )["y_prob"].mean()
    rows: list[dict[str, object]] = []
    for (
        band,
        target,
        feature_set,
        learner,
    ), block in consensus.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
        ]
    ):
        rows.append({
            "event_time_band": str(band),
            "target_lead_q": float(target),
            "feature_set": str(feature_set),
            "learner": str(learner),
            "companies": int(len(block)),
            "bankruptcy_companies": int(
                block["is_bankruptcy"].sum()
            ),
            "roc_auc": float(
                roc_auc_score(
                    block["is_bankruptcy"],
                    block["y_prob"],
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    block["is_bankruptcy"],
                    block["y_prob"],
                )
            ),
        })
    table = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "learner", "feature_set"]
    )
    table.to_csv(
        SENSITIVITY_LEARNER_TABLE_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    return table


def _bootstrap_auc(
    frame: pd.DataFrame,
    methods: list[str],
    iterations: int,
    seed_offset: int = 0,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    positive = frame.loc[frame["is_bankruptcy"].eq(1)]
    negative = frame.loc[frame["is_bankruptcy"].eq(0)]
    observed = {
        method: float(
            roc_auc_score(frame["is_bankruptcy"], frame[method])
        )
        for method in methods
    }
    draws = {
        method: np.empty(iterations, dtype=float) for method in methods
    }
    rng = np.random.default_rng(
        RANDOM_SEED + 20260727 + int(seed_offset)
    )
    for start in range(0, iterations, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, iterations)
        batch = stop - start
        pi = rng.integers(0, len(positive), (batch, len(positive)))
        ni = rng.integers(0, len(negative), (batch, len(negative)))
        for method in methods:
            p = positive[method].to_numpy(float)[pi]
            n = negative[method].to_numpy(float)[ni]
            draws[method][start:stop] = (
                (p[:, :, None] > n[:, None, :]).mean((1, 2))
                + 0.5
                * (p[:, :, None] == n[:, None, :]).mean((1, 2))
            )
    return observed, draws


def _inference(consensus: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    c_methods = ["Model_C", "Model_C_Late", "Model_C_Hybrid"]
    methods = ["Model_A", "Model_B", *c_methods]
    rows: list[dict[str, object]] = []
    observed_by_band: dict[str, dict[str, float]] = {}
    for (band, target), block in consensus.groupby(
        ["event_time_band", "target_lead_q"]
    ):
        observed, draws = _bootstrap_auc(
            block,
            methods,
            BOOTSTRAP_ITERATIONS,
            seed_offset=int(float(target) * 100),
        )
        observed_by_band[str(band)] = observed
        for method_index, c_method in enumerate(c_methods):
            for comparator_index, comparator in enumerate(
                ("Model_A", "Model_B")
            ):
                difference = draws[c_method] - draws[comparator]
                p_one_sided = _paired_permutation_p(
                    block,
                    c_method,
                    comparator,
                    BOOTSTRAP_ITERATIONS,
                    seed=(
                        RANDOM_SEED
                        + 20260731
                        + int(float(target) * 100)
                        + 1000 * method_index
                        + 100 * comparator_index
                    ),
                )
                rows.append({
                    "event_time_band": str(band),
                    "target_lead_q": float(target),
                    "model_c_method": c_method,
                    "comparison": f"{c_method}-{comparator}",
                    "auc_comparator": observed[comparator],
                    "auc_model_c": observed[c_method],
                    "auc_difference": (
                        observed[c_method] - observed[comparator]
                    ),
                    "ci95_low": float(
                        np.quantile(difference, 0.025)
                    ),
                    "ci95_high": float(
                        np.quantile(difference, 0.975)
                    ),
                    "one_sided_p": p_one_sided,
                    "p_value_method": (
                        "paired company score-swap permutation"
                    ),
                })
    inference = pd.DataFrame(rows)
    inference.to_csv(
        SENSITIVITY_INFERENCE_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    early_concat = inference.loc[
        inference["model_c_method"].eq("Model_C")
    ].copy()
    supportive: list[dict[str, object]] = []
    for (band, target), block in early_concat.groupby(
        ["event_time_band", "target_lead_q"]
    ):
        if (
            len(block) == 2
            and block["ci95_low"].gt(0).all()
            and block["auc_difference"].ge(0.03).all()
            and block["one_sided_p"].max() < 0.05
        ):
            supportive.append({
                "event_time_band": str(band),
                "target_lead_q": float(target),
                "auc": observed_by_band[str(band)],
                "joint_iut_p": float(block["one_sided_p"].max()),
                "minimum_auc_gain": float(
                    block["auc_difference"].min()
                ),
                "paired_comparisons": block[
                    [
                        "comparison",
                        "auc_difference",
                        "ci95_low",
                        "ci95_high",
                        "one_sided_p",
                    ]
                ].to_dict(orient="records"),
            })
    details: dict[str, object] = {
        "status": "DEVELOPMENTAL_SENSITIVITY_ONLY",
        "primary_history_result_replaced": False,
        "information_scope": "current_only",
        "auc_by_band": observed_by_band,
        "supportive_early_concat_cells": supportive,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "p_value_method": (
            "paired company score-swap permutation"
        ),
        "guardrail": (
            "These results were computed after the frozen history-block "
            "primary test and cannot replace it."
        ),
    }
    write_json(details, SENSITIVITY_CONCLUSION_FILE)
    return inference, details


def run_model_c_sensitivities(
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    predictions = _fit_current_predictions(rebuild=rebuild)
    _learner_metric_table(predictions)
    consensus = _consensus_variants(predictions)
    table = _metric_table(consensus)
    inference, conclusion = _inference(consensus)
    return table, inference, conclusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    _, inference, conclusion = run_model_c_sensitivities(
        rebuild=args.rebuild
    )
    print(inference.to_string(index=False))
    print(json.dumps(conclusion, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
