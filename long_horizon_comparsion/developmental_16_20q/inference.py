"""Paired company-level inference for the developmental 16--20Q result."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import (
    ALPHA,
    BOOTSTRAP_DRAWS_FILE,
    BOOTSTRAP_ITERATIONS,
    EVENT_TIME_BAND,
    INFERENCE_FILE,
    MINIMUM_AUC_GAIN,
    MODELS,
    PERMUTATION_ITERATIONS,
    RANDOM_SEED,
    RESAMPLE_CHUNK,
    RESULT_FILE,
    TARGET_LEAD_Q,
)
from .experiment import sha256_file


def _sampled_auc(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    positive_index: np.ndarray,
    negative_index: np.ndarray,
) -> np.ndarray:
    positive = positive_scores[positive_index]
    negative = negative_scores[negative_index]
    greater = (
        positive[:, :, None] > negative[:, None, :]
    ).mean(axis=(1, 2))
    equal = (
        positive[:, :, None] == negative[:, None, :]
    ).mean(axis=(1, 2))
    return greater + 0.5 * equal


def paired_stratified_bootstrap(
    consensus: pd.DataFrame,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Resample companies within outcome strata while preserving A/B/C pairs."""
    positive = consensus.loc[consensus["is_bankruptcy"].eq(1)]
    negative = consensus.loc[consensus["is_bankruptcy"].eq(0)]
    if positive.empty or negative.empty:
        raise ValueError("Both outcome classes are required")
    observed = {
        model: float(
            roc_auc_score(consensus["is_bankruptcy"], consensus[model])
        )
        for model in MODELS
    }
    draws = {
        model: np.empty(iterations, dtype=np.float64)
        for model in MODELS
    }
    rng = np.random.default_rng(
        RANDOM_SEED + 20260727 + int(TARGET_LEAD_Q * 100)
    )
    for start in range(0, iterations, RESAMPLE_CHUNK):
        stop = min(start + RESAMPLE_CHUNK, iterations)
        batch = stop - start
        positive_index = rng.integers(
            0,
            len(positive),
            size=(batch, len(positive)),
        )
        negative_index = rng.integers(
            0,
            len(negative),
            size=(batch, len(negative)),
        )
        for model in MODELS:
            draws[model][start:stop] = _sampled_auc(
                positive[model].to_numpy(float),
                negative[model].to_numpy(float),
                positive_index,
                negative_index,
            )
    return observed, draws


def paired_score_swap_p(
    consensus: pd.DataFrame,
    model_c: str,
    comparator: str,
    iterations: int,
    seed: int,
) -> float:
    """One-sided paired randomization p-value for AUC(C)-AUC(comparator)."""
    labels = consensus["is_bankruptcy"].to_numpy(int)
    positive = labels == 1
    negative = labels == 0
    scores_c = consensus[model_c].to_numpy(float)
    scores_comparator = consensus[comparator].to_numpy(float)
    observed = (
        roc_auc_score(labels, scores_c)
        - roc_auc_score(labels, scores_comparator)
    )
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, iterations, RESAMPLE_CHUNK):
        stop = min(start + RESAMPLE_CHUNK, iterations)
        batch = stop - start
        swap = rng.integers(
            0,
            2,
            size=(batch, len(consensus)),
            dtype=np.int8,
        ).astype(bool)
        permuted_c = np.where(
            swap,
            scores_comparator[None, :],
            scores_c[None, :],
        )
        permuted_comparator = np.where(
            swap,
            scores_c[None, :],
            scores_comparator[None, :],
        )
        c_positive = permuted_c[:, positive]
        c_negative = permuted_c[:, negative]
        comparator_positive = permuted_comparator[:, positive]
        comparator_negative = permuted_comparator[:, negative]
        auc_c = (
            (
                c_positive[:, :, None]
                > c_negative[:, None, :]
            ).mean(axis=(1, 2))
            + 0.5
            * (
                c_positive[:, :, None]
                == c_negative[:, None, :]
            ).mean(axis=(1, 2))
        )
        auc_comparator = (
            (
                comparator_positive[:, :, None]
                > comparator_negative[:, None, :]
            ).mean(axis=(1, 2))
            + 0.5
            * (
                comparator_positive[:, :, None]
                == comparator_negative[:, None, :]
            ).mean(axis=(1, 2))
        )
        extreme += int(
            np.count_nonzero(
                auc_c - auc_comparator >= observed - 1e-15
            )
        )
    return float((extreme + 1) / (iterations + 1))


def run_inference(
    consensus: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    observed, draws = paired_stratified_bootstrap(consensus)
    np.savez_compressed(
        BOOTSTRAP_DRAWS_FILE,
        **{model: draws[model] for model in MODELS},
        Model_C_minus_Model_A=draws["Model_C"] - draws["Model_A"],
        Model_C_minus_Model_B=draws["Model_C"] - draws["Model_B"],
    )

    rows: list[dict[str, object]] = []
    for comparator_index, comparator in enumerate(
        ("Model_A", "Model_B")
    ):
        difference = draws["Model_C"] - draws[comparator]
        p_value = paired_score_swap_p(
            consensus=consensus,
            model_c="Model_C",
            comparator=comparator,
            iterations=PERMUTATION_ITERATIONS,
            seed=(
                RANDOM_SEED
                + 20260731
                + int(TARGET_LEAD_Q * 100)
                + 100 * comparator_index
            ),
        )
        rows.append({
            "event_time_band": EVENT_TIME_BAND,
            "target_lead_q": TARGET_LEAD_Q,
            "comparison": f"Model_C-{comparator}",
            "auc_comparator": observed[comparator],
            "auc_model_c": observed["Model_C"],
            "auc_difference": (
                observed["Model_C"] - observed[comparator]
            ),
            "ci95_low": float(np.quantile(difference, 0.025)),
            "ci95_high": float(np.quantile(difference, 0.975)),
            "one_sided_p": p_value,
            "p_value_method": (
                "paired company score-swap permutation"
            ),
            "bootstrap_method": (
                "outcome-stratified paired company bootstrap"
            ),
        })
    inference = pd.DataFrame(rows)
    inference.to_csv(
        INFERENCE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    iut_p = float(inference["one_sided_p"].max())
    effect_pass = bool(
        inference["auc_difference"].ge(MINIMUM_AUC_GAIN).all()
    )
    interval_pass = bool(inference["ci95_low"].gt(0).all())
    significance_pass = bool(iut_p < ALPHA)
    supported = effect_pass and interval_pass and significance_pass
    model_ci = {
        model: [
            float(np.quantile(draws[model], 0.025)),
            float(np.quantile(draws[model], 0.975)),
        ]
        for model in MODELS
    }
    conclusion: dict[str, object] = {
        "classification": (
            "DEVELOPMENTAL_MODEL_C_ADVANTAGE_SUPPORTED"
            if supported
            else "DEVELOPMENTAL_MODEL_C_ADVANTAGE_NOT_SUPPORTED"
        ),
        "confirmatory_status": "DEVELOPMENTAL_INTERNAL_VALIDATION_ONLY",
        "event_time_band": EVENT_TIME_BAND,
        "event_time_interval": "(16, 20] quarters before endpoint",
        "target_lead_q": TARGET_LEAD_Q,
        "sample": {
            "companies": int(len(consensus)),
            "bankruptcy": int(consensus["is_bankruptcy"].sum()),
            "comparison": int(
                len(consensus) - consensus["is_bankruptcy"].sum()
            ),
        },
        "auc": observed,
        "auc_ci95": model_ci,
        "paired_comparisons": inference.to_dict(orient="records"),
        "joint_iut_p": iut_p,
        "decision_rule": {
            "minimum_gain": MINIMUM_AUC_GAIN,
            "ci_lower_bound_must_exceed": 0.0,
            "iut_alpha": ALPHA,
            "effect_size_pass": effect_pass,
            "confidence_interval_pass": interval_pass,
            "iut_significance_pass": significance_pass,
            "all_criteria_pass": supported,
        },
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "permutation_iterations": PERMUTATION_ITERATIONS,
        "multiplicity_note": (
            "The 16--20Q cell was selected after inspecting multiple "
            "developmental windows. The result is not a prospectively "
            "multiplicity-controlled confirmation."
        ),
        "interpretation_guardrail": (
            "The result establishes stronger cross-sectional discrimination "
            "at an approximately 4--5 year landmark in the current sample. "
            "It does not identify a legal-bankruptcy filing date or prove "
            "the first alarm time."
        ),
        "bootstrap_draws_sha256": sha256_file(BOOTSTRAP_DRAWS_FILE),
    }
    RESULT_FILE.write_text(
        json.dumps(conclusion, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return inference, conclusion

