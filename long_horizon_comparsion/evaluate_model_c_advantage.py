"""Evaluate the frozen Model C-centred RQ2 hypothesis.

The active estimand is deliberately narrower than the retired RQ2 searches:
at the prespecified 12--16 quarter band, does the *same* deterministic
cross-learner consensus applied to Models A, B, and C show that the original
feature-level Model C outperforms both single-modality models?

No validation outcome is used to estimate an ensemble weight.  For each
model--learner--band cell, repeated held-out probabilities are averaged by
company, transformed to within-cell percentile ranks, and then averaged with
equal weight across the three fixed learners.  Inference is paired and
stratified at company level.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .build_coverage_aware_panel import (
    CALL_FEATURES_FILE,
    FIRM_BAND_PANEL_FILE,
)
from .config import FIGURES_DIR, OUTPUT_DIR, RANDOM_SEED, ensure_dirs
from .utils import write_json


MODEL_C_ROOT = OUTPUT_DIR / "model_c_primary"
TABLES_DIR = MODEL_C_ROOT / "tables"
BASE_PREDICTIONS_FILE = MODEL_C_ROOT / "base_predictions_30split.csv.gz"
CONSENSUS_FILE = MODEL_C_ROOT / "consensus_scores.csv.gz"
ENSEMBLE_METRICS_FILE = TABLES_DIR / "ensemble_metrics_by_band.csv"
LEARNER_METRICS_FILE = TABLES_DIR / "learner_metrics_by_band.csv"
PRIMARY_INFERENCE_FILE = TABLES_DIR / "primary_paired_inference.csv"
PRIMARY_DRAWS_FILE = MODEL_C_ROOT / "primary_bootstrap_draws.npz"
EQUAL_PROBABILITY_FILE = TABLES_DIR / "equal_probability_sensitivity.csv"
COVERAGE_DIAGNOSTICS_FILE = TABLES_DIR / "coverage_and_endpoint_diagnostics.csv"
CONCLUSION_FILE = MODEL_C_ROOT / "model_c_primary_conclusion.json"
FIGURE_DIR = FIGURES_DIR / "model_c_primary"

MODELS = ("Model_A", "Model_B", "Model_C")
LEARNERS = ("Logistic", "LightGBM", "XGBoost")
PRIMARY_BAND = "12-16"
PRIMARY_TARGET_Q = 14.0
PRACTICAL_GAIN_AUC = 0.03
BOOTSTRAP_ITERATIONS = 20_000
BOOTSTRAP_CHUNK = 500

PANEL_FILE = FIRM_BAND_PANEL_FILE
EVALUATION_OUTPUT_FILES = (
    CONSENSUS_FILE,
    ENSEMBLE_METRICS_FILE,
    LEARNER_METRICS_FILE,
    PRIMARY_INFERENCE_FILE,
    PRIMARY_DRAWS_FILE,
    EQUAL_PROBABILITY_FILE,
    COVERAGE_DIAGNOSTICS_FILE,
    CONCLUSION_FILE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")


def _cached_conclusion(iterations: int) -> dict[str, object] | None:
    """Return cached evaluation metadata only for a complete, matching run."""
    required_inputs = {
        "input_predictions_sha256": BASE_PREDICTIONS_FILE,
        "input_panel_sha256": PANEL_FILE,
        "input_call_features_sha256": CALL_FEATURES_FILE,
    }
    if (
        not all(path.exists() for path in EVALUATION_OUTPUT_FILES)
        or not all(path.exists() for path in required_inputs.values())
    ):
        return None
    try:
        conclusion = json.loads(
            CONCLUSION_FILE.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    if conclusion.get("bootstrap_iterations") != int(iterations):
        return None
    for key, path in required_inputs.items():
        if conclusion.get(key) != _sha256(path):
            return None
    return conclusion


def _build_consensus(predictions: pd.DataFrame) -> pd.DataFrame:
    """Create the symmetric, label-free learner consensus."""
    required = [
        "split_id",
        "event_time_band",
        "target_lead_q",
        "feature_set",
        "learner",
        "finance_company_id",
        "is_bankruptcy",
        "y_prob",
    ]
    _check_columns(predictions, required)
    predictions = predictions.loc[
        predictions["feature_set"].isin(MODELS)
        & predictions["learner"].isin(LEARNERS)
    ].copy()
    predictions["finance_company_id"] = (
        predictions["finance_company_id"].astype(str)
    )
    duplicates = predictions.duplicated(
        [
            "split_id",
            "event_time_band",
            "feature_set",
            "learner",
            "finance_company_id",
        ]
    )
    if duplicates.any():
        raise AssertionError(
            "Expected one held-out prediction per split/band/model/learner/company"
        )

    company_learner = predictions.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    ).agg(
        consensus_probability=("y_prob", "mean"),
        held_out_repeats=("split_id", "nunique"),
    )
    company_learner["risk_percentile"] = company_learner.groupby(
        ["event_time_band", "feature_set", "learner"],
        observed=True,
    )["consensus_probability"].rank(method="average", pct=True)

    consensus = company_learner.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    ).agg(
        ensemble_score=("risk_percentile", "mean"),
        learner_count=("learner", "nunique"),
        held_out_repeats_min=("held_out_repeats", "min"),
        held_out_repeats_max=("held_out_repeats", "max"),
    )
    if not consensus["learner_count"].eq(len(LEARNERS)).all():
        bad = consensus.loc[
            ~consensus["learner_count"].eq(len(LEARNERS))
        ].head()
        raise AssertionError(
            "Every model consensus must contain all fixed learners:\n"
            f"{bad.to_string(index=False)}"
        )
    consensus.to_csv(
        CONSENSUS_FILE,
        index=False,
        compression="gzip",
        encoding="utf-8",
    )
    return consensus


def _recall_at_empirical_fpr(
    y_true: pd.Series,
    score: pd.Series,
    target_fpr: float,
) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    values = np.asarray(score, dtype=float)
    negatives = values[y == 0]
    if len(negatives) == 0 or (y == 1).sum() == 0:
        return np.nan, np.nan
    threshold = np.quantile(
        negatives, 1.0 - target_fpr, method="higher"
    )
    predicted = values >= threshold
    return (
        float(predicted[y == 1].mean()),
        float(predicted[y == 0].mean()),
    )


def _score_metrics(
    frame: pd.DataFrame,
    score_column: str,
) -> dict[str, float | int]:
    y = frame["is_bankruptcy"].to_numpy(int)
    score = frame[score_column].to_numpy(float)
    if len(np.unique(y)) != 2:
        return {
            "companies": int(len(frame)),
            "bankruptcy_companies": int(y.sum()),
            "comparison_companies": int((1 - y).sum()),
            "roc_auc": np.nan,
            "pr_auc": np.nan,
        }
    output: dict[str, float | int] = {
        "companies": int(len(frame)),
        "bankruptcy_companies": int(y.sum()),
        "comparison_companies": int((1 - y).sum()),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }
    for target in (0.05, 0.10, 0.20):
        recall, observed = _recall_at_empirical_fpr(
            frame["is_bankruptcy"], frame[score_column], target
        )
        suffix = f"{int(target * 100):02d}"
        output[f"recall_at_fpr_{suffix}"] = recall
        output[f"observed_fpr_{suffix}"] = observed
    return output


def _ensemble_metrics(consensus: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, block in consensus.groupby(
        ["event_time_band", "target_lead_q", "feature_set"],
        observed=True,
    ):
        band, target, model = keys
        row: dict[str, object] = {
            "event_time_band": str(band),
            "target_lead_q": float(target),
            "feature_set": str(model),
            "score_rule": "mean_percentile_rank_across_three_learners",
        }
        row.update(_score_metrics(block, "ensemble_score"))
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "feature_set"]
    )
    metrics.to_csv(
        ENSEMBLE_METRICS_FILE, index=False, encoding="utf-8-sig"
    )
    return metrics


def _learner_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    company = predictions.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    ).agg(
        consensus_probability=("y_prob", "mean"),
        held_out_repeats=("split_id", "nunique"),
    )
    rows: list[dict[str, object]] = []
    for keys, block in company.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "learner",
        ],
        observed=True,
    ):
        band, target, model, learner = keys
        row: dict[str, object] = {
            "event_time_band": str(band),
            "target_lead_q": float(target),
            "feature_set": str(model),
            "learner": str(learner),
            "held_out_repeats_min": int(block["held_out_repeats"].min()),
            "held_out_repeats_max": int(block["held_out_repeats"].max()),
        }
        row.update(_score_metrics(block, "consensus_probability"))
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "learner", "feature_set"]
    )
    metrics.to_csv(
        LEARNER_METRICS_FILE, index=False, encoding="utf-8-sig"
    )
    return metrics


def _sampled_auc(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    positive_index: np.ndarray,
    negative_index: np.ndarray,
) -> np.ndarray:
    sampled_positive = positive_scores[positive_index]
    sampled_negative = negative_scores[negative_index]
    greater = (
        sampled_positive[:, :, None] > sampled_negative[:, None, :]
    ).mean(axis=(1, 2))
    equal = (
        sampled_positive[:, :, None] == sampled_negative[:, None, :]
    ).mean(axis=(1, 2))
    return greater + 0.5 * equal


def _paired_permutation_p(
    frame: pd.DataFrame,
    model_c: str,
    comparator: str,
    iterations: int,
    seed: int,
) -> float:
    """One-sided paired score-swap randomization test for an AUC gain."""
    labels = frame["is_bankruptcy"].to_numpy(int)
    positive = labels == 1
    negative = labels == 0
    if not positive.any() or not negative.any():
        raise ValueError("Permutation test requires both outcome classes")
    score_c = frame[model_c].to_numpy(float)
    score_comparator = frame[comparator].to_numpy(float)
    observed = (
        roc_auc_score(labels, score_c)
        - roc_auc_score(labels, score_comparator)
    )
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, iterations, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, iterations)
        batch = stop - start
        swap = rng.integers(
            0, 2, size=(batch, len(frame)), dtype=np.int8
        ).astype(bool)
        permuted_c = np.where(
            swap,
            score_comparator[None, :],
            score_c[None, :],
        )
        permuted_comparator = np.where(
            swap,
            score_c[None, :],
            score_comparator[None, :],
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


def _paired_bootstrap(
    primary: pd.DataFrame,
    iterations: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    positive = primary.loc[primary["is_bankruptcy"].eq(1)].copy()
    negative = primary.loc[primary["is_bankruptcy"].eq(0)].copy()
    if positive.empty or negative.empty:
        raise ValueError("Primary band must contain both outcome classes")
    observed = {
        model: float(
            roc_auc_score(primary["is_bankruptcy"], primary[model])
        )
        for model in MODELS
    }
    draws = {
        model: np.empty(iterations, dtype=np.float64) for model in MODELS
    }
    rng = np.random.default_rng(seed)
    for start in range(0, iterations, BOOTSTRAP_CHUNK):
        stop = min(start + BOOTSTRAP_CHUNK, iterations)
        batch = stop - start
        positive_index = rng.integers(
            0, len(positive), size=(batch, len(positive))
        )
        negative_index = rng.integers(
            0, len(negative), size=(batch, len(negative))
        )
        for model in MODELS:
            draws[model][start:stop] = _sampled_auc(
                positive[model].to_numpy(float),
                negative[model].to_numpy(float),
                positive_index,
                negative_index,
            )
    return observed, draws


def _primary_inference(
    consensus: pd.DataFrame,
    iterations: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    block = consensus.loc[
        consensus["event_time_band"].eq(PRIMARY_BAND)
        & consensus["target_lead_q"].eq(PRIMARY_TARGET_Q)
    ].copy()
    primary = block.pivot(
        index=["finance_company_id", "is_bankruptcy"],
        columns="feature_set",
        values="ensemble_score",
    ).reset_index()
    primary = primary[
        ["finance_company_id", "is_bankruptcy", *MODELS]
    ].dropna()
    if primary["finance_company_id"].duplicated().any():
        raise AssertionError("Primary inference requires one row per company")
    observed, draws = _paired_bootstrap(
        primary,
        iterations=iterations,
        seed=RANDOM_SEED + 20260726,
    )
    np.savez_compressed(
        PRIMARY_DRAWS_FILE,
        model_a=draws["Model_A"],
        model_b=draws["Model_B"],
        model_c=draws["Model_C"],
    )

    rows: list[dict[str, object]] = []
    p_values: list[float] = []
    ci_positive: list[bool] = []
    practical: list[bool] = []
    for comparator_index, comparator in enumerate(
        ("Model_A", "Model_B")
    ):
        difference = draws["Model_C"] - draws[comparator]
        point = observed["Model_C"] - observed[comparator]
        p_one_sided = _paired_permutation_p(
            primary,
            "Model_C",
            comparator,
            iterations,
            seed=(
                RANDOM_SEED
                + 20260730
                + 1000 * comparator_index
            ),
        )
        low95, high95 = np.quantile(difference, [0.025, 0.975])
        low90, high90 = np.quantile(difference, [0.05, 0.95])
        row = {
            "primary_band": PRIMARY_BAND,
            "target_lead_q": PRIMARY_TARGET_Q,
            "comparison": f"Model_C-{comparator}",
            "auc_comparator": observed[comparator],
            "auc_model_c": observed["Model_C"],
            "auc_difference": point,
            "ci95_low": float(low95),
            "ci95_high": float(high95),
            "ci90_low": float(low90),
            "ci90_high": float(high90),
            "one_sided_p": p_one_sided,
            "p_value_method": (
                "paired company score-swap permutation"
            ),
            "difference_at_least_003": bool(
                point >= PRACTICAL_GAIN_AUC
            ),
            "ci95_excludes_zero_positive": bool(low95 > 0),
            "bootstrap_iterations": int(iterations),
            "companies": int(len(primary)),
            "bankruptcy_companies": int(
                primary["is_bankruptcy"].sum()
            ),
            "comparison_companies": int(
                (1 - primary["is_bankruptcy"]).sum()
            ),
        }
        rows.append(row)
        p_values.append(p_one_sided)
        ci_positive.append(bool(low95 > 0))
        practical.append(bool(point >= PRACTICAL_GAIN_AUC))
    inference = pd.DataFrame(rows)
    inference.to_csv(
        PRIMARY_INFERENCE_FILE, index=False, encoding="utf-8-sig"
    )

    delta_a = draws["Model_C"] - draws["Model_A"]
    delta_b = draws["Model_C"] - draws["Model_B"]
    minimum_draw = np.minimum(delta_a, delta_b)
    iut_p = max(p_values)
    supported = bool(
        all(practical)
        and all(ci_positive)
        and iut_p < 0.05
    )
    conclusion: dict[str, object] = {
        "analysis": "rq2_model_c_distant_warning",
        "classification": (
            "DEVELOPMENTAL_MODEL_C_SUPPORT"
            if supported
            else "PRIMARY_MODEL_C_HYPOTHESIS_NOT_SUPPORTED"
        ),
        "confirmatory_status": (
            "Developmental/internal validation only because the current "
            "sample informed earlier RQ2 method development."
        ),
        "primary_band": PRIMARY_BAND,
        "target_lead_quarters": PRIMARY_TARGET_Q,
        "primary_score_rule": (
            "For each model, average repeated held-out probabilities by "
            "company and learner, rank within band/model/learner, then take "
            "an equal mean of Logistic, LightGBM, and XGBoost ranks."
        ),
        "model_definition": {
            "Model_A": "dynamic financial block",
            "Model_B": "dynamic textual block",
            "Model_C": "early concatenation of the same A and B blocks",
        },
        "auc": observed,
        "auc_gain_c_minus_a": float(
            observed["Model_C"] - observed["Model_A"]
        ),
        "auc_gain_c_minus_b": float(
            observed["Model_C"] - observed["Model_B"]
        ),
        "joint_minimum_auc_gain": float(
            min(
                observed["Model_C"] - observed["Model_A"],
                observed["Model_C"] - observed["Model_B"],
            )
        ),
        "joint_minimum_gain_bootstrap_ci95": [
            float(np.quantile(minimum_draw, 0.025)),
            float(np.quantile(minimum_draw, 0.975)),
        ],
        "intersection_union_p": float(iut_p),
        "intersection_union_p_method": (
            "maximum of the two one-sided paired company "
            "score-swap permutation p-values"
        ),
        "decision_requirements": {
            "minimum_gain_each": PRACTICAL_GAIN_AUC,
            "paired_ci_each": 0.95,
            "intersection_union_alpha": 0.05,
            "all_requirements_met": supported,
        },
        "bootstrap_iterations": int(iterations),
        "companies": int(len(primary)),
        "bankruptcy_companies": int(
            primary["is_bankruptcy"].sum()
        ),
        "comparison_companies": int(
            (1 - primary["is_bankruptcy"]).sum()
        ),
        "guardrail": (
            "Secondary windows, learners, or fusion rules cannot replace "
            "the frozen primary result."
        ),
    }
    return inference, conclusion


def _equal_probability_sensitivity(
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    company = predictions.groupby(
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
    equal_probability = company.groupby(
        [
            "event_time_band",
            "target_lead_q",
            "feature_set",
            "finance_company_id",
            "is_bankruptcy",
        ],
        as_index=False,
    )["y_prob"].mean()
    rows: list[dict[str, object]] = []
    for keys, block in equal_probability.groupby(
        ["event_time_band", "target_lead_q", "feature_set"],
        observed=True,
    ):
        band, target, model = keys
        row: dict[str, object] = {
            "event_time_band": str(band),
            "target_lead_q": float(target),
            "feature_set": str(model),
            "score_rule": "equal_mean_probability_across_three_learners",
        }
        row.update(_score_metrics(block, "y_prob"))
        rows.append(row)
    sensitivity = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "feature_set"]
    )
    sensitivity.to_csv(
        EQUAL_PROBABILITY_FILE, index=False, encoding="utf-8-sig"
    )
    return sensitivity


def _coverage_diagnostics() -> pd.DataFrame:
    panel = pd.read_csv(
        PANEL_FILE,
        compression="gzip",
        parse_dates=["call_date"],
        dtype={"finance_company_id": str},
    )
    calls = pd.read_csv(
        CALL_FEATURES_FILE,
        compression="gzip",
        usecols=["finance_company_id", "call_id", "call_date"],
        parse_dates=["call_date"],
        dtype={"finance_company_id": str},
    )
    calls = calls.dropna(
        subset=["finance_company_id", "call_id", "call_date"]
    ).drop_duplicates(["finance_company_id", "call_id"])
    calls_per_date = (
        calls.groupby(
            ["finance_company_id", "call_date"],
            as_index=False,
            observed=True,
        )["call_id"]
        .nunique()
        .rename(columns={"call_id": "calls_on_date"})
        .sort_values(["finance_company_id", "call_date"])
    )
    calls_per_date["calls_available_to_date"] = calls_per_date.groupby(
        "finance_company_id", observed=True
    )["calls_on_date"].cumsum()
    panel = panel.merge(
        calls_per_date[
            [
                "finance_company_id",
                "call_date",
                "calls_available_to_date",
            ]
        ],
        on=["finance_company_id", "call_date"],
        how="left",
        validate="many_to_one",
    )
    if panel["calls_available_to_date"].isna().any():
        missing = panel.loc[
            panel["calls_available_to_date"].isna(),
            ["finance_company_id", "call_id", "call_date"],
        ].head()
        raise AssertionError(
            "Could not recover call-history count for every landmark:\n"
            f"{missing.to_string(index=False)}"
        )
    rows: list[dict[str, object]] = []
    for keys, block in panel.groupby(
        ["event_time_band", "target_lead_q", "is_bankruptcy"],
        observed=True,
    ):
        band, target, outcome = keys
        source = (
            block["event_date_source"].fillna("missing").value_counts()
        )
        rows.append({
            "event_time_band": str(band),
            "target_lead_q": float(target),
            "is_bankruptcy": int(outcome),
            "companies": int(block["finance_company_id"].nunique()),
            "median_calls_available_to_date": float(
                block["calls_available_to_date"].median()
            ),
            "event_date_sources": json.dumps(
                {str(key): int(value) for key, value in source.items()},
                ensure_ascii=False,
                sort_keys=True,
            ),
        })
    diagnostics = pd.DataFrame(rows).sort_values(
        ["target_lead_q", "is_bankruptcy"]
    )
    diagnostics.to_csv(
        COVERAGE_DIAGNOSTICS_FILE, index=False, encoding="utf-8-sig"
    )
    return diagnostics


def evaluate_model_c_advantage(
    rebuild: bool = False,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run the frozen primary evaluation and locked sensitivities."""
    ensure_dirs()
    MODEL_C_ROOT.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if not BASE_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {BASE_PREDICTIONS_FILE}. Run fit_model_c_models first."
        )
    cached_conclusion = (
        None if rebuild else _cached_conclusion(iterations)
    )
    if cached_conclusion is not None:
        return (
            pd.read_csv(ENSEMBLE_METRICS_FILE),
            pd.read_csv(PRIMARY_INFERENCE_FILE),
            cached_conclusion,
        )

    predictions = pd.read_csv(
        BASE_PREDICTIONS_FILE,
        compression="gzip",
        dtype={"finance_company_id": str},
    )
    consensus = _build_consensus(predictions)
    metrics = _ensemble_metrics(consensus)
    _learner_metrics(predictions)
    inference, conclusion = _primary_inference(
        consensus, iterations=iterations
    )
    _equal_probability_sensitivity(predictions)
    _coverage_diagnostics()
    conclusion["input_predictions"] = str(BASE_PREDICTIONS_FILE)
    conclusion["input_predictions_sha256"] = _sha256(
        BASE_PREDICTIONS_FILE
    )
    conclusion["input_panel"] = str(PANEL_FILE)
    conclusion["input_panel_sha256"] = _sha256(PANEL_FILE)
    conclusion["input_call_features"] = str(CALL_FEATURES_FILE)
    conclusion["input_call_features_sha256"] = _sha256(
        CALL_FEATURES_FILE
    )
    conclusion["method_freeze"] = (
        "code/document/codex third round/"
        "RQ2_Model_C_Method_Freeze_20260726.md"
    )
    write_json(conclusion, CONCLUSION_FILE)
    return metrics, inference, conclusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=BOOTSTRAP_ITERATIONS,
    )
    args = parser.parse_args()
    _, inference, conclusion = evaluate_model_c_advantage(
        rebuild=args.rebuild,
        iterations=args.bootstrap_iterations,
    )
    print(inference.to_string(index=False))
    print(json.dumps(conclusion, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
