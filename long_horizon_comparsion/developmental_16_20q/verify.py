"""Acceptance tests for the developmental 16--20Q RQ2 package."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import (
    CONSENSUS_SCORES_FILE,
    EXPECTED_BANKRUPTCY,
    EXPECTED_COMPARISON,
    EXPECTED_COMPANIES,
    EXPECTED_RESULTS,
    FIGURE_MANIFEST_FILE,
    FIGURES_DIR,
    FIT_MANIFEST_FILE,
    INFERENCE_FILE,
    LEARNER_METRICS_FILE,
    MODEL_METRICS_FILE,
    MODELS,
    PREDICTIONS_FILE,
    RESULT_FILE,
    RQ1_INTEGRITY_FILE,
)
from .experiment import sha256_file


def _assert_close(
    actual: float,
    expected: float,
    label: str,
    tolerance: float = 1e-12,
) -> None:
    if not math.isclose(
        float(actual),
        float(expected),
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise AssertionError(
            f"{label}: {actual!r} != {expected!r}"
        )


def verify_outputs() -> dict[str, object]:
    required = (
        PREDICTIONS_FILE,
        CONSENSUS_SCORES_FILE,
        MODEL_METRICS_FILE,
        LEARNER_METRICS_FILE,
        INFERENCE_FILE,
        FIT_MANIFEST_FILE,
        RESULT_FILE,
        RQ1_INTEGRITY_FILE,
        FIGURE_MANIFEST_FILE,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required outputs: {missing}")

    predictions = pd.read_csv(
        PREDICTIONS_FILE,
        compression="gzip",
        dtype={"finance_company_id": str},
    )
    consensus = pd.read_csv(
        CONSENSUS_SCORES_FILE,
        dtype={"finance_company_id": str},
    )
    metrics = pd.read_csv(MODEL_METRICS_FILE)
    learner_metrics = pd.read_csv(LEARNER_METRICS_FILE)
    inference = pd.read_csv(INFERENCE_FILE)
    conclusion = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    fit_manifest = json.loads(
        FIT_MANIFEST_FILE.read_text(encoding="utf-8")
    )
    integrity = json.loads(
        RQ1_INTEGRITY_FILE.read_text(encoding="utf-8")
    )
    figures = json.loads(
        FIGURE_MANIFEST_FILE.read_text(encoding="utf-8")
    )

    if consensus["finance_company_id"].nunique() != EXPECTED_COMPANIES:
        raise AssertionError("Consensus does not contain 93 companies")
    if int(consensus["is_bankruptcy"].sum()) != EXPECTED_BANKRUPTCY:
        raise AssertionError("Bankruptcy company count changed")
    if (
        int(len(consensus) - consensus["is_bankruptcy"].sum())
        != EXPECTED_COMPARISON
    ):
        raise AssertionError("Comparison company count changed")
    if predictions["split_id"].nunique() != 30:
        raise AssertionError("Predictions do not cover all 30 splits")
    if predictions.duplicated(
        [
            "split_id",
            "feature_set",
            "learner",
            "finance_company_id",
        ]
    ).any():
        raise AssertionError("Prediction leakage/duplication detected")
    if set(metrics["model"]) != set(MODELS):
        raise AssertionError("Model metric table is incomplete")

    metric_map = metrics.set_index("model")
    for model in MODELS:
        _assert_close(
            metric_map.loc[model, "roc_auc"],
            EXPECTED_RESULTS[model]["roc_auc"],
            f"{model} ROC-AUC",
        )
        _assert_close(
            metric_map.loc[model, "pr_auc"],
            EXPECTED_RESULTS[model]["pr_auc"],
            f"{model} PR-AUC",
        )
    inference_map = inference.set_index("comparison")
    for comparison in ("Model_C-Model_A", "Model_C-Model_B"):
        for field in (
            "auc_difference",
            "ci95_low",
            "ci95_high",
            "one_sided_p",
        ):
            _assert_close(
                inference_map.loc[comparison, field],
                EXPECTED_RESULTS[comparison][field],
                f"{comparison} {field}",
            )

    if (
        conclusion.get("classification")
        != "DEVELOPMENTAL_MODEL_C_ADVANTAGE_SUPPORTED"
    ):
        raise AssertionError("Developmental Model C criteria did not pass")
    _assert_close(
        conclusion["joint_iut_p"],
        EXPECTED_RESULTS["Model_C-Model_A"]["one_sided_p"],
        "IUT p-value",
    )
    if not conclusion["decision_rule"]["all_criteria_pass"]:
        raise AssertionError("Joint developmental decision rule failed")
    if not (
        learner_metrics.groupby("learner")
        .apply(
            lambda block: (
                block.set_index("model").loc["Model_C", "roc_auc"]
                > block.set_index("model").loc[
                    ["Model_A", "Model_B"], "roc_auc"
                ].max()
            ),
            include_groups=False,
        )
        .all()
    ):
        raise AssertionError("Model C does not lead within every learner")
    if fit_manifest["output_hashes"]["predictions_sha256"] != sha256_file(
        PREDICTIONS_FILE
    ):
        raise AssertionError("Prediction file hash does not match manifest")
    if integrity.get("status") != "PASS":
        raise AssertionError("RQ1 assets changed during the RQ2 run")

    if len(figures) != 7:
        raise AssertionError("Expected seven journal figures")
    for record in figures:
        png_path = Path(record["png"])
        pdf_path = Path(record["pdf"])
        if (
            not png_path.exists()
            or not pdf_path.exists()
            or png_path.parent != FIGURES_DIR
        ):
            raise AssertionError(
                f"Figure pair is missing: {record['title']}"
            )
        if sha256_file(png_path) != record["png_sha256"]:
            raise AssertionError("PNG figure hash mismatch")
        if sha256_file(pdf_path) != record["pdf_sha256"]:
            raise AssertionError("PDF figure hash mismatch")
        with Image.open(png_path) as image:
            width, height = image.size
        if min(width, height) < 1800:
            raise AssertionError(
                f"Figure resolution is too low: {png_path.name}"
            )

    return {
        "status": "PASS",
        "classification": conclusion["classification"],
        "companies": EXPECTED_COMPANIES,
        "bankruptcy_companies": EXPECTED_BANKRUPTCY,
        "comparison_companies": EXPECTED_COMPARISON,
        "prediction_rows": int(len(predictions)),
        "figures": len(figures),
        "rq1_unchanged": True,
        "auc": {
            model: float(metric_map.loc[model, "roc_auc"])
            for model in MODELS
        },
        "joint_iut_p": float(conclusion["joint_iut_p"]),
    }


if __name__ == "__main__":
    print(json.dumps(verify_outputs(), ensure_ascii=False, indent=2))

