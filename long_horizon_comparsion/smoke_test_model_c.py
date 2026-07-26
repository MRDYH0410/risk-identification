"""Structural, leakage, and decision-rule checks for the active RQ2."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pandas as pd

from .build_coverage_aware_panel import (
    COVERAGE_ROOT,
    FIRM_BAND_PANEL_FILE,
)
from .evaluate_model_c_advantage import (
    BASE_PREDICTIONS_FILE,
    BOOTSTRAP_ITERATIONS,
    CONCLUSION_FILE,
    CONSENSUS_FILE,
    COVERAGE_DIAGNOSTICS_FILE,
    LEARNERS,
    MODELS,
    PRIMARY_BAND,
    PRIMARY_INFERENCE_FILE,
)
from .fit_calibrated_model_c_models import (
    PREDICTIONS_FILE as CALIBRATED_PREDICTIONS_FILE,
    RUN_FILE as CALIBRATED_RUN_FILE,
)
from .fit_model_c_models import (
    FEATURE_METADATA_FILE,
    RQ1_SPLITS_FILE,
    RUN_FILE as BASE_RUN_FILE,
)
from .run_model_c_sensitivities import (
    SENSITIVITY_CONCLUSION_FILE,
    SENSITIVITY_INFERENCE_FILE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    panel = pd.read_csv(
        FIRM_BAND_PANEL_FILE,
        compression="gzip",
        dtype={"finance_company_id": str},
    )
    predictions = pd.read_csv(
        BASE_PREDICTIONS_FILE,
        compression="gzip",
        dtype={"finance_company_id": str},
    )
    consensus = pd.read_csv(
        CONSENSUS_FILE,
        compression="gzip",
        dtype={"finance_company_id": str},
    )
    inference = pd.read_csv(PRIMARY_INFERENCE_FILE)
    conclusion = json.loads(CONCLUSION_FILE.read_text(encoding="utf-8"))
    base_run = json.loads(BASE_RUN_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(
        FEATURE_METADATA_FILE.read_text(encoding="utf-8")
    )

    assert not panel.duplicated(
        ["finance_company_id", "event_time_band"]
    ).any()
    assert panel["call_date"].lt(panel["endpoint_date"]).all()
    assert set(predictions["feature_set"]) == set(MODELS)
    assert set(predictions["learner"]) == set(LEARNERS)
    assert predictions["split_id"].nunique() == 30
    assert not predictions.duplicated(
        [
            "split_id",
            "event_time_band",
            "feature_set",
            "learner",
            "finance_company_id",
        ]
    ).any()

    split = pd.read_csv(RQ1_SPLITS_FILE, dtype=str)
    split["finance_company_id"] = (
        split["comparison_id"].str.split("::").str[1]
    )
    validation = set(
        zip(
            split.loc[split["split"].eq("val"), "split_id"].astype(int),
            split.loc[
                split["split"].eq("val"), "finance_company_id"
            ].astype(str),
        )
    )
    predicted = set(
        zip(
            predictions["split_id"].astype(int),
            predictions["finance_company_id"].astype(str),
        )
    )
    assert predicted <= validation

    finance = (
        metadata["financial_current_features"]
        + metadata["financial_history_features"]
    )
    text = (
        metadata["text_current_features"]
        + metadata["text_history_features"]
    )
    assert len(finance) == len(set(finance))
    assert len(text) == len(set(text))
    assert not set(finance) & set(text)
    forbidden = {
        "is_bankruptcy",
        "outcome_z",
        "outcome_name",
        "event_date",
        "endpoint_date",
        "days_to_endpoint",
        "quarters_to_endpoint",
        "target_lead_q",
        "event_time_band",
    }
    assert not forbidden & set(finance)
    assert not forbidden & set(text)

    assert consensus["learner_count"].eq(len(LEARNERS)).all()
    assert set(consensus["feature_set"]) == set(MODELS)
    primary = consensus.loc[
        consensus["event_time_band"].eq(PRIMARY_BAND)
    ]
    assert primary["finance_company_id"].nunique() >= 80
    assert primary["is_bankruptcy"].nunique() == 2
    assert set(inference["comparison"]) == {
        "Model_C-Model_A",
        "Model_C-Model_B",
    }
    assert conclusion["bootstrap_iterations"] == BOOTSTRAP_ITERATIONS
    assert (
        conclusion["intersection_union_p_method"]
        == "maximum of the two one-sided paired company "
        "score-swap permutation p-values"
    )
    assert (
        base_run["inputs"]["panel_sha256"]
        == _sha256(FIRM_BAND_PANEL_FILE)
    )
    assert (
        base_run["inputs"]["feature_metadata_sha256"]
        == _sha256(FEATURE_METADATA_FILE)
    )
    assert (
        base_run["inputs"]["rq1_splits_sha256"]
        == _sha256(RQ1_SPLITS_FILE)
    )
    assert (
        conclusion["input_predictions_sha256"]
        == _sha256(BASE_PREDICTIONS_FILE)
    )
    expected = bool(
        inference["difference_at_least_003"].astype(bool).all()
        and inference["ci95_excludes_zero_positive"].astype(bool).all()
        and conclusion["intersection_union_p"] < 0.05
    )
    assert (
        conclusion["decision_requirements"]["all_requirements_met"]
        is expected
    )
    diagnostics = pd.read_csv(COVERAGE_DIAGNOSTICS_FILE)
    primary_diagnostics = diagnostics.loc[
        diagnostics["event_time_band"].eq(PRIMARY_BAND)
    ]
    assert len(primary_diagnostics) == 2
    assert (
        primary_diagnostics["median_calls_available_to_date"] > 1
    ).all()

    sensitivity = json.loads(
        SENSITIVITY_CONCLUSION_FILE.read_text(encoding="utf-8")
    )
    sensitivity_inference = pd.read_csv(SENSITIVITY_INFERENCE_FILE)
    supportive = sensitivity["supportive_early_concat_cells"]
    assert len(supportive) == 1
    assert supportive[0]["event_time_band"] == "16-20"
    assert supportive[0]["joint_iut_p"] < 0.05
    candidate = sensitivity_inference.loc[
        sensitivity_inference["target_lead_q"].eq(18.0)
        & sensitivity_inference["model_c_method"].eq("Model_C")
    ]
    assert len(candidate) == 2
    assert candidate["ci95_low"].gt(0).all()
    assert candidate["auc_difference"].ge(0.03).all()
    assert candidate["one_sided_p"].lt(0.05).all()
    assert candidate["p_value_method"].eq(
        "paired company score-swap permutation"
    ).all()

    if (
        CALIBRATED_PREDICTIONS_FILE.exists()
        and CALIBRATED_RUN_FILE.exists()
    ):
        calibrated = pd.read_csv(
            CALIBRATED_PREDICTIONS_FILE,
            compression="gzip",
        )
        calibrated_run = json.loads(
            CALIBRATED_RUN_FILE.read_text(encoding="utf-8")
        )
        assert calibrated_run["target_fpr"] == 0.05
        assert calibrated["calibration_empirical_fpr"].le(
            calibrated_run["target_fpr"] + 1e-12
        ).all()
    print({
        "status": "PASS",
        "panel_rows": int(len(panel)),
        "prediction_rows": int(len(predictions)),
        "companies": int(consensus["finance_company_id"].nunique()),
        "outer_splits": int(predictions["split_id"].nunique()),
        "primary_companies": int(
            primary["finance_company_id"].nunique()
        ),
        "classification": conclusion["classification"],
        "developmental_candidate": supportive[0]["event_time_band"],
        "developmental_iut_p": supportive[0]["joint_iut_p"],
    })


if __name__ == "__main__":
    main()
