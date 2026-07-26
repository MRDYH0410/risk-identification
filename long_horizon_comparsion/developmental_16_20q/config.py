"""Frozen configuration for the developmental 16--20Q RQ2 analysis."""
from __future__ import annotations

from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
RQ2_PACKAGE_DIR = PACKAGE_DIR.parent
PROJECT_ROOT = RQ2_PACKAGE_DIR.parent
CODE_ROOT = PROJECT_ROOT.parent
DOCUMENT_ROOT = CODE_ROOT / "document"
REPORT_DIR = DOCUMENT_ROOT / "codex third round"
REPORT_FILE = (
    REPORT_DIR
    / "RQ2_16_20Q_Developmental_Method_and_Results_Full_CN_20260726.docx"
)
REPORT_BUILD_MANIFEST_FILE = (
    REPORT_DIR / "RQ2_16_20Q_Report_Build_Manifest_20260726.json"
)

PANEL_FILE = (
    RQ2_PACKAGE_DIR
    / "output"
    / "coverage_aware"
    / "firm_band_panel.csv.gz"
)
FEATURE_METADATA_FILE = (
    RQ2_PACKAGE_DIR
    / "output"
    / "coverage_aware"
    / "feature_sets.json"
)
RQ1_SPLITS_FILE = (
    PROJECT_ROOT
    / "compare_prediction"
    / "output"
    / "splits"
    / "repeated_stratified_splits.csv"
)
HORIZON_CONTEXT_FILE = (
    RQ2_PACKAGE_DIR
    / "output"
    / "model_c_primary"
    / "tables"
    / "model_c_sensitivity_results.csv"
)

OUTPUT_DIR = (
    RQ2_PACKAGE_DIR / "output" / "developmental_16_20q"
)
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = (
    RQ2_PACKAGE_DIR / "figures_output" / "developmental_16_20q"
)

PREDICTIONS_FILE = OUTPUT_DIR / "heldout_predictions_30split.csv.gz"
SPLIT_METRICS_FILE = TABLES_DIR / "split_metrics.csv"
LEARNER_SCORES_FILE = OUTPUT_DIR / "company_learner_scores.csv.gz"
CONSENSUS_SCORES_FILE = OUTPUT_DIR / "company_consensus_scores.csv"
MODEL_METRICS_FILE = TABLES_DIR / "model_performance.csv"
LEARNER_METRICS_FILE = TABLES_DIR / "learner_performance.csv"
INFERENCE_FILE = TABLES_DIR / "paired_inference.csv"
BOOTSTRAP_DRAWS_FILE = OUTPUT_DIR / "paired_bootstrap_draws.npz"
FIT_MANIFEST_FILE = OUTPUT_DIR / "model_fit_manifest.json"
RESULT_FILE = OUTPUT_DIR / "developmental_16_20q_conclusion.json"
RQ1_INTEGRITY_FILE = OUTPUT_DIR / "rq1_integrity_check.json"
FIGURE_MANIFEST_FILE = FIGURES_DIR / "figure_manifest.json"

EVENT_TIME_BAND = "16-20"
BAND_LOWER_Q = 16.0
BAND_UPPER_Q = 20.0
TARGET_LEAD_Q = 18.0
EVENT_TIME_RULE = "(16, 20] quarters before the locked endpoint"

MODELS = ("Model_A", "Model_B", "Model_C")
LEARNERS = ("Logistic", "LightGBM", "XGBoost")
EXPECTED_FEATURE_COUNTS = {
    "Model_A": 15,
    "Model_B": 29,
    "Model_C": 44,
}
EXPECTED_COMPANIES = 93
EXPECTED_BANKRUPTCY = 43
EXPECTED_COMPARISON = 50
EXPECTED_SPLITS = 30

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 20_000
PERMUTATION_ITERATIONS = 20_000
RESAMPLE_CHUNK = 500
MINIMUM_AUC_GAIN = 0.03
ALPHA = 0.05

EXPECTED_RESULTS = {
    "Model_A": {
        "roc_auc": 0.6986046511627907,
        "pr_auc": 0.6504655078118389,
    },
    "Model_B": {
        "roc_auc": 0.6411627906976745,
        "pr_auc": 0.7326631749229209,
    },
    "Model_C": {
        "roc_auc": 0.8153488372093024,
        "pr_auc": 0.8045747073687427,
    },
    "Model_C-Model_A": {
        "auc_difference": 0.11674418604651171,
        "ci95_low": 0.020000000000000018,
        "ci95_high": 0.2160465116279069,
        "one_sided_p": 0.010599470026498675,
    },
    "Model_C-Model_B": {
        "auc_difference": 0.17418604651162795,
        "ci95_low": 0.08232558139534885,
        "ci95_high": 0.2723255813953488,
        "one_sided_p": 0.0000999950002499875,
    },
}


def ensure_output_dirs() -> None:
    """Create only RQ2-owned output directories."""
    for path in (OUTPUT_DIR, TABLES_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
