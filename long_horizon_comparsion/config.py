"""Configuration for the active Model C-centred RQ2 experiment.

The directory name ``long_horizon_comparsion`` is retained for backward
compatibility with the project layout supplied by the authors.
"""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
INPUT_DIR = PACKAGE_DIR / "input"
OUTPUT_DIR = PACKAGE_DIR / "output"
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = PACKAGE_DIR / "figures_output"

FULL_SENTENCE_FILE = (
    PROJECT_ROOT / "identification" / "output"
    / "sentences_scored_llm_ctx_finbert.csv"
)
DATA_CONTRACT_FILE = (
    PROJECT_ROOT / "finance_identification" / "output" / "data_contract.csv"
)
FINANCE_ROOT = PROJECT_ROOT / "grasp_data" / "finance_grasp"

CALL_DOCUMENTS = INTERMEDIATE_DIR / "call_documents.csv.gz"
CALL_TOP_SENTENCES = INTERMEDIATE_DIR / "call_top24_sentences.csv.gz"
FINANCIAL_LANDMARKS = INTERMEDIATE_DIR / "financial_landmarks.csv.gz"

RANDOM_SEED = 42
TOP_SENTENCES_PER_CALL = 24
MIN_SENTENCES_PER_CALL = 20
FIXED_FPR = 0.05
DISCLOSURE_LAG_DAYS = 90

FINANCIAL_FEATURES = [
    "firm_return_1y",
    "market_dd_proxy",
    "book_dd_proxy",
    "market_dd_available",
    "market_equity_m",
    "roa",
    "current_ratio",
    "quick_ratio",
    "cfo_current_liabilities",
    "free_cash_flow_margin",
    "total_debt_total_assets_pct",
    "total_debt_equity_pct",
    "lt_debt_total_assets",
    "price_book",
    "tb3ms_decimal",
]

FORBIDDEN_PRIMARY_FEATURES = {
    "distance_to_default", "asset_default_gap_ratio", "default_point_used"
}

THEMES = (
    "risk_uncertainty", "risk_legal", "risk_constraint", "risk_external"
)
ROLES = (
    "Analyst", "CEO", "CFO", "CIO", "COO", "CTO", "Chair",
    "EVP", "Head", "IR", "Operator", "President", "SVP", "VP",
)
AMIJ_FEATURES = tuple(
    f"amij__{role}__{theme}" for role in ROLES for theme in THEMES
)
RATIO_LABELS = {
    "roa": ("Return on Assets", "= Return on Assets (%)"),
    "current_ratio": ("Current Ratio (x)",),
    "quick_ratio": ("Quick Ratio (x)",),
    "cfo_current_liabilities": ("CFO/Current Liabilities",),
    "free_cash_flow_margin": ("Free Cash Flow Margin",),
    "total_debt_total_assets_pct": ("Total Debt/Total Assets (%)",),
    "total_debt_equity_pct": ("Total Debt/Equity (%)",),
    "lt_debt_total_assets": ("LT Debt/Total Assets",),
    "shares_outstanding_m": (
        "Total Shares Outstanding  (M)",
        "Diluted Shares Outstanding  (M)",
        "Basic Shares Outstanding  (M)",
    ),
    "price_book": ("Price/Book Value",),
}


def ensure_dirs() -> None:
    for path in (
        INPUT_DIR,
        OUTPUT_DIR,
        INTERMEDIATE_DIR,
        TABLES_DIR,
        FIGURES_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
