# -*- coding: utf-8 -*-
"""Configuration for the descriptive analysis of Model B identification outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Final

STATS_DIR: Final[Path] = Path(__file__).resolve().parent
IDENTIFICATION_DIR: Final[Path] = STATS_DIR.parent
PROJECT_ROOT: Final[Path] = IDENTIFICATION_DIR.parent

DEFAULT_A_MIJ_PATH: Final[Path] = IDENTIFICATION_DIR / "output" / "a_mij__sentence_ctx.csv"
DEFAULT_SENTENCE_PATH: Final[Path] = IDENTIFICATION_DIR / "output" / "sentences_scored_llm_ctx.csv"
DEFAULT_OUTPUT_DIR: Final[Path] = STATS_DIR / "output"

RISK_ORDER: Final[list[str]] = [
    "risk_uncertainty",
    "risk_legal",
    "risk_constraint",
    "risk_external",
]

RISK_LABELS: Final[dict[str, str]] = {
    "risk_uncertainty": "Uncertainty",
    "risk_legal": "Legal / regulatory",
    "risk_constraint": "Internal constraint",
    "risk_external": "External shock",
}

# Muted, print-friendly colors inspired by the visual language already used in MS2.
RISK_COLORS: Final[dict[str, str]] = {
    "risk_uncertainty": "#53627A",
    "risk_legal": "#6B8DB5",
    "risk_constraint": "#A8C08D",
    "risk_external": "#CF876E",
}

SOURCE_ORDER: Final[list[str]] = ["Type_1", "Type_2", "Type_3"]
SOURCE_LABELS: Final[dict[str, str]] = {
    "Type_1": "Acquisition / merger",
    "Type_2": "Bankruptcy",
    "Type_3": "Liquidation",
}

# Compact paper tables retain these roles individually; all remaining roles are pooled.
DEFAULT_TOP_ROLES: Final[int] = 8
DEFAULT_TOP_ROLE_THEME_CELLS: Final[int] = 10

# The call operator is retained in formal tables because it is present in a_mij, but it is
# excluded from the language word cloud by default because boilerplate turn-taking language can
# dominate a lexical visualization without adding economic content.
WORDCLOUD_EXCLUDED_ROLES: Final[set[str]] = {"Operator"}
ANALYST_ROLE_NAMES: Final[set[str]] = {"Analyst"}

CUSTOM_STOPWORDS: Final[set[str]] = {
    "able", "about", "above", "actually", "afternoon", "again", "against", "also",
    "analyst", "analysts", "answer", "answers", "around", "back", "based", "basically",
    "before", "being", "believe", "call", "called", "calling", "calls", "certainly",
    "company", "companies", "conference", "continue", "could", "day", "days", "discussion",
    "earnings", "event", "every", "first", "fiscal", "following", "forward", "gentlemen",
    "good", "great", "hello", "here", "hi", "hold", "hope", "inc", "including", "just",
    "ladies", "last", "like", "line", "look", "looking", "made", "make", "many", "may",
    "morning", "much", "next", "now", "number", "okay", "operator", "page", "part",
    "people", "please", "presentation", "quarter", "question", "questions", "quite", "right",
    "said", "say", "second", "see", "slide", "speaker", "speaking", "sure", "take", "talk",
    "talking", "thank", "thanks", "today", "together", "transcript", "turn", "two", "us",
    "use", "used", "using", "want", "wanted", "way", "well", "welcome", "would", "year",
    "years", "yes", "yeah",
    # Conversational and generic earnings-call fillers that otherwise dominate lexical clouds.
    "bit", "come", "comes", "coming", "compared", "currently", "definitely",
    "did", "does", "doing", "don", "end", "expect", "expected", "expecting",
    "fourth", "given", "going", "got", "guess", "i'd", "i'll", "i'm", "i've",
    "kind", "know", "little", "lot", "maybe", "mean", "million",
    "months", "new", "obviously", "overall", "period",
    "potential", "pretty", "probably", "provide", "provided", "really", "related",
    "seeing", "share", "significant", "start", "strong", "stuff",
    "term", "terms", "they'll", "they're", "they've", "thing", "things", "think",
    "that's", "there's", "we'll", "we're", "we've", "you're", "it's", "don't",
    "chief", "vice", "counsel", "host", "commentary", "introduce", "introduced",
    "approximately", "best", "luck", "officer", "hand", "ended", "september",
    "roughly", "compares", "highest", "recall", "display", "displays", "hey", "guys",
}
