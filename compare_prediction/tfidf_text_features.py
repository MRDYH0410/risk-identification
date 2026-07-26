# -*- coding: utf-8 -*-
"""Construct the final label-free company documents used by Model B/C."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = ROOT / "identification" / "output" / "sentences_scored_llm_ctx.csv"
CACHE = (
    ROOT
    / "compare_prediction"
    / "output"
    / "prepared_inputs"
    / "company_documents.csv.gz"
)


def build_documents(top_sentences: int = 1500, rebuild: bool = False) -> pd.DataFrame:
    """Select risk-salient sentences without labels and build one document/firm."""
    cache_is_current = (
        CACHE.exists() and SENTENCES.exists()
        and CACHE.stat().st_mtime >= SENTENCES.stat().st_mtime
    )
    if cache_is_current and not rebuild:
        return pd.read_csv(CACHE, compression="gzip")
    use = ["company_id", "source_type", "text", "sc_near_risk_ratio", "llm_pred_prob"]
    d = pd.read_csv(SENTENCES, usecols=use, low_memory=False)
    d["text"] = d["text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True)
    d["salience"] = (pd.to_numeric(d["sc_near_risk_ratio"], errors="coerce").fillna(0.0)
                     + pd.to_numeric(d["llm_pred_prob"], errors="coerce").fillna(0.0))
    d["sentence_order"] = np.arange(len(d))
    d = (d.sort_values(["company_id", "source_type", "salience"], ascending=[True, True, False])
           .groupby(["company_id", "source_type"], as_index=False).head(top_sentences)
           .sort_values("sentence_order"))
    docs = (d.groupby(["company_id", "source_type"], sort=False)["text"]
              .apply(lambda x: " ".join(x)).reset_index()
              .rename(columns={"company_id": "text_company_id", "text": "document"}))
    cleaned = []
    for name, text in zip(docs["text_company_id"], docs["document"]):
        text = re.sub(re.escape(str(name)), " ", str(text), flags=re.I)
        text = re.sub(r"\b(?:q[1-4]|fy)\s*\d{2,4}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b", " ", text, flags=re.I)
        text = re.sub(r"\b(?:earnings|conference)\s+call\b", " ", text, flags=re.I)
        cleaned.append(re.sub(r"\s+", " ", text).strip())
    docs["document"] = cleaned
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    docs.to_csv(CACHE, index=False, compression="gzip", encoding="utf-8")
    return docs
