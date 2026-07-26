# -*- coding: utf-8 -*-
"""Rebuild Model B company representations under the shared cutoff contract.

The finalized sentence probabilities are not re-tuned.  This script removes
post-cutoff calls, recomputes the backward-compatible a_mij table, and rebuilds
the label-free FinBERT company embedding from the 24 most risk-salient eligible
sentences.  Output schemas remain compatible with the prediction pipeline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
OUT = ROOT / "output"
CONTRACT = PROJECT_ROOT / "finance_identification" / "output" / "data_contract.csv"
FULL_SENTENCE_SOURCE = OUT / "sentences_scored_llm_ctx_finbert.csv"
SENTENCE_OUT = OUT / "sentences_scored_llm_ctx.csv"
AMIJ_OUT = OUT / "a_mij__sentence_ctx.csv"
AMIJ_FINBERT_OUT = OUT / "a_mij__sentence_ctx_finbert.csv"
EMBEDDING_OUT = OUT / "company_finbert_embeddings.csv"
SUMMARY_OUT = OUT / "cutoff_text_build_summary.json"

MODEL = os.environ.get("FINBERT_MODEL", "ProsusAI/finbert")
TOP_SENTENCES = int(os.environ.get("FINBERT_TOP_PER_FIRM", "24"))
BATCH_SIZE = int(os.environ.get("FINBERT_BATCH", "32"))
THEMES = ["risk_uncertainty", "risk_legal", "risk_constraint", "risk_external"]


def _mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.unsqueeze(-1)
    return (last_hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1)


def _encode(texts: list[str]) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, local_files_only=True)
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            tokenized = tokenizer(
                texts[start:start + BATCH_SIZE], padding=True, truncation=True,
                max_length=128, return_tensors="pt",
            )
            pooled = _mean_pool(model(**tokenized).last_hidden_state, tokenized["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            batches.append(pooled.cpu().numpy())
    return np.vstack(batches).astype("float32")


def _load_contract() -> pd.DataFrame:
    contract = pd.read_csv(CONTRACT)
    eligible = contract["primary_eligible"].astype(str).str.lower().isin(["true", "1", "yes"])
    contract = contract.loc[eligible, ["text_company_id", "source_type", "cutoff_date"]].copy()
    contract["cutoff_date"] = pd.to_datetime(contract["cutoff_date"], errors="coerce")
    return contract


def _filter_sentences(contract: pd.DataFrame) -> pd.DataFrame:
    if not FULL_SENTENCE_SOURCE.exists():
        raise FileNotFoundError(f"Missing full sentence source: {FULL_SENTENCE_SOURCE}")
    chunks = []
    for chunk in pd.read_csv(FULL_SENTENCE_SOURCE, chunksize=150_000, low_memory=False):
        chunk["doc_date"] = pd.to_datetime(
            chunk["doc_id"].astype(str).str.extract(r"_(\d{4}-\d{2}-\d{2})_", expand=False),
            errors="coerce",
        )
        chunk = chunk.merge(
            contract, left_on=["company_id", "source_type"],
            right_on=["text_company_id", "source_type"], how="inner",
        )
        chunk = chunk.loc[chunk["doc_date"] <= chunk["cutoff_date"]].copy()
        chunks.append(chunk.drop(columns=["text_company_id"]))
    data = pd.concat(chunks, ignore_index=True)
    if data.empty:
        raise AssertionError("Cutoff filter removed all Model B sentences")
    if not (data["doc_date"] <= data["cutoff_date"]).all():
        raise AssertionError("Post-cutoff text remained in Model B")
    return data


def _build_amij(data: pd.DataFrame) -> pd.DataFrame:
    prob_cols = [f"prob_{theme}" for theme in THEMES]
    long = data.melt(
        id_vars=["company_id", "speaker_role", "source_type"],
        value_vars=prob_cols, var_name="risk_bucket", value_name="prob",
    )
    long["risk_bucket"] = long["risk_bucket"].str.replace("prob_", "", regex=False)
    long["prob"] = pd.to_numeric(long["prob"], errors="coerce").fillna(0.0)
    result = (
        long.groupby(["company_id", "speaker_role", "risk_bucket", "source_type"], as_index=False)
        .agg(sum_prob=("prob", "sum"), N_sent=("prob", "count"))
        .rename(columns={"speaker_role": "role"})
    )
    totals = result.groupby(["company_id", "role", "source_type"])["sum_prob"].transform("sum")
    result["a_mij"] = result["sum_prob"] / np.maximum(totals, 1e-12)
    return result[["company_id", "role", "risk_bucket", "sum_prob", "N_sent", "a_mij", "source_type"]]


def _build_embeddings(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["text"] = data["text"].fillna("").astype(str)
    data["salience"] = (
        pd.to_numeric(data["sc_near_risk_ratio"], errors="coerce").fillna(0.0)
        + pd.to_numeric(data["llm_pred_prob"], errors="coerce").fillna(0.0)
    )
    selected = (
        data.sort_values(["company_id", "source_type", "salience"], ascending=[True, True, False])
        .groupby(["company_id", "source_type"], as_index=False)
        .head(TOP_SENTENCES)
        .reset_index(drop=True)
    )
    embeddings = _encode(selected["text"].tolist())
    prob = selected[[f"prob_{theme}" for theme in THEMES]].apply(pd.to_numeric, errors="coerce").fillna(0.25).to_numpy(float)
    prob /= np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
    rows = []
    for (company, source_type), index in selected.groupby(["company_id", "source_type"]).groups.items():
        idx = np.asarray(list(index), dtype=int)
        sentence_embeddings = embeddings[idx]
        weights = prob[idx]
        vectors = [sentence_embeddings.mean(axis=0)]
        for theme_index in range(len(THEMES)):
            vectors.append(
                (sentence_embeddings * weights[:, theme_index, None]).sum(axis=0)
                / max(weights[:, theme_index].sum(), 1e-12)
            )
        vector = np.concatenate(vectors)
        rows.append({
            "text_company_id": company,
            "source_type": source_type,
            **{f"finbert__{i:04d}": float(value) for i, value in enumerate(vector)},
        })
    return pd.DataFrame(rows)


def main() -> None:
    contract = _load_contract()
    data = _filter_sentences(contract)
    amij = _build_amij(data)
    embeddings = _build_embeddings(data)

    # doc_date and cutoff_date are construction-audit fields; the formal s_mijk
    # interface retains the legacy column set.
    sentence_export = data.drop(columns=["doc_date", "cutoff_date"], errors="ignore")
    sentence_export.to_csv(SENTENCE_OUT, index=False, encoding="utf-8-sig")
    amij.to_csv(AMIJ_OUT, index=False, encoding="utf-8-sig")
    amij.to_csv(AMIJ_FINBERT_OUT, index=False, encoding="utf-8-sig")
    embeddings.to_csv(EMBEDDING_OUT, index=False, encoding="utf-8-sig")
    SUMMARY_OUT.write_text(json.dumps({
        "contract_companies": int(len(contract)),
        "sentence_rows": int(len(sentence_export)),
        "document_count": int(data["doc_id"].nunique()),
        "text_companies": int(data[["company_id", "source_type"]].drop_duplicates().shape[0]),
        "a_mij_rows": int(len(amij)),
        "top_sentences_per_firm": TOP_SENTENCES,
        "finbert_embedding_dimensions": int(len([c for c in embeddings if c.startswith("finbert__")])),
        "post_cutoff_sentence_rows": 0,
        "label_used_in_identification": False,
    }, indent=2), encoding="utf-8")
    print(SENTENCE_OUT, AMIJ_OUT, EMBEDDING_OUT, sep="\n")


if __name__ == "__main__":
    main()

