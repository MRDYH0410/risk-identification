"""Build RQ1-compatible, pre-endpoint earnings-call landmark documents.

TF-IDF uses all sentences in a call.  The 56 role-theme features use the
same a_mij definition as the updated RQ1 Model B.  Separately, the 24 most
risk-salient sentences per call are saved for the five-block FinBERT
representation.  All dates are joined to the primary 149-firm data contract
and no call on or after its endpoint is retained.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import (
    AMIJ_FEATURES, CALL_DOCUMENTS, CALL_TOP_SENTENCES, DATA_CONTRACT_FILE,
    FULL_SENTENCE_FILE, ROLES, THEMES, TOP_SENTENCES_PER_CALL, ensure_dirs,
)
from .utils import clean_text, parse_call_date, write_json

USECOLS = [
    "company_id", "source_type", "doc_id", "text", "speaker_role",
    "sc_near_risk_ratio", "llm_pred_prob",
    *[f"prob_{theme}" for theme in THEMES],
]
KEYS = ["company_id", "source_type", "doc_id", "call_date"]


def _contract() -> pd.DataFrame:
    data = pd.read_csv(DATA_CONTRACT_FILE, dtype={"finance_company_id": str})
    eligible = data["primary_eligible"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
    data = data.loc[eligible].copy()
    data["event_date"] = pd.to_datetime(data["event_date"], errors="coerce")
    if len(data) != 149:
        raise AssertionError(f"Expected 149 primary firms; observed {len(data)}")
    return data[[
        "finance_company_id", "text_company_id", "source_type", "outcome_z",
        "outcome_name", "event_date", "event_date_source", "exact_event_date",
    ]].drop_duplicates()


def build_call_documents(
    top_sentences: int = TOP_SENTENCES_PER_CALL, rebuild: bool = False
) -> pd.DataFrame:
    ensure_dirs()
    if CALL_DOCUMENTS.exists() and CALL_TOP_SENTENCES.exists() and not rebuild:
        return pd.read_csv(
            CALL_DOCUMENTS, compression="gzip", parse_dates=["call_date"]
        )

    contract = _contract()
    map_cols = {
        (str(r.text_company_id), str(r.source_type)): r
        for r in contract.itertuples(index=False)
    }
    mapped_keys = set(map_cols)
    partial_docs: list[pd.DataFrame] = []
    partial_amij: list[pd.DataFrame] = []
    selected: list[pd.DataFrame] = []

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            FULL_SENTENCE_FILE, usecols=USECOLS, chunksize=150_000,
            low_memory=False,
        ),
        start=1,
    ):
        key_mask = [
            (str(company), str(source)) in mapped_keys
            for company, source in zip(chunk["company_id"], chunk["source_type"])
        ]
        chunk = chunk.loc[key_mask].copy()
        if chunk.empty:
            continue
        chunk["call_date"] = chunk["doc_id"].map(parse_call_date)
        chunk["_event_date"] = [
            map_cols[(str(company), str(source))].event_date
            for company, source in zip(chunk["company_id"], chunk["source_type"])
        ]
        chunk = chunk.loc[
            chunk["call_date"].notna()
            & pd.to_datetime(chunk["_event_date"], errors="coerce").notna()
            & (chunk["call_date"] < pd.to_datetime(chunk["_event_date"]))
        ].copy()
        if chunk.empty:
            continue

        chunk["text"] = chunk["text"].fillna("").astype(str)
        chunk["speaker_role"] = chunk["speaker_role"].fillna("").astype(str)
        chunk["salience"] = (
            pd.to_numeric(chunk["sc_near_risk_ratio"], errors="coerce").fillna(0)
            + pd.to_numeric(chunk["llm_pred_prob"], errors="coerce").fillna(0)
        )
        for theme in THEMES:
            col = f"prob_{theme}"
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0.0)

        part = chunk.groupby(KEYS, as_index=False).agg(
            document=("text", lambda values: " ".join(values.astype(str))),
            n_sentences_total=("text", "size"),
            n_risk_salient=(
                "sc_near_risk_ratio",
                lambda values: int(
                    (pd.to_numeric(values, errors="coerce").fillna(0) > 0).sum()
                ),
            ),
            salience_sum=("salience", "sum"),
        )
        partial_docs.append(part)

        role_chunk = chunk.loc[chunk["speaker_role"].isin(ROLES)]
        if not role_chunk.empty:
            pieces = []
            for theme in THEMES:
                piece = (
                    role_chunk.groupby(
                        [*KEYS, "speaker_role"], as_index=False
                    )[f"prob_{theme}"].sum()
                    .rename(columns={f"prob_{theme}": "sum_prob"})
                )
                piece["theme"] = theme
                pieces.append(piece)
            partial_amij.append(pd.concat(pieces, ignore_index=True))

        selected.append(
            chunk.sort_values("salience", ascending=False)
            .groupby(KEYS, as_index=False)
            .head(top_sentences)[
                [*KEYS, "text", "salience", *[f"prob_{t}" for t in THEMES]]
            ]
        )
        print(f"sentence chunk {chunk_number} complete", flush=True)

    if not partial_docs:
        raise RuntimeError("No pre-endpoint sentence rows matched the data contract")

    docs = pd.concat(partial_docs, ignore_index=True)
    docs = docs.groupby(KEYS, as_index=False).agg(
        document=("document", " ".join),
        n_sentences_total=("n_sentences_total", "sum"),
        n_risk_salient=("n_risk_salient", "sum"),
        salience_sum=("salience_sum", "sum"),
    )
    docs["mean_salience"] = (
        docs["salience_sum"]
        / docs["n_sentences_total"].replace(0, np.nan)
    ).fillna(0.0)
    docs = docs.drop(columns=["salience_sum"])

    amij_long = pd.concat(partial_amij, ignore_index=True)
    amij_long = amij_long.groupby(
        [*KEYS, "speaker_role", "theme"], as_index=False
    )["sum_prob"].sum()
    denom = amij_long.groupby(
        [*KEYS, "speaker_role"]
    )["sum_prob"].transform("sum")
    amij_long["a_mij"] = amij_long["sum_prob"] / np.maximum(denom, 1e-12)
    amij_long["feature"] = (
        "amij__" + amij_long["speaker_role"] + "__" + amij_long["theme"]
    )
    amij = amij_long.pivot_table(
        index=KEYS, columns="feature", values="a_mij", fill_value=0
    ).reset_index()
    for feature in AMIJ_FEATURES:
        if feature not in amij:
            amij[feature] = 0.0
    amij = amij[[*KEYS, *AMIJ_FEATURES]]

    top = pd.concat(selected, ignore_index=True)
    top = (
        top.sort_values("salience", ascending=False)
        .groupby(KEYS, as_index=False)
        .head(top_sentences)
        .sort_values([*KEYS, "salience"], ascending=[True, True, True, True, False])
    )
    top["sentence_rank"] = top.groupby(KEYS).cumcount() + 1

    docs = docs.merge(amij, on=KEYS, how="left", validate="one_to_one")
    docs[list(AMIJ_FEATURES)] = docs[list(AMIJ_FEATURES)].fillna(0.0)
    docs["n_selected_sentences"] = docs[KEYS].merge(
        top.groupby(KEYS).size().rename("n_selected_sentences").reset_index(),
        on=KEYS, how="left",
    )["n_selected_sentences"].fillna(0).astype(int)

    mapping = contract.rename(columns={"text_company_id": "company_id"})
    docs = docs.merge(
        mapping, on=["company_id", "source_type"], how="inner",
        validate="many_to_one",
    )
    docs["text_company_id"] = docs["company_id"].astype(str)
    docs["document"] = [
        clean_text(text, company)
        for text, company in zip(docs["document"], docs["company_id"])
    ]
    docs["call_id"] = (
        docs["source_type"].astype(str) + "::"
        + docs["finance_company_id"].astype(str) + "::"
        + docs["call_date"].dt.strftime("%Y-%m-%d")
    )
    docs = (
        docs.sort_values(["finance_company_id", "call_date", "doc_id"])
        .drop_duplicates("call_id", keep="last")
        .reset_index(drop=True)
    )

    top = top.merge(
        docs[[*KEYS, "call_id"]], on=KEYS, how="inner", validate="many_to_one"
    ).sort_values(["call_id", "sentence_rank"])
    docs.to_csv(
        CALL_DOCUMENTS, index=False, compression="gzip", encoding="utf-8"
    )
    top.to_csv(
        CALL_TOP_SENTENCES, index=False, compression="gzip", encoding="utf-8"
    )
    write_json(
        {
            "calls": int(len(docs)),
            "companies": int(docs["finance_company_id"].nunique()),
            "date_min": docs["call_date"].min(),
            "date_max": docs["call_date"].max(),
            "median_total_sentences": float(docs["n_sentences_total"].median()),
            "median_selected_sentences": float(
                docs["n_selected_sentences"].median()
            ),
            "top_sentences_per_call": int(top_sentences),
            "a_mij_features": len(AMIJ_FEATURES),
            "post_endpoint_calls": 0,
        },
        CALL_DOCUMENTS.with_suffix(".summary.json"),
    )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--top-sentences", type=int, default=TOP_SENTENCES_PER_CALL
    )
    args = parser.parse_args()
    data = build_call_documents(args.top_sentences, args.rebuild)
    print(
        f"Saved {len(data):,} call documents for "
        f"{data.finance_company_id.nunique()} firms"
    )


if __name__ == "__main__":
    main()
