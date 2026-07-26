# -*- coding: utf-8 -*-
"""Out-of-fold Model C attribution for the three focal prediction learners.

Learners
--------
1. TF-IDF/FinBERT multinomial Logistic
2. fixed 50/50 LightGBM-XGBoost Ensemble
3. FT-Transformer

All transformations are fitted within each outer training fold. Attribution is
computed on the corresponding validation fold by coherent modality/feature
permutation or textual role/theme occlusion.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from compare_prediction.common import load_prepared_table, load_splits, split_ids_for


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "compare_prediction" / "output" / "attribution_three_learners"
SENTENCES = ROOT / "identification" / "output" / "sentences_scored_llm_ctx.csv"
EMBEDDINGS = ROOT / "identification" / "output" / "company_finbert_embeddings.csv"
AMIJ = ROOT / "identification" / "output" / "a_mij__sentence_ctx.csv"
LABELS = [1, 2, 3]
ROLES = ["Analyst", "Operator", "President", "CEO", "CFO", "CTO", "IR", "Chair"]
THEMES = ["risk_constraint", "risk_external", "risk_legal", "risk_uncertainty"]
LEARNERS = ["Logistic", "Ensemble", "FT-Transformer"]

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class FTTransformer(nn.Module):
    """The same fixed FT-Transformer architecture used by the prediction run."""

    def __init__(self, n_features: int, d_token: int = 16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_token))
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=4,
            dim_feedforward=32,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Linear(d_token, 3)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        return self.head(self.encoder(tokens).mean(1))


def seed_all(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def fit_ft_transformer(x: np.ndarray, y: np.ndarray, seed: int) -> FTTransformer:
    seed_all(seed)
    model = FTTransformer(x.shape[1])
    counts = np.bincount(y - 1, minlength=3)
    weights = len(y) / (3 * np.maximum(counts, 1))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y - 1, dtype=torch.long),
        ),
        batch_size=16,
        shuffle=True,
        generator=generator,
    )
    model.train()
    for _ in range(10):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    return model


def clean(company_name: str, text: str) -> str:
    text = re.sub(re.escape(str(company_name)), " ", str(text), flags=re.I)
    text = re.sub(
        r"\b(?:q[1-4]|fy)\s*\d{2,4}\b|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        " ",
        text,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", text).strip()


def load_sentence_blocks() -> dict:
    usecols = [
        "company_id",
        "source_type",
        "text",
        "speaker_role",
        "llm_pred_bucket",
        "sc_near_risk_ratio",
        "llm_pred_prob",
    ]
    frame = pd.read_csv(SENTENCES, usecols=usecols, low_memory=False)
    frame["text"] = frame["text"].fillna("").astype(str)
    frame["_salience"] = (
        pd.to_numeric(frame["sc_near_risk_ratio"], errors="coerce").fillna(0)
        + pd.to_numeric(frame["llm_pred_prob"], errors="coerce").fillna(0)
    )
    frame["_order"] = np.arange(len(frame))
    frame = (
        frame.sort_values(
            ["company_id", "source_type", "_salience"],
            ascending=[True, True, False],
        )
        .groupby(["company_id", "source_type"], as_index=False)
        .head(1500)
        .sort_values("_order")
    )
    return {
        (str(company), str(source)): list(
            zip(group["text"].astype(str), group["speaker_role"].astype(str), group["llm_pred_bucket"].astype(str))
        )
        for (company, source), group in frame.groupby(
            ["company_id", "source_type"], sort=False
        )
    }


def build_documents(rows, blocks, kind=None, value=None) -> list[str]:
    documents = []
    for _, row in rows.iterrows():
        parts = blocks.get((str(row.text_company_id), str(row.source_type)), [])
        if kind == "role":
            parts = [item for item in parts if item[1] != value]
        elif kind == "theme":
            parts = [item for item in parts if item[2] != value]
        elif kind == "role_theme":
            parts = [
                item
                for item in parts
                if not (item[1] == value[0] and item[2] == value[1])
            ]
        documents.append(
            clean(row.text_company_id, " ".join(item[0] for item in parts))
        )
    return documents


def predict_probabilities(models, tfidf, semantic, finance) -> dict[str, np.ndarray]:
    text_dense = models["text_pca"].transform(tfidf.toarray())
    finbert_dense = models["finbert_pca"].transform(semantic[:, :3840])
    amij_dense = models["amij_scaler"].transform(semantic[:, 3840:])
    dense = np.hstack([text_dense, finbert_dense, amij_dense, finance]).astype(
        np.float32
    )
    sparse = hstack([tfidf, csr_matrix(dense[:, 16:])], format="csr")
    with torch.no_grad():
        ft_prob = torch.softmax(
            models["ft"](torch.tensor(dense, dtype=torch.float32)), dim=1
        ).numpy()
    return {
        "Logistic": models["logistic"].predict_proba(sparse),
        "Ensemble": 0.5 * models["lightgbm"].predict_proba(dense)
        + 0.5 * models["xgboost"].predict_proba(dense),
        "FT-Transformer": ft_prob,
    }


def append_attribution(
    rows,
    split_id,
    learner,
    group_type,
    group,
    y_true,
    baseline,
    perturbed,
) -> None:
    baseline = baseline / np.maximum(baseline.sum(axis=1, keepdims=True), 1e-12)
    perturbed = perturbed / np.maximum(perturbed.sum(axis=1, keepdims=True), 1e-12)
    baseline_true = baseline[np.arange(len(y_true)), y_true - 1]
    perturbed_true = perturbed[np.arange(len(y_true)), y_true - 1]
    for outcome in [0, 1, 2, 3]:
        mask = np.ones(len(y_true), dtype=bool) if outcome == 0 else y_true == outcome
        rows.append(
            {
                "split_id": int(split_id),
                "learner": learner,
                "group_type": group_type,
                "group": group,
                "outcome_z": outcome,
                "n": int(mask.sum()),
                "probability_drop": float(
                    (baseline_true - perturbed_true)[mask].mean()
                ),
                "logloss_increase": float(
                    log_loss(y_true[mask], perturbed[mask], labels=LABELS)
                    - log_loss(y_true[mask], baseline[mask], labels=LABELS)
                ),
            }
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = load_sentence_blocks()
    base = load_prepared_table("Model_C")
    embeddings = pd.read_csv(EMBEDDINGS)
    amij = pd.read_csv(AMIJ)
    amij["key"] = "amij__" + amij["role"].astype(str) + "__" + amij["risk_bucket"].astype(str)
    amij_wide = (
        amij.pivot_table(
            index=["company_id", "source_type"],
            columns="key",
            values="a_mij",
            fill_value=0,
        )
        .reset_index()
        .rename(columns={"company_id": "text_company_id"})
    )
    base = (
        base.merge(embeddings, on=["text_company_id", "source_type"])
        .merge(amij_wide, on=["text_company_id", "source_type"], how="left")
        .set_index("comparison_id", drop=False)
    )
    finance_cols = sorted(col for col in base if col.startswith("fin__"))
    embedding_cols = sorted(col for col in base if col.startswith("finbert__"))
    amij_cols = sorted(col for col in base if col.startswith("amij__"))
    splits = load_splits()
    partial_path = OUT / "importance_by_split.partial.csv"
    force_rebuild = os.environ.get("FORCE_REBUILD", "0") == "1"
    previous = (
        pd.DataFrame()
        if force_rebuild or not partial_path.exists()
        else pd.read_csv(partial_path)
    )
    rows = previous.to_dict("records") if len(previous) else []
    split_ids = sorted(splits["split_id"].unique())
    max_splits = int(os.environ.get("MAX_SPLITS", "0"))
    if max_splits:
        split_ids = split_ids[:max_splits]
    completed = set(previous["split_id"].unique()) if len(previous) else set()

    for split_id in [sid for sid in split_ids if sid not in completed]:
        train_ids, validation_ids = split_ids_for(splits, int(split_id))
        train = base.loc[train_ids]
        validation = base.loc[validation_ids]
        y_train = train["outcome_z"].to_numpy(int)
        y_validation = validation["outcome_z"].to_numpy(int)

        vectorizer = TfidfVectorizer(
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=20000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        train_tfidf = vectorizer.fit_transform(build_documents(train, blocks))
        validation_tfidf = vectorizer.transform(build_documents(validation, blocks))
        text_pca = PCA(
            n_components=16, whiten=True, random_state=142 + int(split_id)
        ).fit(train_tfidf.toarray())

        finance_imputer = SimpleImputer(strategy="median")
        finance_scaler = StandardScaler()
        finance_train = finance_scaler.fit_transform(
            finance_imputer.fit_transform(train[finance_cols])
        )
        finance_validation = finance_scaler.transform(
            finance_imputer.transform(validation[finance_cols])
        )

        embedding_imputer = SimpleImputer(strategy="median")
        embedding_train = embedding_imputer.fit_transform(train[embedding_cols])
        embedding_validation = embedding_imputer.transform(validation[embedding_cols])
        finbert_pca = PCA(
            n_components=24, whiten=True, random_state=42 + int(split_id)
        ).fit(embedding_train)

        amij_imputer = SimpleImputer(strategy="constant", fill_value=0)
        amij_train = amij_imputer.fit_transform(train[amij_cols])
        amij_validation = amij_imputer.transform(validation[amij_cols])
        amij_scaler = StandardScaler().fit(amij_train)

        semantic_train = np.hstack([embedding_train, amij_train])
        semantic_validation = np.hstack([embedding_validation, amij_validation])
        dense_train = np.hstack(
            [
                text_pca.transform(train_tfidf.toarray()),
                finbert_pca.transform(embedding_train),
                amij_scaler.transform(amij_train),
                finance_train,
            ]
        ).astype(np.float32)
        sparse_train = hstack(
            [train_tfidf, csr_matrix(dense_train[:, 16:])], format="csr"
        )
        sample_weight = compute_sample_weight("balanced", y_train)
        models = {
            "text_pca": text_pca,
            "finbert_pca": finbert_pca,
            "amij_scaler": amij_scaler,
            "logistic": LogisticRegression(
                C=0.5,
                max_iter=2000,
                class_weight="balanced",
            ).fit(sparse_train, y_train),
            "lightgbm": LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=5,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_alpha=0.1,
                reg_lambda=0.5,
                verbosity=-1,
                random_state=42 + int(split_id),
                n_jobs=1,
            ).fit(dense_train, y_train, sample_weight=sample_weight),
            "xgboost": XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                n_estimators=120,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_alpha=0.1,
                reg_lambda=1,
                eval_metric="mlogloss",
                random_state=42 + int(split_id),
                n_jobs=1,
            ).fit(dense_train, y_train - 1, sample_weight=sample_weight),
            "ft": fit_ft_transformer(
                dense_train, y_train, 42 + int(split_id)
            ),
        }

        baseline = predict_probabilities(
            models, validation_tfidf, semantic_validation, finance_validation
        )
        rng = np.random.default_rng(2000 + int(split_id))

        # Coherent modality perturbations.
        permutation = rng.permutation(len(y_validation))
        perturbed_text = predict_probabilities(
            models,
            validation_tfidf[permutation],
            semantic_validation[permutation],
            finance_validation,
        )
        perturbed_finance = predict_probabilities(
            models,
            validation_tfidf,
            semantic_validation,
            finance_validation[permutation],
        )
        for learner in LEARNERS:
            append_attribution(
                rows,
                split_id,
                learner,
                "modality",
                "Textual",
                y_validation,
                baseline[learner],
                perturbed_text[learner],
            )
            append_attribution(
                rows,
                split_id,
                learner,
                "modality",
                "Financial",
                y_validation,
                baseline[learner],
                perturbed_finance[learner],
            )

        # Financial single-variable permutation.
        for column_index, column in enumerate(finance_cols):
            perturbed_block = finance_validation.copy()
            perturbed_block[:, column_index] = perturbed_block[
                rng.permutation(len(y_validation)), column_index
            ]
            perturbed_probabilities = predict_probabilities(
                models,
                validation_tfidf,
                semantic_validation,
                perturbed_block,
            )
            for learner in LEARNERS:
                append_attribution(
                    rows,
                    split_id,
                    learner,
                    "financial",
                    column.replace("fin__", ""),
                    y_validation,
                    baseline[learner],
                    perturbed_probabilities[learner],
                )

        # Text role, theme, and role-theme occlusion.
        groups = (
            [("role", role) for role in ROLES]
            + [("theme", theme) for theme in THEMES]
            + [
                ("role_theme", (role, theme))
                for role in ROLES
                for theme in THEMES
            ]
        )
        for group_type, value in groups:
            perturbed_amij = amij_validation.copy()
            selected_columns = [
                index
                for index, column in enumerate(amij_cols)
                if (
                    group_type == "role"
                    and f"amij__{value}__" in column
                )
                or (
                    group_type == "theme"
                    and column.endswith("__" + value)
                )
                or (
                    group_type == "role_theme"
                    and column == f"amij__{value[0]}__{value[1]}"
                )
            ]
            perturbed_amij[:, selected_columns] = 0
            perturbed_semantic = np.hstack(
                [embedding_validation, perturbed_amij]
            )
            perturbed_tfidf = vectorizer.transform(
                build_documents(validation, blocks, group_type, value)
            )
            perturbed_probabilities = predict_probabilities(
                models,
                perturbed_tfidf,
                perturbed_semantic,
                finance_validation,
            )
            group_name = "|".join(value) if isinstance(value, tuple) else value
            for learner in LEARNERS:
                append_attribution(
                    rows,
                    split_id,
                    learner,
                    group_type,
                    group_name,
                    y_validation,
                    baseline[learner],
                    perturbed_probabilities[learner],
                )

        pd.DataFrame(rows).to_csv(
            partial_path, index=False, encoding="utf-8-sig"
        )
        print(f"split {split_id} complete", flush=True)

    detail = pd.DataFrame(rows)
    detail.to_csv(
        OUT / "importance_by_split.csv", index=False, encoding="utf-8-sig"
    )
    summary = (
        detail.groupby(["learner", "group_type", "group", "outcome_z"])[
            ["probability_drop", "logloss_increase"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.to_csv(
        OUT / "importance_summary.csv", index=False, encoding="utf-8-sig"
    )
    (OUT / "run_summary.json").write_text(
        json.dumps(
            {
                "splits": len(split_ids),
                "learners": LEARNERS,
                "model": "Model_C",
                "ensemble_weights": [0.5, 0.5],
                "ft_epochs_fixed": 10,
                "method": "outer-validation permutation/occlusion",
                "outer_label_tuning": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
