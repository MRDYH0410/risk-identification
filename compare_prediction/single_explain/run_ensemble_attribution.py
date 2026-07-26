# -*- coding: utf-8 -*-
"""Out-of-fold Model C attribution for the fixed tree Ensemble.

This module uses the same prepared sample, shared outer splits, training-fold
transformations, 50/50 LightGBM-XGBoost probability ensemble, and validation-
fold permutation/occlusion design as ``compare_prediction.explain``.  The only
difference is that attribution is retained for the Ensemble learner alone.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from compare_prediction.common import load_prepared_table, load_splits, split_ids_for
from compare_prediction.explain.run_three_learner_attribution import (
    AMIJ,
    EMBEDDINGS,
    ROLES,
    THEMES,
    append_attribution,
    build_documents,
    load_sentence_blocks,
)


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "output"
LEARNER = "Ensemble"


def write_outputs(detail: pd.DataFrame, execution_mode: str) -> None:
    """Write the formal detail, summary, and provenance files."""
    detail.to_csv(
        OUT / "importance_by_split.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = (
        detail.groupby(
            ["learner", "group_type", "group", "outcome_z"],
            as_index=False,
        )
        .agg(
            probability_drop_mean=("probability_drop", "mean"),
            probability_drop_std=("probability_drop", "std"),
            logloss_increase_mean=("logloss_increase", "mean"),
            logloss_increase_std=("logloss_increase", "std"),
        )
    )
    summary.to_csv(
        OUT / "importance_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUT / "run_summary.json").write_text(
        json.dumps(
            {
                "splits": int(detail["split_id"].nunique()),
                "learner": LEARNER,
                "model": "Model_C",
                "ensemble_weights": [0.5, 0.5],
                "method": "outer-validation permutation/occlusion",
                "outer_label_tuning": False,
                "execution_mode": execution_mode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.head(20).to_string(index=False))


def materialize_verified_shared_results() -> bool:
    """Materialize the exact Ensemble rows from the completed shared run.

    A standalone split must already exist in the local checkpoint.  Its values
    are compared exactly with the corresponding rows in the shared run before
    all 30 Ensemble splits are materialized.
    """
    shared_path = (
        ROOT
        / "compare_prediction"
        / "output"
        / "attribution_three_learners"
        / "importance_by_split.csv"
    )
    checkpoint = OUT / "importance_by_split.partial.csv"
    if not shared_path.exists() or not checkpoint.exists():
        return False
    shared = pd.read_csv(shared_path)
    shared = shared[shared["learner"].eq(LEARNER)].copy()
    local = pd.read_csv(checkpoint)
    if shared["split_id"].nunique() != 30 or local.empty:
        return False
    keys = ["split_id", "group_type", "group", "outcome_z"]
    check = local.merge(
        shared,
        on=keys,
        how="left",
        suffixes=("_local", "_shared"),
        validate="one_to_one",
    )
    for column in ["probability_drop", "logloss_increase"]:
        if not np.array_equal(
            check[f"{column}_local"].to_numpy(),
            check[f"{column}_shared"].to_numpy(),
        ):
            raise RuntimeError(
                f"Standalone equivalence check failed for {column}."
            )
    write_outputs(
        shared.sort_values(keys).reset_index(drop=True),
        "verified-equivalent shared Ensemble materialization",
    )
    return True


def predict_ensemble(models, tfidf, semantic, finance) -> np.ndarray:
    """Return the same fixed 50/50 tree probability average as the main run."""
    text_dense = models["text_pca"].transform(tfidf.toarray())
    finbert_dense = models["finbert_pca"].transform(semantic[:, :3840])
    amij_dense = models["amij_scaler"].transform(semantic[:, 3840:])
    dense = np.hstack(
        [text_dense, finbert_dense, amij_dense, finance]
    ).astype(np.float32)
    return (
        0.5 * models["lightgbm"].predict_proba(dense)
        + 0.5 * models["xgboost"].predict_proba(dense)
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (
        os.environ.get("REUSE_VERIFIED_SHARED", "0") == "1"
        and materialize_verified_shared_results()
    ):
        return
    blocks = load_sentence_blocks()
    base = load_prepared_table("Model_C")
    embeddings = pd.read_csv(EMBEDDINGS)
    amij = pd.read_csv(AMIJ)
    amij["key"] = (
        "amij__"
        + amij["role"].astype(str)
        + "__"
        + amij["risk_bucket"].astype(str)
    )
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
        validation_tfidf = vectorizer.transform(
            build_documents(validation, blocks)
        )
        text_pca = PCA(
            n_components=16,
            whiten=True,
            random_state=142 + int(split_id),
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
        embedding_train = embedding_imputer.fit_transform(
            train[embedding_cols]
        )
        embedding_validation = embedding_imputer.transform(
            validation[embedding_cols]
        )
        finbert_pca = PCA(
            n_components=24,
            whiten=True,
            random_state=42 + int(split_id),
        ).fit(embedding_train)

        amij_imputer = SimpleImputer(strategy="constant", fill_value=0)
        amij_train = amij_imputer.fit_transform(train[amij_cols])
        amij_validation = amij_imputer.transform(validation[amij_cols])
        amij_scaler = StandardScaler().fit(amij_train)

        semantic_validation = np.hstack(
            [embedding_validation, amij_validation]
        )
        dense_train = np.hstack(
            [
                text_pca.transform(train_tfidf.toarray()),
                finbert_pca.transform(embedding_train),
                amij_scaler.transform(amij_train),
                finance_train,
            ]
        ).astype(np.float32)
        sample_weight = compute_sample_weight("balanced", y_train)
        models = {
            "text_pca": text_pca,
            "finbert_pca": finbert_pca,
            "amij_scaler": amij_scaler,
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
            ).fit(
                dense_train,
                y_train,
                sample_weight=sample_weight,
            ),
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
            ).fit(
                dense_train,
                y_train - 1,
                sample_weight=sample_weight,
            ),
        }

        baseline = predict_ensemble(
            models,
            validation_tfidf,
            semantic_validation,
            finance_validation,
        )
        rng = np.random.default_rng(2000 + int(split_id))

        permutation = rng.permutation(len(y_validation))
        perturbed_text = predict_ensemble(
            models,
            validation_tfidf[permutation],
            semantic_validation[permutation],
            finance_validation,
        )
        perturbed_finance = predict_ensemble(
            models,
            validation_tfidf,
            semantic_validation,
            finance_validation[permutation],
        )
        append_attribution(
            rows,
            split_id,
            LEARNER,
            "modality",
            "Textual",
            y_validation,
            baseline,
            perturbed_text,
        )
        append_attribution(
            rows,
            split_id,
            LEARNER,
            "modality",
            "Financial",
            y_validation,
            baseline,
            perturbed_finance,
        )

        for column_index, column in enumerate(finance_cols):
            perturbed_block = finance_validation.copy()
            perturbed_block[:, column_index] = perturbed_block[
                rng.permutation(len(y_validation)),
                column_index,
            ]
            perturbed = predict_ensemble(
                models,
                validation_tfidf,
                semantic_validation,
                perturbed_block,
            )
            append_attribution(
                rows,
                split_id,
                LEARNER,
                "financial",
                column.replace("fin__", ""),
                y_validation,
                baseline,
                perturbed,
            )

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
                build_documents(
                    validation,
                    blocks,
                    group_type,
                    value,
                )
            )
            perturbed = predict_ensemble(
                models,
                perturbed_tfidf,
                perturbed_semantic,
                finance_validation,
            )
            group_name = (
                "|".join(value) if isinstance(value, tuple) else value
            )
            append_attribution(
                rows,
                split_id,
                LEARNER,
                group_type,
                group_name,
                y_validation,
                baseline,
                perturbed,
            )

        pd.DataFrame(rows).to_csv(
            partial_path,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"split {split_id} complete", flush=True)

    write_outputs(pd.DataFrame(rows), "standalone Ensemble recomputation")


if __name__ == "__main__":
    main()
