# -*- coding: utf-8 -*-
"""Thirty-split TF-IDF/Logistic comparison for Model A/B/C.

Text vocabulary and IDF are fitted on each outer training fold. Model A uses
the same multinomial Logistic learner on financial variables; Model C appends
those variables to the sparse text matrix. No outer labels select parameters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from compare_prediction.common import load_prepared_table, load_splits, split_ids_for
from compare_prediction.tfidf_text_features import build_documents

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compare_prediction" / "output" / "tfidf_logistic"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-splits", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_prepared_table("Model_C")
    base = base.merge(build_documents(), on=["text_company_id", "source_type"], how="left")
    base["document"] = base["document"].fillna("")
    base = base.set_index("comparison_id", drop=False)
    fin = sorted(c for c in base.columns if c.startswith("fin__"))
    splits = load_splits()
    split_ids = sorted(splits.split_id.unique())
    if args.max_splits:
        split_ids = split_ids[:args.max_splits]
    rows = []
    prediction_rows = []
    for sid in split_ids:
        train_ids, val_ids = split_ids_for(splits, int(sid))
        tr, va = base.loc[train_ids], base.loc[val_ids]
        vec = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), min_df=2,
                              max_df=0.98, max_features=20000, sublinear_tf=True,
                              dtype=np.float32)
        text_tr, text_va = vec.fit_transform(tr.document), vec.transform(va.document)
        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        fin_tr = scaler.fit_transform(imp.fit_transform(tr[fin]))
        fin_va = scaler.transform(imp.transform(va[fin]))
        matrices = {
            "Model_A": (csr_matrix(fin_tr), csr_matrix(fin_va)),
            "Model_B": (text_tr, text_va),
            "Model_C": (hstack([text_tr, csr_matrix(fin_tr)], format="csr"),
                        hstack([text_va, csr_matrix(fin_va)], format="csr")),
        }
        for model_name, (xtr, xva) in matrices.items():
            clf = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs", class_weight="balanced")
            clf.fit(xtr, tr.outcome_z)
            pred = clf.predict(xva)
            rec = recall_score(va.outcome_z, pred, labels=[1, 2, 3], average=None, zero_division=0)
            f1 = f1_score(va.outcome_z, pred, labels=[1, 2, 3], average=None, zero_division=0)
            precision = precision_score(va.outcome_z, pred, labels=[1, 2, 3], average=None, zero_division=0)
            rows.append({"split_id": int(sid), "feature_set": model_name,
                         "learner": "TFIDF_Logistic", "accuracy": accuracy_score(va.outcome_z, pred),
                         "macro_f1": f1_score(va.outcome_z, pred, average="macro", labels=[1,2,3], zero_division=0),
                         "recall_z1": rec[0], "recall_z2": rec[1], "recall_z3": rec[2],
                         "precision_z1": precision[0], "precision_z2": precision[1], "precision_z3": precision[2],
                         "f1_z1": f1[0], "f1_z2": f1[1], "f1_z3": f1[2],
                         "vocabulary_size": len(vec.vocabulary_)})
            prediction_rows.extend({"split_id": int(sid), "comparison_id": cid,
                                    "feature_set": model_name, "y_true": int(y), "y_pred": int(p)}
                                   for cid, y, p in zip(val_ids, va.outcome_z, pred))
        print(f"split {sid} complete")
    metrics = pd.DataFrame(rows)
    measure_cols = ["accuracy", "macro_f1", "recall_z1", "recall_z2", "recall_z3",
                    "precision_z1", "precision_z2", "precision_z3", "f1_z1", "f1_z2", "f1_z3"]
    summary = metrics.groupby(["feature_set", "learner"])[measure_cols].agg(["mean", "std"])
    metrics.to_csv(OUT / "metrics_by_split.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(OUT / "predictions_outer_validation.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "metrics_summary.csv", encoding="utf-8-sig")
    (OUT / "run_summary.json").write_text(json.dumps({"splits": [int(x) for x in split_ids],
        "outer_label_tuning": False, "class_weight": "balanced", "C": 1.0}, indent=2), encoding="utf-8")
    print(summary.to_string())


if __name__ == "__main__":
    main()
