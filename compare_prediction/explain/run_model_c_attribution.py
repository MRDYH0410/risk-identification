# -*- coding: utf-8 -*-
"""Run repeated out-of-fold grouped attribution for the combined Model C.

Primary questions supported by the outputs:

4.3.1  How much of a Model C prediction is carried by text versus hard data?
4.3.2  Which speaker role makes the largest positive incremental contribution
       after financial and macro-financial variables are held in the model?
4.3.3  Which risk theme makes the largest positive incremental contribution?

The script retrains Model C on each existing repeated stratified split.  For a
validation firm m and class z, a group contribution is

    Delta_G(m,z) = P_full(m,z) - P_counterfactual_without_G(m,z).

When a text group is removed, fold-specific prior projections are recomputed
from the modified role-risk shares.  This prevents the same text signal from
remaining indirectly in fold_prior_z1..z3.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compare_prediction.explain.common_explain import (  # noqa: E402
    CLASS_IDS,
    CLASS_NAMES,
    DEFAULT_OUT_DIR,
    MODEL_C_FILE,
    RISK_LABELS,
    RISK_ORDER,
    ROLE_ORDER,
    SPLITS_FILE,
    bootstrap_mean_ci,
    ensure_dir,
    fit_predictor,
    load_inputs,
    make_finance_block_counterfactual,
    make_pair_counterfactual,
    make_risk_counterfactual,
    make_role_counterfactual,
    make_text_block_counterfactual,
    prepare_split_data,
    wilson_interval,
    write_csv,
    write_json,
)


def _append_group_rows(
    rows: List[dict],
    split_id: int,
    learner: str,
    comparison_ids: Iterable[str],
    y_true: np.ndarray,
    p_full: np.ndarray,
    p_cf: np.ndarray,
    group_type: str,
    group_name: str,
) -> None:
    ids = list(map(str, comparison_ids))
    for row_idx, cid in enumerate(ids):
        for z in CLASS_IDS:
            rows.append({
                "split_id": int(split_id),
                "learner": learner,
                "comparison_id": cid,
                "outcome_z": int(y_true[row_idx]),
                "z_label": int(z),
                "group_type": group_type,
                "group_name": group_name,
                "p_full": float(p_full[row_idx, z - 1]),
                "p_counterfactual": float(p_cf[row_idx, z - 1]),
                "delta_prob": float(p_full[row_idx, z - 1] - p_cf[row_idx, z - 1]),
            })


def _prediction_rows(split, learner: str, p_full: np.ndarray) -> pd.DataFrame:
    pred = p_full.argmax(axis=1) + 1
    return pd.DataFrame({
        "split_id": int(split.split_id),
        "learner": learner,
        "comparison_id": split.val_ids,
        "outcome_z": split.y_val,
        "predicted_z": pred,
        "prob_z1": p_full[:, 0],
        "prob_z2": p_full[:, 1],
        "prob_z3": p_full[:, 2],
    })


def _split_metric_row(split, learner: str, p_full: np.ndarray, weights: np.ndarray | None) -> dict:
    pred = p_full.argmax(axis=1) + 1
    row = {
        "split_id": int(split.split_id),
        "learner": learner,
        "n_val": int(len(split.y_val)),
        "accuracy": float(accuracy_score(split.y_val, pred)),
        "macro_f1": float(f1_score(split.y_val, pred, labels=CLASS_IDS, average="macro", zero_division=0)),
        "multiclass_log_loss": float(log_loss(split.y_val, p_full, labels=CLASS_IDS)),
    }
    if weights is not None:
        row.update({f"ensemble_weight_z{z}": float(weights[z - 1]) for z in CLASS_IDS})
    return row


def aggregate_firm_attribution(split_long: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated validation appearances to one row per firm and group.

    The principal manuscript interpretation uses the contribution to the firm's
    realised outcome class, so z_label must equal outcome_z before aggregation.
    """
    realised = split_long[split_long["z_label"] == split_long["outcome_z"]].copy()
    agg = (
        realised.groupby(
            ["learner", "comparison_id", "outcome_z", "group_type", "group_name"],
            as_index=False,
        )["delta_prob"]
        .agg(
            delta_prob_mean="mean",
            delta_prob_median="median",
            delta_prob_std="std",
            n_validation_appearances="count",
            positive_share=lambda s: float((s > 0).mean()),
        )
    )
    agg["delta_prob_std"] = agg["delta_prob_std"].fillna(0.0)
    return agg


def choose_winners(
    firm_attr: pd.DataFrame,
    group_type: str,
    winner_policy: str,
) -> pd.DataFrame:
    """Identify one dominant group per firm.

    winner_policy='positive' creates an explicit No positive textual driver
    category when every candidate contribution is non-positive.  'max' always
    assigns the numerically largest group, matching the earlier Model B logic.
    """
    sub = firm_attr[firm_attr["group_type"] == group_type].copy()
    rows: List[dict] = []
    for (learner, cid, z), g in sub.groupby(["learner", "comparison_id", "outcome_z"], sort=False):
        g = g.sort_values(["delta_prob_mean", "group_name"], ascending=[False, True])
        top = g.iloc[0]
        all_nonpositive = bool(top["delta_prob_mean"] <= 0)
        if winner_policy == "positive" and all_nonpositive:
            winner = "No positive textual driver"
            winner_delta = float(top["delta_prob_mean"])
        else:
            winner = str(top["group_name"])
            winner_delta = float(top["delta_prob_mean"])
        rows.append({
            "learner": learner,
            "comparison_id": cid,
            "outcome_z": int(z),
            "group_type": group_type,
            "winner": winner,
            "winner_delta_prob": winner_delta,
            "all_nonpositive": all_nonpositive,
            "winner_policy": winner_policy,
        })
    return pd.DataFrame(rows)


def summarize_winners(winners: pd.DataFrame, firm_attr: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for (learner, z, group_type), g in winners.groupby(["learner", "outcome_z", "group_type"]):
        total = int(g["comparison_id"].nunique())
        attr_z = firm_attr[(firm_attr["learner"] == learner) & (firm_attr["outcome_z"] == z) & (firm_attr["group_type"] == group_type)]
        for winner, wg in g.groupby("winner"):
            count = int(wg["comparison_id"].nunique())
            lo, hi = wilson_interval(count, total)
            if winner == "No positive textual driver":
                vals = wg["winner_delta_prob"]
            else:
                ids = set(wg["comparison_id"].astype(str))
                vals = attr_z[(attr_z["comparison_id"].astype(str).isin(ids)) & (attr_z["group_name"] == winner)]["delta_prob_mean"]
            mean_delta, delta_lo, delta_hi = bootstrap_mean_ci(vals, seed=1000 + int(z) * 17 + count)
            rows.append({
                "learner": learner,
                "outcome_z": int(z),
                "outcome_name": CLASS_NAMES[int(z)],
                "group_type": group_type,
                "winner": winner,
                "count": count,
                "total_firms": total,
                "winner_share": count / max(total, 1),
                "wilson_ci_low": lo,
                "wilson_ci_high": hi,
                "winner_delta_mean": mean_delta,
                "winner_delta_ci_low": delta_lo,
                "winner_delta_ci_high": delta_hi,
            })
    return pd.DataFrame(rows)


def summarize_group_means(firm_attr: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for keys, g in firm_attr.groupby(["learner", "outcome_z", "group_type", "group_name"]):
        learner, z, group_type, group_name = keys
        mean, lo, hi = bootstrap_mean_ci(g["delta_prob_mean"], seed=2000 + int(z) * 31 + len(g))
        rows.append({
            "learner": learner,
            "outcome_z": int(z),
            "outcome_name": CLASS_NAMES[int(z)],
            "group_type": group_type,
            "group_name": group_name,
            "n_firms": int(g["comparison_id"].nunique()),
            "delta_prob_mean": mean,
            "delta_prob_ci_low": lo,
            "delta_prob_ci_high": hi,
            "delta_prob_median": float(g["delta_prob_mean"].median()),
            "positive_firm_share": float((g["delta_prob_mean"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Model C grouped counterfactual attribution for Sections 4.3.1-4.3.3.")
    parser.add_argument("--model-c-file", type=Path, default=MODEL_C_FILE)
    parser.add_argument("--splits-file", type=Path, default=SPLITS_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--learner", choices=["Ensemble", "LightGBM", "XGBoost"], default="Ensemble")
    parser.add_argument("--max-splits", type=int, default=None, help="Limit splits for a smoke test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-folds", type=int, default=3, help="Training-only folds for ensemble weight selection.")
    parser.add_argument("--winner-policy", choices=["positive", "max"], default="positive")
    parser.add_argument("--include-pairs", action="store_true", help="Also calculate 56 role-risk pair counterfactuals.")
    parser.add_argument("--skip-plots", action="store_true", help="Write tables only.")
    args = parser.parse_args()

    out_dir = ensure_dir(args.output_dir)
    df, splits = load_inputs(args.model_c_file, args.splits_file)
    split_ids = sorted(splits["split_id"].unique().tolist())
    if args.max_splits is not None:
        split_ids = split_ids[: int(args.max_splits)]

    attribution_rows: List[dict] = []
    prediction_frames: List[pd.DataFrame] = []
    metric_rows: List[dict] = []
    ensemble_rows: List[dict] = []

    for split_id in split_ids:
        split = prepare_split_data(df, splits, split_id)
        predictor = fit_predictor(
            split.X_train,
            split.y_train,
            learner=args.learner,
            seed=args.seed + int(split_id) * 1009,
            inner_folds=args.inner_folds,
        )
        p_full = predictor.predict_proba(split.X_val)
        prediction_frames.append(_prediction_rows(split, args.learner, p_full))
        metric_rows.append(_split_metric_row(split, args.learner, p_full, predictor.ensemble_weights))
        if predictor.ensemble_weights is not None:
            ensemble_rows.append({
                "split_id": int(split_id),
                **{f"weight_z{z}": float(predictor.ensemble_weights[z - 1]) for z in CLASS_IDS},
            })

        # 4.3.1 information blocks.
        p_no_text = predictor.predict_proba(make_text_block_counterfactual(split))
        _append_group_rows(
            attribution_rows, split_id, args.learner, split.val_ids, split.y_val,
            p_full, p_no_text, "block", "Text risk language",
        )
        p_neutral_fin = predictor.predict_proba(make_finance_block_counterfactual(split))
        _append_group_rows(
            attribution_rows, split_id, args.learner, split.val_ids, split.y_val,
            p_full, p_neutral_fin, "block", "Hard financial information",
        )

        # 4.3.2 speaker roles.
        roles = [r for r in ROLE_ORDER if r in split.role_to_cols]
        roles += sorted(set(split.role_to_cols) - set(roles))
        for role in roles:
            p_cf = predictor.predict_proba(make_role_counterfactual(split, role))
            _append_group_rows(
                attribution_rows, split_id, args.learner, split.val_ids, split.y_val,
                p_full, p_cf, "role", role,
            )

        # 4.3.3 risk themes.
        risks = [r for r in RISK_ORDER if r in split.risk_to_cols]
        risks += sorted(set(split.risk_to_cols) - set(risks))
        for risk in risks:
            p_cf = predictor.predict_proba(make_risk_counterfactual(split, risk))
            _append_group_rows(
                attribution_rows, split_id, args.learner, split.val_ids, split.y_val,
                p_full, p_cf, "risk", risk,
            )

        # Optional appendix / later 4.3.4 role-risk fingerprints.
        if args.include_pairs:
            for role in roles:
                for risk in risks:
                    if (role, risk) not in split.pair_to_col:
                        continue
                    p_cf = predictor.predict_proba(make_pair_counterfactual(split, role, risk))
                    _append_group_rows(
                        attribution_rows, split_id, args.learner, split.val_ids, split.y_val,
                        p_full, p_cf, "pair", f"{role}|{risk}",
                    )

        print(
            f"[Model C attribution] split={split_id:02d} "
            f"train={len(split.train_ids)} val={len(split.val_ids)} learner={args.learner}"
        )

    split_long = pd.DataFrame(attribution_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    split_metrics = pd.DataFrame(metric_rows)
    ensemble_weights = pd.DataFrame(ensemble_rows)
    firm_attr = aggregate_firm_attribution(split_long)
    group_means = summarize_group_means(firm_attr)

    role_winners = choose_winners(firm_attr, "role", args.winner_policy)
    risk_winners = choose_winners(firm_attr, "risk", args.winner_policy)
    winner_frames = [role_winners, risk_winners]
    if args.include_pairs and (firm_attr["group_type"] == "pair").any():
        winner_frames.append(choose_winners(firm_attr, "pair", args.winner_policy))
    winners = pd.concat(winner_frames, ignore_index=True)
    winner_summary = summarize_winners(winners, firm_attr)

    write_csv(split_long, out_dir / "model_c_attribution_by_split_long.csv")
    write_csv(firm_attr, out_dir / "model_c_attribution_by_firm.csv")
    write_csv(group_means, out_dir / "model_c_group_mean_contributions.csv")
    write_csv(predictions, out_dir / "model_c_attribution_predictions.csv")
    write_csv(split_metrics, out_dir / "model_c_attribution_metrics_by_split.csv")
    write_csv(winners, out_dir / "model_c_dominant_group_by_firm.csv")
    write_csv(winner_summary, out_dir / "model_c_dominance_summary.csv")
    if not ensemble_weights.empty:
        write_csv(ensemble_weights, out_dir / "model_c_inner_cv_ensemble_weights.csv")

    role_summary = winner_summary[winner_summary["group_type"] == "role"].copy()
    risk_summary = winner_summary[winner_summary["group_type"] == "risk"].copy()
    block_summary = group_means[group_means["group_type"] == "block"].copy()
    write_csv(role_summary, out_dir / "section_4_3_2_role_dominance_summary.csv")
    write_csv(risk_summary, out_dir / "section_4_3_3_risk_dominance_summary.csv")
    write_csv(block_summary, out_dir / "section_4_3_1_information_block_summary.csv")

    write_json({
        "method": "Repeated out-of-fold grouped counterfactual probability attribution",
        "formula": "Delta_G(m,z) = P_C(z|X_m) - P_C(z|X_m_without_G)",
        "learner": args.learner,
        "splits_used": split_ids,
        "winner_policy": args.winner_policy,
        "include_pairs": bool(args.include_pairs),
        "text_prior_control": "Fold-specific priors re-estimated on training firms and recomputed after every textual counterfactual",
        "risk_counterfactual": "Remove the focal theme and renormalise the remaining risk shares within each role",
        "role_counterfactual": "Set all four role-risk shares for the focal role to zero",
        "finance_counterfactual": "Replace financial variables with training-fold medians",
        "note": "Predictive attribution; not a causal effect",
        "n_common_firms": int(df["comparison_id"].nunique()),
        "outcome_counts": {str(k): int(v) for k, v in df["outcome_z"].value_counts().sort_index().items()},
        "outputs": {
            "split_long": str(out_dir / "model_c_attribution_by_split_long.csv"),
            "firm": str(out_dir / "model_c_attribution_by_firm.csv"),
            "dominance": str(out_dir / "model_c_dominance_summary.csv"),
        },
    }, out_dir / "model_c_attribution_run_summary.json")

    if not args.skip_plots:
        from compare_prediction.explain.plot_model_c_attribution import generate_all_figures
        generate_all_figures(out_dir)

    print("[Completed] Model C attribution outputs written to", out_dir)
    print(split_metrics[["split_id", "macro_f1", "accuracy"]].describe().loc[["mean", "std"]].to_string())


if __name__ == "__main__":
    main()
