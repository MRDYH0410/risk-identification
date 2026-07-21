# -*- coding: utf-8 -*-
"""
Run paper-ready descriptive analysis for Model B identification outputs.

Examples
--------
From the project root:
    python -m identification.stats_performance.run_a_mij_stats

Or directly:
    python identification/stats_performance/run_a_mij_stats.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Support both ``python -m ...`` and direct script execution.
if __package__ in {None, ""}:
    THIS_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = THIS_DIR.parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from identification.stats_performance.config import (  # type: ignore
        DEFAULT_A_MIJ_PATH,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_SENTENCE_PATH,
        DEFAULT_TOP_ROLES,
        DEFAULT_TOP_ROLE_THEME_CELLS,
        RISK_LABELS,
        RISK_ORDER,
    )
    from identification.stats_performance.figures import (  # type: ignore
        plot_outcome_risk_heatmap,
        plot_role_risk_composition,
        plot_role_speech_share,
        plot_role_theme_bubble,
    )
    from identification.stats_performance.io_utils import (  # type: ignore
        ensure_output_dirs,
        load_a_mij,
        write_json,
        write_table_bundle,
    )
    from identification.stats_performance.stats_analysis import (  # type: ignore
        build_outcome_risk_profile,
        build_role_profile,
        build_sample_overview,
        build_top_role_theme_cells,
        scan_sentence_metadata,
    )
    from identification.stats_performance.wordclouds import (  # type: ignore
        extract_weighted_terms,
        plot_role_theme_wordclouds,
        plot_theme_specific_wordclouds,
    )
else:
    from .config import (
        DEFAULT_A_MIJ_PATH,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_SENTENCE_PATH,
        DEFAULT_TOP_ROLES,
        DEFAULT_TOP_ROLE_THEME_CELLS,
        RISK_LABELS,
        RISK_ORDER,
    )
    from .figures import (
        plot_outcome_risk_heatmap,
        plot_role_risk_composition,
        plot_role_speech_share,
        plot_role_theme_bubble,
    )
    from .io_utils import ensure_output_dirs, load_a_mij, write_json, write_table_bundle
    from .stats_analysis import (
        build_outcome_risk_profile,
        build_role_profile,
        build_sample_overview,
        build_top_role_theme_cells,
        scan_sentence_metadata,
    )
    from .wordclouds import (
        extract_weighted_terms,
        plot_role_theme_wordclouds,
        plot_theme_specific_wordclouds,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Descriptive tables and figures for a_mij and s_mijk identification outputs."
    )
    parser.add_argument("--a-mij", type=Path, default=DEFAULT_A_MIJ_PATH)
    parser.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-roles", type=int, default=DEFAULT_TOP_ROLES)
    parser.add_argument("--top-role-theme-cells", type=int, default=DEFAULT_TOP_ROLE_THEME_CELLS)
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument("--skip-sentence-scan", action="store_true")
    parser.add_argument("--skip-wordcloud", action="store_true")
    parser.add_argument("--wordcloud-target-rows-per-group", type=int, default=140_000)
    parser.add_argument("--wordcloud-ngram-max", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--wordcloud-min-occurrences", type=int, default=8)
    parser.add_argument(
        "--wordcloud-min-risk-ratio",
        type=float,
        default=0.0,
        help="Keep sampled sentences only when sc_near_risk_ratio exceeds this value.",
    )
    parser.add_argument(
        "--wordcloud-min-companies",
        type=int,
        default=3,
        help="Approximate minimum number of firms in which a retained cloud term must appear.",
    )
    parser.add_argument("--wordcloud-max-terms", type=int, default=180)
    return parser.parse_args()


def _write_summary(
    output_dir: Path,
    a_df: pd.DataFrame,
    role_profile: pd.DataFrame,
    outcome_profile: pd.DataFrame,
    audit: dict,
) -> None:
    role_rows = role_profile[role_profile["role_group"] != "All roles"].copy()
    leading_role = role_rows.sort_values("speech_share_pct", ascending=False).iloc[0]

    theme_totals = a_df.groupby("risk_bucket")["sum_prob"].sum().reindex(RISK_ORDER).fillna(0.0)
    theme_shares = theme_totals / theme_totals.sum()
    leading_theme = theme_shares.idxmax()

    outcome_rows = outcome_profile[outcome_profile["source_type"] != "All"].copy()
    outcome_dominant = []
    for row in outcome_rows.itertuples(index=False):
        risk_values = {risk: float(getattr(row, risk)) for risk in RISK_ORDER}
        risk = max(risk_values, key=risk_values.get)
        outcome_dominant.append(
            f"- {row.source_type}: {RISK_LABELS[risk]} ({risk_values[risk]:.1f}%)."
        )

    text = f"""# Descriptive evidence for Model B identification outputs

## Construction represented by the files

The sentence file contains the sentence-level posterior vector s_mijk. The a_mij file aggregates
those posteriors by firm and role, then normalizes across the four risk themes. All reported risk
shares therefore describe probability mass rather than hard-label counts.

## Dataset checks

- Firms: {audit['a_mij']['companies']:,}
- Roles: {audit['a_mij']['roles']:,}
- Firm-role cells: {audit['a_mij']['role_firm_cells']:,}
- a_mij rows: {audit['a_mij']['rows']:,}
- Maximum normalization error |sum_j a_mij - 1|: {audit['a_mij']['max_abs_a_sum_error']:.3e}

## Main descriptive patterns

- The largest role by sentence volume is **{leading_role['role_group']}**, representing
  **{leading_role['speech_share_pct']:.1f}%** of sentence units and appearing in
  **{leading_role['firm_coverage_pct']:.1f}%** of firms.
- The largest pooled risk theme is **{RISK_LABELS[leading_theme]}**, accounting for
  **{100*theme_shares[leading_theme]:.1f}%** of total sentence-level probability mass.
- Dominant pooled theme by observed outcome:
{chr(10).join(outcome_dominant)}

## Interpretation limits

`N_sent` counts sentence/clause units produced by the identification preprocessing stage; it is not
a word count or speaking-time measure. The word cloud is a descriptive visualization. Its role and
theme weights come from the full a_mij matrix, while lexical extraction uses a deterministic hash
sample of the large sentence file for computational tractability. The call-operator role is retained
in formal tables but excluded from the lexical cloud to reduce boilerplate turn-taking language.
"""
    (Path(output_dir) / "descriptive_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    table_dir, figure_dir = ensure_output_dirs(args.output_dir)

    print(f"[1/6] Loading a_mij: {args.a_mij}")
    a_df, a_audit = load_a_mij(args.a_mij)

    sentence_meta = None
    sentence_audit: dict = {"available": args.sentences.is_file()}
    if not args.skip_sentence_scan and args.sentences.is_file():
        print(f"[2/6] Scanning sentence metadata: {args.sentences}")
        sentence_meta = scan_sentence_metadata(args.sentences, chunksize=max(args.chunksize, 50_000))
        sentence_audit.update(
            {
                "rows": sentence_meta.total_rows,
                "documents": sentence_meta.total_documents,
                "by_source": sentence_meta.by_source.to_dict(orient="records"),
            }
        )
    else:
        print("[2/6] Sentence metadata scan skipped.")

    print("[3/6] Building compact paper tables")
    sample_raw, sample_display = build_sample_overview(a_df, sentence_meta=sentence_meta)
    write_table_bundle(
        sample_raw,
        sample_display,
        "table_01_sample_overview",
        table_dir,
        caption="Sample coverage of Model B identification outputs",
        label="tab:modelb-sample",
        column_format="lrrrrr",
        notes=[
            "Sentence units are sentence/clause observations after transcript preprocessing.",
            "A role-firm cell is one observed firm and speaker-role combination.",
        ],
    )

    role_raw, role_display, top_roles = build_role_profile(a_df, top_n=args.top_roles)
    write_table_bundle(
        role_raw,
        role_display,
        "table_02_role_risk_profile",
        table_dir,
        caption="Speaker volume and role-specific risk composition",
        label="tab:modelb-role-profile",
        column_format="lrrrrrrr",
        notes=[
            "Risk columns report pooled posterior probability shares within each role.",
            "Other pools roles below the selected top-role cutoff.",
            "N_sent is not a word count or speaking-time measure.",
        ],
    )

    outcome_raw, outcome_display = build_outcome_risk_profile(a_df)
    write_table_bundle(
        outcome_raw,
        outcome_display,
        "table_03_outcome_risk_profile",
        table_dir,
        caption="Risk-theme composition by observed failure outcome",
        label="tab:modelb-outcome-profile",
        column_format="lrrrrrr",
        notes=[
            "Each row reports the share of sentence-level posterior probability mass assigned to each risk theme.",
        ],
    )

    pair_raw, pair_display = build_top_role_theme_cells(
        a_df, top_n=args.top_role_theme_cells
    )
    write_table_bundle(
        pair_raw,
        pair_display,
        "table_04_top_role_theme_cells",
        table_dir,
        caption="Largest role-risk cells in the pooled identification panel",
        label="tab:modelb-top-cells",
        column_format="rlrrrr",
        notes=[
            "Global exposure is a role-risk cell's share of total posterior probability mass.",
            "Mean a_mij is the unweighted mean across firm-role cells in which the role appears.",
        ],
    )

    print("[4/6] Drawing paper-ready figures")
    plot_role_speech_share(role_raw, figure_dir)
    plot_role_risk_composition(role_raw, figure_dir)
    plot_outcome_risk_heatmap(outcome_raw, figure_dir)
    plot_role_theme_bubble(a_df, top_roles, figure_dir)

    wordcloud_audit: dict = {"generated": False}
    if not args.skip_wordcloud and args.sentences.is_file():
        print("[5/6] Extracting risk-weighted lexical terms and drawing word clouds")
        terms, wordcloud_audit = extract_weighted_terms(
            a_df=a_df,
            sentence_path=args.sentences,
            target_rows_per_group=args.wordcloud_target_rows_per_group,
            ngram_max=args.wordcloud_ngram_max,
            min_occurrences=args.wordcloud_min_occurrences,
            max_terms_per_group=args.wordcloud_max_terms,
            min_risk_ratio=args.wordcloud_min_risk_ratio,
            min_companies=args.wordcloud_min_companies,
            chunksize=args.chunksize,
        )
        terms.to_csv(
            table_dir / "wordcloud_role_theme_weights.csv",
            index=False,
            encoding="utf-8-sig",
        )
        plot_role_theme_wordclouds(terms, figure_dir)
        plot_theme_specific_wordclouds(terms, figure_dir)
        wordcloud_audit["generated"] = True
    else:
        print("[5/6] Word cloud skipped.")

    print("[6/6] Writing audits and summary")
    audit = {
        "a_mij": a_audit,
        "sentence_file": sentence_audit,
        "wordcloud": wordcloud_audit,
        "settings": vars(args),
    }
    # Convert Path objects before JSON serialization.
    audit["settings"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in audit["settings"].items()
    }
    write_json(audit, Path(args.output_dir) / "analysis_audit.json")
    _write_summary(args.output_dir, a_df, role_raw, outcome_raw, audit)

    print(f"[DONE] Tables:  {table_dir}")
    print(f"[DONE] Figures: {figure_dir}")


if __name__ == "__main__":
    main()
