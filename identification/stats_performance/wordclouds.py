# -*- coding: utf-8 -*-
"""Risk-salient, role- and theme-weighted word clouds for Model B outputs."""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

from .config import (
    ANALYST_ROLE_NAMES,
    CUSTOM_STOPWORDS,
    RISK_COLORS,
    RISK_LABELS,
    RISK_ORDER,
    WORDCLOUD_EXCLUDED_ROLES,
)
from .figures import save_figure, set_ms_style
from .io_utils import iter_sentence_chunks

TOKEN_RE = re.compile(r"[a-z][a-z'-]{2,}")


def _stable_keep(key: str, rate: float) -> bool:
    """Deterministic row sampling independent of input chunk size."""
    if rate >= 1.0:
        return True
    if rate <= 0.0:
        return False
    digest = hashlib.blake2b(key.encode("utf-8", errors="ignore"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False) / float(2**64 - 1)
    return value < rate


def _coverage_bit(company_id: str, buckets: int = 128) -> int:
    """Approximate cross-company coverage with a compact deterministic bitset."""
    digest = hashlib.blake2b(str(company_id).encode("utf-8", errors="ignore"), digest_size=8).digest()
    bucket = int.from_bytes(digest, byteorder="big", signed=False) % buckets
    return 1 << bucket


def _company_stopwords(company_names: Iterable[str]) -> set[str]:
    result: set[str] = set()
    for name in company_names:
        for token in TOKEN_RE.findall(str(name).lower()):
            if len(token) >= 3:
                result.add(token)
    return result


def _tokenize(text: str, stopwords: set[str]) -> list[str]:
    tokens = TOKEN_RE.findall(str(text).lower().replace("’", "'"))
    cleaned: list[str] = []
    for token in tokens:
        token = token.strip("'-")
        if (
            len(token) >= 3
            and token not in stopwords
            and not token.startswith("www")
            and not token.endswith("com")
        ):
            cleaned.append(token)
    return cleaned


def _ngrams(tokens: list[str], ngram_max: int) -> set[tuple[str, int]]:
    """Return unique n-grams within one sentence to avoid repetition inflation."""
    terms: set[tuple[str, int]] = set()
    n_tokens = len(tokens)
    for n in range(1, min(ngram_max, n_tokens) + 1):
        for i in range(n_tokens - n + 1):
            phrase_tokens = tokens[i : i + n]
            if n > 1 and len(set(phrase_tokens)) == 1:
                continue
            terms.add((" ".join(phrase_tokens), n))
    return terms


def _prune_accumulator(
    accumulator: dict[str, list[float]],
    keep: int,
) -> dict[str, list[float]]:
    if len(accumulator) <= keep:
        return accumulator
    # Payload[0] is raw accumulated relevance.
    return dict(sorted(accumulator.items(), key=lambda kv: kv[1][0], reverse=True)[:keep])


def _wordcloud_role_structure(a_df: pd.DataFrame) -> tuple[dict, dict, dict, dict]:
    role_cells = (
        a_df.groupby(["company_id", "role", "source_type"], as_index=False)
        .agg(N_sent=("N_sent", "first"))
    )
    role_counts = role_cells.groupby("role")["N_sent"].sum().to_dict()
    total_sent = float(sum(role_counts.values()))
    speech_share = {role: count / total_sent for role, count in role_counts.items()}

    group_roles = {
        "Management / corporate speakers": [
            role
            for role in role_counts
            if role not in ANALYST_ROLE_NAMES and role not in WORDCLOUD_EXCLUDED_ROLES
        ],
        "Analyst questions": [
            role for role in role_counts if role in ANALYST_ROLE_NAMES
        ],
    }
    group_counts = {
        group: int(sum(role_counts.get(role, 0) for role in roles))
        for group, roles in group_roles.items()
    }

    role_weights: dict[str, float] = {}
    for group, roles in group_roles.items():
        max_share = max((speech_share.get(role, 0.0) for role in roles), default=1.0)
        for role in roles:
            # Sub-linear scaling: important roles receive more weight, but volume cannot fully dominate.
            role_weights[role] = (
                speech_share.get(role, 0.0) / max(max_share, 1e-12)
            ) ** 0.35

    role_to_group = {
        role: group for group, roles in group_roles.items() for role in roles
    }
    return role_counts, group_roles, group_counts, {"role_weights": role_weights, "role_to_group": role_to_group}


def extract_weighted_terms(
    a_df: pd.DataFrame,
    sentence_path: Path,
    target_rows_per_group: int = 140_000,
    ngram_max: int = 2,
    min_occurrences: int = 8,
    max_terms_per_group: int = 180,
    chunksize: int = 40_000,
    min_risk_ratio: float = 0.0,
    min_companies: int = 3,
    seed_tag: str = "model-b-stats-v2",
) -> tuple[pd.DataFrame, dict]:
    """
    Extract risk-salient terms and weight them with the role-theme structure in ``a_mij``.

    The word cloud is intentionally not a raw frequency cloud. A sentence contributes only when its
    lexical risk-proximity ratio exceeds ``min_risk_ratio``. Term scores combine:

    * sentence-level risk salience and LLM posterior confidence;
    * the relative sentence volume of the speaker role;
    * the pooled importance of the dominant risk theme in ``a_mij``;
    * theme specificity (lift relative to the group's baseline theme mix); and
    * a class-based TF-IDF penalty that suppresses terms appearing in every role-theme cell.
    """
    role_counts, group_roles, group_counts, role_meta = _wordcloud_role_structure(a_df)
    role_weights: dict[str, float] = role_meta["role_weights"]
    role_to_group: dict[str, str] = role_meta["role_to_group"]

    sample_rates = {
        group: min(1.0, target_rows_per_group / max(count, 1))
        for group, count in group_counts.items()
    }

    theme_total = a_df.groupby("risk_bucket")["sum_prob"].sum().reindex(RISK_ORDER).fillna(0.0)
    theme_share = theme_total / theme_total.sum()
    max_theme = float(theme_share.max())
    theme_weights = {
        risk: (float(theme_share[risk]) / max(max_theme, 1e-12)) ** 0.50
        for risk in RISK_ORDER
    }

    stopwords = set(ENGLISH_STOP_WORDS) | CUSTOM_STOPWORDS
    stopwords |= _company_stopwords(a_df["company_id"].dropna().unique())
    stopwords |= {str(role).lower() for role in role_counts}
    stopwords |= {"ceo", "cfo", "cto", "coo", "cio", "svp", "evp", "vp", "ir"}

    # Payload layout: [raw total, theme_0..theme_3, occurrence count, ngram length].
    accumulators: dict[str, dict[str, list[float]]] = {
        group: {} for group in group_roles
    }
    company_masks: dict[str, dict[str, int]] = {group: {} for group in group_roles}
    group_theme_sentence_mass = {
        group: np.zeros(len(RISK_ORDER), dtype=float) for group in group_roles
    }
    sampled_rows: defaultdict[str, int] = defaultdict(int)
    risk_eligible_rows: defaultdict[str, int] = defaultdict(int)
    scanned_rows = 0
    skipped_short = 0
    skipped_low_risk = 0

    usecols = [
        "sent_idx",
        "text",
        "doc_id",
        "company_id",
        "speaker_role",
        "sc_near_risk_ratio",
        "prob_risk_uncertainty",
        "prob_risk_legal",
        "prob_risk_constraint",
        "prob_risk_external",
    ]

    for chunk in iter_sentence_chunks(sentence_path, usecols=usecols, chunksize=chunksize):
        scanned_rows += len(chunk)
        for row in chunk.itertuples(index=False):
            role = str(row.speaker_role).strip()
            group = role_to_group.get(role)
            if group is None:
                continue

            key = f"{seed_tag}|{row.doc_id}|{row.sent_idx}|{group}"
            if not _stable_keep(key, sample_rates[group]):
                continue
            sampled_rows[group] += 1

            risk_ratio = float(row.sc_near_risk_ratio)
            if not math.isfinite(risk_ratio) or risk_ratio <= min_risk_ratio:
                skipped_low_risk += 1
                continue
            risk_eligible_rows[group] += 1

            tokens = _tokenize(row.text, stopwords)
            if len(tokens) < 2:
                skipped_short += 1
                continue

            probabilities = np.asarray(
                [
                    row.prob_risk_uncertainty,
                    row.prob_risk_legal,
                    row.prob_risk_constraint,
                    row.prob_risk_external,
                ],
                dtype=float,
            )
            if not np.isfinite(probabilities).all():
                continue
            probabilities = np.clip(probabilities, 0.0, None)
            if probabilities.sum() <= 0:
                continue
            probabilities /= probabilities.sum()

            pmax = float(probabilities.max())

            # 0.25 is the uninformative four-class baseline. The lexical factor reaches roughly 2
            # around a risk-word ratio of 20%, while remaining bounded for very short sentences.
            confidence = max((pmax - 0.25) / 0.75, 0.0)
            lexical_factor = 0.45 + 1.55 * math.sqrt(min(risk_ratio / 0.20, 1.0))
            sentence_weight = (
                (0.20 + confidence**1.25)
                * lexical_factor
                * role_weights.get(role, 1.0)
            )
            soft_theme_weights = np.asarray(
                [probabilities[idx] * theme_weights[risk] for idx, risk in enumerate(RISK_ORDER)],
                dtype=float,
            )
            group_theme_sentence_mass[group] += sentence_weight * soft_theme_weights

            for term, n in _ngrams(tokens, ngram_max=ngram_max):
                phrase_factor = 1.0 + 0.52 * (n - 1)
                theme_contribution = sentence_weight * phrase_factor * soft_theme_weights
                score = float(theme_contribution.sum())
                payload = accumulators[group].get(term)
                if payload is None:
                    payload = [0.0] * (3 + len(RISK_ORDER))
                    payload[-1] = float(n)
                    accumulators[group][term] = payload
                payload[0] += score
                for idx in range(len(RISK_ORDER)):
                    payload[1 + idx] += float(theme_contribution[idx])
                payload[-2] += 1.0
                company_masks[group][term] = company_masks[group].get(term, 0) | _coverage_bit(
                    row.company_id
                )

        # Bound memory on unusually diverse corpora.
        for group in accumulators:
            if len(accumulators[group]) > 220_000:
                accumulators[group] = _prune_accumulator(accumulators[group], keep=100_000)

    # Build a term-by-(speaker group x theme) presence map for class-based IDF.
    term_cell_presence: defaultdict[str, int] = defaultdict(int)
    group_theme_term_totals = {
        group: np.zeros(len(RISK_ORDER), dtype=float) for group in group_roles
    }
    for group, accumulator in accumulators.items():
        for term, payload in accumulator.items():
            theme_scores = np.asarray(payload[1 : 1 + len(RISK_ORDER)], dtype=float)
            group_theme_term_totals[group] += theme_scores
            term_cell_presence[term] += int(np.count_nonzero(theme_scores > 0))

    num_cells = max(1, len(group_roles) * len(RISK_ORDER))
    records: list[dict] = []
    for group, accumulator in accumulators.items():
        baseline_mass = group_theme_sentence_mass[group]
        baseline_share = baseline_mass / max(float(baseline_mass.sum()), 1e-12)
        for term, payload in accumulator.items():
            occurrence = int(payload[-2])
            ngram_length = int(payload[-1])
            if occurrence < min_occurrences:
                continue

            theme_scores = np.asarray(payload[1 : 1 + len(RISK_ORDER)], dtype=float)
            total_score = float(theme_scores.sum())
            if total_score <= 0:
                continue
            term_theme_share = theme_scores / total_score
            raw_theme_lifts = term_theme_share / np.maximum(baseline_share, 1e-9)
            reliability = occurrence / (occurrence + 30.0)
            smoothed_lifts = 1.0 + reliability * (raw_theme_lifts - 1.0)
            smoothed_lifts = np.clip(smoothed_lifts, 0.50, 3.00)

            approx_companies = int(company_masks[group].get(term, 0).bit_count())
            if approx_companies < min_companies:
                continue

            # Class-based TF-IDF over the eight role-group x theme cells. The denominator uses
            # the full group mass rather than one small theme cell, preventing rare theme cells
            # or front-matter artifacts from receiving mechanically extreme weights.
            group_total = max(float(group_theme_term_totals[group].sum()), 1e-12)
            class_df = max(1, term_cell_presence[term])
            class_idf = math.log((1.0 + num_cells) / (1.0 + class_df)) + 1.0
            phrase_bonus = 1.0 + 0.30 * (ngram_length - 1)
            coverage_bonus = math.log1p(approx_companies) ** 0.35
            common_factor = (
                class_idf
                * math.log1p(occurrence) ** 0.25
                * coverage_bonus
                * phrase_bonus
            )

            display_scores = np.zeros(len(RISK_ORDER), dtype=float)
            for idx in range(len(RISK_ORDER)):
                class_tf = float(theme_scores[idx]) / group_total
                specificity = max(float(smoothed_lifts[idx]) - 0.85, 0.04)
                display_scores[idx] = (
                    class_tf
                    * specificity**1.35
                    * float(term_theme_share[idx])**1.10
                    * common_factor
                )

            # Assign color by the theme for which the term has the strongest specificity-adjusted
            # score relative to the speaker group's baseline composition.
            dominant_idx = int(np.argmax(display_scores))
            dominant_theme = RISK_ORDER[dominant_idx]
            display_weight = float(display_scores[dominant_idx])
            if display_weight <= 0 or not math.isfinite(display_weight):
                continue

            records.append(
                {
                    "speaker_group": group,
                    "term": term,
                    "weight": display_weight,
                    "raw_relevance": float(payload[0]),
                    "occurrences_in_sample": occurrence,
                    "ngram_length": ngram_length,
                    "dominant_theme": dominant_theme,
                    "dominant_theme_share": float(term_theme_share[dominant_idx]),
                    "theme_lift": float(raw_theme_lifts[dominant_idx]),
                    "smoothed_theme_lift": float(smoothed_lifts[dominant_idx]),
                    "approx_companies": approx_companies,
                    "class_idf": class_idf,
                    **{
                        f"weight_{risk}": float(theme_scores[idx])
                        for idx, risk in enumerate(RISK_ORDER)
                    },
                    **{
                        f"lift_{risk}": float(raw_theme_lifts[idx])
                        for idx, risk in enumerate(RISK_ORDER)
                    },
                    **{
                        f"display_{risk}": float(display_scores[idx])
                        for idx, risk in enumerate(RISK_ORDER)
                    },
                }
            )

    terms = pd.DataFrame(records)
    if terms.empty:
        raise RuntimeError(
            "No eligible word-cloud terms were extracted. Reduce --wordcloud-min-occurrences "
            "or --wordcloud-min-risk-ratio, then inspect the sentence-level text and risk-distance columns."
        )

    # Retain theme coverage for the four-panel cloud, then fill the remaining slots with the
    # strongest overall terms while preserving a substantial multiword share.
    selected: list[pd.DataFrame] = []
    for group, subset in terms.groupby("speaker_group", sort=False):
        subset = subset.sort_values("weight", ascending=False).copy()
        chosen_terms: set[str] = set()
        chosen_frames: list[pd.DataFrame] = []

        per_theme_quota = max(8, int(round(max_terms_per_group * 0.13)))
        for risk in RISK_ORDER:
            candidates = subset[~subset["term"].isin(chosen_terms)].sort_values(
                f"display_{risk}", ascending=False
            )
            take = candidates.head(per_theme_quota)
            chosen_frames.append(take)
            chosen_terms.update(take["term"].tolist())

        multi_quota = max(1, int(round(max_terms_per_group * 0.30)))
        multi = subset[
            (subset["ngram_length"] > 1) & (~subset["term"].isin(chosen_terms))
        ].head(multi_quota)
        chosen_frames.append(multi)
        chosen_terms.update(multi["term"].tolist())

        combined = pd.concat(chosen_frames, ignore_index=True).drop_duplicates("term")
        if len(combined) < max_terms_per_group:
            extras = subset[~subset["term"].isin(set(combined["term"]))].head(
                max_terms_per_group - len(combined)
            )
            combined = pd.concat([combined, extras], ignore_index=True)
        combined = combined.sort_values("weight", ascending=False).head(max_terms_per_group)
        selected.append(combined)
    terms = pd.concat(selected, ignore_index=True)

    audit = {
        "sentence_file": str(sentence_path),
        "scanned_rows": int(scanned_rows),
        "target_rows_per_group": int(target_rows_per_group),
        "estimated_group_rows": group_counts,
        "sample_rates": sample_rates,
        "sampled_rows_before_risk_filter": dict(sampled_rows),
        "risk_eligible_rows": dict(risk_eligible_rows),
        "skipped_low_risk_sampled_rows": int(skipped_low_risk),
        "skipped_short_risk_rows": int(skipped_short),
        "minimum_risk_ratio": float(min_risk_ratio),
        "minimum_approx_companies": int(min_companies),
        "ngram_max": int(ngram_max),
        "minimum_occurrences": int(min_occurrences),
        "terms_retained": terms.groupby("speaker_group").size().to_dict(),
        "excluded_roles": sorted(WORDCLOUD_EXCLUDED_ROLES),
        "weighting": "risk salience x posterior confidence x role importance x theme importance x c-TF-IDF x theme lift",
    }
    return terms, audit


def _ellipse_mask(width: int = 1000, height: int = 760) -> np.ndarray:
    y, x = np.ogrid[:height, :width]
    cx, cy = width / 2.0, height / 2.0
    rx, ry = width * 0.47, height * 0.45
    inside = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0
    mask = np.full((height, width), 255, dtype=np.uint8)
    mask[inside] = 0
    return mask


def plot_role_theme_wordclouds(terms: pd.DataFrame, figure_dir: Path) -> None:
    """Two-panel, Figure-16-style clouds colored by dominant risk theme."""
    set_ms_style()
    groups = ["Management / corporate speakers", "Analyst questions"]
    mask = _ellipse_mask()

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    for ax, group in zip(axes, groups):
        subset = terms[terms["speaker_group"] == group].copy()
        if subset.empty:
            ax.axis("off")
            ax.set_title(f"{group}\n(no eligible terms)")
            continue
        frequencies = dict(zip(subset["term"], subset["weight"]))
        theme_lookup = dict(zip(subset["term"], subset["dominant_theme"]))

        def color_func(word: str, **_: object) -> str:
            return RISK_COLORS.get(theme_lookup.get(word, "risk_uncertainty"), "#4C4C4C")

        cloud = WordCloud(
            width=1000,
            height=760,
            background_color="white",
            mask=mask,
            max_words=min(110, len(frequencies)),
            prefer_horizontal=0.90,
            relative_scaling=0.36,
            min_font_size=7,
            max_font_size=108,
            margin=3,
            collocations=False,
            random_state=42,
            color_func=color_func,
            normalize_plurals=False,
        ).generate_from_frequencies(frequencies)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(group, fontsize=12, pad=4)
        ax.axis("off")

    legend_handles = [
        mpatches.Patch(color=RISK_COLORS[risk], label=RISK_LABELS[risk])
        for risk in RISK_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=4,
        frameon=False,
        columnspacing=1.5,
        handlelength=1.5,
    )
    fig.subplots_adjust(wspace=0.04, bottom=0.12, left=0.01, right=0.99, top=0.93)
    save_figure(fig, figure_dir, "figure_05_role_theme_weighted_wordcloud")


def plot_theme_specific_wordclouds(terms: pd.DataFrame, figure_dir: Path) -> None:
    """Four theme-specific clouds; word color identifies the speaker group carrying the term."""
    set_ms_style()
    mask = _ellipse_mask(width=900, height=650)
    group_colors = {
        "Management / corporate speakers": "#4E6A87",
        "Analyst questions": "#C9795D",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))
    for ax, risk in zip(axes.ravel(), RISK_ORDER):
        score_col = f"display_{risk}"
        subset = terms[["speaker_group", "term", score_col]].copy()
        subset = subset[subset[score_col] > 0]
        if subset.empty:
            ax.axis("off")
            ax.set_title(RISK_LABELS[risk])
            continue

        # When a term appears in both groups, use the group that contributes the larger
        # theme-specific score. This makes color a direct role-channel indicator.
        idx = subset.groupby("term")[score_col].idxmax()
        subset = subset.loc[idx].sort_values(score_col, ascending=False).head(95)
        frequencies = dict(zip(subset["term"], subset[score_col]))
        group_lookup = dict(zip(subset["term"], subset["speaker_group"]))

        def color_func(word: str, **_: object) -> str:
            return group_colors.get(group_lookup.get(word, ""), "#555555")

        cloud = WordCloud(
            width=900,
            height=650,
            background_color="white",
            mask=mask,
            max_words=min(80, len(frequencies)),
            prefer_horizontal=0.90,
            relative_scaling=0.34,
            min_font_size=7,
            max_font_size=92,
            margin=3,
            collocations=False,
            random_state=42,
            color_func=color_func,
            normalize_plurals=False,
        ).generate_from_frequencies(frequencies)
        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(RISK_LABELS[risk], fontsize=11, pad=2)
        ax.axis("off")

    handles = [
        mpatches.Patch(color=color, label=group)
        for group, color in group_colors.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
        columnspacing=2.0,
    )
    fig.subplots_adjust(wspace=0.02, hspace=0.08, bottom=0.09, left=0.01, right=0.99, top=0.95)
    save_figure(fig, figure_dir, "figure_06_theme_specific_role_weighted_wordclouds")
