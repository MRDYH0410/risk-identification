# -*- coding: utf-8 -*-
"""Publication-style multiview attribution figures for three focal learners."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
INPUT = (
    ROOT
    / "compare_prediction"
    / "output"
    / "attribution_three_learners"
    / "importance_by_split.csv"
)
OUTPUT = (
    ROOT
    / "compare_prediction"
    / "output"
    / "attribution_three_learners"
    / "figures_multiview"
)
OUTPUT.mkdir(parents=True, exist_ok=True)
DATA = pd.read_csv(INPUT)
CLASS_DATA = DATA[DATA["outcome_z"].isin([1, 2, 3])].copy()
OVERALL_DATA = DATA[DATA["outcome_z"].eq(0)].copy()
LEARNERS = ["Logistic", "Ensemble", "FT-Transformer"]
OUTCOMES = [1, 2, 3]
ROLES = ["Analyst", "Operator", "CEO", "CFO", "President", "CTO", "IR", "Chair"]
THEMES = [
    "risk_uncertainty",
    "risk_legal",
    "risk_constraint",
    "risk_external",
]
THEME_LABELS = {
    "risk_uncertainty": "Uncertainty",
    "risk_legal": "Legal",
    "risk_constraint": "Constraint",
    "risk_external": "External",
}
BLUE = "#2A6F97"
ORANGE = "#D97757"
GREEN = "#4F8A70"
COLORS = {"Logistic": BLUE, "Ensemble": ORANGE, "FT-Transformer": GREEN}
CMAP = "RdBu_r"
FINANCIAL_LABELS = {
    "firm_return_1y": "1-year firm return",
    "market_dd_proxy": "Market DD proxy",
    "book_dd_proxy": "Book DD proxy",
    "market_dd_available": "Market DD observed",
    "market_equity_m": "Market equity",
    "roa": "ROA",
    "current_ratio": "Current ratio",
    "quick_ratio": "Quick ratio",
    "cfo_current_liabilities": "CFO / current liabilities",
    "free_cash_flow_margin": "Free-cash-flow margin",
    "total_debt_total_assets_pct": "Debt / total assets",
    "total_debt_equity_pct": "Debt / equity",
    "lt_debt_total_assets": "LT debt / assets",
    "price_book": "Price / book",
    "tb3ms_decimal": "3-month T-bill rate",
}

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 180,
    }
)


def save(fig, filename: str) -> None:
    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def normalize_signed(values: np.ndarray) -> np.ndarray:
    scale = np.nanmax(np.abs(values))
    return values / (scale if scale else 1)


# Figure 2: financial fingerprints by learner and failure path.
financial = CLASS_DATA[CLASS_DATA["group_type"].eq("financial")]
top_financial = (
    financial.groupby("group")["probability_drop"]
    .mean()
    .abs()
    .sort_values(ascending=False)
    .head(12)
    .index.tolist()
)
fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.8), sharey=True)
for axis, learner in zip(axes, LEARNERS):
    panel = (
        financial[financial["learner"].eq(learner)]
        .groupby(["group", "outcome_z"])["probability_drop"]
        .mean()
        .unstack(fill_value=0)
        .reindex(top_financial)
    )
    values = panel.values
    signed = normalize_signed(values)
    ranks = pd.DataFrame(np.abs(values), index=panel.index).rank(
        pct=True, axis=0
    ).values
    for row_index, _ in enumerate(panel.index):
        for column_index, _ in enumerate(OUTCOMES):
            axis.scatter(
                column_index,
                row_index,
                s=45 + 250 * ranks[row_index, column_index],
                c=signed[row_index, column_index],
                cmap=CMAP,
                norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
                edgecolor="white",
                linewidth=0.7,
            )
    axis.set_xticks(range(3), ["Type 1", "Type 2", "Type 3"])
    axis.set_title(learner, loc="left", fontweight="bold")
    axis.grid(axis="both", color="#E7EDF2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.invert_yaxis()
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
axes[0].set_yticks(
    range(len(top_financial)),
    [FINANCIAL_LABELS.get(value, value) for value in top_financial],
)
for axis in axes[1:]:
    axis.tick_params(labelleft=False)
fig.suptitle(
    "Financial attribution fingerprints across failure paths",
    fontweight="bold",
    fontsize=13,
    y=0.98,
)
fig.text(
    0.5,
    0.02,
    "Bubble area = within-outcome importance rank; color = signed contribution scaled within learner.",
    ha="center",
    color="#52606D",
)
save(fig, "figure_02_financial_fingerprint.png")


# Figure 3: role winner frequency across validation splits.
role_data = CLASS_DATA[CLASS_DATA["group_type"].eq("role")]
fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), sharey=True)
for axis, learner in zip(axes, LEARNERS):
    panel = role_data[role_data["learner"].eq(learner)]
    winners = panel.loc[
        panel.groupby(["split_id", "outcome_z"])["probability_drop"].idxmax()
    ]
    frequency = (
        winners.groupby(["outcome_z", "group"])
        .size()
        .div(winners.groupby("outcome_z").size())
        .unstack(fill_value=0)
        .T.reindex(ROLES)
        .fillna(0)
    )
    mean = (
        panel.groupby(["group", "outcome_z"])["probability_drop"]
        .mean()
        .unstack(fill_value=0)
        .reindex(ROLES)
        .fillna(0)
    )
    signed = normalize_signed(mean.values)
    for row_index, role in enumerate(ROLES):
        for column_index, outcome in enumerate(OUTCOMES):
            axis.scatter(
                column_index,
                row_index,
                s=30 + 700 * frequency.loc[role, outcome],
                c=signed[row_index, column_index],
                cmap=CMAP,
                norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
                edgecolor="white",
                linewidth=0.8,
            )
    axis.set_xticks(range(3), ["Type 1", "Type 2", "Type 3"])
    axis.set_title(learner, loc="left", fontweight="bold")
    axis.grid(color="#E7EDF2", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.invert_yaxis()
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
axes[0].set_yticks(range(len(ROLES)), ROLES)
for axis in axes[1:]:
    axis.tick_params(labelleft=False)
fig.suptitle(
    "Which speaker role most often carries the marginal textual signal?",
    fontweight="bold",
    fontsize=13,
)
fig.text(
    0.5,
    0.02,
    "Bubble area = share of validation splits in which the role ranks first; color = signed mean probability drop.",
    ha="center",
    color="#52606D",
)
save(fig, "figure_03a_role_winners.png")


# Figure 4: risk-theme composition profiles.
theme_data = CLASS_DATA[CLASS_DATA["group_type"].eq("theme")]
angles = np.linspace(0, 2 * np.pi, len(THEMES), endpoint=False)
closed_angles = np.r_[angles, angles[0]]
fig, axes = plt.subplots(
    3,
    3,
    figsize=(12, 10.4),
    subplot_kw={"polar": True},
)
for row_index, learner in enumerate(LEARNERS):
    for column_index, outcome in enumerate(OUTCOMES):
        axis = axes[row_index, column_index]
        values = (
            theme_data[
                theme_data["learner"].eq(learner)
                & theme_data["outcome_z"].eq(outcome)
            ]
            .groupby("group")["probability_drop"]
            .mean()
            .reindex(THEMES)
            .clip(lower=0)
        )
        values = values / (values.sum() if values.sum() > 0 else 1)
        closed_values = np.r_[values.values, values.values[0]]
        axis.plot(closed_angles, closed_values, color=COLORS[learner], linewidth=2)
        axis.fill(closed_angles, closed_values, color=COLORS[learner], alpha=0.20)
        axis.set_xticks(angles, ["U", "L", "C", "E"], fontsize=8)
        axis.tick_params(axis="x", pad=7)
        axis.set_yticklabels([])
        axis.grid(color="#DDE5EC")
        axis.set_title(
            f"{learner} · Type {outcome}",
            fontweight="bold",
            pad=20,
        )
fig.subplots_adjust(hspace=0.42, wspace=0.34, top=0.90, bottom=0.08)
fig.text(
    0.5,
    0.02,
    "U = uncertainty · L = legal/regulatory · C = internal constraint · E = external shock",
    ha="center",
    color="#52606D",
)
save(fig, "figure_03b_theme_profiles.png")


# Figure 5: role-theme fingerprints.
role_theme = CLASS_DATA[CLASS_DATA["group_type"].eq("role_theme")].copy()
role_theme[["role", "theme"]] = role_theme["group"].str.split(
    "|", expand=True
)
fig, axes = plt.subplots(3, 3, figsize=(11, 10.2), sharex=True, sharey=True)
for row_index, learner in enumerate(LEARNERS):
    for column_index, outcome in enumerate(OUTCOMES):
        axis = axes[row_index, column_index]
        series = (
            role_theme[
                role_theme["learner"].eq(learner)
                & role_theme["outcome_z"].eq(outcome)
            ]
            .groupby(["role", "theme"])["probability_drop"]
            .mean()
        )
        matrix = (
            series.unstack(fill_value=0)
            .reindex(index=ROLES, columns=THEMES)
            .fillna(0)
        )
        signed = normalize_signed(matrix.values)
        ranks = pd.DataFrame(np.abs(matrix.values)).rank(pct=True).values
        for role_index in range(len(ROLES)):
            for theme_index in range(len(THEMES)):
                axis.scatter(
                    theme_index,
                    role_index,
                    s=20 + 250 * ranks[role_index, theme_index],
                    c=signed[role_index, theme_index],
                    cmap=CMAP,
                    norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
                    edgecolor="white",
                    linewidth=0.6,
                )
        axis.set_title(
            f"{learner} · Type {outcome}",
            fontweight="bold",
        )
        axis.grid(color="#E7EDF2", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.invert_yaxis()
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
for axis in axes[-1]:
    axis.set_xticks(
        range(4),
        [THEME_LABELS[value] for value in THEMES],
        rotation=25,
        ha="right",
    )
for axis in axes[:, 0]:
    axis.set_yticks(range(len(ROLES)), ROLES)
fig.suptitle(
    "Role × theme textual fingerprints",
    fontweight="bold",
    fontsize=13,
    y=0.99,
)
fig.text(
    0.5,
    0.01,
    "Bubble area = within-cell importance rank; color = signed contribution scaled within each learner-outcome panel.",
    ha="center",
    color="#52606D",
)
save(fig, "figure_04_role_theme_fingerprints.png")


# Figure 7: cross-modal co-priority networks.
fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5))
for axis, learner in zip(axes, LEARNERS):
    financial_score = (
        OVERALL_DATA[
            OVERALL_DATA["learner"].eq(learner)
            & OVERALL_DATA["group_type"].eq("financial")
        ]
        .groupby("group")["probability_drop"]
        .mean()
        .clip(lower=0)
        .nlargest(5)
    )
    textual_score = (
        OVERALL_DATA[
            OVERALL_DATA["learner"].eq(learner)
            & OVERALL_DATA["group_type"].eq("role_theme")
        ]
        .groupby("group")["probability_drop"]
        .mean()
        .clip(lower=0)
        .nlargest(5)
    )
    financial_norm = financial_score / (
        financial_score.max() if financial_score.max() > 0 else 1
    )
    textual_norm = textual_score / (
        textual_score.max() if textual_score.max() > 0 else 1
    )
    financial_y = np.linspace(0.88, 0.12, len(financial_score))
    textual_y = np.linspace(0.88, 0.12, len(textual_score))
    for left_index, (_, left_weight) in enumerate(financial_norm.items()):
        for right_index, (_, right_weight) in enumerate(textual_norm.items()):
            edge_weight = np.sqrt(left_weight * right_weight)
            if edge_weight >= 0.48:
                axis.plot(
                    [0.18, 0.82],
                    [financial_y[left_index], textual_y[right_index]],
                    color=BLUE,
                    alpha=0.08 + 0.38 * edge_weight,
                    linewidth=0.3 + 3.5 * edge_weight,
                    zorder=1,
                )
    axis.scatter(
        np.full(len(financial_score), 0.18),
        financial_y,
        s=250 + 520 * financial_norm.values,
        color=BLUE,
        edgecolor="white",
        zorder=3,
    )
    axis.scatter(
        np.full(len(textual_score), 0.82),
        textual_y,
        s=250 + 520 * textual_norm.values,
        color=ORANGE,
        edgecolor="white",
        zorder=3,
    )
    for y_value, name in zip(financial_y, financial_score.index):
        axis.text(
            0.13,
            y_value,
            FINANCIAL_LABELS.get(name, name),
            ha="right",
            va="center",
            fontsize=8,
        )
    for y_value, name in zip(textual_y, textual_score.index):
        axis.text(
            0.87,
            y_value,
            name.replace("|", " × ").replace("risk_", ""),
            ha="left",
            va="center",
            fontsize=8,
        )
    axis.text(
        0.18,
        0.98,
        "Financial indicators",
        ha="center",
        fontweight="bold",
        color=BLUE,
    )
    axis.text(
        0.82,
        0.98,
        "Textual fingerprints",
        ha="center",
        fontweight="bold",
        color=ORANGE,
    )
    axis.set_title(learner, fontweight="bold", fontsize=11)
    axis.set_xlim(-0.12, 1.14)
    axis.set_ylim(0, 1.04)
    axis.axis("off")
fig.suptitle(
    "Cross-modal co-priority network",
    fontweight="bold",
    fontsize=13,
)
fig.text(
    0.5,
    0.02,
    "Node and edge weights combine within-modality normalized marginal importance; links are prioritization cues, not causal interactions.",
    ha="center",
    color="#52606D",
)
save(fig, "figure_07_cross_modal_network.png")

print(OUTPUT)
