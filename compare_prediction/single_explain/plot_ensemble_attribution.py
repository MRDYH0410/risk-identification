# -*- coding: utf-8 -*-
"""Publication figures for single-learner Model C attribution (Ensemble)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

DATA = pd.read_csv(OUTPUT / "importance_by_split.csv")
if set(DATA["learner"].unique()) != {"Ensemble"}:
    raise ValueError("Single-model attribution output must contain Ensemble only.")
if DATA["split_id"].nunique() != 30:
    raise ValueError("Publication figures require all 30 out-of-fold splits.")

OVERALL = DATA[DATA["outcome_z"].eq(0)].copy()
CLASS_DATA = DATA[DATA["outcome_z"].isin([1, 2, 3])].copy()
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
BLUE = "#2A6F97"
ORANGE = "#D97757"
CMAP = "RdBu_r"

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 180,
    }
)
sns.set_style("whitegrid")


def save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def normalize_signed(values: np.ndarray) -> np.ndarray:
    scale = np.nanmax(np.abs(values))
    return values / (scale if scale else 1)


def positive_normalize(series: pd.Series) -> pd.Series:
    series = series.clip(lower=0)
    maximum = float(series.max())
    return series / (maximum if maximum > 0 else 1.0)


def individual_factor_label(group_type: str, group: str) -> str:
    if group_type == "financial":
        return f"F  {FINANCIAL_LABELS.get(group, group)}"
    role, theme = group.split("|", maxsplit=1)
    return f"T  {role} × {THEME_LABELS.get(theme, theme.replace('risk_', '').title())}"


# Figure 1: modality-level marginal contribution.
modality = (
    OVERALL[OVERALL["group_type"].eq("modality")]
    .groupby("group")["probability_drop"]
    .agg(["mean", "std"])
    .reindex(["Financial", "Textual"])
)
fig, ax = plt.subplots(figsize=(8.8, 4.4))
bars = ax.bar(
    np.arange(2),
    modality["mean"],
    width=0.48,
    yerr=modality["std"],
    capsize=4,
    color=ORANGE,
    edgecolor="white",
    linewidth=0.8,
)
for bar, value in zip(bars, modality["mean"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        max(value, 0) + 0.003,
        f"{value:.3f}",
        ha="center",
        va="bottom",
        fontweight="bold",
    )
ax.axhline(0, color="#7A8793", linewidth=0.8)
ax.set_xticks(np.arange(2), ["Financial block", "Textual block"])
ax.set_ylabel("True-class probability drop")
ax.grid(axis="y", color="#E4EBF0")
ax.grid(axis="x", visible=False)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "figure_01_modality.png")


# Figure 2: financial fingerprints by failure path.
financial = CLASS_DATA[CLASS_DATA["group_type"].eq("financial")]
top_financial = (
    financial.groupby("group")["probability_drop"]
    .mean()
    .abs()
    .sort_values(ascending=False)
    .head(12)
    .index.tolist()
)
panel = (
    financial.groupby(["group", "outcome_z"])["probability_drop"]
    .mean()
    .unstack(fill_value=0)
    .reindex(index=top_financial, columns=OUTCOMES)
)
values = panel.values
signed = normalize_signed(values)
ranks = pd.DataFrame(np.abs(values), index=panel.index).rank(pct=True, axis=0).values
fig, ax = plt.subplots(figsize=(8.9, 6.1))
for row_index in range(len(panel.index)):
    for column_index in range(len(OUTCOMES)):
        ax.scatter(
            column_index,
            row_index,
            s=45 + 280 * ranks[row_index, column_index],
            c=[signed[row_index, column_index]],
            cmap=CMAP,
            norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
            edgecolor="white",
            linewidth=0.7,
        )
ax.set_xticks(range(3), ["Type 1", "Type 2", "Type 3"])
ax.set_yticks(
    range(len(top_financial)),
    [FINANCIAL_LABELS.get(value, value) for value in top_financial],
)
ax.grid(axis="both", color="#E7EDF2", linewidth=0.7)
ax.set_axisbelow(True)
ax.invert_yaxis()
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
fig.text(
    0.5,
    0.01,
    "Bubble area = within-outcome importance rank; color = signed contribution scaled across the panel.",
    ha="center",
    color="#52606D",
)
fig.subplots_adjust(left=0.31, right=0.98, top=0.97, bottom=0.10)
save(fig, "figure_02_financial_fingerprint.png")


# Figure 3: role winner frequency across validation splits.
role_data = CLASS_DATA[CLASS_DATA["group_type"].eq("role")]
winners = role_data.loc[
    role_data.groupby(["split_id", "outcome_z"])["probability_drop"].idxmax()
]
frequency = (
    winners.groupby(["outcome_z", "group"])
    .size()
    .div(winners.groupby("outcome_z").size())
    .unstack(fill_value=0)
    .T.reindex(ROLES)
    .fillna(0)
)
role_mean = (
    role_data.groupby(["group", "outcome_z"])["probability_drop"]
    .mean()
    .unstack(fill_value=0)
    .reindex(index=ROLES, columns=OUTCOMES)
    .fillna(0)
)
signed = normalize_signed(role_mean.values)
fig, ax = plt.subplots(figsize=(8.6, 5.2))
for row_index, role in enumerate(ROLES):
    for column_index, outcome in enumerate(OUTCOMES):
        ax.scatter(
            column_index,
            row_index,
            s=30 + 760 * frequency.loc[role, outcome],
            c=[signed[row_index, column_index]],
            cmap=CMAP,
            norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
            edgecolor="white",
            linewidth=0.8,
        )
ax.set_xticks(range(3), ["Type 1", "Type 2", "Type 3"])
ax.set_yticks(range(len(ROLES)), ROLES)
ax.grid(color="#E7EDF2", linewidth=0.7)
ax.set_axisbelow(True)
ax.invert_yaxis()
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
fig.text(
    0.5,
    0.01,
    "Bubble area = share of validation splits in which the role ranks first; color = signed mean probability drop.",
    ha="center",
    color="#52606D",
)
fig.subplots_adjust(left=0.18, right=0.98, top=0.97, bottom=0.12)
save(fig, "figure_03_role_winners.png")


# Figure 4: risk-theme composition profiles.
theme_data = CLASS_DATA[CLASS_DATA["group_type"].eq("theme")]
angles = np.linspace(0, 2 * np.pi, len(THEMES), endpoint=False)
closed_angles = np.r_[angles, angles[0]]
fig, axes = plt.subplots(
    1,
    3,
    figsize=(11.4, 5.0),
    subplot_kw={"polar": True},
)
for axis, outcome in zip(axes, OUTCOMES):
    theme_values = (
        theme_data[theme_data["outcome_z"].eq(outcome)]
        .groupby("group")["probability_drop"]
        .mean()
        .reindex(THEMES)
        .clip(lower=0)
    )
    theme_values = theme_values / (
        theme_values.sum() if theme_values.sum() > 0 else 1
    )
    closed_values = np.r_[theme_values.values, theme_values.values[0]]
    axis.plot(closed_angles, closed_values, color=ORANGE, linewidth=2)
    axis.fill(closed_angles, closed_values, color=ORANGE, alpha=0.20)
    axis.set_xticks(angles, ["U", "L", "C", "E"], fontsize=8)
    axis.tick_params(axis="x", pad=7)
    axis.set_yticklabels([])
    axis.grid(color="#DDE5EC")
    axis.set_title(f"Type {outcome}", fontweight="bold", pad=12)
fig.text(
    0.5,
    0.01,
    "U = uncertainty · L = legal/regulatory · C = internal constraint · E = external shock",
    ha="center",
    color="#52606D",
)
fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.12, wspace=0.35)
save(fig, "figure_04_theme_profiles.png")


# Figure 5: role-theme fingerprints.
role_theme = CLASS_DATA[CLASS_DATA["group_type"].eq("role_theme")].copy()
role_theme[["role", "theme"]] = role_theme["group"].str.split("|", expand=True)
fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.8), sharex=True, sharey=True)
for axis, outcome in zip(axes, OUTCOMES):
    series = (
        role_theme[role_theme["outcome_z"].eq(outcome)]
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
                c=[signed[role_index, theme_index]],
                cmap=CMAP,
                norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1),
                edgecolor="white",
                linewidth=0.6,
            )
    axis.set_title(f"Type {outcome}", fontweight="bold")
    axis.grid(color="#E7EDF2", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.invert_yaxis()
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.set_xticks(
        range(4),
        [THEME_LABELS[value] for value in THEMES],
        rotation=25,
        ha="right",
    )
axes[0].set_yticks(range(len(ROLES)), ROLES)
for axis in axes[1:]:
    axis.tick_params(labelleft=False)
fig.text(
    0.5,
    0.01,
    "Bubble area = within-cell importance rank; color = signed contribution scaled within each outcome panel.",
    ha="center",
    color="#52606D",
)
fig.subplots_adjust(left=0.10, right=0.99, top=0.96, bottom=0.19, wspace=0.16)
save(fig, "figure_05_role_theme_fingerprints.png")


# Figure 6: cross-modal joint-priority matrix.
financial_score = (
    OVERALL[OVERALL["group_type"].eq("financial")]
    .groupby("group")["probability_drop"]
    .mean()
    .clip(lower=0)
    .nlargest(4)
)
textual_score = (
    OVERALL[OVERALL["group_type"].eq("role_theme")]
    .groupby("group")["probability_drop"]
    .mean()
    .clip(lower=0)
    .nlargest(4)
)
financial_scale = positive_normalize(financial_score)
textual_scale = positive_normalize(textual_score)
joint_score = pd.DataFrame(
    (
        np.asarray(financial_scale)[:, None]
        + np.asarray(textual_scale)[None, :]
    )
    / 2,
    index=[FINANCIAL_LABELS.get(name, name) for name in financial_score.index],
    columns=[
        name.replace("|", " × ").replace("risk_", "") for name in textual_score.index
    ],
)
fig, ax = plt.subplots(figsize=(9.3, 5.2))
sns.heatmap(
    joint_score,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1,
    cbar=False,
    linewidths=0.7,
    linecolor="white",
    ax=ax,
    annot_kws={"fontsize": 9},
)
ax.set_xlabel("Textual role × theme", labelpad=8)
ax.set_ylabel("Financial indicator", labelpad=8)
ax.tick_params(axis="x", rotation=18, labelsize=8.5)
ax.tick_params(axis="y", rotation=0, labelsize=9)
fig.text(
    0.5,
    0.01,
    "Cells average within-modality normalized marginal importance; scores prioritize combinations rather than estimate causal interactions.",
    ha="center",
    color="#52606D",
    fontsize=8.5,
)
fig.subplots_adjust(left=0.24, right=0.98, top=0.96, bottom=0.23)
save(fig, "figure_06_cross_modal_joint_priority.png")


# Figure 7: cross-modal co-priority network.
financial_network = (
    OVERALL[OVERALL["group_type"].eq("financial")]
    .groupby("group")["probability_drop"]
    .mean()
    .clip(lower=0)
    .nlargest(5)
)
textual_network = (
    OVERALL[OVERALL["group_type"].eq("role_theme")]
    .groupby("group")["probability_drop"]
    .mean()
    .clip(lower=0)
    .nlargest(5)
)
financial_norm = positive_normalize(financial_network)
textual_norm = positive_normalize(textual_network)
financial_y = np.linspace(0.88, 0.12, len(financial_network))
textual_y = np.linspace(0.88, 0.12, len(textual_network))
fig, ax = plt.subplots(figsize=(10.2, 5.2))
for left_index, (_, left_weight) in enumerate(financial_norm.items()):
    for right_index, (_, right_weight) in enumerate(textual_norm.items()):
        edge_weight = np.sqrt(left_weight * right_weight)
        if edge_weight >= 0.48:
            ax.plot(
                [0.24, 0.76],
                [financial_y[left_index], textual_y[right_index]],
                color=BLUE,
                alpha=0.08 + 0.38 * edge_weight,
                linewidth=0.3 + 3.5 * edge_weight,
                zorder=1,
            )
ax.scatter(
    np.full(len(financial_network), 0.24),
    financial_y,
    s=250 + 520 * financial_norm.values,
    color=BLUE,
    edgecolor="white",
    zorder=3,
)
ax.scatter(
    np.full(len(textual_network), 0.76),
    textual_y,
    s=250 + 520 * textual_norm.values,
    color=ORANGE,
    edgecolor="white",
    zorder=3,
)
for y_value, name in zip(financial_y, financial_network.index):
    ax.text(
        0.19,
        y_value,
        FINANCIAL_LABELS.get(name, name),
        ha="right",
        va="center",
        fontsize=8,
    )
for y_value, name in zip(textual_y, textual_network.index):
    ax.text(
        0.81,
        y_value,
        name.replace("|", " × ").replace("risk_", ""),
        ha="left",
        va="center",
        fontsize=8,
    )
ax.text(
    0.24,
    0.98,
    "Financial indicators",
    ha="center",
    fontweight="bold",
    color=BLUE,
)
ax.text(
    0.76,
    0.98,
    "Textual fingerprints",
    ha="center",
    fontweight="bold",
    color=ORANGE,
)
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(0, 1.04)
ax.axis("off")
fig.text(
    0.5,
    0.01,
    "Node and edge weights combine within-modality normalized marginal importance; links are prioritization cues, not causal interactions.",
    ha="center",
    color="#52606D",
)
fig.subplots_adjust(left=0.04, right=0.96, top=0.96, bottom=0.10)
save(fig, "figure_07_cross_modal_network.png")


# Figure 8: direct ranking of individual financial and textual factors.
# Aggregated modality, role, and theme groups are excluded to avoid counting
# the same signal at more than one attribution level.
individual = OVERALL[
    OVERALL["group_type"].isin(["financial", "role_theme"])
].copy()
individual_summary = (
    individual.groupby(["group_type", "group"])["probability_drop"]
    .agg(["mean", "std", "count"])
    .sort_values("mean", ascending=False)
)
top_individual = individual_summary.head(10).copy()
top_labels = [
    individual_factor_label(group_type, group)
    for group_type, group in top_individual.index
]
top_colors = [
    BLUE if group_type == "financial" else ORANGE
    for group_type, _ in top_individual.index
]

fig, ax = plt.subplots(figsize=(10.8, 6.1))
y = np.arange(len(top_individual), dtype=float)
for row_index in range(len(top_individual)):
    if row_index % 2 == 0:
        ax.axhspan(
            row_index - 0.48,
            row_index + 0.48,
            color="#F5F7F9",
            zorder=0,
        )
bars = ax.barh(
    y,
    top_individual["mean"],
    height=0.56,
    xerr=top_individual["std"],
    color=top_colors,
    alpha=0.94,
    edgecolor="white",
    linewidth=0.6,
    error_kw={
        "ecolor": "#65727E",
        "elinewidth": 0.85,
        "capsize": 2.5,
        "capthick": 0.85,
    },
    zorder=3,
)
ax.axvline(0, color="#6B7785", linewidth=0.9, zorder=2)
ax.grid(axis="x", color="#DFE6EC", linewidth=0.7, zorder=1)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.set_yticks(y, top_labels)
ax.invert_yaxis()
ax.set_xlabel("Mean decrease in true-class probability")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0, pad=8)
for tick_label, (group_type, _) in zip(
    ax.get_yticklabels(),
    top_individual.index,
):
    tick_label.set_color(BLUE if group_type == "financial" else ORANGE)
    tick_label.set_fontweight("semibold")

x_min = min(-0.004, float((top_individual["mean"] - top_individual["std"]).min()) - 0.003)
x_max = max(0.04, float((top_individual["mean"] + top_individual["std"]).max()) + 0.013)
ax.set_xlim(x_min, x_max)
label_pad = 0.006 * (x_max - x_min)
for bar, value in zip(bars, top_individual["mean"]):
    ax.text(
        value + label_pad,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.3f}",
        ha="left",
        va="center",
        fontsize=8,
        fontweight="semibold",
        color="#35414D",
    )
ax.legend(
    handles=[
        Patch(facecolor=BLUE, label="Financial indicator"),
        Patch(facecolor=ORANGE, label="Textual role × theme"),
    ],
    loc="lower right",
    frameon=False,
)
fig.text(
    0.5,
    0.015,
    "Factors are ranked by their mean marginal contribution; "
    "error bars show the standard deviation across 30 validation splits.",
    ha="center",
    color="#52606D",
    fontsize=8.3,
)
fig.subplots_adjust(left=0.32, right=0.98, top=0.98, bottom=0.13)
save(fig, "figure_08_top_individual_contributors.png")


# Machine-readable statistics for the report builder.
overall_ranking = (
    OVERALL[OVERALL["group_type"].eq("financial")]
    .groupby("group")["probability_drop"]
    .mean()
    .sort_values(ascending=False)
)
role_ranking = (
    OVERALL[OVERALL["group_type"].eq("role")]
    .groupby("group")["probability_drop"]
    .mean()
    .sort_values(ascending=False)
)
theme_ranking = (
    OVERALL[OVERALL["group_type"].eq("theme")]
    .groupby("group")["probability_drop"]
    .mean()
    .sort_values(ascending=False)
)
pair_ranking = (
    OVERALL[OVERALL["group_type"].eq("role_theme")]
    .groupby("group")["probability_drop"]
    .mean()
    .sort_values(ascending=False)
)
stats = {
    "splits": int(DATA["split_id"].nunique()),
    "modality": {
        group: {
            "mean": float(row["mean"]),
            "std": float(row["std"]),
        }
        for group, row in modality.iterrows()
    },
    "top_financial": [
        {"group": name, "mean": float(value)}
        for name, value in overall_ranking.head(5).items()
    ],
    "top_role": {
        "group": str(role_ranking.index[0]),
        "mean": float(role_ranking.iloc[0]),
    },
    "top_theme": {
        "group": str(theme_ranking.index[0]),
        "mean": float(theme_ranking.iloc[0]),
    },
    "top_role_theme": {
        "group": str(pair_ranking.index[0]),
        "mean": float(pair_ranking.iloc[0]),
    },
    "top_joint": {
        "financial": str(financial_score.index[0]),
        "textual": str(textual_score.index[0]),
        "score": float(joint_score.iloc[0, 0]),
    },
}
(OUTPUT / "report_statistics.json").write_text(
    json.dumps(stats, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(FIGURES)
