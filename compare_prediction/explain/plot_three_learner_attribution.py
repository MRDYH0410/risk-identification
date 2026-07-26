# -*- coding: utf-8 -*-
"""Core publication figures for three-learner Model C attribution."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "compare_prediction" / "output" / "attribution_three_learners"
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
DATA = pd.read_csv(OUTPUT / "importance_by_split.csv")
OVERALL = DATA[DATA["outcome_z"].eq(0)].copy()
LEARNERS = ["Logistic", "Ensemble", "FT-Transformer"]
COLORS = {
    "Logistic": "#2A6F97",
    "Ensemble": "#D97757",
    "FT-Transformer": "#4F8A70",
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
    "cfo_current_liabilities": "CFO/current liabilities",
    "free_cash_flow_margin": "Free-cash-flow margin",
    "total_debt_total_assets_pct": "Debt/total assets",
    "total_debt_equity_pct": "Debt/equity",
    "lt_debt_total_assets": "LT debt/total assets",
    "price_book": "Price/book",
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
sns.set_style("whitegrid")


def save(fig, filename: str) -> None:
    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


# Figure 1: modality-level marginal contribution.
summary = (
    OVERALL[OVERALL["group_type"].eq("modality")]
    .groupby(["learner", "group"])["probability_drop"]
    .agg(["mean", "std"])
)
locations = np.arange(2)
width = 0.23
fig, ax = plt.subplots(figsize=(8.8, 4.4))
for index, learner in enumerate(LEARNERS):
    offset = (index - 1) * width
    means = [summary.loc[(learner, group), "mean"] for group in ["Financial", "Textual"]]
    errors = [summary.loc[(learner, group), "std"] for group in ["Financial", "Textual"]]
    ax.bar(
        locations + offset,
        means,
        width,
        yerr=errors,
        capsize=3,
        label=learner,
        color=COLORS[learner],
        edgecolor="white",
        linewidth=0.7,
    )
ax.axhline(0, color="#7A8793", linewidth=0.8)
ax.set_xticks(locations, ["Financial block", "Textual block"])
ax.set_ylabel("True-class probability drop")
ax.set_title("Information-block attribution in Model C", fontweight="bold", fontsize=13)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.99))
ax.grid(axis="y", color="#E4EBF0")
ax.grid(axis="x", visible=False)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "figure_01_modality.png")


# Figure 6: three aligned cross-modal joint-priority heatmaps.
# Stacking the panels preserves labels when the figure is placed on a portrait page.
fig, axes = plt.subplots(3, 1, figsize=(9.8, 12.6))
for axis, learner in zip(axes, LEARNERS):
    financial = (
        OVERALL[
            OVERALL["learner"].eq(learner)
            & OVERALL["group_type"].eq("financial")
        ]
        .groupby("group")["probability_drop"]
        .mean()
        .clip(lower=0)
        .nlargest(4)
    )
    textual = (
        OVERALL[
            OVERALL["learner"].eq(learner)
            & OVERALL["group_type"].eq("role_theme")
        ]
        .groupby("group")["probability_drop"]
        .mean()
        .clip(lower=0)
        .nlargest(4)
    )
    financial_scale = financial / (financial.max() if financial.max() > 0 else 1)
    textual_scale = textual / (textual.max() if textual.max() > 0 else 1)
    score = pd.DataFrame(
        (
            np.asarray(financial_scale)[:, None]
            + np.asarray(textual_scale)[None, :]
        )
        / 2,
        index=[FINANCIAL_LABELS.get(name, name) for name in financial.index],
        columns=[
            name.replace("|", " × ").replace("risk_", "")
            for name in textual.index
        ],
    )
    sns.heatmap(
        score,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        cbar=False,
        linewidths=0.7,
        linecolor="white",
        ax=axis,
        annot_kws={"fontsize": 9},
    )
    axis.set_title(learner, fontweight="bold", loc="left", pad=8)
    axis.set_xlabel("Textual role × theme", labelpad=8)
    axis.set_ylabel("")
    axis.tick_params(axis="x", rotation=18, labelsize=8.5)
    axis.tick_params(axis="y", rotation=0, labelsize=9)
fig.suptitle(
    "Cross-modal joint-priority matrices",
    fontweight="bold",
    fontsize=13,
    y=0.985,
)
fig.text(
    0.035,
    0.52,
    "Financial indicator",
    rotation=90,
    va="center",
    ha="center",
    fontsize=10,
)
fig.text(
    0.5,
    0.012,
    "Each panel averages within-modality normalized marginal importance; scores prioritize combinations rather than estimate causal interactions.",
    ha="center",
    color="#52606D",
    fontsize=8.5,
)
fig.subplots_adjust(left=0.25, right=0.98, top=0.955, bottom=0.115, hspace=0.66)
save(fig, "figure_06_cross_modal_joint_priority.png")

print(FIGURES)
