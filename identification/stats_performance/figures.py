# -*- coding: utf-8 -*-
"""Management Science-style figures for Model B descriptive evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RISK_COLORS, RISK_LABELS, RISK_ORDER, SOURCE_LABELS, SOURCE_ORDER


def set_ms_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def save_figure(fig: plt.Figure, figure_dir: Path, stem: str, dpi: int = 600) -> None:
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{stem}.png", dpi=dpi, facecolor="white")
    fig.savefig(figure_dir / f"{stem}.pdf", facecolor="white")
    fig.savefig(figure_dir / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def plot_role_speech_share(role_profile: pd.DataFrame, figure_dir: Path) -> None:
    """Horizontal lollipop chart: sentence share, with firm coverage shown in labels."""
    set_ms_style()
    data = role_profile[role_profile["role_group"] != "All roles"].copy()
    data = data.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.1, 4.25))
    y = np.arange(len(data))
    x = data["speech_share_pct"].to_numpy()
    ax.hlines(y, 0, x, color="#A7A7A7", linewidth=1.3, zorder=1)
    ax.scatter(x, y, s=34, color="#202020", zorder=2)

    max_x = max(float(x.max()), 1.0)
    for yi, share, coverage, count in zip(
        y,
        data["speech_share_pct"],
        data["firm_coverage_pct"],
        data["sentence_units"],
    ):
        ax.text(
            share + max_x * 0.018,
            yi,
            f"{share:.1f}%  (coverage {coverage:.1f}%; n={int(count):,})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#444444",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(data["role_group"])
    ax.set_xlabel("Share of sentence units (%)")
    ax.set_xlim(0, max_x * 1.48)
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_01_role_speech_share")


def plot_role_risk_composition(role_profile: pd.DataFrame, figure_dir: Path) -> None:
    """Compact 100% stacked bars showing the pooled a_mij composition by role."""
    set_ms_style()
    data = role_profile[role_profile["role_group"] != "All roles"].copy()
    data = data.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    y = np.arange(len(data))
    left = np.zeros(len(data))

    for risk in RISK_ORDER:
        values = data[f"{risk}_pct"].to_numpy()
        ax.barh(
            y,
            values,
            left=left,
            height=0.62,
            label=RISK_LABELS[risk],
            color=RISK_COLORS[risk],
            edgecolor="white",
            linewidth=0.6,
        )
        for yi, lft, value in zip(y, left, values):
            if value >= 8.0:
                ax.text(lft + value / 2, yi, f"{value:.0f}%", ha="center", va="center", fontsize=7.1)
        left += values

    ax.set_yticks(y)
    ax.set_yticklabels(data["role_group"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Within-role share of risk probability mass (%)")
    ax.grid(axis="x", color="#E8E8E8", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=4,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.2,
    )
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_02_role_risk_composition")


def plot_outcome_risk_heatmap(outcome_profile: pd.DataFrame, figure_dir: Path) -> None:
    """Heatmap of pooled risk-theme shares by observed failure outcome."""
    set_ms_style()
    data = outcome_profile[outcome_profile["source_type"].isin(SOURCE_ORDER)].copy()
    data["sort"] = data["source_type"].map({s: i for i, s in enumerate(SOURCE_ORDER)})
    data = data.sort_values("sort")
    matrix = data[RISK_ORDER].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.9, 2.5))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=float(matrix.min()) - 1, vmax=float(matrix.max()) + 1)
    ax.set_xticks(np.arange(len(RISK_ORDER)))
    ax.set_xticklabels([RISK_LABELS[r] for r in RISK_ORDER])
    ax.set_yticks(np.arange(len(data)))
    ax.set_yticklabels([SOURCE_LABELS.get(s, s) for s in data["source_type"]])

    midpoint = (matrix.min() + matrix.max()) / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white" if value > midpoint else "#202020",
                fontsize=8,
            )

    ax.set_xlabel("Risk theme")
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Share of probability mass (%)")
    cbar.outline.set_linewidth(0.5)
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_03_outcome_risk_heatmap")


def plot_role_theme_bubble(
    a_df: pd.DataFrame,
    roles: Iterable[str],
    figure_dir: Path,
) -> None:
    """Bubble map where size is global exposure and color is within-role a_mij composition."""
    set_ms_style()
    roles = list(roles)
    pair = (
        a_df[a_df["role"].isin(roles)]
        .groupby(["role", "risk_bucket"], as_index=False)["sum_prob"]
        .sum()
    )
    pair["global_share"] = pair["sum_prob"] / a_df["sum_prob"].sum()
    pair["within_role_share"] = pair["sum_prob"] / pair.groupby("role")["sum_prob"].transform("sum")

    x_map = {r: i for i, r in enumerate(RISK_ORDER)}
    y_map = {r: i for i, r in enumerate(roles[::-1])}
    x = pair["risk_bucket"].map(x_map).to_numpy()
    y = pair["role"].map(y_map).to_numpy()
    size = 40 + 1800 * np.sqrt(pair["global_share"].to_numpy())
    color = pair["within_role_share"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    sc = ax.scatter(
        x,
        y,
        s=size,
        c=color,
        cmap="viridis",
        vmin=0.20,
        vmax=max(0.32, float(color.max())),
        edgecolor="white",
        linewidth=0.6,
    )
    for _, row in pair.iterrows():
        if row["global_share"] >= 0.01:
            ax.text(
                x_map[row["risk_bucket"]],
                y_map[row["role"]],
                f"{100*row['global_share']:.1f}%",
                ha="center",
                va="center",
                fontsize=6.7,
                color="white" if row["within_role_share"] > 0.27 else "#111111",
            )

    ax.set_xticks(range(len(RISK_ORDER)))
    ax.set_xticklabels([RISK_LABELS[r] for r in RISK_ORDER])
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles[::-1])
    ax.set_xlabel("Risk theme")
    ax.set_ylabel("Speaker role")
    ax.grid(color="#E8E8E8", linewidth=0.55)
    ax.set_axisbelow(True)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Within-role risk share")
    cbar.ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    fig.tight_layout()
    save_figure(fig, figure_dir, "figure_04_role_theme_bubble")
