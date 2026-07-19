# -*- coding: utf-8 -*-
"""Publication-quality figures for Model C attribution (Sections 4.3.1-4.3.3)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compare_prediction.explain.common_explain import (  # noqa: E402
    CLASS_NAMES,
    DEFAULT_OUT_DIR,
    RISK_LABELS,
    RISK_ORDER,
    ROLE_ORDER,
)

CLASS_COLORS = {1: "#3F5F8A", 2: "#B7683D", 3: "#4F8175"}
BLOCK_COLORS = {
    "Text risk language": "#5D7FA3",
    "Hard financial information": "#A56B46",
}
NO_DRIVER = "No positive textual driver"


def apply_academic_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 360,
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.6,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.55,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def _load(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dom = pd.read_csv(out_dir / "model_c_dominance_summary.csv")
    means = pd.read_csv(out_dir / "model_c_group_mean_contributions.csv")
    firm = pd.read_csv(out_dir / "model_c_attribution_by_firm.csv")
    return dom, means, firm


def plot_information_blocks(means: pd.DataFrame, out_dir: Path) -> None:
    """Figure 6: conditional contribution of text and hard-information blocks."""
    sub = means[means["group_type"] == "block"].copy()
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    y_positions = []
    y_labels = []
    offset_map = {"Text risk language": -0.16, "Hard financial information": 0.16}
    marker_map = {"Text risk language": "o", "Hard financial information": "s"}
    for z in [1, 2, 3]:
        base_y = 3 - z
        y_positions.append(base_y)
        y_labels.append(CLASS_NAMES[z].replace(": ", "\n"))
        for group in ["Text risk language", "Hard financial information"]:
            row = sub[(sub["outcome_z"] == z) & (sub["group_name"] == group)]
            if row.empty:
                continue
            r = row.iloc[0]
            y = base_y + offset_map[group]
            x = float(r["delta_prob_mean"])
            lo = float(r["delta_prob_ci_low"])
            hi = float(r["delta_prob_ci_high"])
            ax.errorbar(
                x, y,
                xerr=np.array([[x - lo], [hi - x]]),
                fmt=marker_map[group],
                markersize=7.2,
                color=BLOCK_COLORS[group],
                ecolor=BLOCK_COLORS[group],
                elinewidth=1.5,
                capsize=3.2,
                label=group if z == 1 else None,
                zorder=3,
            )
            ax.text(hi + 0.002, y, f"{x:+.3f}", va="center", fontsize=8.7, color="#303030")
    ax.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Change in predicted probability of the realised outcome")
    ax.set_title("Model C information-block attribution")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    ax.grid(axis="y", visible=False)
    fig.text(
        0.01, -0.035,
        "Notes: points are firm-level means across repeated validation appearances; whiskers are 95% firm-bootstrap intervals. "
        "Text removal also recomputes fold-specific text priors. Positive values indicate support for the realised outcome.",
        fontsize=8.2,
    )
    save_figure(fig, out_dir / "figure6_model_c_information_block_attribution")
    plt.close(fig)


def _collapse_role_rows(sub: pd.DataFrame, max_roles: int = 8) -> pd.DataFrame:
    """Keep the most prevalent role winners and combine a sparse tail."""
    no_driver = sub[sub["winner"] == NO_DRIVER].copy()
    roles = sub[sub["winner"] != NO_DRIVER].sort_values("winner_share", ascending=False).copy()
    keep = roles.head(max_roles)
    tail = roles.iloc[max_roles:]
    frames = [keep]
    if not tail.empty:
        count = int(tail["count"].sum())
        total = int(tail["total_firms"].iloc[0])
        # The exact Wilson interval is recomputed from the aggregated count.
        from compare_prediction.explain.common_explain import wilson_interval
        lo, hi = wilson_interval(count, total)
        frames.append(pd.DataFrame([{
            **{c: tail.iloc[0][c] for c in tail.columns if c not in {
                "winner", "count", "winner_share", "wilson_ci_low", "wilson_ci_high",
                "winner_delta_mean", "winner_delta_ci_low", "winner_delta_ci_high"
            }},
            "winner": "Other roles",
            "count": count,
            "winner_share": count / max(total, 1),
            "wilson_ci_low": lo,
            "wilson_ci_high": hi,
            "winner_delta_mean": np.nan,
            "winner_delta_ci_low": np.nan,
            "winner_delta_ci_high": np.nan,
        }]))
    if not no_driver.empty:
        frames.append(no_driver)
    return pd.concat(frames, ignore_index=True)


def plot_role_dominance(dom: pd.DataFrame, out_dir: Path) -> None:
    """Figure 7: outcome-specific dominant role shares with Wilson intervals."""
    role = dom[dom["group_type"] == "role"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.7), sharex=True)
    for ax, z in zip(axes, [1, 2, 3]):
        sub = _collapse_role_rows(role[role["outcome_z"] == z], max_roles=8)
        if sub.empty:
            ax.set_visible(False)
            continue
        sub = sub.sort_values(["winner_share", "winner"], ascending=[True, True])
        y = np.arange(len(sub))
        x = sub["winner_share"].to_numpy(dtype=float)
        lo = sub["wilson_ci_low"].to_numpy(dtype=float)
        hi = sub["wilson_ci_high"].to_numpy(dtype=float)
        labels = sub["winner"].replace({NO_DRIVER: "No positive\ntext role"}).tolist()
        colors = ["#8A8A8A" if w == NO_DRIVER else CLASS_COLORS[z] for w in sub["winner"]]
        for yi, xi, loi, hii, color in zip(y, x, lo, hi, colors):
            ax.plot([loi, hii], [yi, yi], color=color, linewidth=1.35, alpha=0.88)
            ax.scatter([xi], [yi], s=38, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        x_max = 1.0
        for yi, xi, loi, hii, n in zip(y, x, lo, hi, sub["count"]):
            label = f"{xi:.1%}  (n={int(n)})"
            if hii <= 0.82:
                ax.text(hii + 0.014, yi, label, va="center", ha="left", fontsize=8.2)
            else:
                ax.text(max(loi - 0.014, 0.02), yi, label, va="center", ha="right", fontsize=8.2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0, x_max)
        ax.set_xlabel("Share of firms")
        ax.set_title(CLASS_NAMES[z].replace(": ", "\n"), color=CLASS_COLORS[z], fontweight="semibold")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Who carries the loudest incremental textual voice inside Model C?", y=1.015)
    fig.text(
        0.01, -0.03,
        "Notes: each firm is counted once after averaging its out-of-fold contributions across repeated splits. "
        "The winning role produces the largest positive probability contribution to the firm's realised outcome after hard information remains controlled. "
        "Whiskers are Wilson 95% intervals.",
        fontsize=8.2,
    )
    save_figure(fig, out_dir / "figure7_model_c_role_dominance")
    plt.close(fig)


def plot_risk_dominance(dom: pd.DataFrame, means: pd.DataFrame, out_dir: Path) -> None:
    """Figure 8: risk-theme dominance matrix.

    Circle area encodes how often a theme is the largest positive textual driver;
    fill encodes the mean probability contribution of that theme across firms.
    """
    risk_dom = dom[dom["group_type"] == "risk"].copy()
    risk_means = means[means["group_type"] == "risk"].copy()
    columns = [r for r in RISK_ORDER if r in set(risk_dom["winner"]) or r in set(risk_means["group_name"])]
    if (risk_dom["winner"] == NO_DRIVER).any():
        columns.append(NO_DRIVER)
    rows = [1, 2, 3]

    share = np.zeros((len(rows), len(columns)), dtype=float)
    delta = np.zeros_like(share)
    counts = np.zeros_like(share)
    for i, z in enumerate(rows):
        for j, g in enumerate(columns):
            drow = risk_dom[(risk_dom["outcome_z"] == z) & (risk_dom["winner"] == g)]
            if not drow.empty:
                share[i, j] = float(drow["winner_share"].iloc[0])
                counts[i, j] = float(drow["count"].iloc[0])
            if g == NO_DRIVER:
                delta[i, j] = 0.0
            else:
                mrow = risk_means[(risk_means["outcome_z"] == z) & (risk_means["group_name"] == g)]
                if not mrow.empty:
                    delta[i, j] = float(mrow["delta_prob_mean"].iloc[0])

    vmax = max(float(np.nanmax(np.abs(delta))), 0.01)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    cmap = mpl.colormaps["RdBu_r"]
    for i in range(len(rows)):
        for j in range(len(columns)):
            size = 90 + 1500 * share[i, j]
            color = "#8A8A8A" if columns[j] == NO_DRIVER else cmap(norm(delta[i, j]))
            ax.scatter(j, i, s=size, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            if share[i, j] > 0:
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(delta[i, j]) > 0.45 * vmax or columns[j] == NO_DRIVER else "#222222",
                        fontweight="semibold")
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels([RISK_LABELS.get(c, "No positive\ntext theme") for c in columns])
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([CLASS_NAMES[z].replace(": ", "\n") for z in rows])
    ax.invert_yaxis()
    ax.set_title("Which risk themes dominate the Model C narrative?")
    ax.set_xlabel("Risk theme removed in the counterfactual")
    ax.grid(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_visible(False)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.04)
    cbar.set_label("Mean contribution to realised-outcome probability")
    fig.text(
        0.01, -0.035,
        "Notes: circle area and labels show the share of firms for which a theme is the largest positive textual driver. "
        "Colour shows the mean grouped counterfactual contribution across all firms of that outcome. "
        "Removing a theme preserves each role's total text mass by renormalising the remaining themes.",
        fontsize=8.2,
    )
    save_figure(fig, out_dir / "figure8_model_c_risk_theme_dominance")
    plt.close(fig)


def plot_role_risk_fingerprint(dom: pd.DataFrame, means: pd.DataFrame, out_dir: Path) -> None:
    """Optional Figure 9 when pair-level attribution was requested."""
    pair_dom = dom[dom["group_type"] == "pair"].copy()
    pair_means = means[means["group_type"] == "pair"].copy()
    if pair_dom.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 6.3), sharex=True, sharey=True)
    for ax, z in zip(axes, [1, 2, 3]):
        sub = pair_dom[pair_dom["outcome_z"] == z].copy()
        sub = sub[sub["winner"] != NO_DRIVER]
        roles = ROLE_ORDER
        for _, r in sub.iterrows():
            if "|" not in str(r["winner"]):
                continue
            role, risk = str(r["winner"]).split("|", 1)
            if role not in roles or risk not in RISK_ORDER:
                continue
            x = RISK_ORDER.index(risk)
            y = roles.index(role)
            s = 90 + 1800 * float(r["winner_share"])
            mrow = pair_means[(pair_means["outcome_z"] == z) & (pair_means["group_name"] == r["winner"])]
            d = float(mrow["delta_prob_mean"].iloc[0]) if not mrow.empty else 0.0
            ax.scatter(x, y, s=s, color=CLASS_COLORS[z], alpha=min(0.35 + 5 * abs(d), 0.95), edgecolor="white", linewidth=0.6)
            ax.text(x, y, f"{float(r['winner_share']):.0%}", ha="center", va="center", fontsize=7.2, color="white")
        ax.set_title(CLASS_NAMES[z].replace(": ", "\n"), color=CLASS_COLORS[z])
        ax.set_xticks(range(len(RISK_ORDER)))
        ax.set_xticklabels([RISK_LABELS[r] for r in RISK_ORDER], rotation=24, ha="right")
        ax.set_yticks(range(len(roles)))
        ax.set_yticklabels(roles)
        ax.invert_yaxis()
        ax.grid(alpha=0.12)
    fig.suptitle("Model C role-risk fingerprints", y=1.01)
    save_figure(fig, out_dir / "figure9_model_c_role_risk_fingerprint")
    plt.close(fig)


def generate_all_figures(out_dir: str | Path = DEFAULT_OUT_DIR) -> None:
    out_dir = Path(out_dir)
    apply_academic_style()
    dom, means, firm = _load(out_dir)
    plot_information_blocks(means, out_dir)
    plot_role_dominance(dom, out_dir)
    plot_risk_dominance(dom, means, out_dir)
    plot_role_risk_fingerprint(dom, means, out_dir)
    print("[Completed] Model C attribution figures written to", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Model C attribution figures for Sections 4.3.1-4.3.3.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    generate_all_figures(args.output_dir)


if __name__ == "__main__":
    main()
