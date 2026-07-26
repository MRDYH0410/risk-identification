"""Create the active RQ2 Model C figures from frozen evaluation tables."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluate_model_c_advantage import (
    ENSEMBLE_METRICS_FILE,
    FIGURE_DIR,
    PRIMARY_BAND,
    PRIMARY_INFERENCE_FILE,
    PRIMARY_TARGET_Q,
)
from .run_model_c_sensitivities import (
    SENSITIVITY_INFERENCE_FILE,
    SENSITIVITY_TABLE_FILE,
)


COLORS = {
    "Model_A": "#4C78A8",
    "Model_B": "#F58518",
    "Model_C": "#2A9D8F",
}
LABELS = {
    "Model_A": "Model A\nFinance",
    "Model_B": "Model B\nText",
    "Model_C": "Model C\nCombined",
}


def _format_p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"={value:.3f}"


def _save_all(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            FIGURE_DIR / f"{stem}.{extension}",
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _bar_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    title: str,
    lower_limit: float,
) -> None:
    ordered = table.loc[["Model_A", "Model_B", "Model_C"]]
    x = np.arange(len(ordered))
    ax.bar(
        x,
        ordered["roc_auc"],
        color=[COLORS[model] for model in ordered.index],
        width=0.68,
    )
    ax.set_xticks(
        x,
        [LABELS[model] for model in ordered.index],
        fontsize=9,
    )
    ax.set_ylim(
        lower_limit,
        max(0.88, float(ordered["roc_auc"].max()) + 0.07),
    )
    ax.axhline(0.50, color="#777777", linestyle="--", linewidth=1)
    ax.set_ylabel("ROC AUC")
    ax.set_title(title)
    for position, value in zip(x, ordered["roc_auc"]):
        ax.text(
            position,
            value + 0.012,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )


def _paired_panel(
    ax: plt.Axes,
    inference: pd.DataFrame,
    title: str,
) -> None:
    ordered = inference.set_index("comparison").loc[
        ["Model_C-Model_A", "Model_C-Model_B"]
    ]
    y = np.arange(len(ordered))[::-1]
    point = ordered["auc_difference"].to_numpy(float)
    low = ordered["ci95_low"].to_numpy(float)
    high = ordered["ci95_high"].to_numpy(float)
    ax.errorbar(
        point,
        y,
        xerr=np.vstack([point - low, high - point]),
        fmt="o",
        color=COLORS["Model_C"],
        ecolor="#264653",
        capsize=4,
        markersize=7,
        linewidth=1.8,
    )
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
    ax.axvline(0.03, color="#B56576", linestyle=":", linewidth=1.2)
    ax.set_yticks(y, ["C − A", "C − B"])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("Paired AUC difference (95% company bootstrap CI)")
    ax.set_title(title)
    left = min(-0.03, float(low.min()) - 0.015)
    right = max(0.31, float(high.max()) + 0.04)
    ax.set_xlim(left, right)
    for yi, estimate, p_value in zip(
        y,
        point,
        ordered["one_sided_p"].to_numpy(float),
    ):
        ax.text(
            estimate + 0.008,
            yi + 0.08,
            f"Δ={estimate:.3f}; p{_format_p(p_value)}",
            fontsize=9,
            va="center",
        )


def _primary_figure(
    metrics: pd.DataFrame,
    inference: pd.DataFrame,
) -> None:
    primary = metrics.loc[
        metrics["event_time_band"].eq(PRIMARY_BAND)
        & metrics["target_lead_q"].eq(PRIMARY_TARGET_Q)
    ].set_index("feature_set")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.4),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )
    _bar_panel(
        axes[0],
        primary,
        "A. Distant-warning discrimination",
        0.45,
    )
    _paired_panel(
        axes[1],
        inference,
        "B. Frozen joint Model C test",
    )
    fig.text(
        0.5,
        -0.02,
        "Equal learner-consensus rule for A, B, and C; frozen history-block "
        "primary hypothesis is not supported.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout()
    _save_all(fig, "figure_mc_01_primary_joint_advantage")


def _trajectory_figure(metrics: pd.DataFrame) -> None:
    data = metrics.loc[
        metrics["feature_set"].isin(["Model_A", "Model_B", "Model_C"])
        & metrics["target_lead_q"].between(6, 22)
    ].copy()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for model in ("Model_A", "Model_B", "Model_C"):
        block = data.loc[data["feature_set"].eq(model)].sort_values(
            "target_lead_q"
        )
        ax.plot(
            block["target_lead_q"],
            block["roc_auc"],
            marker="o",
            linewidth=2.2 if model == "Model_C" else 1.8,
            markersize=6,
            color=COLORS[model],
            label=LABELS[model].replace("\n", " — "),
        )
    ax.axvspan(12, 16, color=COLORS["Model_C"], alpha=0.10)
    ax.axhline(0.50, color="#777777", linestyle="--", linewidth=1)
    ax.set_xticks([6, 10, 14, 18, 22])
    ax.set_xlabel("Target lead time (quarters before endpoint)")
    ax.set_ylabel("ROC AUC")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    ax.text(
        14,
        ax.get_ylim()[1] - 0.02,
        "Frozen primary band",
        ha="center",
        va="top",
        fontsize=9,
        color="#1F6F65",
    )
    fig.tight_layout()
    _save_all(fig, "figure_mc_02_horizon_trajectory")


def _development_candidate_figure(
    sensitivity: pd.DataFrame,
    inference: pd.DataFrame,
) -> None:
    target = 18.0
    block = sensitivity.loc[
        sensitivity["target_lead_q"].eq(target)
        & sensitivity["method"].isin(["Model_A", "Model_B", "Model_C"])
    ].set_index("method")
    paired = inference.loc[
        inference["target_lead_q"].eq(target)
        & inference["model_c_method"].eq("Model_C")
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.4),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
    )
    _bar_panel(
        axes[0],
        block,
        "A. Current-state A/B/C",
        0.50,
    )
    _paired_panel(
        axes[1],
        paired,
        "B. Developmental joint advantage",
    )
    fig.text(
        0.5,
        -0.02,
        "Current-state early feature fusion; 30 shared company splits; "
        "developmental evidence requiring independent replication.",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.tight_layout()
    _save_all(fig, "figure_mc_03_development_candidate_16_20q")


def _current_trajectory_figure(sensitivity: pd.DataFrame) -> None:
    data = sensitivity.loc[
        sensitivity["method"].isin(["Model_A", "Model_B", "Model_C"])
    ].copy()
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for model in ("Model_A", "Model_B", "Model_C"):
        block = data.loc[data["method"].eq(model)].sort_values(
            "target_lead_q"
        )
        ax.plot(
            block["target_lead_q"],
            block["roc_auc"],
            marker="o",
            linewidth=2.2 if model == "Model_C" else 1.8,
            markersize=6,
            color=COLORS[model],
            label=LABELS[model].replace("\n", " — "),
        )
    ax.axvspan(16, 20, color=COLORS["Model_C"], alpha=0.10)
    ax.axhline(0.50, color="#777777", linestyle="--", linewidth=1)
    ax.set_xticks([6, 10, 14, 18, 22])
    ax.set_xlabel("Target lead time (quarters before endpoint)")
    ax.set_ylabel("ROC AUC")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    fig.tight_layout()
    _save_all(fig, "figure_mc_04_current_state_trajectory")


def plot_model_c_advantage() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(ENSEMBLE_METRICS_FILE)
    inference = pd.read_csv(PRIMARY_INFERENCE_FILE)
    _primary_figure(metrics, inference)
    _trajectory_figure(metrics)
    if (
        SENSITIVITY_TABLE_FILE.exists()
        and SENSITIVITY_INFERENCE_FILE.exists()
    ):
        sensitivity = pd.read_csv(SENSITIVITY_TABLE_FILE)
        sensitivity_inference = pd.read_csv(
            SENSITIVITY_INFERENCE_FILE
        )
        _development_candidate_figure(
            sensitivity,
            sensitivity_inference,
        )
        _current_trajectory_figure(sensitivity)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    plot_model_c_advantage()
    print(f"Saved active Model C figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
