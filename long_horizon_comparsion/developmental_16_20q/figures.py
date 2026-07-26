"""Journal-style figures for the developmental 16--20Q RQ2 analysis."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import (
    BOOTSTRAP_DRAWS_FILE,
    CONSENSUS_SCORES_FILE,
    FIGURE_MANIFEST_FILE,
    FIGURES_DIR,
    HORIZON_CONTEXT_FILE,
    INFERENCE_FILE,
    LEARNER_METRICS_FILE,
    MODELS,
    MODEL_METRICS_FILE,
    TARGET_LEAD_Q,
    ensure_output_dirs,
)
from .experiment import sha256_file


COLORS = {
    "Model_A": "#315B7D",
    "Model_B": "#C96B4B",
    "Model_C": "#16817A",
}
LABELS = {
    "Model_A": "Model A · Finance",
    "Model_B": "Model B · Text",
    "Model_C": "Model C · Combined",
}
INK = "#20313D"
MUTED = "#65737E"
LIGHT_GRID = "#D9E1E5"
PALE_TEAL = "#DCEEEB"
PALE_GOLD = "#F3E7C9"


def _set_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#8A969E",
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _clean_axes(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(
            axis=grid_axis,
            color=LIGHT_GRID,
            linewidth=0.65,
            alpha=0.8,
            zorder=0,
        )
    ax.set_axisbelow(True)


def _export(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)
    return png_path, pdf_path


def _event_time_design(
    horizon: pd.DataFrame,
) -> tuple[Path, Path]:
    base = horizon.loc[
        horizon["method"].isin(MODELS),
        [
            "event_time_band",
            "target_lead_q",
            "companies",
            "bankruptcy_companies",
        ],
    ].drop_duplicates("event_time_band")
    base = base.sort_values("target_lead_q", ascending=False)

    fig, ax = plt.subplots(figsize=(10.4, 4.0))
    ax.set_xlim(-24.5, 1.8)
    ax.set_ylim(-0.2, 1.0)
    ax.axis("off")
    ax.plot([-24, 0], [0.46, 0.46], color=INK, linewidth=1.2)
    ax.annotate(
        "",
        xy=(0.6, 0.46),
        xytext=(0, 0.46),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2),
    )
    bands = {
        "20-24": (-24, -20),
        "16-20": (-20, -16),
        "12-16": (-16, -12),
        "8-12": (-12, -8),
        "4-8": (-8, -4),
    }
    for row in base.itertuples(index=False):
        if str(row.event_time_band) not in bands:
            continue
        left, right = bands[str(row.event_time_band)]
        selected = str(row.event_time_band) == "16-20"
        fill = "#16817A" if selected else "#E9EEF1"
        edge = "#0F625D" if selected else "#AAB5BC"
        patch = FancyBboxPatch(
            (left + 0.10, 0.32),
            (right - left) - 0.20,
            0.28,
            boxstyle="round,pad=0.015,rounding_size=0.08",
            linewidth=1.15 if selected else 0.75,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(patch)
        text_color = "white" if selected else INK
        comparison = int(row.companies - row.bankruptcy_companies)
        ax.text(
            (left + right) / 2,
            0.495,
            f"{row.event_time_band}Q",
            ha="center",
            va="center",
            color=text_color,
            fontweight="semibold" if selected else "normal",
            fontsize=10.5,
        )
        ax.text(
            (left + right) / 2,
            0.18,
            (
                f"n={int(row.companies)}  "
                f"({int(row.bankruptcy_companies)} / {comparison})"
            ),
            ha="center",
            va="center",
            color=INK if selected else MUTED,
            fontsize=8.5,
        )
    ax.scatter(
        [-TARGET_LEAD_Q],
        [0.70],
        s=52,
        color="#D6A432",
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
    )
    ax.vlines(
        -TARGET_LEAD_Q,
        0.60,
        0.68,
        color="#A67C17",
        linewidth=1.2,
    )
    ax.text(
        -TARGET_LEAD_Q,
        0.78,
        "Developmental landmark · 18Q",
        ha="center",
        va="bottom",
        color=INK,
        fontsize=10,
        fontweight="semibold",
    )
    ax.axvline(0, ymin=0.30, ymax=0.72, color="#9C3D3D", lw=1.2)
    ax.text(
        0,
        0.76,
        "Locked endpoint",
        ha="center",
        color="#7B3030",
        fontsize=9.5,
        fontweight="semibold",
    )
    for quarter in range(24, -1, -4):
        x = -quarter
        ax.plot([x, x], [0.425, 0.495], color=INK, lw=0.8)
        ax.text(
            x,
            0.03,
            str(quarter),
            ha="center",
            va="top",
            color=MUTED,
            fontsize=8.5,
        )
    ax.text(
        -12,
        -0.10,
        "Quarters before the locked endpoint (earlier → later)",
        ha="center",
        va="top",
        color=INK,
        fontsize=10,
    )
    return _export(fig, "figure_01_event_time_design")


def _auc_forest(
    metrics: pd.DataFrame,
    draws: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    metric_map = metrics.set_index("model")
    order = ["Model_C", "Model_A", "Model_B"]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.3, 4.5))
    for index, model in enumerate(order):
        auc = float(metric_map.loc[model, "roc_auc"])
        low, high = np.quantile(draws[model], [0.025, 0.975])
        ax.plot(
            [low, high],
            [index, index],
            color=COLORS[model],
            linewidth=3.2,
            solid_capstyle="round",
            alpha=0.85,
            zorder=2,
        )
        ax.scatter(
            auc,
            index,
            s=92 if model == "Model_C" else 70,
            color=COLORS[model],
            edgecolor="white",
            linewidth=1.1,
            zorder=3,
        )
        ax.text(
            high + 0.012,
            index,
            f"{auc:.3f}  [{low:.3f}, {high:.3f}]",
            va="center",
            ha="left",
            color=INK,
            fontsize=9.5,
        )
    ax.axvline(
        0.5,
        color="#9CA6AD",
        linestyle=(0, (3, 3)),
        linewidth=1.0,
    )
    ax.set_xlim(0.46, 1.00)
    ax.set_yticks(y, [LABELS[model] for model in order])
    ax.invert_yaxis()
    ax.set_xlabel("ROC-AUC with paired company bootstrap 95% CI")
    _clean_axes(ax, grid_axis="x")
    return _export(fig, "figure_02_model_auc_forest")


def _gain_forest(inference: pd.DataFrame) -> tuple[Path, Path]:
    block = inference.copy()
    block["label"] = block["comparison"].map({
        "Model_C-Model_A": "C − A · Added text to finance",
        "Model_C-Model_B": "C − B · Added finance to text",
    })
    block = block.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(block))
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.axvspan(
        0.03,
        0.30,
        color=PALE_TEAL,
        alpha=0.55,
        zorder=0,
    )
    ax.axvline(0, color="#6B747A", linewidth=1.0)
    ax.axvline(
        0.03,
        color="#A67C17",
        linewidth=1.1,
        linestyle=(0, (3, 2)),
    )
    for index, row in block.iterrows():
        ax.plot(
            [row.ci95_low, row.ci95_high],
            [index, index],
            color="#1F6F69",
            linewidth=3.0,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            row.auc_difference,
            index,
            s=86,
            marker="D",
            color="#16817A",
            edgecolor="white",
            linewidth=1.0,
            zorder=3,
        )
        p_text = (
            "p < .001"
            if row.one_sided_p < 0.001
            else f"p = {row.one_sided_p:.3f}"
        )
        ax.text(
            row.ci95_high + 0.012,
            index,
            (
                f"Δ={row.auc_difference:.3f}  "
                f"[{row.ci95_low:.3f}, {row.ci95_high:.3f}]  "
                f"{p_text}"
            ),
            va="center",
            ha="left",
            color=INK,
            fontsize=9.2,
        )
    ax.set_yticks(y, block["label"])
    ax.set_xlim(-0.035, 0.38)
    ax.set_xlabel("Paired ROC-AUC difference")
    ax.text(
        0.034,
        0.50,
        "minimum gain = .03",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="center",
        rotation=90,
        color="#866515",
        fontsize=8.5,
    )
    ax.text(
        0.32,
        0.50,
        "IUT p = .0106",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        color=MUTED,
        fontsize=9.2,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "#CBD4D9",
            "linewidth": 0.7,
        },
    )
    _clean_axes(ax, grid_axis="x")
    return _export(fig, "figure_03_incremental_auc_forest")


def _roc_curves(
    consensus: pd.DataFrame,
    metrics: pd.DataFrame,
) -> tuple[Path, Path]:
    metric_map = metrics.set_index("model")["roc_auc"].to_dict()
    fig, ax = plt.subplots(figsize=(6.8, 6.0))
    ax.plot(
        [0, 1],
        [0, 1],
        color="#A8B1B7",
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        label="Chance",
    )
    styles = {
        "Model_A": "-",
        "Model_B": (0, (5, 2)),
        "Model_C": "-",
    }
    widths = {"Model_A": 1.8, "Model_B": 1.8, "Model_C": 2.8}
    for model in MODELS:
        fpr, tpr, _ = roc_curve(
            consensus["is_bankruptcy"],
            consensus[model],
        )
        ax.plot(
            fpr,
            tpr,
            color=COLORS[model],
            linewidth=widths[model],
            linestyle=styles[model],
            label=f"{LABELS[model]} · AUC {metric_map[model]:.3f}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.legend(loc="lower right")
    _clean_axes(ax, grid_axis="both")
    return _export(fig, "figure_04_roc_curves")


def _learner_heatmap(
    learner_metrics: pd.DataFrame,
) -> tuple[Path, Path]:
    table = learner_metrics.pivot(
        index="learner",
        columns="model",
        values="roc_auc",
    ).reindex(index=["Logistic", "LightGBM", "XGBoost"], columns=MODELS)
    annotation = table.map(lambda value: f"{value:.3f}")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sns.heatmap(
        table,
        annot=annotation,
        fmt="",
        cmap=sns.light_palette("#16817A", as_cmap=True),
        vmin=0.48,
        vmax=0.86,
        linewidths=1.5,
        linecolor="white",
        cbar=False,
        annot_kws={"fontsize": 10.5, "fontweight": "semibold"},
        ax=ax,
    )
    ax.set_xticklabels(
        ["Model A\nFinance", "Model B\nText", "Model C\nCombined"],
        rotation=0,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xlim(0, 4.25)
    ax.axvline(3.08, color="#C8D1D6", linewidth=0.8)
    ax.text(
        3.56,
        0.10,
        "Incremental gain",
        ha="center",
        va="top",
        color=MUTED,
        fontsize=9,
        fontweight="semibold",
    )
    for y_index, learner in enumerate(table.index):
        c_value = table.loc[learner, "Model_C"]
        a_value = table.loc[learner, "Model_A"]
        b_value = table.loc[learner, "Model_B"]
        ax.text(
            3.22,
            y_index + 0.5,
            f"C−A {c_value-a_value:+.3f}\nC−B {c_value-b_value:+.3f}",
            va="center",
            ha="left",
            color=INK,
            fontsize=8.8,
            clip_on=False,
        )
    return _export(fig, "figure_05_learner_robustness")


def _horizon_profile(
    horizon: pd.DataFrame,
) -> tuple[Path, Path]:
    block = horizon.loc[horizon["method"].isin(MODELS)].copy()
    block = block.sort_values("target_lead_q")
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.axvspan(
        16,
        20,
        color=PALE_GOLD,
        alpha=0.65,
        zorder=0,
    )
    markers = {"Model_A": "o", "Model_B": "s", "Model_C": "D"}
    line_styles = {
        "Model_A": "-",
        "Model_B": (0, (4, 2)),
        "Model_C": "-",
    }
    for model in MODELS:
        series = block.loc[block["method"].eq(model)]
        ax.plot(
            series["target_lead_q"],
            series["roc_auc"],
            color=COLORS[model],
            marker=markers[model],
            markersize=6.3 if model == "Model_C" else 5.6,
            linewidth=2.5 if model == "Model_C" else 1.7,
            linestyle=line_styles[model],
            label=LABELS[model],
            zorder=3,
        )
    selected = block.loc[
        block["target_lead_q"].eq(TARGET_LEAD_Q)
        & block["method"].eq("Model_C")
    ]
    if not selected.empty:
        value = float(selected["roc_auc"].iloc[0])
        ax.annotate(
            "Developmental candidate\nC = .815",
            xy=(TARGET_LEAD_Q, value),
            xytext=(15.7, 0.895),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#8B6B1B",
                lw=1.0,
            ),
            ha="right",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_xlim(5, 23)
    ax.set_ylim(0.50, 0.91)
    ticks = (
        block[["target_lead_q", "event_time_band"]]
        .drop_duplicates()
        .sort_values("target_lead_q")
    )
    ax.set_xticks(
        ticks["target_lead_q"],
        [f"{band}Q" for band in ticks["event_time_band"]],
    )
    ax.set_xlabel("Event-time band before the locked endpoint")
    ax.set_ylabel("ROC-AUC")
    ax.legend(loc="lower left", ncol=3)
    _clean_axes(ax, grid_axis="y")
    return _export(fig, "figure_06_horizon_profile")


def _precision_recall_curves(
    consensus: pd.DataFrame,
    metrics: pd.DataFrame,
) -> tuple[Path, Path]:
    metric_map = metrics.set_index("model")["pr_auc"].to_dict()
    prevalence = float(consensus["is_bankruptcy"].mean())
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.axhline(
        prevalence,
        color="#9AA5AC",
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        label=f"Prevalence · {prevalence:.3f}",
    )
    for model in MODELS:
        precision, recall, _ = precision_recall_curve(
            consensus["is_bankruptcy"],
            consensus[model],
        )
        ax.step(
            recall,
            precision,
            where="post",
            color=COLORS[model],
            linewidth=2.5 if model == "Model_C" else 1.7,
            label=f"{LABELS[model]} · PR-AUC {metric_map[model]:.3f}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0.30, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    _clean_axes(ax, grid_axis="both")
    return _export(fig, "figure_07_precision_recall_curves")


def generate_figures() -> list[dict[str, object]]:
    """Generate seven print-ready PNG/PDF figure pairs and a manifest."""
    ensure_output_dirs()
    required = (
        CONSENSUS_SCORES_FILE,
        MODEL_METRICS_FILE,
        LEARNER_METRICS_FILE,
        INFERENCE_FILE,
        BOOTSTRAP_DRAWS_FILE,
        HORIZON_CONTEXT_FILE,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing figure inputs: {missing}")
    _set_style()
    consensus = pd.read_csv(
        CONSENSUS_SCORES_FILE,
        dtype={"finance_company_id": str},
    )
    metrics = pd.read_csv(MODEL_METRICS_FILE)
    learner_metrics = pd.read_csv(LEARNER_METRICS_FILE)
    inference = pd.read_csv(INFERENCE_FILE)
    horizon = pd.read_csv(HORIZON_CONTEXT_FILE)
    draw_archive = np.load(BOOTSTRAP_DRAWS_FILE)
    draws = {model: draw_archive[model] for model in MODELS}

    figure_specs = [
        (
            _event_time_design(horizon),
            "Event-time design",
            (
                "Four-quarter landmark bands and available company coverage; "
                "the 18Q center of the 16–20Q interval is highlighted."
            ),
        ),
        (
            _auc_forest(metrics, draws),
            "Model performance with uncertainty",
            (
                "ROC-AUC and outcome-stratified paired company bootstrap "
                "95% confidence intervals for Models A, B, and C."
            ),
        ),
        (
            _gain_forest(inference),
            "Incremental Model C gains",
            (
                "Paired AUC gains, 95% intervals, one-sided score-swap "
                "permutation p-values, and the predeclared 0.03 gain threshold."
            ),
        ),
        (
            _roc_curves(consensus, metrics),
            "ROC curves",
            "Company-consensus ROC curves for the three information sets.",
        ),
        (
            _learner_heatmap(learner_metrics),
            "Learner robustness",
            (
                "Learner-specific held-out AUCs showing that Model C exceeds "
                "both unimodal models within each constituent learner."
            ),
        ),
        (
            _horizon_profile(horizon),
            "Horizon profile",
            (
                "Current-only AUC profiles across stable event-time bands; "
                "the developmental 16–20Q cell is highlighted."
            ),
        ),
        (
            _precision_recall_curves(consensus, metrics),
            "Precision–recall curves",
            (
                "Company-consensus precision–recall curves with the observed "
                "bankruptcy prevalence as a reference."
            ),
        ),
    ]
    records: list[dict[str, object]] = []
    for index, ((png_path, pdf_path), title, description) in enumerate(
        figure_specs,
        start=1,
    ):
        with Image.open(png_path) as image:
            width, height = image.size
        records.append({
            "figure": index,
            "title": title,
            "description": description,
            "png": str(png_path),
            "png_sha256": sha256_file(png_path),
            "png_pixels": [int(width), int(height)],
            "pdf": str(pdf_path),
            "pdf_sha256": sha256_file(pdf_path),
        })
    FIGURE_MANIFEST_FILE.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return records


if __name__ == "__main__":
    print(json.dumps(generate_figures(), ensure_ascii=False, indent=2))
