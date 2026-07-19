# analyse_term_improtance.py
# -*- coding: utf-8 -*-
"""
Analyse term importance summary (Step 5.3 输出汇总版 → 生成简表)

【当前版本仅针对 clean_table】

输入：
    /home/ubuntu/project/term_analyse/output/importance/term_importance_summary_clean.csv

输出：
    /home/ubuntu/project/term_analyse/output/importance/table/res_table_clean.csv

过滤规则（稳健保留）：
    imp_early、imp_late、imp_delta 三个指标中至少有一个 ≠ 0

输出列：
    company,
    term,
    imp_early,
    imp_late,
    imp_delta,
    term_score_mean,
    mode_speaker_early,
    mode_speaker_late,
    mode_dominant_cause_early,
    mode_dominant_cause_late
"""

import os
import logging
import pandas as pd

# -----------------------------
# 路径配置
# -----------------------------

PROJ_ROOT = "/home/ubuntu/project"

SUMMARY_CLEAN_CSV = os.path.join(
    PROJ_ROOT,
    "term_analyse",
    "output",
    "importance",
    "term_importance_summary_clean.csv",
)

OUT_TABLE_DIR = os.path.join(
    PROJ_ROOT,
    "term_analyse",
    "output",
    "importance",
    "table",
)
os.makedirs(OUT_TABLE_DIR, exist_ok=True)

OUT_TABLE_CSV = os.path.join(OUT_TABLE_DIR, "res_table_clean.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("analyse_term_importance_clean")


# -----------------------------
# 主逻辑
# -----------------------------

def main():
    logger.info("===== Analyse term importance CLEAN summary START =====")

    # 1) 读取 clean summary 表
    if not os.path.isfile(SUMMARY_CLEAN_CSV):
        logger.error(f"Clean summary CSV not found: {SUMMARY_CLEAN_CSV}")
        return

    df = pd.read_csv(SUMMARY_CLEAN_CSV)
    logger.info(f"[load] Raw shape: {df.shape}")
    logger.info(f"[load] Columns: {list(df.columns)}")

    required_cols = [
        "company",
        "term",
        "imp_early",
        "imp_late",
        "imp_delta",
        "term_score_mean",
        "mode_speaker_early",
        "mode_speaker_late",
        "mode_dominant_cause_early",
        "mode_dominant_cause_late",
    ]
    for c in required_cols:
        if c not in df.columns:
            logger.error(f"Required column '{c}' not found in clean summary CSV.")
            return

    # 2) 把 imp_* 转成数值，NaN 当 0
    for c in ["imp_early", "imp_late", "imp_delta"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    before_filter = len(df)

    # 3) 稳健过滤（即便 clean 表理论上已无全 0 行）
    mask_non_zero = (
        (df["imp_early"] != 0.0)
        | (df["imp_late"] != 0.0)
        | (df["imp_delta"] != 0.0)
    )
    df = df[mask_non_zero].copy()

    after_filter = len(df)
    logger.info(
        f"[filter] Rows before filter: {before_filter}, "
        f"rows with any imp_* != 0: {after_filter}"
    )

    # 4) 只保留需要的列
    res_df = df[required_cols].copy()

    # 可选排序
    res_df = res_df.sort_values(
        by=["company", "imp_delta"],
        ascending=[True, False],
    )

    logger.info(f"[result] Final res_table_clean shape: {res_df.shape}")
    if not res_df.empty:
        logger.info("[result] Sample rows:\n%s", res_df.head(10).to_string(index=False))

    # 5) 输出
    logger.info(f"[save] Saving res_table_clean to {OUT_TABLE_CSV}")
    res_df.to_csv(OUT_TABLE_CSV, index=False)

    logger.info("===== Analyse term importance CLEAN summary DONE =====")


if __name__ == "__main__":
    main()
