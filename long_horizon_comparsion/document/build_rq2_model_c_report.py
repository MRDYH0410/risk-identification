from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(
    r"C:\MRDYH\paper\risk identification\code\pythonProject - Copy"
)
PACKAGE = ROOT / "long_horizon_comparsion"
OUT = Path(
    r"C:\MRDYH\paper\risk identification\code\document\codex third round"
)
MODEL_OUT = PACKAGE / "output" / "model_c_primary"
TABLES = MODEL_OUT / "tables"
FIGURES = PACKAGE / "figures_output" / "model_c_primary"

REPORT = OUT / "RQ2_Model_C_Methodology_and_Results_CN_20260726.docx"
MANIFEST = OUT / "RQ2_Model_C_Report_Build_Manifest_20260726.json"

NAVY = "15324A"
TEAL = "147D75"
TEAL_LIGHT = "E8F5F3"
BLUE_LIGHT = "EAF1F8"
ORANGE = "D9782D"
ORANGE_LIGHT = "FFF2E8"
RED = "A33A3A"
RED_LIGHT = "FCECEC"
GRAY = "5A6570"
GRAY_LIGHT = "F1F3F5"
WHITE = "FFFFFF"
BLACK = "1E252B"


def set_run_font(run, name: str = "Microsoft YaHei", size: float | None = None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, **edges) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge not in edges:
            continue
        edge_data = edges.get(edge)
        tag = "w:{}".format(edge)
        element = tc_borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            tc_borders.append(element)
        for key in ("val", "sz", "space", "color"):
            if key in edge_data:
                element.set(qn(f"w:{key}"), str(edge_data[key]))


def set_cell_margins(cell, top=110, start=120, bottom=110, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_repeat_table_header(row) -> None:
    repeat_header(row)


def cant_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:cantSplit")
    tr_pr.append(node)


def keep_with_next(paragraph) -> None:
    paragraph.paragraph_format.keep_with_next = True


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)


def set_column_widths(table, widths_cm: list[float]) -> None:
    for row in table.rows:
        for index, width in enumerate(widths_cm):
            row.cells[index].width = Cm(width)


def style_table(
    table,
    widths_cm: list[float] | None = None,
    header_fill: str = NAVY,
    font_size: float = 8.2,
) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if widths_cm:
        set_column_widths(table, widths_cm)
    for row_index, row in enumerate(table.rows):
        cant_split(row)
        for cell in row.cells:
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_border(
                cell,
                top={"val": "single", "sz": 3, "color": "C7CDD2"},
                bottom={"val": "single", "sz": 3, "color": "C7CDD2"},
                left={"val": "single", "sz": 3, "color": "C7CDD2"},
                right={"val": "single", "sz": 3, "color": "C7CDD2"},
            )
            if row_index == 0:
                shade_cell(cell, header_fill)
            elif row_index % 2 == 0:
                shade_cell(cell, GRAY_LIGHT)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.space_before = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, size=font_size)
                    if row_index == 0:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
    set_repeat_table_header(table.rows[0])


def add_table(
    doc,
    headers: list[str],
    rows: list[list[str]],
    widths_cm: list[float] | None = None,
    header_fill: str = NAVY,
    font_size: float = 8.2,
):
    table = doc.add_table(rows=1, cols=len(headers))
    for index, text in enumerate(headers):
        table.rows[0].cells[index].text = str(text)
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = str(value)
    style_table(
        table,
        widths_cm=widths_cm,
        header_fill=header_fill,
        font_size=font_size,
    )
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_callout(doc, title: str, body: str, fill: str, accent: str):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(17.2)
    cell = table.cell(0, 0)
    shade_cell(cell, fill)
    set_cell_margins(cell, top=150, start=180, bottom=150, end=180)
    set_cell_border(
        cell,
        left={"val": "single", "sz": 18, "color": accent},
        top={"val": "nil"},
        bottom={"val": "nil"},
        right={"val": "nil"},
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(title)
    set_run_font(run, size=10)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(accent)
    p2 = cell.add_paragraph(body)
    p2.paragraph_format.space_after = Pt(0)
    p2.paragraph_format.line_spacing = 1.15
    for run in p2.runs:
        set_run_font(run, size=9.2)
        run.font.color.rgb = RGBColor.from_string(BLACK)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_heading(doc, text: str, level: int = 1):
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.add_run(text)
    keep_with_next(paragraph)
    return paragraph


def add_body(doc, text: str, bold_prefix: str | None = None):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.25
    if bold_prefix and text.startswith(bold_prefix):
        run = paragraph.add_run(bold_prefix)
        run.bold = True
        set_run_font(run, size=9.5)
        run2 = paragraph.add_run(text[len(bold_prefix):])
        set_run_font(run2, size=9.5)
    else:
        run = paragraph.add_run(text)
        set_run_font(run, size=9.5)
    return paragraph


def add_bullets(doc, items: list[str], level: int = 0):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.15
        run = paragraph.add_run(item)
        set_run_font(run, size=9.2)


def add_numbered(doc, items: list[str]):
    for index, item in enumerate(items, start=1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.15
        paragraph.paragraph_format.left_indent = Cm(0.55)
        paragraph.paragraph_format.first_line_indent = Cm(-0.55)
        run = paragraph.add_run(f"{index}. {item}")
        set_run_font(run, size=9.2)


def add_caption(doc, text: str):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(3)
    paragraph.paragraph_format.space_after = Pt(7)
    run = paragraph.add_run(text)
    set_run_font(run, size=8.2)
    run.italic = True
    run.font.color.rgb = RGBColor.from_string(GRAY)


def add_figure(doc, image_path: Path, caption: str, width: float = 6.8):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width))
    add_caption(doc, caption)


def add_page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


def fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.55)
    section.bottom_margin = Cm(1.45)
    section.left_margin = Cm(1.65)
    section.right_margin = Cm(1.65)
    section.header_distance = Cm(0.65)
    section.footer_distance = Cm(0.65)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = RGBColor.from_string(BLACK)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.widow_control = True

    heading_specs = {
        "Heading 1": (17, NAVY, 12, 6),
        "Heading 2": (12.5, TEAL, 9, 4),
        "Heading 3": (10.5, NAVY, 7, 3),
    }
    for style_name, (size, color, before, after) in heading_specs.items():
        style = doc.styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True

    for style_name in ("List Bullet", "List Bullet 2", "List Number"):
        style = doc.styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(9.2)

    header = section.header
    table = header.add_table(rows=1, cols=2, width=Cm(17.7))
    table.autofit = False
    table.columns[0].width = Cm(11.8)
    table.columns[1].width = Cm(5.9)
    left, right = table.rows[0].cells
    left.text = "RISK IDENTIFICATION · RQ2 METHOD UPDATE"
    right.text = "MODEL C DISTANT WARNING"
    for cell, alignment in (
        (left, WD_ALIGN_PARAGRAPH.LEFT),
        (right, WD_ALIGN_PARAGRAPH.RIGHT),
    ):
        for p in cell.paragraphs:
            p.alignment = alignment
            for run in p.runs:
                set_run_font(run, size=7.4)
                run.font.bold = True
                run.font.color.rgb = RGBColor.from_string(TEAL)
        set_cell_border(
            cell,
            bottom={"val": "single", "sz": 8, "color": TEAL},
        )

    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run("Internal methodology and evidence report  |  2026-07-26")
    set_run_font(run, size=7.4)
    run.font.color.rgb = RGBColor.from_string(GRAY)
    p.add_run("\t")
    add_page_number(p)


def build_report() -> None:
    primary = json.loads(
        (MODEL_OUT / "model_c_primary_conclusion.json").read_text(
            encoding="utf-8"
        )
    )
    sensitivity = json.loads(
        (MODEL_OUT / "model_c_sensitivity_conclusion.json").read_text(
            encoding="utf-8"
        )
    )
    primary_inference = pd.read_csv(
        TABLES / "primary_paired_inference.csv"
    ).set_index("comparison")
    current_metrics = pd.read_csv(
        TABLES / "model_c_sensitivity_results.csv"
    )
    current_inference = pd.read_csv(
        TABLES / "model_c_sensitivity_inference.csv"
    )
    learner_metrics = pd.read_csv(
        TABLES / "model_c_sensitivity_results_by_learner.csv"
    )
    history_metrics = pd.read_csv(
        TABLES / "ensemble_metrics_by_band.csv"
    )
    cleanup = pd.read_csv(
        OUT / "RQ2_Legacy_Deletion_Manifest_20260726.csv"
    )

    candidate = current_metrics.loc[
        current_metrics["target_lead_q"].eq(18.0)
        & current_metrics["method"].isin(["Model_A", "Model_B", "Model_C"])
    ].set_index("method")
    candidate_inference = current_inference.loc[
        current_inference["target_lead_q"].eq(18.0)
        & current_inference["model_c_method"].eq("Model_C")
    ].set_index("comparison")
    learner_candidate = learner_metrics.loc[
        learner_metrics["target_lead_q"].eq(18.0)
    ]

    doc = Document()
    configure_document(doc)
    doc.core_properties.title = (
        "RQ2 方法论更新与 Model C 远期预警实验报告"
    )
    doc.core_properties.subject = (
        "Model A/B/C 横向比较、公司配对推断与代码重构"
    )
    doc.core_properties.author = "Risk Identification Project"
    doc.core_properties.keywords = (
        "RQ2; bankruptcy; early warning; text; finance; multimodal"
    )

    # Cover
    cover_band = doc.add_table(rows=1, cols=1)
    cover_band.autofit = False
    cover_band.columns[0].width = Cm(17.4)
    cell = cover_band.cell(0, 0)
    shade_cell(cell, NAVY)
    set_cell_margins(cell, top=420, start=360, bottom=420, end=360)
    p = cell.paragraphs[0]
    run = p.add_run("RQ2")
    set_run_font(run, size=14)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string("79D0C8")
    p2 = cell.add_paragraph()
    run = p2.add_run("方法论更新与 Model C\n远期预警实验报告")
    set_run_font(run, size=27)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(WHITE)
    p2.paragraph_format.space_before = Pt(10)
    p2.paragraph_format.space_after = Pt(10)
    p3 = cell.add_paragraph()
    run = p3.add_run("从“文本早于财务”转向“多模态互补”的可检验框架")
    set_run_font(run, size=12)
    run.font.color.rgb = RGBColor.from_string("DDE8EF")

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    run = p.add_run("研究定位")
    set_run_font(run, size=10)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(TEAL)
    p = doc.add_paragraph()
    run = p.add_run(
        "Model A（财务） · Model B（文本） · Model C（组合）\n"
        "固定公司级外层切分 · 对称学习器共识 · 配对公司 bootstrap"
    )
    set_run_font(run, size=15)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(NAVY)
    p.paragraph_format.line_spacing = 1.3

    add_callout(
        doc,
        "当前证据状态",
        "冻结的历史累积主检验未通过；16–20 个季度的当前状态型 "
        "Model C 获得显著开发性优势，但必须在独立样本上复现后才能作确认性表述。",
        ORANGE_LIGHT,
        ORANGE,
    )
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    run = p.add_run("Prepared for: risk-identification research project")
    set_run_font(run, size=9)
    run.font.color.rgb = RGBColor.from_string(GRAY)
    p2 = doc.add_paragraph()
    run = p2.add_run("Version 2026-07-26 · Sydney")
    set_run_font(run, size=9)
    run.font.color.rgb = RGBColor.from_string(GRAY)

    add_page_break(doc)

    # Executive summary
    add_heading(doc, "执行摘要", 1)
    add_callout(
        doc,
        "结论 1｜冻结主检验必须保留为未支持",
        "12–16 个季度、历史累积特征：AUC(A)=0.669，AUC(B)=0.591，"
        "AUC(C)=0.702。C−A=0.033，95% CI 跨 0，联合单侧 p=0.221；"
        "因此不能声称该预先冻结规格证明了 Model C 的联合优势。",
        RED_LIGHT,
        RED,
    )
    add_callout(
        doc,
        "结论 2｜得到一个清晰的下一轮预注册候选",
        "16–20 个季度、当前状态早期融合：AUC(A)=0.699，"
        "AUC(B)=0.641，AUC(C)=0.815。C−A=0.117，95% CI "
        "[0.020, 0.216]；C−B=0.174，95% CI [0.082, 0.272]；"
        "intersection–union permutation p=0.011。该结果是同样本开发证据，"
        "不是独立确认。",
        TEAL_LIGHT,
        TEAL,
    )
    add_table(
        doc,
        ["证据层级", "规格", "判定", "论文可用状态"],
        [
            [
                "冻结主检验",
                "12–16Q；current + history",
                "未同时显著优于 A/B",
                "必须如实报告未支持",
            ],
            [
                "开发性候选",
                "16–20Q；current-only early fusion",
                "C 显著优于 A/B",
                "可作探索性/内部验证",
            ],
            [
                "下一轮确认",
                "独立样本；预注册 16–20Q",
                "尚未执行",
                "通过后方可作确认性结论",
            ],
        ],
        [3.0, 5.1, 4.2, 5.1],
    )
    add_body(
        doc,
        "方法论上的关键变化不是给 Model C 更多调参预算，而是把 RQ2 的"
        "可检验命题改为同一时点、同一切分、同一学习器下的联合信息增量。"
        "A/B 不再需要互相等价；C 必须分别直接胜过 A 与 B。"
    )
    add_body(
        doc,
        "工程上已替换旧 RQ2 管线、保留可重建的新面板与 FactSet 数据审计，"
        "并删除 107 个旧版文件（257,517,207 bytes）。所有删除项均有 SHA-256"
        " 清单和可恢复归档。清理后端到端管线与 smoke test 均通过。"
    )

    add_heading(doc, "本报告回答什么", 2)
    add_numbered(
        doc,
        [
            "完整回顾主 chat，并将其划分为“方法论与代码讨论”和“数据问题”两部分。",
            "说明 RQ1 的横向比较如何为新 RQ2 的互补性假设提供基础。",
            "冻结可复现的 A/B/C 横向方法、对称验证和联合推断规则。",
            "同时呈现失败的主检验与成功的开发性候选，不以后者覆盖前者。",
            "给出下一轮独立复现、数据修复和论文措辞边界。",
        ],
    )

    add_page_break(doc)

    # Chat audit
    add_heading(doc, "1. 完整 chat 审阅：两部分结构", 1)
    add_body(
        doc,
        "已从原始会话记录逐条读取 108 条实际 user/assistant 消息。其内容"
        "可明确分成两个连续但目的不同的部分：前半段推进 RQ2 方法和代码，"
        "后半段因样本与终点问题转入数据治理。"
    )

    add_heading(doc, "1.1 第一部分：RQ2 方法论框架与实现代码", 2)
    add_table(
        doc,
        ["阶段", "核心任务", "方法/代码演化", "得到的认识"],
        [
            [
                "原始命题",
                "文本是否比财务更早识别风险",
                "单电话会 landmark；A/B/C；4/8/12/16Q",
                "命题把重点放在 B>A",
            ],
            [
                "动态化",
                "把预测改为远期预警",
                "按事件时间对齐，固定公司标签，训练折内处理",
                "避免时间泄漏，但远期覆盖下降",
            ],
            [
                "coverage-aware",
                "控制电话会密度差异",
                "每公司每四季度带只取一个 landmark",
                "减少高频电话会公司的权重",
            ],
            [
                "直接比较",
                "检验文本领先财务",
                "公司共识 AUC、paired bootstrap、onset",
                "B 很难稳定高于 A",
            ],
            [
                "互补性补丁",
                "转向组合模型增量",
                "late fusion / equal-rank 等探索",
                "出现 C>A/B 候选，但属于事后单元格",
            ],
            [
                "任务交接",
                "主 chat 转向数据问题",
                "FactSet 补充清单、终点与控制组审计",
                "新 agent 继续 RQ2 方法更新",
            ],
        ],
        [2.2, 3.8, 6.2, 5.1],
        font_size=7.7,
    )
    add_body(
        doc,
        "这一演化揭示了旧命题的结构性困难：财务变量直接刻画资产、偿债、"
        "流动性与市场状态，因而在远期阶段仍可能是强基线；文本信号稀疏且"
        "受披露行为影响，要求 B 单独普遍胜过 A 并不是互补理论的必要推论。"
    )

    add_heading(doc, "1.2 第二部分：RQ2 发现的数据问题", 2)
    add_table(
        doc,
        ["问题", "审计事实", "对 RQ2 的影响", "本轮处理"],
        [
            [
                "远期文本稀疏",
                "149 家、2,978 场电话会；77 家破产",
                "16Q 远期动态历史估计不稳定",
                "使用低维当前状态；历史块降为敏感性",
            ],
            [
                "覆盖不对称",
                "77 家破产中：26 家 16Q 内无电话会；43 家少于 4 场；仅 20 家至少 8 场",
                "高维滚动特征易出现 n≪p",
                "每公司每带一个 landmark；报告覆盖",
            ],
            [
                "终点错位",
                "71/77 主要使用 Compustat delisting date；6 家 legacy fallback",
                "并非统一法律破产申请日",
                "当前称 locked endpoint；下一轮核验 petition date",
            ],
            [
                "控制组结构",
                "60 家并购/合并退出，12 家清算；无持续经营健康组",
                "只能区分破产与其他退出路径",
                "限制外推；建议新增健康匹配组",
            ],
            [
                "FactSet 状态",
                "现有 manifest 是补充任务清单，没有自动下载新数据",
                "无法宣称数据缺口已解决",
                "保留 manifest 与审计文件",
            ],
        ],
        [2.3, 5.0, 5.2, 4.8],
        font_size=7.6,
    )
    add_callout(
        doc,
        "数据边界",
        "当前结果回答的是“相对于锁定终点的远期区分度”，不是严格意义上"
        "“相对于法律破产申请日的提前期”；比较对象也是其他退出公司，而非"
        "完整的健康持续经营总体。",
        ORANGE_LIGHT,
        ORANGE,
    )

    add_page_break(doc)

    # RQ1 RQ2
    add_heading(doc, "2. RQ1 与新 RQ2 的逻辑衔接", 1)
    add_body(
        doc,
        "第一、二轮本地报告显示，RQ1 是固定预测时点上的横向信息集比较："
        "149 家共同公司、30 次重复分层 119/30 训练—验证切分，A/B/C 在完全"
        "相同 split_id 上评估，所有预处理均在训练折拟合。正式五类学习器中，"
        "Model C 的准确率均高于相应单模态模型；归因报告也显示财务与文本"
        "整组置换贡献均为正 [L1–L3]。"
    )
    add_table(
        doc,
        ["维度", "RQ1", "旧 RQ2", "本轮新 RQ2"],
        [
            [
                "核心问题",
                "同一时点哪个信息集预测更好",
                "文本是否比财务更早",
                "组合是否在远期同时优于两种单模态",
            ],
            [
                "比较结构",
                "A vs B vs C",
                "主要 B vs A",
                "主要 C−A 与 C−B 的联合检验",
            ],
            [
                "时间结构",
                "point-in-time",
                "多个远期 horizon",
                "固定四季度事件时间带",
            ],
            [
                "验证",
                "30 个共享公司切分",
                "多代代码口径并存",
                "复用 30 个切分并统一 A/B/C 预算",
            ],
            [
                "结论边界",
                "横向预测互补",
                "文本早于财务未获稳定支持",
                "远期多模态增量；需独立复现",
            ],
        ],
        [2.5, 4.7, 4.7, 5.5],
        font_size=7.8,
    )

    add_heading(doc, "2.1 新命题", 2)
    add_callout(
        doc,
        "RQ2（建议预注册表述）",
        "在距离破产终点较远的阶段，将同一预测时点可获得的财务硬信息与"
        "电话会文本软信息联合建模，是否能比只使用任一信息源更准确地识别"
        "最终破产风险？",
        TEAL_LIGHT,
        TEAL,
    )
    add_body(
        doc,
        "这个命题与理论更一致：财务信息记录已经实现的资产负债、现金流、"
        "市场与宏观状态；电话会文本记录管理层与分析师对约束、不确定性、"
        "法律和外部风险的讨论。两类信号可以相关，但不需要等价，也不要求"
        "文本单独胜过财务；组合增量才是互补性的直接统计含义。"
    )

    add_heading(doc, "2.2 理论与文献依据", 2)
    add_bullets(
        doc,
        [
            "结构化违约框架把企业价值、杠杆和违约边界联系起来，为 Model A 的财务/市场硬信息提供基础 [4–5]。",
            "电话会陈述与问答包含增量信息，且讨论部分具有相对更高的信息含量；金融文本需要领域词典与语境处理 [6–7]。",
            "Stacking 与 Super Learner 说明在共享验证框架下组合多个互补预测器可降低单一模型偏差，但组合规则必须在测试结果之前固定 [8–9]。",
            "直接相关的新研究表明，基于电话会沟通价值的文本指标可改善破产预测，较长预测期增量更突出，并与会计信息互补 [10]。",
            "硬信息、软信息与市场信息的联合使用在违约预测中可提高预测能力，为多模态假设提供相邻证据 [11]。",
        ],
    )

    add_page_break(doc)

    # Method
    add_heading(doc, "3. 更新后的 Model C 中心方法论", 1)
    add_heading(doc, "3.1 观测单位、标签与事件时间", 2)
    add_numbered(
        doc,
        [
            "把公司—事件时间带作为分析单位；每家公司在每个四季度带只保留一场最接近中心的电话会。",
            "使用 4–8、8–12、12–16、16–20、20–24 个季度五个稳定远期带；0–4Q 仅作近端诊断。",
            "公司结局标签在所有 horizon 恒定：最终破产=1，现有比较退出=0；标签不随 horizon 翻转。",
            "电话会日之后的信息禁止进入该 landmark；财务数据按披露可得日处理，并保留 90 天披露滞后规则。",
        ],
    )

    add_heading(doc, "3.2 三个信息模型", 2)
    flow = doc.add_table(rows=1, cols=3)
    flow.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, (title, body, fill) in enumerate(
        [
            ("MODEL A", "15 个当前财务/市场变量\n硬信息状态", BLUE_LIGHT),
            ("MODEL B", "29 个当前电话会风险测量\n软信息状态", ORANGE_LIGHT),
            ("MODEL C", "A 与 B 的 44 维早期拼接\n联合状态", TEAL_LIGHT),
        ]
    ):
        cell = flow.cell(0, index)
        shade_cell(cell, fill)
        set_cell_margins(cell, top=180, start=130, bottom=180, end=130)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title)
        set_run_font(r, size=11)
        r.bold = True
        r.font.color.rgb = RGBColor.from_string(
            TEAL if title == "MODEL C" else NAVY
        )
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r2 = p2.add_run(body)
        set_run_font(r2, size=8.5)
    doc.add_paragraph()
    add_body(
        doc,
        "Model C 是相同 A 与 B 特征块的早期拼接，不使用结果驱动的融合权重。"
        "Logistic、LightGBM、XGBoost 分别在 A、B、C 上单独训练，因此三个"
        "信息集获得相同的学习器预算。"
    )
    add_table(
        doc,
        ["模型", "当前状态特征", "维度", "信息含义"],
        [
            [
                "A",
                "收益、违约距离代理、市值、ROA、流动性、现金流、杠杆、P/B、T-bill 等",
                "15",
                "已实现的财务/市场状态",
            ],
            [
                "B",
                "风险显著度、LLM/SC 分布、四类主题、FinBERT 主题、分析师/管理层及差距",
                "29",
                "当前披露中的风险表达与交互",
            ],
            [
                "C",
                "完全相同的 A + B",
                "44",
                "硬信息与软信息的联合状态",
            ],
        ],
        [2.0, 8.2, 1.6, 5.4],
        font_size=7.7,
    )

    add_heading(doc, "3.3 为什么推荐 current-only，而不是强行累积高维历史", 2)
    add_body(
        doc,
        "最初冻结规格把 15 个财务变量扩为 60 个历史特征，把文本扩为"
        "约 92 个当前+历史特征，Model C 约 152 维；而每个带的外层训练公司"
        "通常只有约 51–56 家。结合远期电话会稀疏，这一 n≪p 结构会放大"
        "插补、趋势与树分裂的不稳定性。冻结检验失败后，current-only 规格"
        "以 44 维联合状态表达“截至该时点已积累的信息”，更符合当前数据承载力。"
    )
    add_callout(
        doc,
        "解释注意",
        "current-only 并不等于“没有信息积累”。资产负债表与市场变量是截至"
        "该时点的累积结果，电话会是管理层与分析师对截至该时点状况的总结。"
        "这里检验的是两个状态估计的联合增量，而不是逐场电话会历史的参数化轨迹。",
        BLUE_LIGHT,
        NAVY,
    )

    add_heading(doc, "3.4 外层验证与对称学习器共识", 2)
    add_numbered(
        doc,
        [
            "复用 RQ1 的 30 个重复分层公司级外层切分；同一公司的所有电话会与事件时间带始终位于同一侧。",
            "训练折内独立估计中位数插补和标准化；验证公司不参与任何变换拟合。",
            "分别按 learner × model × band 平均一家公司重复留出时的预测概率。",
            "把每个 learner 的公司共识概率转换为带内百分位风险秩。",
            "对 Logistic、LightGBM、XGBoost 的风险秩等权平均；A、B、C 使用完全同一规则。",
        ],
    )
    add_body(
        doc,
        "主评分：Sₘᵢ = (rankᵢ,Logistic + rankᵢ,LightGBM + "
        "rankᵢ,XGBoost) / 3。百分位秩只改变尺度，不改变单个学习器的 AUC；"
        "其作用是避免某一学习器因概率校准尺度更极端而在等权集成中占优。"
    )

    add_heading(doc, "3.5 联合推断与判定", 2)
    add_body(
        doc,
        "主要估计量为 ΔCA=AUC(C)−AUC(A) 与 ΔCB=AUC(C)−AUC(B)。"
        "置信区间以公司为配对单位、在结局层内分层 bootstrap 20,000 次；"
        "单侧 p 值使用公司内成对 score-swap permutation 20,000 次。两种"
        "推断均使三种模型面对完全相同的公司与随机化单位。"
    )
    add_table(
        doc,
        ["条件", "阈值", "目的"],
        [
            ["效应大小", "ΔCA ≥ 0.03 且 ΔCB ≥ 0.03", "避免只依赖微小显著差异"],
            ["区间证据", "两个 paired 95% CI 下界均 > 0", "要求分别胜过 A 和 B"],
            ["联合显著性", "IUT p=max(pCA,pCB)<0.05", "控制“同时成立”的交集命题"],
            ["不需要", "A 与 B 等价", "新命题不依赖两个基线彼此相等"],
        ],
        [3.3, 6.2, 7.7],
        font_size=8.0,
    )
    add_callout(
        doc,
        "科学边界",
        "方法可以提高检验力、减少不必要方差并公平测试互补性，但不能保证"
        "显著性。窗口、特征或融合规则一旦看过结果再改变，当前样本中的新"
        "显著性必须降级为开发证据，并在独立样本预注册复现。",
        RED_LIGHT,
        RED,
    )

    add_page_break(doc)

    # Frozen result
    add_heading(doc, "4. 冻结历史累积主检验：未支持", 1)
    primary_rows = [
        [
            "Model A",
            fmt(primary["auc"]["Model_A"]),
            "—",
            "—",
            "—",
        ],
        [
            "Model B",
            fmt(primary["auc"]["Model_B"]),
            "—",
            "—",
            "—",
        ],
        [
            "Model C vs A",
            fmt(primary["auc"]["Model_C"]),
            fmt(primary["auc_gain_c_minus_a"]),
            f"[{fmt(primary_inference.loc['Model_C-Model_A','ci95_low'])}, "
            f"{fmt(primary_inference.loc['Model_C-Model_A','ci95_high'])}]",
            fmt(primary_inference.loc["Model_C-Model_A", "one_sided_p"]),
        ],
        [
            "Model C vs B",
            fmt(primary["auc"]["Model_C"]),
            fmt(primary["auc_gain_c_minus_b"]),
            f"[{fmt(primary_inference.loc['Model_C-Model_B','ci95_low'])}, "
            f"{fmt(primary_inference.loc['Model_C-Model_B','ci95_high'])}]",
            fmt(primary_inference.loc["Model_C-Model_B", "one_sided_p"]),
        ],
    ]
    add_table(
        doc,
        ["模型/比较", "AUC", "ΔAUC", "paired 95% CI", "单侧 p"],
        primary_rows,
        [3.4, 2.2, 2.4, 5.0, 2.5],
    )
    add_body(
        doc,
        "12–16Q 主带包含 94 家公司（41 家破产、53 家比较）。Model C "
        "点估计高于 A 与 B，且两项点增量均达到 0.03 门槛；但 C−A 的区间"
        "跨越 0，IUT permutation p=0.221。因此联合假设未通过。"
    )
    add_figure(
        doc,
        FIGURES / "figure_mc_01_primary_joint_advantage.png",
        "图 1  冻结 12–16Q 历史累积规格：Model C 对 Model A 的差异未被统计区分。",
        6.75,
    )
    add_callout(
        doc,
        "不得覆盖的结果",
        "后续窗口、特征范围、学习器或融合规则都不能把这一冻结主检验改写为"
        "“成功”。本报告将其永久保留，开发性候选在下一节单独呈现。",
        RED_LIGHT,
        RED,
    )

    add_page_break(doc)

    # Development candidate
    add_heading(doc, "5. 当前状态型开发候选：16–20Q 联合优势", 1)
    candidate_rows = []
    for model, label in (
        ("Model_A", "Model A｜Finance"),
        ("Model_B", "Model B｜Text"),
        ("Model_C", "Model C｜Combined"),
    ):
        candidate_rows.append(
            [
                label,
                str(int(candidate.loc[model, "companies"])),
                fmt(candidate.loc[model, "roc_auc"]),
                fmt(candidate.loc[model, "pr_auc"]),
            ]
        )
    add_table(
        doc,
        ["模型", "公司数", "ROC AUC", "PR AUC"],
        candidate_rows,
        [6.3, 2.6, 3.5, 3.5],
        header_fill=TEAL,
    )
    add_table(
        doc,
        ["配对比较", "ΔAUC", "paired 95% CI", "单侧 p", "联合判定"],
        [
            [
                "C−A",
                fmt(candidate_inference.loc["Model_C-Model_A", "auc_difference"]),
                f"[{fmt(candidate_inference.loc['Model_C-Model_A','ci95_low'])}, "
                f"{fmt(candidate_inference.loc['Model_C-Model_A','ci95_high'])}]",
                fmt(candidate_inference.loc["Model_C-Model_A", "one_sided_p"]),
                "通过",
            ],
            [
                "C−B",
                fmt(candidate_inference.loc["Model_C-Model_B", "auc_difference"]),
                f"[{fmt(candidate_inference.loc['Model_C-Model_B','ci95_low'])}, "
                f"{fmt(candidate_inference.loc['Model_C-Model_B','ci95_high'])}]",
                "<0.001",
                "通过",
            ],
            [
                "IUT",
                fmt(
                    min(
                        candidate_inference.loc[
                            "Model_C-Model_A", "auc_difference"
                        ],
                        candidate_inference.loc[
                            "Model_C-Model_B", "auc_difference"
                        ],
                    )
                ),
                "两个区间下界均 > 0",
                "0.011",
                "开发样本通过",
            ],
        ],
        [3.0, 2.5, 5.1, 2.5, 3.2],
        header_fill=TEAL,
    )
    add_body(
        doc,
        "该带有 93 家公司（43 家破产、50 家比较）。Model C 的 AUC "
        "相对 A 提高 0.117，相对 B 提高 0.174；最小增量、两个正区间与"
        "联合单侧 permutation 检验均达到冻结判定阈值。"
    )
    add_figure(
        doc,
        FIGURES / "figure_mc_03_development_candidate_16_20q.png",
        "图 2  16–20Q current-only early fusion：Model C 在开发样本上同时显著优于 A 与 B。",
        6.75,
    )
    add_callout(
        doc,
        "证据等级",
        "这一结果是在冻结历史主检验之后、使用同一数据选择出的简化规格，"
        "因此只能称为 developmental / internal-validation evidence。最合理"
        "的用途是固定下一轮独立复现方案，而不是替代失败的主检验。",
        ORANGE_LIGHT,
        ORANGE,
    )

    add_page_break(doc)

    add_heading(doc, "6. 稳健性与边界诊断", 1)
    add_heading(doc, "6.1 三个学习器的方向一致性", 2)
    learner_rows = []
    for learner in ("Logistic", "LightGBM", "XGBoost"):
        block = learner_candidate.loc[
            learner_candidate["learner"].eq(learner)
        ].set_index("feature_set")
        learner_rows.append(
            [
                learner,
                fmt(block.loc["Model_A", "roc_auc"]),
                fmt(block.loc["Model_B", "roc_auc"]),
                fmt(block.loc["Model_C", "roc_auc"]),
                fmt(
                    block.loc["Model_C", "roc_auc"]
                    - max(
                        block.loc["Model_A", "roc_auc"],
                        block.loc["Model_B", "roc_auc"],
                    )
                ),
            ]
        )
    add_table(
        doc,
        ["学习器", "AUC(A)", "AUC(B)", "AUC(C)", "C−max(A,B)"],
        learner_rows,
        [4.0, 2.8, 2.8, 2.8, 3.6],
        header_fill=TEAL,
    )
    add_body(
        doc,
        "Logistic、LightGBM、XGBoost 在 16–20Q 均给出 C>A 且 C>B 的"
        "点估计方向。正式统计量仍是预先定义的等权 learner-consensus；"
        "单学习器表只用于说明结论不是由某一个函数形式单独驱动。"
    )

    add_heading(doc, "6.2 跨 horizon 轨迹", 2)
    horizon_rows = []
    for target in (6.0, 10.0, 14.0, 18.0, 22.0):
        block = current_metrics.loc[
            current_metrics["target_lead_q"].eq(target)
            & current_metrics["method"].isin(
                ["Model_A", "Model_B", "Model_C"]
            )
        ].set_index("method")
        horizon_rows.append(
            [
                str(block["event_time_band"].iloc[0]),
                fmt(block.loc["Model_A", "roc_auc"]),
                fmt(block.loc["Model_B", "roc_auc"]),
                fmt(block.loc["Model_C", "roc_auc"]),
                (
                    "开发性联合通过"
                    if target == 18.0
                    else "未通过/未设为主检验"
                ),
            ]
        )
    add_table(
        doc,
        ["事件时间带", "AUC(A)", "AUC(B)", "AUC(C)", "状态"],
        horizon_rows,
        [3.2, 2.5, 2.5, 2.5, 5.4],
        font_size=8.0,
    )
    add_figure(
        doc,
        FIGURES / "figure_mc_04_current_state_trajectory.png",
        "图 3  current-only learner-consensus 轨迹。Model C 的显著联合优势集中在 16–20Q，不代表所有 horizon 普遍占优。",
        6.75,
    )
    add_body(
        doc,
        "靠近事件的 4–12Q，Model A 仍是强基线；20–24Q 的 C 点估计也高于"
        "A/B，但 C−A 区间未稳定排除 0。结果支持“特定远期阶段存在互补增量”，"
        "不支持“C 在所有时段都占优”。"
    )

    add_heading(doc, "6.3 其他已执行敏感性", 2)
    add_bullets(
        doc,
        [
            "late fusion（A/B 等权风险秩）和 hybrid fusion（early 与 late 再等权）均未超过 16–20Q early fusion 的 AUC=0.815。",
            "内层训练公司保留 25% 作保守阈值校准；因内层负类中位数仅 10 家，5% 的非零误报率不可实现，规则取零内层误报阈值；外层负类实际 alarm rate 为 8.1%，提示操作阈值仍不稳定。",
            "历史累积与 current-only 被明确区分；敏感性不能覆盖主检验失败。",
            "所有关键预测、输入哈希、bootstrap 次数和输出路径均写入 JSON/CSV。",
        ],
    )

    add_page_break(doc)

    # Data repair
    add_heading(doc, "7. 数据修复与独立复现方案", 1)
    add_heading(doc, "7.1 必须先修复的三项数据条件", 2)
    add_numbered(
        doc,
        [
            "法律破产日期：逐公司核验 Chapter 7/11 petition date；保留 delisting date 仅作替代终点敏感性。",
            "持续经营健康对照：按行业、规模、年份和数据可得性匹配，避免只比较不同退出路径。",
            "远期电话会补充：使用 FactSet Events & Transcripts 按 manifest 检索缺失期次，并记录没有电话会与未抓取到电话会的区别。",
        ],
    )
    add_heading(doc, "7.2 下一轮确认性预注册", 2)
    add_table(
        doc,
        ["项目", "锁定值"],
        [
            ["主要窗口", "16–20 个季度，中心 18Q；不得再按结果移动"],
            ["信息范围", "current-only：A=15，B=29，C=44 early fusion"],
            ["学习器", "Logistic、LightGBM、XGBoost；固定超参数族"],
            ["外层验证", "30 次公司级重复分层切分；全部预处理 fold-local"],
            ["主指标", "learner-consensus ROC AUC"],
            ["推断", "20,000 次结局分层公司配对 bootstrap CI；20,000 次 score-swap permutation p"],
            ["联合成功规则", "两个 Δ≥0.03；两个 CI 下界>0；IUT p<0.05"],
            ["次要指标", "PR AUC、固定 FPR recall、20–24Q 与 12–16Q"],
            ["禁止事项", "看结果后换窗口、换信息范围、改权重或删除失败学习器"],
        ],
        [4.3, 12.7],
        font_size=8.0,
    )
    add_callout(
        doc,
        "确认性终点",
        "如果独立样本按上述锁定规则再次同时通过 C−A 和 C−B，才可把论文"
        "命题写为“Model C 在远期阶段显著优于两个单模态模型”。若未通过，"
        "应保留效应量与区间，而不是继续在同一样本搜索新的窗口。",
        TEAL_LIGHT,
        TEAL,
    )

    add_heading(doc, "7.3 建议论文措辞", 2)
    add_body(
        doc,
        "当前可用中文：在开发性内部验证中，16–20 个季度的当前状态型组合"
        "模型获得 AUC 0.815，显著高于财务模型 0.699 和文本模型 0.641；"
        "然而，该规格是在冻结历史主检验未获支持后于同一样本确定，需在"
        "独立数据上预注册复现。"
    )
    add_body(
        doc,
        "Current English wording: In developmental internal validation, the "
        "current-state combined model achieved an AUC of 0.815 at 16–20 "
        "quarters, exceeding the financial-only (0.699) and text-only "
        "(0.641) models. Because this specification was selected after the "
        "frozen history-block primary test was not supported, independent "
        "preregistered replication is required."
    )
    add_body(
        doc,
        "禁止措辞：不要写“RQ2 已被确认”“Model C 在所有远期阶段都更优”"
        "“相对于法律破产日提前 4–5 年”，也不要把 FactSet manifest 写成"
        "已经补齐的数据。"
    )

    add_page_break(doc)

    # Code audit
    add_heading(doc, "8. 代码重构、删除与复现审计", 1)
    add_heading(doc, "8.1 当前有效管线", 2)
    add_table(
        doc,
        ["模块", "职责"],
        [
            ["build_call_documents.py", "电话会文档、日期和 top-sentence 中间件"],
            ["build_financial_landmarks.py", "按可得日构建 15 个财务时点变量"],
            ["build_coverage_aware_panel.py", "固定事件时间带、RQ1 冻结文本测量和面板"],
            ["fit_model_c_models.py", "30-split 历史 A/B/C 主模型"],
            ["evaluate_model_c_advantage.py", "对称共识、20k paired bootstrap CI 与 score-swap permutation p"],
            ["run_model_c_sensitivities.py", "current-only early/late/hybrid 与 learner 表"],
            [
                "fit_calibrated_model_c_models.py",
                "目标 5% FPR 的保守内层阈值敏感性",
            ],
            ["plot_model_c_advantage.py", "四组当前论文图"],
            ["run_model_c_pipeline.py", "端到端入口"],
            ["smoke_test_model_c.py", "切分、模式、泄漏、输出与判定检查"],
            ["build_factset_supplement_manifest.py", "数据缺口审计与补充检索清单"],
        ],
        [6.2, 10.8],
        font_size=7.8,
    )
    add_heading(doc, "8.2 删除审计", 2)
    cleanup_rows = []
    for category, block in cleanup.groupby("category"):
        cleanup_rows.append(
            [
                category,
                str(len(block)),
                f"{block['bytes'].sum() / 1024 / 1024:.2f}",
            ]
        )
    add_table(
        doc,
        ["类别", "删除文件数", "大小（MiB）"],
        cleanup_rows
        + [
            [
                "合计",
                str(len(cleanup)),
                f"{cleanup['bytes'].sum() / 1024 / 1024:.2f}",
            ]
        ],
        [8.5, 4.0, 4.0],
        font_size=8.0,
    )
    add_body(
        doc,
        "删除前生成 RQ2_Legacy_Deletion_Manifest_20260726.csv，记录每个目标"
        "的相对路径、类别、字节数和 SHA-256。小于 25 MiB 的删除项打包为"
        " RQ2_Legacy_Code_Reports_Outputs_20260726.zip；两个大型旧中间件在"
        "删除前逐一核对存在于 RQ2_FROZEN_20260725.zip。"
    )
    add_body(
        doc,
        "归档哈希：lightweight ZIP = "
        "09CF18EC1B335A3F1B3414C67925D71B13780E8BDB983EA3AAAAEB096A4A9848；"
        "full frozen snapshot = "
        "66BB5C7470546F01E743CB66ADB7A03B7A762DF7EF9A95E8308967B4E9DE9DA7。"
    )
    add_heading(doc, "8.3 复现检查", 2)
    add_bullets(
        doc,
        [
            "清理后所有 14 个 Python 模块通过 py_compile。",
            "端到端命令重新生成缺失的 coverage 表并成功完成。",
            "smoke test：panel_rows=487；prediction_rows=23,706；companies=126；outer_splits=30；primary_companies=94；PASS。",
            "冻结主结果 JSON 仍为 PRIMARY_MODEL_C_HYPOTHESIS_NOT_SUPPORTED；开发性结论单独保存在 sensitivity JSON。",
        ],
    )
    add_callout(
        doc,
        "一键复现",
        r"在 C:\MRDYH\paper\risk identification\code\pythonProject - Copy 下运行："
        "\nC:\\Users\\Owner\\anaconda3\\python.exe -m "
        "long_horizon_comparsion.run_model_c_pipeline\n"
        "随后运行：C:\\Users\\Owner\\anaconda3\\python.exe -m "
        "long_horizon_comparsion.smoke_test_model_c",
        GRAY_LIGHT,
        NAVY,
    )

    add_page_break(doc)

    # References
    add_heading(doc, "参考资料", 1)
    references = [
        (
            "[L1]",
            "Prediction Module Evaluation Report, three-learner final update. "
            r"Local: C:\MRDYH\paper\risk identification\code\document"
            r"\codex sec round\three_learner_update"
            r"\4. Prediction_Module_Evaluation_Report_updated_final.docx",
        ),
        (
            "[L2]",
            "Attribution Analysis Report, three-learner final update. "
            r"Local: C:\MRDYH\paper\risk identification\code\document"
            r"\codex sec round\three_learner_update"
            r"\5. Attribution_Analysis_Report_updated_final.docx",
        ),
        (
            "[L3]",
            "Single-Model Attribution Analysis Report, Ensemble. "
            r"Local: C:\MRDYH\paper\risk identification\code\document"
            r"\codex sec round\single_ensemble_attribution"
            r"\6.Single_Model_Attribution_Analysis_Report_updated.docx",
        ),
        (
            "[4]",
            "Merton, R. C. (1974). On the pricing of corporate debt: The risk "
            "structure of interest rates. Journal of Finance, 29(2), 449–470. "
            "https://doi.org/10.1111/j.1540-6261.1974.tb03058.x",
        ),
        (
            "[5]",
            "Duffie, D., Saita, L., & Wang, K. (2007). Multi-period corporate "
            "default prediction with stochastic covariates. Journal of "
            "Financial Economics, 83(3), 635–665.",
        ),
        (
            "[6]",
            "Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes "
            "conference calls useful? The information content of managers’ "
            "presentations and analysts’ discussion sessions. The Accounting "
            "Review, 86(4), 1383–1414. "
            "https://doi.org/10.2308/accr-10034",
        ),
        (
            "[7]",
            "Loughran, T., & McDonald, B. (2011). When is a liability not a "
            "liability? Textual analysis, dictionaries, and 10-Ks. Journal "
            "of Finance, 66(1), 35–65. "
            "https://doi.org/10.1111/j.1540-6261.2010.01625.x",
        ),
        (
            "[8]",
            "Breiman, L. (1996). Stacked regressions. Machine Learning, 24, "
            "49–64. https://doi.org/10.1023/A:1018046112532",
        ),
        (
            "[9]",
            "van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007). "
            "Super Learner. Statistical Applications in Genetics and "
            "Molecular Biology, 6(1). "
            "https://doi.org/10.2202/1544-6115.1309",
        ),
        (
            "[10]",
            "Hao, Y., Chen, H., & Lin, Y. (2025). Bankruptcy prediction using "
            "the text-based communicative value of earnings call transcripts. "
            "Review of Quantitative Finance and Accounting. "
            "https://doi.org/10.1007/s11156-025-01465-7",
        ),
        (
            "[11]",
            "Filomeni, S. (2024). Hybrid default prediction using hard, soft, "
            "and market information. International Journal of Finance & "
            "Economics. https://doi.org/10.1002/ijfe.2840",
        ),
    ]
    for tag, reference in references:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.7)
        paragraph.paragraph_format.first_line_indent = Cm(-0.7)
        paragraph.paragraph_format.space_after = Pt(5)
        run = paragraph.add_run(f"{tag} ")
        set_run_font(run, size=8.5)
        run.bold = True
        run.font.color.rgb = RGBColor.from_string(TEAL)
        run2 = paragraph.add_run(reference)
        set_run_font(run2, size=8.5)

    add_heading(doc, "交付物索引", 2)
    add_table(
        doc,
        ["交付物", "位置"],
        [
            ["本报告", str(REPORT)],
            [
                "冻结方法",
                str(OUT / "RQ2_Model_C_Method_Freeze_20260726.md"),
            ],
            [
                "开发规格 v2",
                str(
                    OUT
                    / "RQ2_Model_C_Development_Specification_v2_20260726.md"
                ),
            ],
            [
                "删除清单",
                str(OUT / "RQ2_Legacy_Deletion_Manifest_20260726.csv"),
            ],
            [
                "有效代码说明",
                str(PACKAGE / "README.md"),
            ],
        ],
        [4.0, 13.0],
        font_size=7.2,
    )

    # Footer/header on any additional sections.
    for section in doc.sections:
        section.header.is_linked_to_previous = True
        section.footer.is_linked_to_previous = True

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(REPORT)
    build_manifest = {
        "report": str(REPORT),
        "source_primary_conclusion": str(
            MODEL_OUT / "model_c_primary_conclusion.json"
        ),
        "source_sensitivity_conclusion": str(
            MODEL_OUT / "model_c_sensitivity_conclusion.json"
        ),
        "figures": [
            str(FIGURES / "figure_mc_01_primary_joint_advantage.png"),
            str(
                FIGURES
                / "figure_mc_03_development_candidate_16_20q.png"
            ),
            str(FIGURES / "figure_mc_04_current_state_trajectory.png"),
        ],
        "primary_classification": primary["classification"],
        "developmental_supportive_cells": sensitivity[
            "supportive_early_concat_cells"
        ],
        "cleanup_files": int(len(cleanup)),
        "cleanup_bytes": int(cleanup["bytes"].sum()),
    }
    MANIFEST.write_text(
        json.dumps(build_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(REPORT)


if __name__ == "__main__":
    build_report()
