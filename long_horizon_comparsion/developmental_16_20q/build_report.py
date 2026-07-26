"""Build the detailed Chinese RQ2 16--20Q methodology/results report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import (
    WD_CELL_VERTICAL_ALIGNMENT,
    WD_TABLE_ALIGNMENT,
)
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_LINE_SPACING,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from .config import (
    CONSENSUS_SCORES_FILE,
    FEATURE_METADATA_FILE,
    FIGURE_MANIFEST_FILE,
    FIGURES_DIR,
    FIT_MANIFEST_FILE,
    INFERENCE_FILE,
    LEARNER_METRICS_FILE,
    MODEL_METRICS_FILE,
    OUTPUT_DIR,
    REPORT_BUILD_MANIFEST_FILE,
    REPORT_DIR,
    REPORT_FILE,
    RESULT_FILE,
    RQ1_INTEGRITY_FILE,
)


RQ2_ROOT = Path(__file__).resolve().parents[1]
PRIMARY_ROOT = RQ2_ROOT / "output" / "model_c_primary"
PRIMARY_CONCLUSION_FILE = (
    PRIMARY_ROOT / "model_c_primary_conclusion.json"
)
HISTORY_METRICS_FILE = (
    PRIMARY_ROOT / "tables" / "ensemble_metrics_by_band.csv"
)

NAVY = "183A4A"
TEAL = "16817A"
GOLD = "B8891B"
CORAL = "C96B4B"
INK = "24343E"
MUTED = "66757E"
PALE_TEAL = "E7F3F1"
PALE_BLUE = "EAF0F5"
PALE_GOLD = "F7F0DF"
PALE_CORAL = "F9ECE7"
TABLE_ALT = "F3F6F7"
BORDER = "C8D2D8"
WHITE = "FFFFFF"

USABLE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
CELL_TOP_BOTTOM_DXA = 80
CELL_START_END_DXA = 120


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def _set_run_font(
    run,
    size: float | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    color: str | None = None,
    ascii_font: str = "Aptos",
    east_asia_font: str = "Microsoft YaHei",
) -> None:
    run.font.name = ascii_font
    run._element.get_or_add_rPr()
    fonts = run._element.rPr.get_or_add_rFonts()
    fonts.set(qn("w:ascii"), ascii_font)
    fonts.set(qn("w:hAnsi"), ascii_font)
    fonts.set(qn("w:eastAsia"), east_asia_font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = _rgb(color)


def _set_style_font(
    style,
    size: float,
    color: str,
    bold: bool = False,
) -> None:
    style.font.name = "Aptos"
    style._element.get_or_add_rPr()
    fonts = style._element.rPr.get_or_add_rFonts()
    fonts.set(qn("w:ascii"), "Aptos")
    fonts.set(qn("w:hAnsi"), "Aptos")
    fonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = _rgb(color)


def _paragraph_shading(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = p_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        p_pr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def _paragraph_border_left(
    paragraph,
    color: str,
    size: int = 18,
) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    borders = p_pr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        p_pr.append(borders)
    left = borders.find(qn("w:left"))
    if left is None:
        left = OxmlElement("w:left")
        borders.append(left)
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), color)


def _set_cell_margins(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.find(qn("w:tcMar"))
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for name, value in (
        ("top", CELL_TOP_BOTTOM_DXA),
        ("bottom", CELL_TOP_BOTTOM_DXA),
        ("start", CELL_START_END_DXA),
        ("end", CELL_START_END_DXA),
    ):
        node = margins.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def _set_cell_borders(cell, color: str = BORDER) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge_name in ("top", "start", "bottom", "end"):
        edge = borders.find(qn(f"w:{edge_name}"))
        if edge is None:
            edge = OxmlElement(f"w:{edge_name}")
            borders.append(edge)
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), "3")
        edge.set(qn("w:space"), "0")
        edge.set(qn("w:color"), color)


def _repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def _prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def _set_table_geometry(table, widths_dxa: list[int]) -> None:
    if sum(widths_dxa) != USABLE_WIDTH_DXA:
        raise ValueError(
            f"Table widths must sum to {USABLE_WIDTH_DXA}: {widths_dxa}"
        )
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr

    width = tbl_pr.find(qn("w:tblW"))
    if width is None:
        width = OxmlElement("w:tblW")
        tbl_pr.append(width)
    width.set(qn("w:w"), str(USABLE_WIDTH_DXA))
    width.set(qn("w:type"), "dxa")

    indent = tbl_pr.find(qn("w:tblInd"))
    if indent is None:
        indent = OxmlElement("w:tblInd")
        tbl_pr.append(indent)
    indent.set(qn("w:w"), str(TABLE_INDENT_DXA))
    indent.set(qn("w:type"), "dxa")

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for value in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(value))
        grid.append(col)

    for row in table.rows:
        _prevent_row_split(row)
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_width = tc_pr.find(qn("w:tcW"))
            if tc_width is None:
                tc_width = OxmlElement("w:tcW")
                tc_pr.append(tc_width)
            tc_width.set(qn("w:w"), str(widths_dxa[index]))
            tc_width.set(qn("w:type"), "dxa")
            _set_cell_margins(cell)
            _set_cell_borders(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def _add_page_field(paragraph) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def _configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    _set_style_font(normal, size=10.5, color=INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.widow_control = True

    title_specs = {
        "Title": (27, NAVY, 0, 8),
        "Subtitle": (13, MUTED, 0, 12),
        "Heading 1": (16, TEAL, 18, 10),
        "Heading 2": (13, NAVY, 12, 6),
        "Heading 3": (11.5, NAVY, 8, 4),
    }
    for style_name, (size, color, before, after) in title_specs.items():
        style = doc.styles[style_name]
        _set_style_font(
            style,
            size=size,
            color=color,
            bold=style_name != "Subtitle",
        )
        style.font.italic = False
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = style_name.startswith(
            "Heading"
        )
        style.paragraph_format.keep_together = style_name.startswith(
            "Heading"
        )

    caption = doc.styles["Caption"]
    _set_style_font(caption, size=8.6, color=MUTED)
    caption.font.italic = True
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(7)
    caption.paragraph_format.keep_together = True

    for style_name in ("List Bullet", "List Number"):
        style = doc.styles[style_name]
        _set_style_font(style, size=10.2, color=INK)
        style.paragraph_format.left_indent = Inches(0.50)
        style.paragraph_format.first_line_indent = Inches(-0.25)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.20

    header = section.header
    paragraph = header.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.5))
    left = paragraph.add_run(
        "RQ2 · DEVELOPMENTAL 16–20Q METHOD"
    )
    _set_run_font(left, size=7.8, bold=True, color=TEAL)
    right = paragraph.add_run(
        "\tMODEL C DISTANT-RISK IDENTIFICATION"
    )
    _set_run_font(right, size=7.8, bold=True, color=MUTED)

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.5))
    left = paragraph.add_run(
        "Risk-identification research report · 2026-07-26"
    )
    _set_run_font(left, size=7.5, color=MUTED)
    paragraph.add_run("\t")
    _add_page_field(paragraph)
    for run in paragraph.runs:
        _set_run_font(run, size=7.5, color=MUTED)

    first_header = section.first_page_header
    first_header.paragraphs[0].text = ""
    first_footer = section.first_page_footer
    first_footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = first_footer.paragraphs[0].add_run("2026-07-26 · Sydney")
    _set_run_font(run, size=8.2, color=MUTED)


def _add_heading(doc: Document, text: str, level: int = 1):
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    paragraph.add_run(text)
    return paragraph


def _add_body(
    doc: Document,
    text: str,
    bold_prefix: str | None = None,
):
    paragraph = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        first = paragraph.add_run(bold_prefix)
        _set_run_font(first, size=10.5, bold=True, color=INK)
        second = paragraph.add_run(text[len(bold_prefix):])
        _set_run_font(second, size=10.5, color=INK)
    else:
        run = paragraph.add_run(text)
        _set_run_font(run, size=10.5, color=INK)
    return paragraph


def _add_callout(
    doc: Document,
    title: str,
    body: str,
    fill: str = PALE_TEAL,
    accent: str = TEAL,
):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.10)
    paragraph.paragraph_format.right_indent = Inches(0.05)
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.18
    _paragraph_shading(paragraph, fill)
    _paragraph_border_left(paragraph, accent)
    title_run = paragraph.add_run(f"{title}\n")
    _set_run_font(
        title_run,
        size=10.3,
        bold=True,
        color=accent,
    )
    body_run = paragraph.add_run(body)
    _set_run_font(body_run, size=9.8, color=INK)
    return paragraph


def _add_list(
    doc: Document,
    items: list[str],
    numbered: bool = False,
) -> None:
    style_name = "List Number" if numbered else "List Bullet"
    for item in items:
        paragraph = doc.add_paragraph(style=style_name)
        run = paragraph.add_run(item)
        _set_run_font(run, size=10.2, color=INK)


def _add_table_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    _set_run_font(run, size=9.0, bold=True, color=NAVY)


def _add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths_dxa: list[int],
    header_fill: str = NAVY,
    font_size: float = 8.5,
):
    table = doc.add_table(rows=1, cols=len(headers))
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = str(header)
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = str(value)
    _set_table_geometry(table, widths_dxa)
    _repeat_header(table.rows[0])
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            if row_index == 0:
                _shade_cell(cell, header_fill)
            elif row_index % 2 == 0:
                _shade_cell(cell, TABLE_ALT)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.12
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT
                    if column_index == 0
                    else WD_ALIGN_PARAGRAPH.CENTER
                )
                for run in paragraph.runs:
                    _set_run_font(
                        run,
                        size=font_size,
                        bold=row_index == 0,
                        color=WHITE if row_index == 0 else INK,
                    )
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    return table


def _add_page_break(doc: Document) -> None:
    paragraph = doc.add_paragraph()
    paragraph.add_run().add_break(WD_BREAK.PAGE)


def _add_figure(
    doc: Document,
    image_path: Path,
    caption: str,
    width_inches: float,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    inline_shape = run.add_picture(
        str(image_path),
        width=Inches(width_inches),
    )
    inline_shape._inline.docPr.set("title", image_path.stem)
    inline_shape._inline.docPr.set("descr", caption)
    caption_paragraph = doc.add_paragraph(style="Caption")
    caption_run = caption_paragraph.add_run(caption)
    _set_run_font(
        caption_run,
        size=8.6,
        italic=True,
        color=MUTED,
    )


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _load_inputs() -> dict[str, object]:
    model_metrics = pd.read_csv(MODEL_METRICS_FILE)
    learner_metrics = pd.read_csv(LEARNER_METRICS_FILE)
    inference = pd.read_csv(INFERENCE_FILE)
    consensus = pd.read_csv(
        CONSENSUS_SCORES_FILE,
        dtype={"finance_company_id": str},
    )
    feature_metadata = json.loads(
        FEATURE_METADATA_FILE.read_text(encoding="utf-8")
    )
    result = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    fit = json.loads(FIT_MANIFEST_FILE.read_text(encoding="utf-8"))
    integrity = json.loads(
        RQ1_INTEGRITY_FILE.read_text(encoding="utf-8")
    )
    figures = json.loads(
        FIGURE_MANIFEST_FILE.read_text(encoding="utf-8")
    )
    primary = json.loads(
        PRIMARY_CONCLUSION_FILE.read_text(encoding="utf-8")
    )
    history = pd.read_csv(HISTORY_METRICS_FILE)
    return {
        "model_metrics": model_metrics,
        "learner_metrics": learner_metrics,
        "inference": inference,
        "consensus": consensus,
        "feature_metadata": feature_metadata,
        "result": result,
        "fit": fit,
        "integrity": integrity,
        "figures": figures,
        "primary": primary,
        "history": history,
    }


def build_report() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inputs = _load_inputs()
    metrics = inputs["model_metrics"].set_index("model")
    inference = inputs["inference"].set_index("comparison")
    learner = inputs["learner_metrics"]
    consensus = inputs["consensus"]
    metadata = inputs["feature_metadata"]
    result = inputs["result"]
    figures = inputs["figures"]
    history = inputs["history"]

    q_min = float(consensus["quarters_to_endpoint"].min())
    q_median = float(consensus["quarters_to_endpoint"].median())
    q_max = float(consensus["quarters_to_endpoint"].max())
    repeat_min = int(consensus["heldout_repetitions"].min())
    repeat_median = float(consensus["heldout_repetitions"].median())
    repeat_max = int(consensus["heldout_repetitions"].max())

    doc = Document()
    _configure_document(doc)
    doc.core_properties.title = (
        "RQ2 16–20Q 开发性新方法与 Model C 远期风险识别结果"
    )
    doc.core_properties.subject = (
        "当前状态跨模态早期融合、公司级配对推断与论文第五章图表"
    )
    doc.core_properties.author = "Risk Identification Project"
    doc.core_properties.keywords = (
        "RQ2; bankruptcy; distant-risk identification; multimodal; "
        "earnings calls; financial information; Model C"
    )

    # Editorial cover
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(70)
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(14)
    run = kicker.add_run("RQ2 · DEVELOPMENTAL METHOD REPORT")
    _set_run_font(run, size=10.2, bold=True, color=GOLD)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    title.add_run("16–20Q 远期风险识别：\nModel C 跨模态组合方法")
    for title_run in title.runs:
        _set_run_font(title_run, size=27, bold=True, color=NAVY)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(12)
    subtitle.add_run(
        "从单一信息源比较转向财务硬信息与电话会议文本软信息的联合增量检验"
    )
    for subtitle_run in subtitle.runs:
        _set_run_font(
            subtitle_run,
            size=13,
            bold=False,
            color=MUTED,
        )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(28)
    for text, color in (
        ("Model A ROC-AUC 0.699", NAVY),
        ("Model B ROC-AUC 0.641", CORAL),
        ("Model C ROC-AUC 0.815", TEAL),
    ):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(text)
        _set_run_font(run, size=15, bold=True, color=color)

    _add_callout(
        doc,
        "证据状态｜开发性内部验证",
        "C−A=0.117，95% CI [0.020, 0.216]；"
        "C−B=0.174，95% CI [0.082, 0.272]；IUT p=0.0106。"
        "该规格在冻结主检验之后形成，适合作为下一轮独立预注册的候选，"
        "不替代12–16Q冻结主检验的未支持结论。",
        fill=PALE_GOLD,
        accent=GOLD,
    )
    _add_body(
        doc,
        "版本：2026-07-26｜样本：93家公司（43破产、50比较）｜"
        "目标时点：距锁定事件端点18个季度",
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER

    _add_page_break(doc)

    # Executive overview
    _add_heading(doc, "执行摘要", 1)
    _add_body(
        doc,
        "本报告给出一套可独立运行的RQ2开发性新方法：在距离锁定事件"
        "端点约4–5年的16–20Q区间内，为每家公司选取最接近18Q目标点的"
        "一场电话会议；Model A仅使用15项同期财务变量，Model B仅使用"
        "29项同期电话会议文本变量，Model C将两组完全相同的变量直接拼接"
        "为44维早期融合输入。三个模型共享30组公司级外层切分、相同学习器、"
        "相同训练权重和相同共识规则。"
    )
    _add_body(
        doc,
        "更新后的RQ2研究问题是：在距离破产或锁定退出端点较远的阶段，"
        "组合模型能否通过整合财务硬信息与电话会议文本软信息，较任何单一"
        "信息源获得更强的风险区分能力，并因此提供发生在更远期的风险识别"
        "证据？“更早”在本文中指远期landmark上的识别能力，而不是已经"
        "完成首次报警时间或报警提前量的正式比较。"
    )
    _add_callout(
        doc,
        "核心发现",
        "Model C的ROC-AUC为0.815，高于Model A的0.699和Model B的"
        "0.641；两项配对差异的95%区间均完全大于0，且IUT p=0.0106。"
        "预设的最小实际增益0.03、区间下界大于0和联合显著性三项条件"
        "全部满足。",
    )
    _add_callout(
        doc,
        "必须保留的科学边界",
        "16–20Q是在查看多个开发窗口后识别的唯一支持性cell，未进行"
        "前瞻性多重比较控制；当前终点主要是Compustat退市日，不统一等于"
        "法律破产申请日；比较组主要是并购或清算退出公司。因此当前证据"
        "应表述为开发性远期风险区分，而不是确认性法律破产提前预警。",
        fill=PALE_CORAL,
        accent=CORAL,
    )

    _add_table_caption(doc, "表1　12–16Q与16–20Q的含义及证据层级")
    _add_table(
        doc,
        [
            "设计",
            "事件时间定义",
            "约合年份",
            "目标点",
            "信息范围",
            "证据状态",
        ],
        [
            [
                "冻结主检验",
                "12 < Q ≤ 16",
                "端点前3–4年",
                "14Q",
                "当前+历史",
                "未支持完整命题",
            ],
            [
                "开发性新方法",
                "16 < Q ≤ 20",
                "端点前4–5年",
                "18Q",
                "仅当前状态",
                "支持C>A且C>B",
            ],
        ],
        [1500, 1500, 1500, 1000, 1760, 2100],
    )

    _add_heading(doc, "报告结构", 2)
    _add_list(
        doc,
        [
            "第1节界定12–16Q、16–20Q以及“新方法”的准确含义。",
            "第2节提出新版RQ2、研究意义与理论机制。",
            "第3–4节冻结样本、特征、训练、集成和统计推断规则。",
            "第5节给出论文第五章可直接采用的七张实验图及逐图结论。",
            "第6–8节讨论证据边界、RQ1隔离性、复现方式与后续确认计划。",
        ],
    )

    _add_page_break(doc)

    # 1. Definitions
    _add_heading(doc, "1. 12–16Q和16–20Q分别是什么意思", 1)
    _add_body(
        doc,
        "Q不是财报季度编号，而是电话会议日距离锁定事件端点的连续季度数："
        "Q=(endpoint_date−call_date)/91.3125。面板使用左开右闭区间，"
        "因此12–16Q表示12<Q≤16，16–20Q表示16<Q≤20。"
    )
    _add_body(
        doc,
        "12–16Q约对应端点前3–4年，目标点为14Q；16–20Q约对应端点前"
        "4–5年，目标点为18Q。每家公司在一个窗口中只贡献一场电话会议，"
        "选择与目标点距离最小的会议，以防电话会议较多的公司主导估计。"
    )
    _add_callout(
        doc,
        "16–20Q样本的实际时间位置",
        f"93家公司所选landmark的实际范围为{q_min:.3f}–{q_max:.3f}Q，"
        f"中位数为{q_median:.3f}Q，和18Q目标点高度一致。",
    )

    _add_heading(doc, "1.1 16–20Q是不是新的方法论", 2)
    _add_body(
        doc,
        "可以称为“开发性新方法”，但不能把它理解为只把12–16Q窗口向前"
        "平移。新规格同时改变了两个要素：事件时间窗口从12–16Q移至16–20Q；"
        "特征范围从高维历史累积块改为低维当前状态块。"
    )
    _add_table_caption(doc, "表2　冻结主检验与开发性新方法的结构差异")
    _add_table(
        doc,
        [
            "规格",
            "窗口",
            "Model A",
            "Model B",
            "Model C",
            "主要风险",
        ],
        [
            [
                "冻结主检验",
                "12–16Q",
                "15当前+60历史",
                "29当前+48历史",
                "152维",
                "n≪p与稀疏历史",
            ],
            [
                "开发性方法",
                "16–20Q",
                "15当前",
                "29当前",
                "44维直接拼接",
                "窗口选择偏差",
            ],
        ],
        [1500, 1100, 1650, 1650, 1600, 1860],
    )
    _add_body(
        doc,
        "同一16–20Q窗口若仍使用历史块，Model A、B、C的AUC约为"
        "0.802、0.637、0.804，C几乎没有超过A。这说明当前显著结果不能"
        "归因于“累积越多信息越强”；更准确的机制是远期时点的跨模态"
        "互补与低维化：同期财务状态和同期风险表达提供不同视角，直接融合"
        "捕捉联合风险结构，同时避免稀疏历史汇总造成的估计方差。"
    )

    # 2. Research question
    _add_heading(doc, "2. 新版RQ2研究问题、假设与研究意义", 1)
    _add_heading(doc, "2.1 新的研究问题", 2)
    _add_callout(
        doc,
        "RQ2（更新版）",
        "在距离破产或锁定事件端点较远的阶段，融合财务硬信息与电话会议"
        "文本软信息的组合模型，能否较单独使用财务信息或文本信息实现更强"
        "的风险识别能力，并从而提供更早期的风险区分证据？",
    )
    _add_body(
        doc,
        "研究对象不再是Model B是否必然早于Model A，而是Model C是否"
        "对两个单模态基准都具有联合增量。这样既保留“远期风险识别”的"
        "研究目的，又把命题对准多源信息互补这一更可检验、也更符合RQ1"
        "横向结果的理论机制。"
    )

    _add_heading(doc, "2.2 可检验假设", 2)
    _add_list(
        doc,
        [
            "H2a：在16–20Q，AUC(C)−AUC(A)≥0.03，且其配对95%置信区间下界大于0。",
            "H2b：在16–20Q，AUC(C)−AUC(B)≥0.03，且其配对95%置信区间下界大于0。",
            "H2joint：两项单侧配对置换检验构成的intersection–union检验满足max[p(C−A),p(C−B)]<0.05。",
        ],
    )

    _add_heading(doc, "2.3 理论意义", 2)
    _add_body(
        doc,
        "财务变量属于相对标准化、可验证的硬信息，反映已经实现的盈利、"
        "流动性、杠杆、市场价值和宏观资金成本；电话会议文本属于更具"
        "前瞻性和语境性的软信息，能够呈现不确定性、法律风险、经营约束、"
        "外部冲击以及分析师与管理层之间的信息差。电话会议的管理层陈述和"
        "分析师问答具有增量信息含量（Matsumoto et al., 2011），金融语境"
        "专用文本测量能够减少通用词典误分类（Loughran & McDonald, 2011）。"
    )
    _add_body(
        doc,
        "因此，Model C的理论价值不是简单增加变量数量，而是在同一时点"
        "共同观察“已经体现在财务数据中的风险状态”和“尚未完全反映于报表"
        "的前瞻风险表达”。已有研究发现，电话会议文本变量能够在财务变量"
        "之外改善破产预测，且较长期预测中的增量更突出（Hao et al., 2025）；"
        "混合使用硬信息、软信息和市场信息也可提高违约预测能力"
        "（Filomeni et al., 2024）。"
    )

    _add_heading(doc, "2.4 方法与实践意义", 2)
    _add_list(
        doc,
        [
            "把RQ1的同期互补性发现扩展到事件时间维度，形成RQ1→RQ2的逻辑连续性。",
            "在约4–5年前的landmark检验联合信号，为债权人、审计师和监管者提供更长干预窗口。",
            "以完全对称的A/B/C设计排除Model C因使用不同切分、学习器或调参预算而获得机械优势。",
            "用IUT要求C同时超过A和B，避免只选择较弱基准形成表面显著性。",
        ],
    )

    _add_page_break(doc)

    # 3. Data and features
    _add_heading(doc, "3. 样本、事件时间与信息集合", 1)
    _add_heading(doc, "3.1 样本与landmark选择", 2)
    _add_body(
        doc,
        "16–20Q样本包含93家公司，其中43家标记为bankruptcy、50家为"
        "comparison。每个公司—窗口只有一个landmark，避免频繁召开电话"
        "会议的公司获得更高权重。该样本与12–16Q样本重叠82家公司，因此"
        "两个窗口的AUC不能直接解释为完全相同公司随时间变化的因果趋势。"
    )
    _add_body(
        doc,
        "终点日期沿用锁定的RQ1数据契约。当前77个bankruptcy endpoint中，"
        "71个来自Compustat delisting date，6个来自旧版fallback；它们尚未"
        "统一核验为法律破产申请日。comparison组主要由并购、清算等退出"
        "构成，缺少持续经营健康公司。论文中必须据此限制外推。"
    )

    _add_heading(doc, "3.2 Model A：15项当前财务信息", 2)
    _add_body(
        doc,
        "Model A使用电话会议时点可得的15项财务和市场变量，不使用历史"
        "rolling mean、delta、slope或expanding mean。价格和利率采用"
        "电话会议日之前最近观测；报表与比率遵守期末日后90天披露滞后。"
    )
    _add_table_caption(doc, "表3　Model A当前财务特征")
    finance_labels = {
        "firm_return_1y": "公司一年收益率",
        "market_dd_proxy": "市场违约距离代理",
        "book_dd_proxy": "账面违约距离代理",
        "market_dd_available": "市场DD可得性指示",
        "market_equity_m": "市场权益价值",
        "roa": "资产收益率",
        "current_ratio": "流动比率",
        "quick_ratio": "速动比率",
        "cfo_current_liabilities": "经营现金流/流动负债",
        "free_cash_flow_margin": "自由现金流利润率",
        "total_debt_total_assets_pct": "总债务/总资产",
        "total_debt_equity_pct": "总债务/权益",
        "lt_debt_total_assets": "长期债务/总资产",
        "price_book": "市净率",
        "tb3ms_decimal": "三个月国库券利率",
    }
    finance_rows = [
        [str(index), name, finance_labels.get(name, name)]
        for index, name in enumerate(
            metadata["financial_current_features"],
            start=1,
        )
    ]
    _add_table(
        doc,
        ["序号", "代码字段", "经济含义"],
        finance_rows,
        [700, 3900, 4760],
        header_fill=NAVY,
        font_size=8.2,
    )

    _add_heading(doc, "3.3 Model B：29项当前文本信息", 2)
    _add_body(
        doc,
        "Model B只使用所选电话会议本身的文本信息，不使用此前电话会议"
        "的历史汇总。底层句子分数来自冻结的RQ1 sentence-level模型，"
        "RQ2不重新训练RQ1文本模型。29项变量分为文档规模与风险显著性、"
        "LLM风险概率分布、semantic-closeness分布、四类风险主题、"
        "分析师/管理层风险水平及双方差异。"
    )
    text_groups = [
        [
            "文档与显著性",
            "3",
            "句子量、风险显著句占比、平均显著性",
        ],
        [
            "LLM风险分布",
            "5",
            "均值、标准差、P90、最大值、高风险占比",
        ],
        [
            "语义接近度分布",
            "5",
            "均值、标准差、P90、最大值、正风险占比",
        ],
        [
            "风险主题",
            "8",
            "LLM与FinBERT的uncertainty/legal/constraint/external均值",
        ],
        [
            "角色信息",
            "6",
            "分析师与管理层的LLM/semantic-closeness水平与高风险占比",
        ],
        [
            "角色差异",
            "2",
            "分析师−管理层的LLM与semantic-closeness差值",
        ],
    ]
    _add_table_caption(doc, "表4　Model B文本特征结构")
    _add_table(
        doc,
        ["特征组", "数量", "内容"],
        text_groups,
        [2100, 900, 6360],
        header_fill=CORAL,
        font_size=8.4,
    )

    _add_heading(doc, "3.4 Model C：44维当前状态早期融合", 2)
    _add_body(
        doc,
        "Model C是15项Model A特征与29项Model B特征的直接拼接。"
        "它没有专属变量、额外标签、不同时间窗口或更有利的外层切分。"
        "因此C相对A的增量可以解释为加入文本信息后的联合收益，C相对B"
        "的增量可以解释为加入财务信息后的联合收益。"
    )
    _add_callout(
        doc,
        "信息公平性约束",
        "所有输入必须在电话会议landmark时点已经可得；禁止任何"
        "finance_history__或text_history__字段进入当前状态规格；"
        "Model C的44维必须恰好等于A的15维与B的29维之和。",
        fill=PALE_BLUE,
        accent=NAVY,
    )

    # 4. Estimation
    _add_heading(doc, "4. 训练、集成与统计推断框架", 1)
    _add_heading(doc, "4.1 30组公司级外层验证", 2)
    _add_body(
        doc,
        "方法复用RQ1的30组公司级train/validation切分。每家公司在任一"
        "split中只能位于训练集或验证集，不允许公司级泄漏。映射到16–20Q"
        "可用样本后，每个split实际训练69–79家公司、验证14–24家公司。"
        f"每家公司获得{repeat_min}–{repeat_max}次held-out预测，"
        f"中位数为{repeat_median:.0f}次。"
    )
    _add_body(
        doc,
        "缺失值中位数填补仅在训练子集拟合；Logistic的标准化也仅在训练"
        "子集拟合；LightGBM和XGBoost使用填补后的原始尺度。类别权重采用"
        "balanced sample weights，并标准化为均值1。"
    )

    _add_heading(doc, "4.2 对称学习器", 2)
    _add_table_caption(doc, "表5　固定学习器与超参数")
    _add_table(
        doc,
        ["学习器", "核心超参数", "适用输入", "随机性控制"],
        [
            [
                "L2 Logistic",
                "C=0.5；liblinear；max_iter=3000",
                "中位数填补+标准化",
                "固定split/model/learner seed",
            ],
            [
                "LightGBM",
                "120 trees；lr=.04；depth=3；leaves=7",
                "中位数填补原尺度",
                "n_jobs=1；固定seed",
            ],
            [
                "XGBoost",
                "120 trees；lr=.04；depth=2；min_child_weight=3",
                "中位数填补原尺度",
                "n_jobs=1；固定seed",
            ],
        ],
        [1700, 3440, 2180, 2040],
    )

    _add_heading(doc, "4.3 公司共识分数", 2)
    _add_list(
        doc,
        [
            "第一步：对每个Model–learner–company，平均其重复held-out预测概率。",
            "第二步：在16–20Q的同一Model与learner内部，将平均概率转为百分位风险排名。",
            "第三步：对Logistic、LightGBM和XGBoost的三个风险百分位进行等权平均。",
        ],
        numbered=True,
    )
    _add_body(
        doc,
        "最终ROC-AUC来自这个公司级共识分数，而不是三个学习器AUC的"
        "简单算术平均。百分位化降低了不同学习器概率刻度不一致造成的影响，"
        "等权规则又避免用验证标签学习对Model C更有利的集成权重。"
    )

    _add_heading(doc, "4.4 推断与联合判定", 2)
    _add_body(
        doc,
        "置信区间使用20,000次结局分层、公司配对bootstrap：分别在43家"
        "bankruptcy和50家comparison公司中有放回抽样，同时保留同一公司"
        "A/B/C分数之间的配对关系。95%区间取AUC差异分布的2.5%与97.5%"
        "分位数。"
    )
    _add_body(
        doc,
        "p值使用20,000次公司级配对score-swap单侧置换检验。对每家公司"
        "随机交换Model C与比较模型的两个分数，在零假设下形成AUC差异分布。"
        "联合命题采用intersection–union test（IUT），其p值为"
        "max[p(C−A),p(C−B)]。只有两项差异均≥0.03、两项95%区间下界均"
        "大于0且IUT p<0.05，才判为支持。"
    )
    _add_callout(
        doc,
        "为什么A与B不需要互相显著不同",
        "RQ2的目标是证明组合信息相对每一个单一信息源都有增量，而不是"
        "要求文本与财务互为等价或要求B>A。A/B之间的大小不进入联合判定。",
        fill=PALE_GOLD,
        accent=GOLD,
    )

    _add_page_break(doc)

    # 5. Results and figures
    _add_heading(doc, "5. RQ2实验结果与论文第五章图表", 1)
    _add_table_caption(doc, "表6　16–20Q公司共识模型表现")
    performance_rows = []
    display_names = {
        "Model_A": "Model A（财务）",
        "Model_B": "Model B（文本）",
        "Model_C": "Model C（组合）",
    }
    for model in ("Model_A", "Model_B", "Model_C"):
        performance_rows.append([
            display_names[model],
            str(int(metrics.loc[model, "companies"])),
            str(int(metrics.loc[model, "bankruptcy_companies"])),
            _fmt(metrics.loc[model, "roc_auc"], 6),
            _fmt(metrics.loc[model, "pr_auc"], 6),
        ])
    _add_table(
        doc,
        ["模型", "公司", "破产", "ROC-AUC", "PR-AUC"],
        performance_rows,
        [2700, 1300, 1300, 2030, 2030],
        header_fill=TEAL,
    )

    _add_table_caption(doc, "表7　Model C配对增量与联合显著性")
    inference_rows = []
    for comparison in ("Model_C-Model_A", "Model_C-Model_B"):
        row = inference.loc[comparison]
        p_value = float(row["one_sided_p"])
        inference_rows.append([
            comparison.replace("Model_", ""),
            _fmt(row["auc_difference"], 6),
            (
                f"[{_fmt(row['ci95_low'], 6)}, "
                f"{_fmt(row['ci95_high'], 6)}]"
            ),
            "<0.001" if p_value < 0.001 else _fmt(p_value, 6),
            "通过",
        ])
    _add_table(
        doc,
        ["比较", "AUC差异", "配对95% CI", "单侧p", "判定"],
        inference_rows,
        [1800, 1700, 2500, 1600, 1760],
        header_fill=TEAL,
    )
    _add_callout(
        doc,
        "联合结论",
        "Model C同时超过Model A和Model B；最小AUC增益为0.117，"
        "IUT p=0.010599。该cell满足开发性方法冻结的全部成功条件。",
    )
    _add_heading(doc, "图表阅读路线", 2)
    _add_list(
        doc,
        [
            "先看图1确认16–20Q的事件时间含义、18Q目标点与样本覆盖；",
            "再用图2–图5判断总体区分力、配对增量及学习器层面的方向一致性；",
            "最后用图6–图7检查窗口局部性与类别检索表现，界定结论的可推广范围。",
        ],
    )
    _add_body(
        doc,
        "论文中的核心证据链不是“C的点估计最高”这一单项事实，而是："
        "C>A与C>B同时达到预设实际增益门槛、两组配对区间下界均大于零，"
        "且联合交集检验通过；其他图形用于解释、稳健性检查与边界披露。",
    )

    figure_sections = [
        {
            "heading": "5.1 图1：事件时间设计与样本覆盖",
            "file": "figure_01_event_time_design.png",
            "width": 6.35,
            "caption": (
                "图1　事件时间landmark及各稳定窗口的公司覆盖。"
                "括号内为bankruptcy/comparison公司数；18Q目标点和"
                "16–20Q开发窗口以高亮显示。"
            ),
            "description": (
                "该图把Q解释为距锁定端点的连续季度数，并呈现每个四季度"
                "窗口的可用样本。16–20Q拥有93家公司（43/50），实际覆盖"
                "足以执行公司级横向比较。"
            ),
            "conclusion": (
                "开发性结论定位在约4–5年前；它比12–16Q更远离端点，"
                "但仍是固定landmark的横截面区分，而不是首次报警时间。"
            ),
        },
        {
            "heading": "5.2 图2：A/B/C模型AUC与不确定性",
            "file": "figure_02_model_auc_forest.png",
            "width": 6.35,
            "caption": (
                "图2　Model A、B、C的ROC-AUC与20,000次结局分层、"
                "公司配对bootstrap 95%置信区间。"
            ),
            "description": (
                "Model C的点估计0.815高于A的0.699和B的0.641。单个"
                "模型区间用于展示估计不确定性；模型间是否显著不同仍以"
                "配对差异区间和置换检验为准。"
            ),
            "conclusion": (
                "组合信息在远期landmark上具有最强总体区分力；"
                "不能仅凭三个单独区间是否重叠判断差异显著性。"
            ),
        },
        {
            "heading": "5.3 图3：Model C的配对增量",
            "file": "figure_03_incremental_auc_forest.png",
            "width": 6.35,
            "caption": (
                "图3　C−A与C−B的配对AUC差异、95%置信区间、单侧"
                "score-swap置换p值及0.03最小实际增益门槛。"
            ),
            "description": (
                "C−A=0.117，95% CI [0.020,0.216]，p=0.0106；"
                "C−B=0.174，95% CI [0.082,0.272]，p<0.001。两项"
                "差异均位于零右侧且超过0.03门槛。"
            ),
            "conclusion": (
                "Model C的优势不是只针对较弱的Model B；它同时相对财务"
                "基准和文本基准获得具有实际量级且统计显著的增益。"
            ),
        },
        {
            "heading": "5.4 图4：ROC曲线",
            "file": "figure_04_roc_curves.png",
            "width": 5.15,
            "caption": (
                "图4　16–20Q公司共识分数的ROC曲线。对角线为随机基准。"
            ),
            "description": (
                "Model C曲线在大部分假阳性率范围内位于A与B上方，"
                "表明其优势不是由单一阈值附近的偶然波动驱动。"
            ),
            "conclusion": (
                "组合模型在阈值无关的排序意义上更有效；具体运营阈值仍需"
                "在更大的独立校准样本中确定。"
            ),
        },
        {
            "heading": "5.5 图5：学习器层面的稳健性",
            "file": "figure_05_learner_robustness.png",
            "width": 6.20,
            "caption": (
                "图5　Logistic、LightGBM和XGBoost内部的Model A/B/C "
                "held-out ROC-AUC及Model C增量。"
            ),
            "description": (
                "Logistic中A/B/C为0.503/0.660/0.741；LightGBM为"
                "0.766/0.652/0.835；XGBoost为0.719/0.662/0.805。"
                "三个学习器内部均满足C>A且C>B。"
            ),
            "conclusion": (
                "组合优势并非由某一个单独算法垄断；线性与两种树模型均"
                "提供同方向证据，这支持等权学习器共识的稳健性。"
            ),
        },
        {
            "heading": "5.6 图6：不同事件时间窗口的开发性轮廓",
            "file": "figure_06_horizon_profile.png",
            "width": 6.35,
            "caption": (
                "图6　当前状态规格在稳定事件时间窗口上的ROC-AUC轮廓。"
                "16–20Q开发性候选以阴影标识。"
            ),
            "description": (
                "Model C并非在所有窗口都超过Model A：4–8Q和8–12Q中"
                "A略高于C；12–16Q中C略高；16–20Q出现最明显的C优势；"
                "20–24Q优势缩小。"
            ),
            "conclusion": (
                "优势具有窗口局部性。该图是防止选择性报告的重要证据，"
                "也是为什么16–20Q只能视为开发性候选而不能追溯性宣称为"
                "预注册主检验。"
            ),
        },
        {
            "heading": "5.7 图7：Precision–Recall结果",
            "file": "figure_07_precision_recall_curves.png",
            "width": 5.30,
            "caption": (
                "图7　16–20Q公司共识分数的precision–recall曲线；"
                "虚线为样本bankruptcy比例0.462。"
            ),
            "description": (
                "PR-AUC分别为A=0.650、B=0.733、C=0.805。Model B在"
                "PR-AUC上高于A，显示文本模型虽然整体排序AUC较低，却在"
                "正类检索中包含不同于财务模型的有用信号。"
            ),
            "conclusion": (
                "Model C在ROC-AUC与PR-AUC上均为最高；A/B在两个指标上"
                "的相对排序变化进一步支持两种信息源具有互补而非完全重复"
                "的风险信号。"
            ),
        },
    ]

    for index, spec in enumerate(figure_sections):
        _add_page_break(doc)
        _add_heading(doc, spec["heading"], 2)
        _add_figure(
            doc,
            FIGURES_DIR / spec["file"],
            spec["caption"],
            spec["width"],
        )
        _add_body(
            doc,
            f"图形说明：{spec['description']}",
            bold_prefix="图形说明：",
        )
        _add_callout(
            doc,
            "本图结论",
            spec["conclusion"],
            fill=PALE_BLUE,
            accent=NAVY,
        )

    _add_page_break(doc)

    # 6. Interpretation
    _add_heading(doc, "6. 如何解释结果及其与12–16Q主检验的关系", 1)
    primary_history = history.loc[
        history["event_time_band"].astype(str).eq("12-16")
        & history["feature_set"].isin(
            ["Model_A", "Model_B", "Model_C"]
        )
    ].set_index("feature_set")
    same_window_history = history.loc[
        history["event_time_band"].astype(str).eq("16-20")
        & history["feature_set"].isin(
            ["Model_A", "Model_B", "Model_C"]
        )
    ].set_index("feature_set")
    _add_table_caption(doc, "表8　主检验、同窗口历史块与开发性新方法")
    _add_table(
        doc,
        ["规格", "A AUC", "B AUC", "C AUC", "C−A", "解释"],
        [
            [
                "12–16Q历史块主检验",
                _fmt(primary_history.loc["Model_A", "roc_auc"]),
                _fmt(primary_history.loc["Model_B", "roc_auc"]),
                _fmt(primary_history.loc["Model_C", "roc_auc"]),
                _fmt(
                    primary_history.loc["Model_C", "roc_auc"]
                    - primary_history.loc["Model_A", "roc_auc"]
                ),
                "冻结联合命题未通过",
            ],
            [
                "16–20Q历史块",
                _fmt(same_window_history.loc["Model_A", "roc_auc"]),
                _fmt(same_window_history.loc["Model_B", "roc_auc"]),
                _fmt(same_window_history.loc["Model_C", "roc_auc"]),
                _fmt(
                    same_window_history.loc["Model_C", "roc_auc"]
                    - same_window_history.loc["Model_A", "roc_auc"]
                ),
                "高维历史未带来C增量",
            ],
            [
                "16–20Q当前状态",
                _fmt(metrics.loc["Model_A", "roc_auc"]),
                _fmt(metrics.loc["Model_B", "roc_auc"]),
                _fmt(metrics.loc["Model_C", "roc_auc"]),
                _fmt(
                    metrics.loc["Model_C", "roc_auc"]
                    - metrics.loc["Model_A", "roc_auc"]
                ),
                "低维融合开发性支持",
            ],
        ],
        [2200, 1100, 1100, 1100, 1100, 2760],
    )
    _add_body(
        doc,
        "冻结主检验和开发性新方法回答的是相关但不同的规格问题。前者"
        "检验12–16Q的历史累积信息块；后者检验16–20Q的当前状态低维融合。"
        "由于窗口、特征维度和样本均有变化，不能把两者的AUC差异简单解释为"
        "时间移动造成的因果提升。"
    )
    _add_body(
        doc,
        "最稳妥的论文表述是：冻结主检验没有支持Model C对A/B的完整"
        "联合优势；后续开发分析识别出一个有理论基础且可明确冻结的"
        "16–20Q当前状态融合规格，该规格在当前样本中支持Model C优势，"
        "并将作为独立复现的预注册候选。"
    )

    _add_heading(doc, "6.1 “更强”与“更早”的准确含义", 2)
    _add_list(
        doc,
        [
            "更强：Model C在同一16–20Q样本上的ROC-AUC同时高于A和B，并通过配对联合检验。",
            "更早：该区分能力已在距锁定端点约4–5年的landmark出现。",
            "尚未证明：Model C首次越过运营阈值的时间显著早于A/B，或相对法律破产申请日具有确定的提前量。",
        ],
    )

    # 7. Validity and RQ1
    _add_heading(doc, "7. 内部效度、RQ1隔离与局限", 1)
    _add_heading(doc, "7.1 为什么没有影响RQ1结论和出图", 2)
    _add_body(
        doc,
        "新的16–20Q包仅读取冻结的landmark面板、RQ1 sentence scores和"
        "RQ1的30组公司切分；它不会调用RQ1训练程序，不会重训RQ1模型，"
        "也不会写入RQ1结果或图件目录。全部新输出严格位于"
        "long_horizon_comparsion/output/developmental_16_20q与"
        "figures_output/developmental_16_20q。"
    )
    _add_callout(
        doc,
        "RQ1完整性核验",
        "管线在运行前后对finance_identification、identification、"
        "combine_identification、compare_prediction、关键RQ1输入、"
        "21张正式RQ1图件及三份RQ1报告执行SHA-256、字节数与mtime"
        "比较；结果为PASS，未发现任何RQ1资产变化。",
    )

    _add_heading(doc, "7.2 主要局限", 2)
    _add_list(
        doc,
        [
            "开发窗口是在查看多个敏感性窗口后选出，未对窗口搜索进行前瞻性多重比较控制。",
            "bootstrap对固定共识分数进行公司抽样，未完整纳入重新训练引起的模型不确定性。",
            "远期文本覆盖不均衡，且控制组并非持续健康公司。",
            "终点主要是退市日期，不能直接等同于法律破产申请日期。",
            "16–20Q与12–16Q样本并不完全相同，不能将横向AUC直接解释为同一公司的时间路径。",
            "当前结果来自内部重复held-out验证，仍需独立公司或后续时间段复现。",
        ],
    )

    _add_heading(doc, "7.3 确认性复现方案", 2)
    _add_list(
        doc,
        [
            "在查看新样本标签前冻结16<Q≤20、18Q目标点和一公司一landmark规则。",
            "冻结15/29/44维current-only特征及所有学习器超参数。",
            "冻结30组公司级切分生成规则、等权百分位共识和IUT判定。",
            "预先声明唯一主窗口为16–20Q；其他窗口只作次要稳健性分析。",
            "优先补充法律破产申请日和持续经营健康对照；对事件终点进行人工核验。",
            "只有独立样本同时通过两项增益、两项CI和IUT，才将开发性结论升级为确认性结论。",
        ],
        numbered=True,
    )

    # 8. Reproducibility
    _add_heading(doc, "8. 完整代码、输出与复现", 1)
    _add_body(
        doc,
        "独立代码包位于long_horizon_comparsion/developmental_16_20q。"
        "入口会验证输入哈希、缓存有效性、样本规模、特征数量、公司泄漏、"
        "结果精确值、图像分辨率和RQ1完整性。强制重跑使用："
    )
    command = doc.add_paragraph()
    command.paragraph_format.left_indent = Inches(0.25)
    command.paragraph_format.right_indent = Inches(0.25)
    command.paragraph_format.space_before = Pt(4)
    command.paragraph_format.space_after = Pt(8)
    _paragraph_shading(command, "F1F3F4")
    run = command.add_run("C:\\Users\\Owner\\anaconda3\\python.exe")
    run.add_break()
    run.add_text(
        "-m long_horizon_comparsion.developmental_16_20q.run_pipeline"
    )
    run.add_break()
    run.add_text("--rebuild-models")
    _set_run_font(
        run,
        size=8.5,
        color=INK,
        ascii_font="Consolas",
        east_asia_font="Microsoft YaHei",
    )

    code_rows = [
        [
            "__init__.py",
            "包版本与RQ1只读边界说明",
        ],
        [
            "config.py",
            "冻结窗口、特征数、判定阈值、路径与期望结果",
        ],
        [
            "experiment.py",
            "样本审计、30-split训练、公司共识与运行manifest",
        ],
        [
            "inference.py",
            "20,000次配对bootstrap、score-swap置换与IUT",
        ],
        [
            "figures.py",
            "七张600-dpi PNG与矢量PDF期刊图",
        ],
        [
            "integrity.py",
            "RQ1代码、结果、图件、输入与报告的前后哈希保护",
        ],
        [
            "verify.py",
            "精确指标、图件、泄漏与完整性验收",
        ],
        [
            "run_pipeline.py",
            "端到端一键入口",
        ],
        [
            "build_report.py",
            "本报告的可复现生成器",
        ],
    ]
    _add_table_caption(doc, "表9　独立16–20Q代码包")
    _add_table(
        doc,
        ["代码文件", "职责"],
        code_rows,
        [2800, 6560],
        header_fill=NAVY,
        font_size=8.5,
    )

    _add_body(
        doc,
        "核心输出包括5085行重复held-out预测、93家公司级共识分数、"
        "模型与学习器表现表、配对推断表、20,000次bootstrap draws、"
        "运行环境与输入哈希manifest、RQ1完整性报告，以及七组PNG/PDF"
        "图件。最终acceptance test状态为PASS。"
    )

    # 9. Chapter 5 wording
    _add_heading(doc, "9. 论文第五章建议写法", 1)
    _add_heading(doc, "9.1 研究问题表述", 2)
    _add_callout(
        doc,
        "可直接使用的学术表述",
        "RQ2 investigates whether, at a distant pre-failure landmark, "
        "a multimodal model integrating contemporaneously available "
        "financial and earnings-call textual information provides stronger "
        "risk discrimination than either information source in isolation.",
        fill=PALE_BLUE,
        accent=NAVY,
    )
    _add_body(
        doc,
        "中文可写为：RQ2考察在距离破产或锁定退出端点较远的阶段，"
        "整合同期财务信息与电话会议文本信息的多模态模型，能否较任何"
        "单一信息源提供更强的风险区分能力。"
    )

    _add_heading(doc, "9.2 结果段落建议", 2)
    _add_callout(
        doc,
        "可直接使用的结果段落",
        "在距锁定事件端点16–20个季度的开发性landmark样本中，"
        "Model C取得0.815的ROC-AUC，高于Model A的0.699和Model B的"
        "0.641。公司配对推断表明，C−A为0.117（95% CI [0.020, 0.216]；"
        "单侧p=0.0106），C−B为0.174（95% CI [0.082, 0.272]；"
        "p<0.001），联合IUT p=0.0106。三个组成学习器均显示C>A且C>B。"
        "这些结果与财务硬信息和电话会议文本软信息在远期风险识别中的"
        "互补性一致。由于该窗口是在冻结主检验之后识别，结果应被视为"
        "开发性内部验证，并需在独立预注册样本中确认。",
    )

    _add_heading(doc, "9.3 不建议使用的表述", 2)
    _add_list(
        doc,
        [
            "“RQ2主假设已被最终证实”——当前冻结主检验并未通过。",
            "“历史信息积累导致Model C显著提升”——显著规格实际使用current-only特征。",
            "“Model C比A/B提前若干年报警”——尚未比较首次越阈时间。",
            "“终点就是法律破产申请日”——当前主要是Compustat退市日。",
            "“16–20Q在所有时间窗口上都最优”——优势具有窗口局部性。",
        ],
    )

    # Appendix
    _add_page_break(doc)
    _add_heading(doc, "附录A　Model B的29项完整字段", 1)
    text_rows = [
        [str(index), name]
        for index, name in enumerate(
            metadata["text_current_features"],
            start=1,
        )
    ]
    _add_table(
        doc,
        ["序号", "文本特征字段"],
        text_rows,
        [900, 8460],
        header_fill=CORAL,
        font_size=8.2,
    )

    _add_heading(doc, "附录B　关键结果校验值", 1)
    _add_table(
        doc,
        ["项目", "冻结值"],
        [
            ["样本", "93（43 bankruptcy / 50 comparison）"],
            ["Model A ROC-AUC / PR-AUC", "0.698604651 / 0.650465508"],
            ["Model B ROC-AUC / PR-AUC", "0.641162791 / 0.732663175"],
            ["Model C ROC-AUC / PR-AUC", "0.815348837 / 0.804574707"],
            ["C−A", "0.116744186；CI [0.020000000, 0.216046512]"],
            ["C−B", "0.174186047；CI [0.082325581, 0.272325581]"],
            ["IUT p", "0.010599470"],
            ["模型预测行数", "5,085"],
            ["RQ1完整性", "PASS / unchanged"],
        ],
        [3400, 5960],
        header_fill=TEAL,
        font_size=8.5,
    )

    _add_heading(doc, "参考文献", 1)
    references = [
        (
            "Breiman, L. (1996). Stacked regressions. Machine Learning, "
            "24, 49–64. https://doi.org/10.1023/A:1018046112532"
        ),
        (
            "Filomeni, S., Bose, U., Megaritis, A., & Triantafyllou, A. "
            "(2024). Can market information outperform hard and soft "
            "information in predicting corporate defaults? International "
            "Journal of Finance & Economics, 29(3), 3567–3592. "
            "https://doi.org/10.1002/ijfe.2840"
        ),
        (
            "Hao, Y., Chen, T.-K., & Lin, Y.-C. (2025). Bankruptcy "
            "prediction using the text-based communicative value of earnings "
            "call transcripts. Review of Quantitative Finance and Accounting. "
            "https://doi.org/10.1007/s11156-025-01465-7"
        ),
        (
            "Loughran, T., & McDonald, B. (2011). When is a liability not a "
            "liability? Textual analysis, dictionaries, and 10-Ks. Journal "
            "of Finance, 66(1), 35–65. "
            "https://doi.org/10.1111/j.1540-6261.2010.01625.x"
        ),
        (
            "Mai, F., Tian, S., Lee, C., & Ma, L. (2019). Deep learning "
            "models for bankruptcy prediction using textual disclosures. "
            "European Journal of Operational Research, 274(2), 743–758. "
            "https://doi.org/10.1016/j.ejor.2018.10.024"
        ),
        (
            "Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes "
            "conference calls useful? The information content of managers’ "
            "presentations and analysts’ discussion sessions. The Accounting "
            "Review, 86(4), 1383–1414. "
            "https://doi.org/10.2308/accr-10034"
        ),
    ]
    for reference in references:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        paragraph.paragraph_format.space_after = Pt(5)
        paragraph.paragraph_format.line_spacing = 1.15
        run = paragraph.add_run(reference)
        _set_run_font(run, size=8.8, color=INK)

    doc.save(REPORT_FILE)
    manifest = {
        "report": str(REPORT_FILE),
        "report_sha256": sha256_file(REPORT_FILE),
        "preset": "narrative_proposal",
        "named_overrides": {
            "body_font": "Microsoft YaHei/Aptos",
            "body_size_pt": 10.5,
            "body_line_spacing": 1.25,
            "page_size": "US Letter",
            "figure_style": "journal editorial, 600-dpi PNG + vector PDF",
        },
        "figures_embedded": len(figures),
        "inputs": {
            "model_metrics_sha256": sha256_file(MODEL_METRICS_FILE),
            "learner_metrics_sha256": sha256_file(
                LEARNER_METRICS_FILE
            ),
            "inference_sha256": sha256_file(INFERENCE_FILE),
            "consensus_sha256": sha256_file(CONSENSUS_SCORES_FILE),
            "result_sha256": sha256_file(RESULT_FILE),
            "fit_manifest_sha256": sha256_file(FIT_MANIFEST_FILE),
            "rq1_integrity_sha256": sha256_file(RQ1_INTEGRITY_FILE),
            "figure_manifest_sha256": sha256_file(
                FIGURE_MANIFEST_FILE
            ),
        },
        "developmental_guardrail": result["confirmatory_status"],
    }
    REPORT_BUILD_MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return REPORT_FILE


def main() -> None:
    report = build_report()
    print(report)


if __name__ == "__main__":
    main()
