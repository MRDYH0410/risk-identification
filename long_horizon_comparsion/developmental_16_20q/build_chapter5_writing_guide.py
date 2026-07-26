"""Build the paragraph-level Chinese Chapter 5 RQ2 writing guide."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_LINE_SPACING,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from .build_report import (
    BORDER,
    CORAL,
    FIGURES_DIR,
    GOLD,
    INK,
    MUTED,
    NAVY,
    PALE_BLUE,
    PALE_CORAL,
    PALE_GOLD,
    PALE_TEAL,
    TABLE_ALT,
    TEAL,
    USABLE_WIDTH_DXA,
    WHITE,
    _add_figure,
    _add_heading,
    _add_page_break,
    _configure_document,
    _paragraph_border_left,
    _paragraph_shading,
    _prevent_row_split,
    _repeat_header,
    _set_run_font,
    _set_table_geometry,
    _shade_cell,
)
from .config import (
    FIGURE_MANIFEST_FILE,
    FIT_MANIFEST_FILE,
    INFERENCE_FILE,
    LEARNER_METRICS_FILE,
    MODEL_METRICS_FILE,
    RESULT_FILE,
    RQ1_INTEGRITY_FILE,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_ROOT = PROJECT_ROOT.parent / "document"
REPORT_DIR = DOCUMENT_ROOT / "codex third round"
SOURCE_REPORT = (
    REPORT_DIR
    / "RQ2_16_20Q_Developmental_Method_and_Results_Full_CN_20260726.docx"
)
OUTPUT_FILE = (
    REPORT_DIR
    / "RQ2_Chapter5_Writing_Guide_MS_UTD_Style_CN_20260726.docx"
)
MANIFEST_FILE = (
    REPORT_DIR
    / "RQ2_Chapter5_Writing_Guide_Build_Manifest_20260726.json"
)

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
GUIDE_GOLD = "9A7000"
FUNCTION_FILL = "FFF2CC"
OBJECTIVE_FILL = "E7F3F1"
COPY_FILL = "EEF3F8"
WARNING_FILL = "FCEDE8"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _set_run_shading(run, fill: str) -> None:
    r_pr = run._r.get_or_add_rPr()
    shading = r_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        r_pr.append(shading)
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:fill"), fill)


def _configure_guide(doc: Document) -> None:
    """Resolve compact_reference_guide with named CJK/editorial overrides."""
    _configure_document(doc)
    section = doc.sections[0]

    normal = doc.styles["Normal"]
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.25

    heading_specs = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, DARK_BLUE, 10, 5),
    }
    for name, (size, color, before, after) in heading_specs.items():
        style = doc.styles[name]
        style.font.size = Pt(size)
        style.font.color.rgb = __import__(
            "docx.shared", fromlist=["RGBColor"]
        ).RGBColor.from_string(color)
        style.font.bold = True
        style.font.italic = False
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25

    header = section.header
    paragraph = header.paragraphs[0]
    paragraph.clear()
    paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.5))
    left = paragraph.add_run("CHAPTER 5 · RQ2 WRITING PLAYBOOK")
    _set_run_font(left, size=7.8, bold=True, color=TEAL)
    right = paragraph.add_run("\tMS/UTD-STYLE EMPIRICAL NARRATIVE")
    _set_run_font(right, size=7.8, bold=True, color=MUTED)

    footer = section.footer
    paragraph = footer.paragraphs[0]
    if paragraph.runs:
        paragraph.runs[0].text = (
            "Risk-identification · Chapter 5 writing guide · 2026-07-26"
        )

    first_footer = section.first_page_footer
    first_footer.paragraphs[0].clear()
    first_footer.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = first_footer.paragraphs[0].add_run(
        "Writing guide · developmental evidence · 2026-07-26"
    )
    _set_run_font(run, size=8.2, color=MUTED)


def _add_plain_title(
    doc: Document,
    text: str,
    size: float,
    color: str,
    after: float,
    bold: bool = True,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(after)
    run = paragraph.add_run(text)
    _set_run_font(run, size=size, color=color, bold=bold)


def _add_section_brief(
    doc: Document,
    objective: str,
    logic: str,
    evidence: str | None = None,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.10)
    paragraph.paragraph_format.right_indent = Inches(0.05)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(9)
    paragraph.paragraph_format.line_spacing = 1.18
    paragraph.paragraph_format.keep_together = True
    _paragraph_shading(paragraph, OBJECTIVE_FILL)
    _paragraph_border_left(paragraph, TEAL, size=20)

    title = paragraph.add_run("本节写作目标与逻辑\n")
    _set_run_font(title, size=10.3, bold=True, color=TEAL)
    objective_run = paragraph.add_run(f"目标：{objective}\n")
    _set_run_font(objective_run, size=9.8, bold=True, color=INK)
    logic_run = paragraph.add_run(f"逻辑链：{logic}")
    _set_run_font(logic_run, size=9.8, color=INK)
    if evidence:
        evidence_run = paragraph.add_run(f"\n核心证据：{evidence}")
        _set_run_font(evidence_run, size=9.5, color=MUTED)


def _add_note(
    doc: Document,
    title: str,
    body: str,
    fill: str = PALE_GOLD,
    accent: str = GOLD,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.10)
    paragraph.paragraph_format.right_indent = Inches(0.05)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.18
    _paragraph_shading(paragraph, fill)
    _paragraph_border_left(paragraph, accent, size=18)
    title_run = paragraph.add_run(f"{title}\n")
    _set_run_font(title_run, size=10.0, bold=True, color=accent)
    body_run = paragraph.add_run(body)
    _set_run_font(body_run, size=9.6, color=INK)


def _add_guided_paragraph(
    doc: Document,
    text: str,
    function: str,
    *,
    label: str | None = None,
) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(8)
    paragraph.paragraph_format.line_spacing = 1.25
    paragraph.paragraph_format.widow_control = True
    if label:
        label_run = paragraph.add_run(f"{label} ")
        _set_run_font(label_run, size=10.5, bold=True, color=NAVY)
    body_run = paragraph.add_run(text)
    _set_run_font(body_run, size=10.5, color=INK)
    tag = paragraph.add_run(f"\n【本段功能：{function}】")
    _set_run_font(tag, size=8.8, bold=True, color=GUIDE_GOLD)
    _set_run_shading(tag, FUNCTION_FILL)


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        run = paragraph.add_run(item)
        _set_run_font(run, size=10.2, color=INK)


def _add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        run = paragraph.add_run(item)
        _set_run_font(run, size=10.2, color=INK)


def _add_guide_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths_dxa: list[int],
    *,
    alignments: list[int] | None = None,
    font_size: float = 8.5,
    header_fill: str = DARK_BLUE,
) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    for index, header in enumerate(headers):
        table.rows[0].cells[index].text = header
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)

    _set_table_geometry(table, widths_dxa)
    _repeat_header(table.rows[0])
    for row_index, row in enumerate(table.rows):
        _prevent_row_split(row)
        for col_index, cell in enumerate(row.cells):
            if row_index == 0:
                _shade_cell(cell, header_fill)
            elif row_index % 2 == 0:
                _shade_cell(cell, TABLE_ALT)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.12
                if alignments:
                    paragraph.alignment = alignments[col_index]
                else:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in paragraph.runs:
                    _set_run_font(
                        run,
                        size=font_size,
                        bold=row_index == 0,
                        color=WHITE if row_index == 0 else INK,
                    )
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)


def _add_table_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(text)
    _set_run_font(run, size=9.0, bold=True, color=NAVY)


def _add_figure_block(
    doc: Document,
    filename: str,
    caption: str,
    width: float,
    before_text: str,
    after_text: str,
    result_function: str,
) -> None:
    _add_note(
        doc,
        "图前导语（放在图之前）",
        before_text,
        fill=COPY_FILL,
        accent=BLUE,
    )
    _add_figure(doc, FIGURES_DIR / filename, caption, width)
    _add_guided_paragraph(
        doc,
        after_text,
        result_function,
        label="图后解释：",
    )


def _require_inputs() -> None:
    required = [
        SOURCE_REPORT,
        RESULT_FILE,
        MODEL_METRICS_FILE,
        LEARNER_METRICS_FILE,
        INFERENCE_FILE,
        FIT_MANIFEST_FILE,
        RQ1_INTEGRITY_FILE,
        FIGURE_MANIFEST_FILE,
    ]
    required.extend(
        FIGURES_DIR / f"figure_{index:02d}_{stem}.png"
        for index, stem in (
            (1, "event_time_design"),
            (2, "model_auc_forest"),
            (3, "incremental_auc_forest"),
            (4, "roc_curves"),
            (5, "learner_robustness"),
            (6, "horizon_profile"),
            (7, "precision_recall_curves"),
        )
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Chapter 5 guide inputs:\n" + "\n".join(missing)
        )


def build_guide() -> Path:
    _require_inputs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    model_metrics = pd.read_csv(MODEL_METRICS_FILE).set_index("model")
    learner_metrics = pd.read_csv(LEARNER_METRICS_FILE)
    inference = pd.read_csv(INFERENCE_FILE).set_index("comparison")
    fit_manifest = json.loads(FIT_MANIFEST_FILE.read_text(encoding="utf-8"))
    integrity = json.loads(RQ1_INTEGRITY_FILE.read_text(encoding="utf-8"))

    expected = {
        "Model_A": 0.6986046511627907,
        "Model_B": 0.6411627906976745,
        "Model_C": 0.8153488372093024,
    }
    for model, value in expected.items():
        observed = float(model_metrics.loc[model, "roc_auc"])
        if abs(observed - value) > 1e-12:
            raise ValueError(f"Unexpected {model} ROC-AUC: {observed}")
    if not result["decision_rule"]["all_criteria_pass"]:
        raise ValueError("Frozen developmental decision is not PASS")
    if integrity.get("rq1_unchanged") is not True:
        raise ValueError("RQ1 integrity is not PASS")

    doc = Document()
    _configure_guide(doc)
    doc.core_properties.title = (
        "RQ2 Chapter 5 Writing Guide: 16–20Q Developmental Method"
    )
    doc.core_properties.subject = (
        "Paragraph-level writing guidance for the RQ2 empirical chapter"
    )
    doc.core_properties.author = "Risk-identification research project"
    doc.core_properties.keywords = (
        "RQ2; Chapter 5; writing guide; Management Science; "
        "multimodal risk identification; 16-20Q"
    )

    # Cover.
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(72)
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(14)
    run = kicker.add_run("CHAPTER 5 · WRITING PLAYBOOK")
    _set_run_font(run, size=10.2, bold=True, color=GOLD)

    _add_plain_title(
        doc,
        "第五章 RQ2 正文写作指导",
        size=28,
        color=NAVY,
        after=7,
    )
    _add_plain_title(
        doc,
        "16–20Q远期landmark下Model C跨模态优势",
        size=15,
        color=TEAL,
        after=6,
    )
    _add_plain_title(
        doc,
        "MS/UTD高水平实证论文的论证结构、段落功能与图表叙事",
        size=11.2,
        color=MUTED,
        after=30,
        bold=False,
    )
    _add_note(
        doc,
        "本指南的用途",
        "把方法论报告转换为第五章可执行的写作蓝图。每个正式小节先给出高亮的"
        "“本节写作目标与逻辑”，随后提供可直接改写的正文示范；每个示范段落末尾"
        "均附有黄色“本段功能”标签。复制到论文时保留正文、删除指导标签。",
        fill=PALE_GOLD,
        accent=GOLD,
    )
    _add_note(
        doc,
        "证据状态",
        "当前16–20Q结果属于主检验之后形成的开发性内部验证。写作可以报告"
        "Model C在当前样本中同时超过Model A与Model B，但不得将其表述为"
        "事前注册、已校正窗口搜索或已独立确认的最终证据。",
        fill=PALE_CORAL,
        accent=CORAL,
    )
    metadata = doc.add_paragraph()
    metadata.alignment = WD_ALIGN_PARAGRAPH.CENTER
    metadata.paragraph_format.space_before = Pt(12)
    metadata_run = metadata.add_run(
        "版本：2026-07-26  |  样本：93家公司（43 bankruptcy / 50 comparison）"
        "  |  目标点：18Q"
    )
    _set_run_font(metadata_run, size=9.0, color=MUTED)

    _add_page_break(doc)

    # 1. How to use.
    _add_heading(doc, "1. 如何使用这份第五章写作指导", 1)
    _add_section_brief(
        doc,
        "把“方法、结果和限制”组织成一条可审稿、可复核的论证链，而不是把方法论报告原样搬入论文。",
        "研究缺口 → RQ2 → 设计选择 → 识别与推断 → 主结果 → 机制解释 → 边界 → 小结。",
        "冻结结果、7张正式图、开发性证据边界与RQ1完整性记录。",
    )
    _add_guided_paragraph(
        doc,
        "高水平实证论文的第五章不是实验日志。正文需要围绕一个核心问题推进："
        "为什么当前设计能够回答RQ2、哪些结果构成直接证据、这些证据能够支持到何种"
        "程度。模型参数和软件细节只在它们影响可复核性或内部效度时进入正文，其余内容"
        "应放入附录或复现材料。",
        "确立第五章的读者任务，避免把章节写成代码或指标清单。",
    )
    _add_guided_paragraph(
        doc,
        "本指南采用“主张—证据—解释—边界”的段落结构。每段首先提出单一可检验"
        "主张，随后给出最少但充分的数值或图表证据，再解释其研究含义，并在需要时明确"
        "该证据不能推出什么。黄色“本段功能”标签只服务于写作管理，不属于最终论文。",
        "规定段落内部结构，并说明如何处理指导标注。",
    )
    _add_table_caption(doc, "表1　MS/UTD式第五章的证据推进顺序")
    _add_guide_table(
        doc,
        ["阶段", "读者问题", "本章回答方式", "主要载体"],
        [
            [
                "定位",
                "为什么需要RQ2？",
                "从单模态比较转向跨模态联合增量，并限定“远期”含义。",
                "5.1正文",
            ],
            [
                "设计",
                "比较是否公平？",
                "同一landmark、同一外层切分、同一学习器；C没有专属变量。",
                "5.2流程",
            ],
            [
                "条件",
                "实验在什么数据和约束下运行？",
                "样本、特征、参数、泄漏控制与端点定义。",
                "5.3表格",
            ],
            [
                "证据",
                "C是否同时优于A和B？",
                "点估计、配对区间、置换p值和IUT联合判定。",
                "5.4图1–7",
            ],
            [
                "解释",
                "为什么组合信息可能有效？",
                "同期硬信息与软信息互补，避免历史高维稀疏性。",
                "5.5正文",
            ],
            [
                "边界",
                "结论可推广到哪里？",
                "开发性、窗口局部、端点和comparison组成限制。",
                "5.6正文",
            ],
            [
                "收束",
                "RQ2最终回答是什么？",
                "用一段结果、一段贡献和一段后续验证收束。",
                "5.7小结",
            ],
        ],
        [1150, 2200, 4050, 1960],
        font_size=8.2,
    )
    _add_note(
        doc,
        "复制规则",
        "蓝绿色目标框、黄色“本段功能”标签、图前导语提示和“不建议表述”均属于写作"
        "辅助层。完成论文正文时删除这些标记，但保留其所对应的论证顺序和证据边界。",
        fill=PALE_BLUE,
        accent=BLUE,
    )

    _add_page_break(doc)

    # 2. Architecture.
    _add_heading(doc, "2. 第五章建议结构与篇幅配置", 1)
    _add_section_brief(
        doc,
        "先固定章节功能，再填充正文，防止研究问题、方法和结果相互重复。",
        "每节只承担一个一级任务；主结果篇幅最大，限制集中处理而不是在每个结果段反复道歉。",
    )
    _add_table_caption(doc, "表2　第五章推荐目录、功能与篇幅预算")
    _add_guide_table(
        doc,
        ["建议编号", "建议标题", "核心任务", "建议篇幅"],
        [
            ["5.1", "RQ2与远期联合识别命题", "研究问题、概念界定和可检验假设", "700–900字"],
            ["5.2", "研究设计与方法论流程", "landmark、A/B/C、公平比较、推断", "1,200–1,600字"],
            ["5.3", "实验条件与实施内容", "样本、特征、学习器、切分和信息约束", "900–1,200字"],
            ["5.4", "实验结果", "按图1–7形成主证据链", "2,500–3,500字"],
            ["5.5", "RQ2回答与理论解释", "组合优势、互补机制及“更早”含义", "800–1,100字"],
            ["5.6", "稳健性、RQ1关系与边界", "局部性、开发性和外推限制", "800–1,100字"],
            ["5.7", "本章小结", "结论、贡献和下一章过渡", "350–500字"],
        ],
        [1050, 2480, 3890, 1940],
        font_size=8.4,
    )
    _add_guided_paragraph(
        doc,
        "章节的中心应放在5.4，而不是在5.2堆积技术细节。方法部分只需让审稿人确认"
        "比较对象、信息可得性、外层验证和统计检验是公平且可复核的；结果部分则依次展示"
        "时间位置、总体区分力、配对增量、学习器稳健性、窗口局部性和类别检索表现。",
        "分配篇幅并确立图表叙事的主次顺序。",
    )
    _add_guided_paragraph(
        doc,
        "5.5和5.6必须分开。5.5解释结果为何与跨模态互补理论一致；5.6负责说明"
        "结果来自开发性窗口、终点主要是退市日、comparison并非持续经营健康公司等限制。"
        "这种分离可以避免理论贡献被限制性信息打断，同时保持披露透明。",
        "区分理论解释与证据边界，形成审稿友好的章节节奏。",
    )
    _add_heading(doc, "2.1 全章统一的段落公式", 2)
    _add_numbered(
        doc,
        [
            "主张：第一句明确本段要说明的判断，避免以“图X显示”作为空洞开头。",
            "证据：只报告支撑该主张所需的样本量、效应量、区间或p值。",
            "解释：说明证据与RQ2、跨模态互补或远期识别之间的关系。",
            "边界：仅在确有外推风险时补充，避免把相关结果写成因果或提前量。",
            "承接：段末把读者带到下一证据层级。",
        ],
    )
    _add_note(
        doc,
        "结果段的最低信息集",
        "只报告AUC高低不够。核心主结果段必须同时出现C−A、C−B、两组95% CI和"
        "IUT p；它们分别回答效应大小、不确定性和“同时优于两个基准”的联合命题。",
        fill=PALE_GOLD,
        accent=GOLD,
    )

    _add_page_break(doc)

    # 5.1.
    _add_heading(doc, "3. 段落级正文模板", 1)
    _add_heading(doc, "5.1 RQ2与远期联合风险识别命题", 2)
    _add_section_brief(
        doc,
        "完成从RQ1到RQ2的逻辑过渡，提出组合模型相对两个单模态基准的联合增量命题。",
        "RQ1留下的时间维度问题 → 远期landmark → A/B/C横向比较 → “更强”和“更早”的可操作定义。",
        "16–20Q对应端点前约4–5年；联合判定要求C同时优于A和B。",
    )
    _add_note(
        doc,
        "推荐小节开头",
        "不要用“为了让Model C显著”描述研究动机。应写成：前文结果提示单一信息源的"
        "相对优势并不稳定，因此RQ2转而检验多源信息能否产生对两个单模态基准均成立的"
        "联合增量。",
        fill=WARNING_FILL,
        accent=CORAL,
    )
    _add_guided_paragraph(
        doc,
        "前文的RQ1比较了财务信息、电话会议文本信息及其组合在风险识别任务中的"
        "总体表现，但该比较并未直接回答风险信息在较远事件时间上的可识别性。随着事件"
        "端点临近，财务恶化和文本风险表达可能同时增强，因此仅在汇总样本上比较模型"
        "表现，难以识别组合信息是否已经在更早阶段形成增量价值。",
        "承接RQ1并提出必须引入事件时间维度的研究缺口。",
    )
    _add_guided_paragraph(
        doc,
        "基于这一缺口，RQ2考察：在距离破产或锁定退出端点较远的阶段，整合同期"
        "财务信息与电话会议文本信息的多模态模型，能否较仅使用任一单一信息源的模型"
        "获得更强的风险区分能力。经验检验以Model A作为财务基准、Model B作为文本"
        "基准，并将二者的同期特征直接融合为Model C。",
        "用一句可检验的问题明确RQ2，并定义三个比较对象。",
    )
    _add_guided_paragraph(
        doc,
        "本文将“更强”操作化为Model C的ROC-AUC同时高于Model A和Model B，"
        "且两项配对差异满足实际增益、区间和联合显著性条件；将“更早”限定为这种"
        "联合优势已经出现在距离锁定端点约4–5年的16–20Q landmark。该定义不等同于"
        "首次报警时点或相对于法律破产申请日的正式提前量。",
        "把抽象概念转为可检验标准，并预先限制“更早”的解释范围。",
    )
    _add_guided_paragraph(
        doc,
        "据此，本章检验两个组成假设及其联合命题。H2a预期在16–20Q窗口中"
        "AUC(C)−AUC(A)至少为0.03且配对95%置信区间下界大于零；H2b对"
        "AUC(C)−AUC(B)提出相同要求。联合命题通过intersection–union test进行"
        "判定，只有两项单侧检验均通过时，才支持Model C相对两个单模态基准的联合优势。",
        "提出可复核的组成假设和联合判定规则。",
    )
    _add_table_caption(doc, "表3　RQ2组成假设、经验对象与判定标准")
    _add_guide_table(
        doc,
        ["命题", "经验比较", "通过条件", "回答的问题"],
        [
            [
                "H2a",
                "Model C − Model A",
                "增量≥0.03；配对95% CI下界>0",
                "文本加入财务后是否产生增量？",
            ],
            [
                "H2b",
                "Model C − Model B",
                "增量≥0.03；配对95% CI下界>0",
                "财务加入文本后是否产生增量？",
            ],
            [
                "H2joint",
                "H2a ∩ H2b",
                "IUT=max[p(C−A),p(C−B)]<0.05",
                "C是否同时优于两个单模态基准？",
            ],
        ],
        [1200, 2200, 3300, 2660],
        font_size=8.2,
    )

    _add_page_break(doc)

    # 5.2.
    _add_heading(doc, "5.2 研究设计与方法论流程", 2)
    _add_section_brief(
        doc,
        "说明为什么16–20Q current-only early fusion能够形成公平、无前视且可复核的A/B/C比较。",
        "landmark选择 → 同期信息集 → 三模型对称性 → 外层验证 → 公司共识 → 配对推断。",
        "93家公司、15/29/44维、30组公司切分、3个固定学习器。",
    )
    _add_heading(doc, "5.2.1 事件时间landmark", 3)
    _add_guided_paragraph(
        doc,
        "事件时间Q定义为锁定端点日期与电话会议日期之差除以91.3125天。16–20Q"
        "窗口保留满足16<Q≤20的电话会议，对应端点前约4–5年；每家公司仅选择一场"
        "最接近18Q目标点的电话会议。最终样本的实际位置为16.164–19.855Q，中位数"
        "18.015Q。",
        "给出时间变量、窗口边界、单公司选择规则及其实际实现位置。",
    )
    _add_guided_paragraph(
        doc,
        "单一landmark设计将所有模型置于相同的信息截面，避免公司因电话会议数量"
        "不同而获得不对称的历史暴露。该设计回答的是固定远期时点上的横截面风险排序"
        "问题，而不是追踪同一家公司随时间变化的因果轨迹。",
        "解释landmark设计的识别作用，并排除纵向因果解读。",
    )
    _add_heading(doc, "5.2.2 Model A、B与C的信息结构", 3)
    _add_guided_paragraph(
        doc,
        "Model A使用电话会议时点可得的15项当前财务与市场变量，包括公司回报、"
        "违约距离代理、规模、盈利能力、流动性、现金流、杠杆、估值和无风险利率。"
        "价格与利率使用电话会议日之前最近观测，报表变量在期末日后加入90天披露滞后，"
        "从而保持信息可得性。",
        "界定财务基准并说明关键的无前视信息规则。",
    )
    _add_guided_paragraph(
        doc,
        "Model B使用所选电话会议自身的29项文本特征，不引入此前电话会议的历史"
        "汇总。这些变量覆盖文档风险显著性、LLM风险分布、semantic-closeness分布、"
        "风险主题、分析师与管理层风险水平以及双方风险表达差异。底层句子分数来自冻结"
        "的RQ1模型，RQ2不重新训练文本表示。",
        "界定文本基准，并说明RQ1到RQ2的只读复用关系。",
    )
    _add_guided_paragraph(
        doc,
        "Model C将Model A的15项财务特征与Model B的29项文本特征直接拼接为"
        "44维早期融合输入。Model C没有额外标签、专属变量或不同的样本选择规则，因此"
        "C相对A和B的增量可以解释为加入另一信息模态后的联合收益，而不是信息机会集"
        "不对称。",
        "建立三模型比较的对称性和Model C增量的可解释性。",
    )
    _add_guided_paragraph(
        doc,
        "采用current-only低维结构的理论与统计动机是：在远期且样本有限的环境中，"
        "同期财务状态和文本风险表达可能提供互补但不完全重合的信号；直接融合能够捕捉"
        "联合风险结构，同时减少稀疏历史汇总造成的估计方差。该机制不同于“历史积累越多"
        "效果越好”的叙述。",
        "提出与实际实现一致的互补机制，并排除错误的历史累积机制。",
    )
    _add_heading(doc, "5.2.3 外层验证、共识集成与统计推断", 3)
    _add_guided_paragraph(
        doc,
        "三个模型复用RQ1的30组公司级训练—验证切分，并在每个split内使用完全"
        "相同的样本边界。缺失值中位数填补仅在训练折拟合，Logistic的标准化同样限制"
        "在训练折；所有学习器采用balanced sample weights。公司不会同时出现在同一"
        "split的训练集和验证集中。",
        "说明外层验证和预处理如何控制公司泄漏与信息泄漏。",
    )
    _add_guided_paragraph(
        doc,
        "模型集合包括L2 Logistic、LightGBM和XGBoost。对每个"
        "Model–learner–company组合，首先平均重复held-out预测，再在模型与学习器"
        "内部转换为公司百分位风险排名，最后对三个学习器等权平均。最终ROC-AUC基于"
        "这一公司共识分数，而不是三个学习器AUC的简单平均。",
        "精确定义公司级共识分数，避免审稿人误解集成方式。",
    )
    _add_guided_paragraph(
        doc,
        "不确定性评估使用20,000次结局分层的公司配对bootstrap，并在同一次抽样中"
        "保留同一公司A/B/C分数的配对关系。单侧p值来自20,000次公司级配对"
        "score-swap置换；联合显著性采用IUT，取p(C−A)与p(C−B)中的较大值。"
        "这种规则要求Model C同时通过两个基准，而不能依靠只超过较弱模型获得支持。",
        "说明区间、p值和联合判定为何与RQ2的联合命题匹配。",
    )
    _add_table_caption(doc, "表4　方法论流程及每一步在论文中的功能")
    _add_guide_table(
        doc,
        ["步骤", "操作", "写作中要证明什么"],
        [
            ["1", "锁定端点并计算连续事件时间Q", "时间顺序与远期定位清晰"],
            ["2", "在16<Q≤20中选择最接近18Q的一场电话会议", "公司层面比较单位一致"],
            ["3", "构建15维A、29维B和44维C", "C的机会集等于A与B的并集"],
            ["4", "复用30组公司级外层切分", "三个模型拥有相同验证难度"],
            ["5", "生成学习器内公司排名并等权共识", "避免量纲和概率校准差异"],
            ["6", "配对bootstrap、score-swap和IUT", "回答C是否同时优于A和B"],
        ],
        [850, 4000, 4510],
        font_size=8.3,
    )

    _add_page_break(doc)

    # 5.3.
    _add_heading(doc, "5.3 实验条件与实施内容", 2)
    _add_section_brief(
        doc,
        "集中披露样本、输入、算法、切分、运算和信息约束，使结果可复现但不让正文退化为参数清单。",
        "样本构成 → 信息可得性 → 学习器条件 → 预测产物 → 完整性与泄漏检查。",
        "93家公司；30 splits；5,085行held-out预测；RQ1哈希前后不变。",
    )
    _add_guided_paragraph(
        doc,
        "16–20Q样本包含93家公司，其中43家被标记为bankruptcy，50家为"
        "comparison。每个split映射到该窗口后包含69–79家训练公司和14–24家验证"
        "公司；每家公司获得2–11次held-out预测，中位数为6次。该重复覆盖为公司共识"
        "分数提供了基础。",
        "报告样本规模、类别构成和外层预测覆盖。",
    )
    _add_guided_paragraph(
        doc,
        "实验只允许在电话会议landmark时已经可得的信息进入模型。任何"
        "finance_history__或text_history__字段均被禁止进入开发性主规格；Model C"
        "必须精确等于15项Model A特征与29项Model B特征的拼接。代码在运行时验证"
        "特征数量、重复记录、公司泄漏和禁止字段。",
        "说明current-only约束和自动化泄漏防护。",
    )
    _add_guided_paragraph(
        doc,
        "学习器参数在开发规格中固定：L2 Logistic使用C=0.5；LightGBM使用"
        "120棵树、学习率0.04、最大深度3和7个叶节点；XGBoost使用120棵树、"
        "学习率0.04和最大深度2。集成权重为预先固定的等权，不使用验证标签学习"
        "权重。",
        "披露影响复制的主要超参数，并说明不存在验证集权重优化。",
    )
    _add_guided_paragraph(
        doc,
        "完整实验生成5,085行重复held-out预测、93家公司共识分数、学习器层面"
        "绩效表、20,000次配对bootstrap draws和配对置换结果。运行manifest记录"
        "输入面板、特征元数据和RQ1切分文件的SHA-256，并在缓存复用前验证这些哈希。",
        "说明实验产物与缓存有效性控制，增强可复现性。",
    )
    _add_guided_paragraph(
        doc,
        "结果标签和comparison定义限制了外推范围。锁定端点主要来自Compustat"
        "delisting date，并未统一核验为法律破产申请日；comparison主要由并购、"
        "清算和其他退出公司构成，而非持续经营健康公司。因此，正文应使用“bankruptcy"
        "风险识别样本”或“锁定退出端点”，避免把端点直接称为法院申请日。",
        "在结果出现前披露标签结构，防止对法律破产和健康对照的过度推断。",
    )
    _add_table_caption(doc, "表5　建议放入正文或附录的实验条件")
    _add_guide_table(
        doc,
        ["内容", "冻结值", "建议位置"],
        [
            ["事件窗口", "16<Q≤20；目标18Q", "正文"],
            ["样本", "93家公司：43 bankruptcy / 50 comparison", "正文"],
            ["特征", "A=15，B=29，C=44；全部current-only", "正文"],
            ["学习器", "Logistic、LightGBM、XGBoost", "正文"],
            ["外层验证", "RQ1冻结的30组公司级切分", "正文"],
            ["预处理", "fold-local填补；Logistic fold-local标准化", "正文/附录"],
            ["超参数", "固定参数，无验证集调权", "附录为主"],
            ["推断", "20,000 bootstrap + 20,000 permutation + IUT", "正文"],
            ["复现", "输入哈希、manifest、精确验收值", "附录/代码仓库"],
        ],
        [1750, 5450, 2160],
        font_size=8.3,
    )

    _add_page_break(doc)

    # 5.4 Results intro.
    _add_heading(doc, "5.4 实验结果", 2)
    _add_section_brief(
        doc,
        "用图1–7形成从“样本在哪里”到“C为什么构成联合优势”的完整证据链。",
        "时间位置 → 总体AUC → 配对增量 → ROC → 学习器一致性 → 窗口局部性 → PR-AUC。",
        "C=0.815；C−A=0.117；C−B=0.174；IUT p=0.0106。",
    )
    _add_guided_paragraph(
        doc,
        "结果部分按照证据强度而不是代码执行顺序展开。图1首先确认开发性样本处于"
        "端点前约4–5年的landmark；图2展示A/B/C的总体区分力；图3给出直接回答"
        "RQ2的配对增量与联合显著性；图4–7随后用于解释阈值无关表现、学习器稳健性、"
        "窗口局部性和正类检索表现。",
        "为结果部分提供路线图，告诉读者每张图承担什么证据角色。",
    )

    _add_heading(doc, "5.4.1 事件时间设计与样本覆盖", 3)
    _add_section_brief(
        doc,
        "证明所谓“远期”在数据中确实位于约4–5年前，并交代不同窗口的可用公司数。",
        "先定义横轴，再报告16–20Q覆盖，最后强调该图不构成性能证据。",
    )
    _add_figure_block(
        doc,
        "figure_01_event_time_design.png",
        "图1　事件时间landmark与稳定窗口覆盖；括号内为bankruptcy/comparison公司数。",
        6.35,
        "图1给出锁定端点之前的连续事件时间轴、五个四季度稳定窗口以及各窗口的"
        "公司覆盖。16–20Q开发性窗口和18Q目标点以高亮标识。",
        "图1表明16–20Q窗口包含93家公司，其中43家bankruptcy、50家comparison。"
        "所选电话会议围绕18Q目标点分布，因此后续模型比较确实发生在距离锁定端点"
        "约4–5年的位置。该图只建立时间与样本基础，不用于判断Model C是否显著更优。",
        "确认远期landmark和样本覆盖，并限定图1的证据用途。",
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.2 Model A、B和C的总体区分力", 3)
    _add_section_brief(
        doc,
        "先报告三模型的公司共识AUC，再把“最高点估计”和“显著联合优势”明确分开。",
        "点估计 → 单模型不确定性 → 转向配对差异检验。",
    )
    _add_table_caption(doc, "表6　16–20Q公司共识模型表现")
    _add_guide_table(
        doc,
        ["模型", "ROC-AUC", "95% CI", "PR-AUC"],
        [
            ["Model A（财务）", "0.698605", "[0.588366, 0.800930]", "0.650466"],
            ["Model B（文本）", "0.641163", "[0.515349, 0.760000]", "0.732663"],
            ["Model C（组合）", "0.815349", "[0.720930, 0.897442]", "0.804575"],
        ],
        [2700, 1800, 3000, 1860],
        font_size=8.6,
    )
    _add_figure_block(
        doc,
        "figure_02_model_auc_forest.png",
        "图2　Model A、B和C的ROC-AUC及20,000次结局分层公司配对bootstrap 95%置信区间。",
        6.35,
        "表6和图2比较三个信息集的总体区分能力。Model C取得最高的ROC-AUC，"
        "而单模型区间用于展示每个估计的抽样不确定性。",
        "Model C的ROC-AUC为0.815，高于Model A的0.699和Model B的0.641。"
        "这一排序与组合信息具有更强总体区分力的预期一致；但三个单模型区间是否重叠"
        "不能直接回答模型差异是否显著，联合命题仍需使用公司配对差异和IUT检验。",
        "报告总体排序，同时把读者引向更有识别力的配对推断。",
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.3 Model C的配对增量与联合判定", 3)
    _add_section_brief(
        doc,
        "给出直接回答RQ2的效应量、配对区间、单侧p值和IUT结果。",
        "C−A → C−B → 最小实际增益 → 两项CI → IUT联合结论。",
        "C−A=0.116744；C−B=0.174186；两项CI下界>0；IUT p=0.010599。",
    )
    _add_figure_block(
        doc,
        "figure_03_incremental_auc_forest.png",
        "图3　Model C相对A和B的配对ROC-AUC增量、95%置信区间、单侧置换p值及0.03实际增益门槛。",
        6.35,
        "图3报告Model C相对两个单模态基准的公司配对增量。虚线表示零差异和"
        "0.03最小实际增益门槛；阴影区域表示达到预设实际增益要求的范围。",
        "Model C相对Model A的AUC增量为0.116744，95% CI为[0.020000, "
        "0.216047]，单侧p=0.010599；相对Model B的增量为0.174186，95% CI为"
        "[0.082326, 0.272326]，单侧p<0.001。两项点估计均超过0.03，且两项"
        "区间下界均大于零。",
        "报告两个组成假设的效应量、区间和显著性。",
    )
    _add_guided_paragraph(
        doc,
        "联合IUT p值取两项单侧p值的最大值，等于0.010599。由于两个组成检验"
        "同时通过，当前开发样本支持Model C相对Model A和Model B均具有增量区分力。"
        "这一结论比“C的AUC最高”更强，因为它要求组合模型不能只超过其中一个较弱基准。",
        "完成联合命题判定，并解释IUT对RQ2的必要性。",
    )
    _add_note(
        doc,
        "建议使用的主结果句",
        "“在16–20Q开发性landmark样本中，Model C同时超过两个单模态基准；"
        "最小配对AUC增量为0.117，两项95%置信区间下界均大于零，联合IUT "
        "p=0.0106。”",
        fill=PALE_TEAL,
        accent=TEAL,
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.4 ROC曲线与阈值无关表现", 3)
    _add_section_brief(
        doc,
        "用曲线形态说明Model C优势并非只由某一个阈值附近的偶然波动产生。",
        "整体曲线位置 → AUC排序 → 运营阈值仍需独立校准。",
    )
    _add_figure_block(
        doc,
        "figure_04_roc_curves.png",
        "图4　16–20Q公司共识分数的ROC曲线；对角线为随机基准。",
        5.15,
        "图4展示三个公司共识分数在全部分类阈值上的真阳性率与假阳性率权衡。",
        "Model C曲线在大部分假阳性率范围内位于Model A和Model B上方，与其"
        "0.815的AUC一致。这说明组合优势具有较广泛的阈值支持，而不是集中在单一阈值。"
        "不过，ROC曲线不决定具体运营阈值；部署阈值仍需在独立校准样本中结合误报成本"
        "确定。",
        "解释ROC曲线对阈值稳健性的支持，同时避免直接给出部署决策。",
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.5 学习器层面的方向一致性", 3)
    _add_section_brief(
        doc,
        "排除组合优势完全由某一个学习算法驱动的解释。",
        "逐学习器比较A/B/C → 检查C>A且C>B → 解释等权共识的合理性。",
    )
    _add_figure_block(
        doc,
        "figure_05_learner_robustness.png",
        "图5　Logistic、LightGBM和XGBoost内的Model A/B/C held-out ROC-AUC及Model C增量。",
        6.20,
        "图5将共识结果分解到三个组成学习器，以检验Model C优势的方向一致性。",
        "Logistic下A/B/C分别为0.503/0.660/0.741，LightGBM下分别为"
        "0.766/0.652/0.835，XGBoost下分别为0.719/0.662/0.805。三个学习器"
        "内部均满足C>A且C>B，因此组合优势不是单一算法异常所致；这也支持不利用"
        "验证标签学习权重的等权共识设计。",
        "提供跨学习器稳健性证据，并连接到集成规则。",
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.6 不同事件时间窗口的开发性轮廓", 3)
    _add_section_brief(
        doc,
        "主动披露16–20Q优势具有窗口局部性，并据此把结果定位为开发性候选。",
        "跨窗口轮廓 → 16–20Q局部峰值 → 后选择风险 → 需要独立复制。",
    )
    _add_figure_block(
        doc,
        "figure_06_horizon_profile.png",
        "图6　current-only规格在稳定事件时间窗口上的ROC-AUC轮廓；16–20Q开发性候选以阴影标识。",
        6.35,
        "图6将相同current-only规格应用于多个稳定事件时间窗口，以展示Model C"
        "优势是否在时间维度上普遍存在。",
        "Model C并非在所有窗口都超过Model A：4–8Q和8–12Q中A略高于C，"
        "12–16Q中C仅略高，16–20Q出现最明显的C优势，20–24Q优势再次缩小。"
        "这一轮廓说明结果具有窗口局部性，也是为什么16–20Q必须被称为开发性候选、"
        "而不能追溯性宣称为预注册主检验。",
        "披露窗口搜索与局部性，保护结论的学术可信度。",
    )
    _add_guided_paragraph(
        doc,
        "同一16–20Q窗口若使用历史高维规格，A/B/C的AUC约为0.802/0.637/"
        "0.804，C几乎没有超过A。因而，当前显著结果应归因于远期landmark与低维"
        "同期早期融合的联合规格，而不能解释为历史信息不断积累后自然产生的提升。",
        "用同窗历史规格排除与代码不一致的历史累积机制。",
    )
    _add_table_caption(doc, "表7　冻结主检验、同窗历史规格与开发性规格的对照")
    _add_guide_table(
        doc,
        ["规格", "窗口", "A/B/C维度", "A/B/C ROC-AUC", "解释"],
        [
            [
                "冻结主检验",
                "12–16Q",
                "75/77/152",
                "0.669/0.591/0.702",
                "C−A仅0.033，联合命题未通过。",
            ],
            [
                "同窗历史块",
                "16–20Q",
                "75/77/152",
                "0.802/0.637/0.804",
                "C几乎不超过A，历史块不是优势来源。",
            ],
            [
                "开发性current-only",
                "16–20Q",
                "15/29/44",
                "0.699/0.641/0.815",
                "低维同期早期融合支持C的联合优势。",
            ],
        ],
        [1900, 1100, 1700, 2300, 2360],
        font_size=7.9,
    )

    _add_page_break(doc)

    _add_heading(doc, "5.4.7 Precision–Recall结果", 3)
    _add_section_brief(
        doc,
        "补充说明在正类检索视角下的模型表现，并利用A/B排序变化解释信息互补。",
        "报告prevalence → PR-AUC排序 → 比较ROC与PR排序 → 连接互补机制。",
    )
    _add_figure_block(
        doc,
        "figure_07_precision_recall_curves.png",
        "图7　16–20Q公司共识分数的precision–recall曲线；虚线为bankruptcy比例0.462。",
        5.30,
        "图7在样本bankruptcy比例0.462的基准上比较三个模型的正类检索表现。",
        "Model A、B和C的PR-AUC分别为0.650、0.733和0.805，Model C仍然最高。"
        "值得注意的是，Model B的PR-AUC高于Model A，尽管其ROC-AUC更低；两种指标"
        "上的相对排序变化表明文本模型可能包含不同于财务模型的正类检索信号，这与"
        "Model C整合互补信息的解释一致。",
        "报告PR-AUC并用指标排序差异支持信息互补，而非否定Model A。",
    )

    _add_page_break(doc)

    # 5.5.
    _add_heading(doc, "5.5 RQ2回答与理论解释", 2)
    _add_section_brief(
        doc,
        "把统计结果转化为对RQ2的直接回答，并提出与实现一致、不过度延伸的机制解释。",
        "联合结果 → 远期含义 → 硬/软信息互补 → 为什么B不必优于A → 排除历史累积叙述。",
    )
    _add_guided_paragraph(
        doc,
        "综合上述结果，在当前16–20Q开发样本中，Model C相对财务基准和文本基准"
        "均表现出统计与实际意义上的增量。其ROC-AUC达到0.815，C−A和C−B分别为"
        "0.117和0.174，两项配对置信区间下界均大于零，IUT p=0.0106。因此，"
        "RQ2获得开发性支持：组合信息在约4–5年前的landmark上具有更强的风险区分力。",
        "用一段话完整回答RQ2，并保留开发性限定。",
    )
    _add_guided_paragraph(
        doc,
        "这一增量与财务硬信息和电话会议文本软信息的互补机制一致。财务变量刻画"
        "已经反映在盈利、流动性、杠杆、估值和市场表现中的风险状态；文本变量则捕捉"
        "管理层与分析师对不确定性、法律约束、合同和外部环境的表达。两类信息在相同"
        "landmark被联合观察时，能够揭示单一模态难以充分排序的风险组合。",
        "从变量含义解释跨模态互补的经济机制。",
    )
    _add_guided_paragraph(
        doc,
        "RQ2并不要求Model B必须优于Model A。联合命题关注的是加入另一模态后"
        "是否产生增量，因此A和B之间的相对高低不进入IUT判定。文本模型在ROC-AUC上"
        "低于财务模型、但在PR-AUC上高于财务模型，反而说明两类信息可能强调不同的"
        "排序区域，为Model C的联合收益提供了辅助证据。",
        "解释为什么单模态排序不影响联合命题，并利用ROC/PR差异强化互补解释。",
    )
    _add_guided_paragraph(
        doc,
        "本章中的“更早”应理解为：较强的联合区分能力已经在距离锁定端点约4–5年"
        "的固定横截面上出现。由于研究没有比较模型首次跨越统一报警阈值的日期，也没有"
        "统一获得法律破产申请日，结果不能写成Model C将报警提前了若干年。",
        "精确限定“更早”，防止把landmark结果误写成正式lead-time。",
    )
    _add_note(
        doc,
        "理论贡献的推荐写法",
        "“结果将多模态风险识别的互补性扩展到事件时间维度：在风险尚未完全反映于"
        "单一信息源的远期landmark，同期硬信息与软信息的联合观察可以改善公司风险排序。”"
        "不要写成“历史文本和财务数据积累必然带来持续提升”。",
        fill=PALE_TEAL,
        accent=TEAL,
    )

    _add_page_break(doc)

    # 5.6.
    _add_heading(doc, "5.6 稳健性、与RQ1的关系及证据边界", 2)
    _add_section_brief(
        doc,
        "集中处理稳健性与限制，使主结果透明而不失焦，并说明RQ2没有改变RQ1资产。",
        "学习器一致性 → 窗口局部性 → RQ1隔离 → 后选择限制 → 标签与推断限制。",
    )
    _add_guided_paragraph(
        doc,
        "学习器分解为主结论提供了方向稳健性：Logistic、LightGBM和XGBoost"
        "内部均观察到C>A且C>B。然而，这种方向一致性并不替代公司配对推断；它的作用"
        "是说明共识优势没有被某一单独算法完全驱动。",
        "将学习器结果定位为稳健性而不是第二套主检验。",
    )
    _add_guided_paragraph(
        doc,
        "跨窗口轮廓显示联合优势集中在16–20Q，并未在所有event-time band上"
        "单调出现。由于该窗口是在主检验之后查看多个开发性窗口时识别，当前p值没有"
        "前瞻性控制窗口搜索的多重比较。因此，结果适合作为下一轮预注册独立复制的候选"
        "规格，而不应替代冻结的12–16Q主检验。",
        "披露后选择和多重比较限制，界定开发性证据等级。",
    )
    _add_guided_paragraph(
        doc,
        "RQ2只读取冻结的RQ1 sentence scores和30组公司级切分，不重新训练RQ1"
        "模型，也不写入RQ1代码、结果或正式图件目录。运行前后对RQ1代码、关键输入、"
        "21张正式图和三份RQ1报告执行SHA-256、文件数、字节数和mtime比较，结果均"
        "为PASS。",
        "证明RQ2扩展没有改变RQ1结论或图表资产。",
    )
    _add_guided_paragraph(
        doc,
        "事件终点主要是Compustat退市日期，而不是统一核验的法院破产申请日；"
        "comparison主要由退出公司构成，并不代表一般持续经营健康公司。此外，"
        "20,000次bootstrap刻画的是固定公司共识分数下的抽样不确定性，没有包含"
        "每次重新训练模型所产生的全部估计不确定性。",
        "集中披露端点、对照组和bootstrap覆盖范围的限制。",
    )
    _add_guided_paragraph(
        doc,
        "后续确认性研究应在独立公司或后续时间段上预先冻结16–20Q、18Q目标点、"
        "15/29/44维current-only信息集、三个学习器参数、公司共识规则以及IUT判定。"
        "只有独立样本再次同时通过两项增益、两项区间和IUT，才能把开发性结论升级为"
        "确认性证据。",
        "把当前限制转化为具体且可执行的确认性研究方案。",
    )

    _add_page_break(doc)

    # 5.7.
    _add_heading(doc, "5.7 本章小结", 2)
    _add_section_brief(
        doc,
        "用最少段落完成结果、贡献、边界和下一章过渡，不重复整章所有参数。",
        "一句设计 → 一句结果 → 一句理论含义 → 一句证据等级 → 下一章。",
    )
    _add_guided_paragraph(
        doc,
        "本章在距离锁定事件端点约4–5年的16–20Q landmark上，比较了仅使用"
        "当前财务信息的Model A、仅使用当前电话会议文本信息的Model B，以及直接"
        "融合两类同期信息的Model C。三个模型共享公司样本、外层切分、学习器和共识"
        "规则，从而形成对称的横向比较。",
        "用一句设计概括提醒读者比较为何公平。",
    )
    _add_guided_paragraph(
        doc,
        "Model C取得0.815的ROC-AUC，高于Model A的0.699和Model B的0.641；"
        "C−A为0.117，C−B为0.174，两组95%置信区间下界均大于零，联合IUT "
        "p=0.0106。学习器分解、ROC曲线和PR-AUC提供了方向一致的辅助证据。",
        "只保留回答RQ2所需的核心数值和稳健性概括。",
    )
    _add_guided_paragraph(
        doc,
        "这些结果表明，在当前开发样本的远期landmark上，同期财务硬信息与文本"
        "软信息的联合观察可以改善风险排序，支持组合模型相对两个单模态基准的增量价值。"
        "但由于16–20Q来自主检验后的窗口开发，该证据仍需在预注册独立样本中确认。",
        "收束理论含义和证据等级，避免把开发性发现升级为最终证明。",
    )
    _add_guided_paragraph(
        doc,
        "下一章可进一步讨论这一跨模态互补机制对远期风险监测、审计筛查和监管资源"
        "配置的含义，并把独立复制、终点核验和健康对照扩充列为后续研究重点。",
        "把第五章自然过渡到讨论、贡献与未来研究章节。",
    )

    _add_page_break(doc)

    # Figure map.
    _add_heading(doc, "4. 图表插入顺序、标题与段落配对", 1)
    _add_section_brief(
        doc,
        "确保每张图都由图前主张引入、由图后段落解释，并且只承担一个主要证据任务。",
        "先说为什么看图 → 插图 → 报告关键数字 → 解释RQ2含义 → 给出必要边界。",
    )
    _add_table_caption(doc, "表8　七张图在第五章中的推荐位置与证据角色")
    _add_guide_table(
        doc,
        ["图", "推荐位置", "主要问题", "图后必须写出的结论"],
        [
            ["图1", "5.4.1", "样本是否确实位于远期？", "93家公司，约4–5年前；不用于性能判定。"],
            ["图2", "5.4.2", "三模型总体区分力如何？", "C点估计最高；显著性仍看配对差异。"],
            ["图3", "5.4.3", "C是否同时超过A和B？", "两项增益、两项CI和IUT均通过。"],
            ["图4", "5.4.4", "优势是否跨阈值存在？", "C在多数FPR范围位于A/B上方。"],
            ["图5", "5.4.5", "是否由单一算法驱动？", "三个学习器均C>A且C>B。"],
            ["图6", "5.4.6", "优势是否跨窗口普遍？", "优势局部于16–20Q，故属开发性。"],
            ["图7", "5.4.7", "正类检索表现如何？", "C的PR-AUC最高；B>A提示互补信号。"],
        ],
        [700, 1150, 3100, 4410],
        font_size=8.1,
    )
    _add_guided_paragraph(
        doc,
        "图题应描述图中对象和统计量，不在标题中提前宣判因果结论。例如使用"
        "“Model A、B和C的ROC-AUC及95%置信区间”，而不是“Model C证明了"
        "更早预警”。结论应留在图后正文，并与图所能支持的证据层级一致。",
        "规定图题与正文结论的分工，避免标题过度宣称。",
    )
    _add_guided_paragraph(
        doc,
        "正文首次引用图时，应先说明读者为什么需要看该图；图后第一句报告最重要"
        "的数值或模式，第二句解释其与RQ2的关系，必要时第三句给出边界。不要逐点"
        "复述所有坐标，也不要让图表在正文中没有明确结论。",
        "提供统一的图前—图后写作模板。",
    )

    _add_page_break(doc)

    # Phrase guide.
    _add_heading(doc, "5. 推荐表述与禁止表述", 1)
    _add_section_brief(
        doc,
        "把开发性证据写得有力但不过度，提前消除审稿人最容易质疑的因果、时间和选择性表述。",
        "保留效应量与联合判定的强度，同时明确post-selection、端点和lead-time边界。",
    )
    _add_table_caption(doc, "表9　高水平期刊风格的用语替换")
    _add_guide_table(
        doc,
        ["不建议写法", "建议写法", "原因"],
        [
            [
                "RQ2最终证明Model C更优。",
                "16–20Q开发样本支持Model C相对两个单模态基准的联合优势。",
                "冻结主检验未通过，当前为开发性内部验证。",
            ],
            [
                "Model C提前四至五年报警。",
                "较强区分力已经出现在距锁定端点约四至五年的landmark。",
                "尚未比较首次跨阈值报警时间。",
            ],
            [
                "历史信息积累使Model C显著提升。",
                "低维同期财务与文本信号的联合观察产生增量。",
                "显著规格是current-only而非历史汇总。",
            ],
            [
                "终点是法律破产申请日。",
                "终点主要为Compustat退市日或锁定退出端点。",
                "法律申请日未统一核验。",
            ],
            [
                "comparison是健康公司。",
                "comparison为比较公司，主要包括并购、清算及其他退出。",
                "对照组并非持续经营健康样本。",
            ],
            [
                "三个AUC区间不重叠，因此差异显著。",
                "显著性由公司配对差异区间、score-swap p值和IUT判定。",
                "单模型区间重叠不是模型比较检验。",
            ],
            [
                "B低于A，因此文本没有价值。",
                "B的ROC-AUC低于A但PR-AUC高于A，表明两类模态强调不同排序区域。",
                "RQ2检验互补增量，不要求B>A。",
            ],
        ],
        [2700, 4300, 2360],
        font_size=7.9,
    )
    _add_note(
        doc,
        "语气控制",
        "主结果用“supports / is consistent with / provides developmental evidence”"
        "对应的中文表达，如“支持”“与……一致”“提供开发性证据”。只有在预注册独立"
        "样本复现后，才考虑使用“确认”或“稳健建立”等更强措辞。",
        fill=PALE_GOLD,
        accent=GOLD,
    )

    _add_page_break(doc)

    # Checklist.
    _add_heading(doc, "6. 第五章提交前检查清单", 1)
    _add_section_brief(
        doc,
        "在删除所有指导标签后，检查章节是否形成完整、准确、可审稿的证据链。",
        "研究问题一致性 → 方法对称性 → 数值一致性 → 图表配对 → 边界披露 → 复现引用。",
    )
    _add_heading(doc, "6.1 研究问题与理论", 2)
    _add_bullets(
        doc,
        [
            "RQ2始终表述为C是否同时优于A和B，而不是B是否优于A。",
            "“更早”始终限定为远期landmark区分力，不写成正式报警提前量。",
            "互补机制建立在同期财务硬信息与文本软信息上，不写成历史累积。",
        ],
    )
    _add_heading(doc, "6.2 方法与实验", 2)
    _add_bullets(
        doc,
        [
            "写清16<Q≤20、18Q目标点和每家公司一场电话会议。",
            "写清A/B/C为15/29/44维，且C没有专属变量。",
            "写清30组公司级外层切分、fold-local预处理和三个固定学习器。",
            "写清公司共识不是学习器AUC的简单平均。",
            "写清20,000次配对bootstrap、20,000次score-swap与IUT。",
        ],
    )
    _add_heading(doc, "6.3 结果与图表", 2)
    _add_bullets(
        doc,
        [
            "主结果数值与冻结表一致：A=0.698605、B=0.641163、C=0.815349。",
            "同时报告C−A=0.116744和C−B=0.174186及其配对95% CI。",
            "联合结论报告IUT p=0.010599，而不是只挑较小的p值。",
            "七张图均在图前被引入、在图后得到解释，并保持编号一致。",
            "PR-AUC报告A=0.650、B=0.733、C=0.805。",
        ],
    )
    _add_heading(doc, "6.4 证据边界与复现", 2)
    _add_bullets(
        doc,
        [
            "明确16–20Q来自窗口开发，未前瞻性校正窗口搜索。",
            "明确终点主要为Compustat退市日，comparison并非一般健康公司。",
            "明确bootstrap未覆盖完整重新训练不确定性。",
            "说明RQ2对RQ1只读，RQ1完整性检查为PASS。",
            "把独立预注册复现列为确认性研究的必要下一步。",
        ],
    )
    _add_note(
        doc,
        "最终删除项",
        "提交论文前删除所有“本节写作目标与逻辑”“本段功能”“图前导语”“复制规则”"
        "等指导性标记；保留其背后的论证顺序、数值、图表引用和证据边界。",
        fill=WARNING_FILL,
        accent=CORAL,
    )

    _add_heading(doc, "附录A　冻结数值速查", 1)
    _add_table_caption(doc, "表A1　第五章不得改写或四舍五入错位的关键数值")
    _add_guide_table(
        doc,
        ["项目", "冻结值"],
        [
            ["样本", "93家公司（43 bankruptcy / 50 comparison）"],
            ["Model A ROC-AUC / PR-AUC", "0.698604651 / 0.650465508"],
            ["Model B ROC-AUC / PR-AUC", "0.641162791 / 0.732663175"],
            ["Model C ROC-AUC / PR-AUC", "0.815348837 / 0.804574707"],
            ["C−A", "0.116744186；95% CI [0.020000000, 0.216046512]"],
            ["C−B", "0.174186047；95% CI [0.082325581, 0.272325581]"],
            ["IUT p", "0.010599470"],
            ["预测行数", "5,085"],
            ["RQ1完整性", "PASS / unchanged"],
        ],
        [3300, 6060],
        font_size=8.5,
    )

    _add_heading(doc, "附录B　参考文献与引用位置建议", 1)
    _add_guided_paragraph(
        doc,
        "理论部分可使用Matsumoto, Pronk, and Roelofsen (2011)支持电话会议包含"
        "管理层与分析师的增量信息，使用Loughran and McDonald (2011)说明金融文本"
        "词义具有领域特异性，并用近期破产预测和混合信息研究支撑财务与文本联合建模。"
        "引用应服务于机制，不要在结果段堆积文献。",
        "说明文献应进入理论机制段，而不是替代本研究的经验结果。",
    )
    references = [
        "Breiman, L. (1996). Stacked regressions. Machine Learning, 24, 49–64.",
        "Filomeni, S., Böse, U., Megaritis, A., & Triantafyllou, A. (2024). "
        "Can market information outperform hard and soft information in "
        "predicting corporate defaults? International Journal of Finance & "
        "Economics, 29(3), 3567–3592.",
        "Hao, Y., Chen, T.-K., & Lin, Y.-C. (2025). Bankruptcy prediction "
        "using the text-based communicative value of earnings call transcripts. "
        "Review of Quantitative Finance and Accounting.",
        "Loughran, T., & McDonald, B. (2011). When is a liability not a "
        "liability? Textual analysis, dictionaries, and 10-Ks. Journal of "
        "Finance, 66(1), 35–65.",
        "Mai, F., Tian, S., Lee, C., & Ma, L. (2019). Deep learning models "
        "for bankruptcy prediction using textual disclosures. European Journal "
        "of Operational Research, 274(2), 743–758.",
        "Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes "
        "conference calls useful? The information content of managers’ "
        "presentations and analysts’ discussion sessions. The Accounting "
        "Review, 86(4), 1383–1414.",
    ]
    for reference in references:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.20)
        paragraph.paragraph_format.first_line_indent = Inches(-0.20)
        paragraph.paragraph_format.space_after = Pt(4)
        run = paragraph.add_run(reference)
        _set_run_font(run, size=8.5, color=INK)

    doc.save(OUTPUT_FILE)

    manifest = {
        "document": str(OUTPUT_FILE),
        "document_sha256": sha256_file(OUTPUT_FILE),
        "source_method_report": str(SOURCE_REPORT),
        "source_method_report_sha256": sha256_file(SOURCE_REPORT),
        "preset": "compact_reference_guide",
        "named_overrides": {
            "body_font": "Microsoft YaHei/Aptos",
            "body_size_pt": 10.5,
            "heading_palette": "MS/UTD-style restrained blue/teal",
            "section_objective_callout": OBJECTIVE_FILL,
            "paragraph_function_tag": FUNCTION_FILL,
            "header_template": "editorial_cover",
        },
        "figures_embedded": 7,
        "frozen_inputs": {
            "result_sha256": sha256_file(RESULT_FILE),
            "model_metrics_sha256": sha256_file(MODEL_METRICS_FILE),
            "learner_metrics_sha256": sha256_file(LEARNER_METRICS_FILE),
            "inference_sha256": sha256_file(INFERENCE_FILE),
            "fit_manifest_sha256": sha256_file(FIT_MANIFEST_FILE),
            "rq1_integrity_sha256": sha256_file(RQ1_INTEGRITY_FILE),
            "figure_manifest_sha256": sha256_file(FIGURE_MANIFEST_FILE),
        },
        "evidence_guardrail": (
            "DEVELOPMENTAL_INTERNAL_VALIDATION_ONLY; delete writing-function "
            "tags before manuscript submission."
        ),
    }
    MANIFEST_FILE.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return OUTPUT_FILE


def main() -> None:
    print(build_guide())


if __name__ == "__main__":
    main()
