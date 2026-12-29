# -*- coding: utf-8 -*-
"""把 REVIEW.md（综述）+ REPORT.md（实验报告）合并成一份可编辑的 Word 文档。

结构：封面 -> 目录（Word 域）-> 第一部分 文献综述 -> 第二部分 实验报告 -> 附录（随实验报告）。
用法：python analysis/build_docx.py [--out docs/报告_合并.docx]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
BODY_FONT_CN = "宋体"
BODY_FONT_EN = "Times New Roman"
HEAD_FONT_CN = "黑体"


def _set_font(run, cn=BODY_FONT_CN, en=BODY_FONT_EN, size=None, bold=None, mono=False):
    run.font.name = "Consolas" if mono else en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:ascii"), "Consolas" if mono else en)
    rfonts.set(qn("w:hAnsi"), "Consolas" if mono else en)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def setup(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    sec.left_margin = sec.right_margin = Cm(2.6)
    sec.different_first_page_header_footer = True   # 封面不显示页码

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT_EN
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_CN)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)

    for name, size in (("Heading 1", 18), ("Heading 2", 15), ("Heading 3", 13),
                       ("Heading 4", 12)):
        st = doc.styles[name]
        st.font.name = BODY_FONT_EN
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x1D, 0x23, 0x2B)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_FONT_CN)
        st.paragraph_format.space_before = Pt(12 if name != "Heading 1" else 6)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.3


def add_page_number_footer(doc: Document) -> None:
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._r.append(fld)
        elif text == "PAGE":
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = " PAGE "
            run._r.append(instr)
        else:
            t = OxmlElement("w:t")
            t.text = text or ""
            run._r.append(t)
    _set_font(run, size=9)


def add_cover(doc: Document, title: str, subtitle: str, meta: list[tuple[str, str]]) -> None:
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run(title), cn=HEAD_FONT_CN, size=24, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run(subtitle), cn=HEAD_FONT_CN, size=15, bold=False)

    for _ in range(4):
        doc.add_paragraph()
    table = doc.add_table(rows=len(meta), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(meta):
        cell_k, cell_v = table.rows[i].cells
        cell_k.width, cell_v.width = Cm(4.2), Cm(8.0)
        pk = cell_k.paragraphs[0]
        pk.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_font(pk.add_run(k + "："), size=13)
        pv = cell_v.paragraphs[0]
        _set_font(pv.add_run(v), size=13)
    doc.add_page_break()


def add_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(p.add_run("目  录"), cn=HEAD_FONT_CN, size=18, bold=True)

    p = doc.add_paragraph()
    run = p.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    tail = OxmlElement("w:t")
    tail.text = "（在 Word 中右键此处 → 更新域，即可生成带页码的目录）"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, tail, end):
        run._r.append(el)
    _set_font(run, size=10.5)


INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def add_inline(par, text: str, size: float = 12, bold: bool = False, mono_all=False):
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            _set_font(par.add_run(piece[2:-2]), size=size, bold=True)
        elif piece.startswith("`") and piece.endswith("`"):
            _set_font(par.add_run(piece[1:-1]), size=size - 1, mono=True)
        else:
            _set_font(par.add_run(piece), size=size, bold=bold, mono=mono_all)


def add_body(doc: Document, text: str, indent=True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    add_inline(p, text.strip())


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.5
    add_inline(p, text.strip())


def add_code(doc: Document, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = 1.0
        pf.space_after = Pt(0)
        pf.left_indent = Cm(0.6)
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F4F7")
        p._p.get_or_add_pPr().append(shd)
        _set_font(p.add_run(line if line else " "), size=9, mono=True)


def add_caption(doc: Document, text: str, keep_next: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.keep_with_next = keep_next
    _set_font(p.add_run(text), cn=HEAD_FONT_CN, size=10.5, bold=True)


def set_three_line(table) -> None:
    """三线表：仅保留表顶线、表头下线与表底线，无竖线。"""
    tbl_pr = table._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 12), ("bottom", 12), ("left", 0), ("right", 0),
                     ("insideH", 0), ("insideV", 0)):
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), "single" if sz else "none")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tbl_pr.append(borders)
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tcb = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "0")
        bottom.set(qn("w:color"), "000000")
        tcb.append(bottom)
        tc_pr.append(tcb)


def add_table(doc: Document, rows: list[list[str]], three_line: bool = False) -> None:
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if three_line:
        set_three_line(table)

    # 按内容长度分配列宽（总宽 15.4 cm），避免表头被挤成两行
    weights = []
    for j in range(cols):
        longest = max(len(re.sub(r"[`*]", "", r[j])) if j < len(r) else 0 for r in rows)
        weights.append(max(4, min(24, longest)))
    total = sum(weights)
    widths = [Cm(15.4 * w / total) for w in weights]
    for j, w in enumerate(widths):
        for row in table.rows:
            row.cells[j].width = w
    for i, row in enumerate(rows):
        for j in range(cols):
            cell = table.rows[i].cells[j]
            cell.paragraphs[0].text = ""
            par = cell.paragraphs[0]
            par.paragraph_format.line_spacing = 1.15
            par.paragraph_format.space_after = Pt(0)
            add_inline(par, row[j] if j < len(row) else "", size=9.5, bold=(i == 0))
    # 表头跨页重复 + 单行不跨页断开
    hdr = OxmlElement("w:tblHeader")
    table.rows[0]._tr.get_or_add_trPr().append(hdr)
    for row in table.rows:
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
    # 整表尽量不跨页：除最后一行外，其余行与下一行保持同页
    for row in table.rows[:-1]:
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(doc: Document, path: Path, alt: str) -> None:
    if not path.exists():
        print("[警告] 缺图：", path)
        return
    width = Cm(15.0)
    try:                                     # 竖长图缩窄，避免整页只放得下一张图
        raw = path.read_bytes()[:24]
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            w = int.from_bytes(raw[16:20], "big")
            h = int.from_bytes(raw[20:24], "big")
            if w and h / w > 0.95:
                width = Cm(12.2)
    except OSError:
        pass
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(path), width=width)
    add_caption(doc, alt)


CAPTION = re.compile(r"^(表|图)\s*(\d+)\s+\S")


def render_md(doc: Document, md_path: Path, part: str, level_shift: int = 0,
              three_line: bool = False, text: str | None = None) -> None:
    raw = text if text is not None else md_path.read_text(encoding="utf-8")
    lines = raw.split("\n")
    i = 0
    buf: list[str] = []

    def flush():
        nonlocal buf
        if buf:
            add_body(doc, " ".join(x.strip() for x in buf))
            buf = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush()
            i += 1
            block = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            add_code(doc, block)
            i += 1
            continue

        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if m:
            flush()
            add_image(doc, (md_path.parent / m.group(2)).resolve(), m.group(1))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            flush()
            rows = []
            header = [c.strip() for c in stripped.strip("|").split("|")]
            rows.append(header)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            add_table(doc, rows, three_line=three_line)
            continue

        if CAPTION.match(stripped) and stripped.startswith("表"):
            flush()
            add_caption(doc, stripped, keep_next=True)
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1:
                i += 1
                continue                     # 文档大标题由封面承担
            if text == "摘要":
                text = "摘要（%s）" % part
            doc.add_heading(text, level=max(1, min(level + level_shift, 4)))
            i += 1
            continue

        if re.match(r"^---+$", stripped):
            flush()
            i += 1
            continue

        if stripped.startswith(">"):
            flush()
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.line_spacing = 1.4
            add_inline(p, stripped.lstrip("> ").strip(), size=10.5)
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x44, 0x50, 0x5C)
            i += 1
            continue

        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            flush()
            text = re.sub(r"^([-*]|\d+\.)\s+", "", stripped)
            i += 1
            while (i < len(lines) and lines[i].startswith("  ") and lines[i].strip()
                   and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
                   and not lines[i].strip().startswith(("|", "```", "#", ">"))):
                text += " " + lines[i].strip()      # 列表项的换行续写
                i += 1
            add_bullet(doc, text)
            continue

        if not stripped:
            flush()
            i += 1
            continue

        buf.append(line)
        i += 1

    flush()


def part_title(doc: Document, text: str) -> None:
    doc.add_page_break()
    h = doc.add_heading("", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_font(h.add_run(text), cn=HEAD_FONT_CN, size=18, bold=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 Word 报告（合并版 / 课程论文正式稿）")
    ap.add_argument("--mode", choices=["merged", "paper"], default="merged")
    ap.add_argument("--review", default=str(ROOT / "REVIEW.md"))
    ap.add_argument("--report", default=str(ROOT / "REPORT.md"))
    ap.add_argument("--paper", default=str(ROOT / "PAPER.md"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "报告_合并.docx"))
    ap.add_argument("--title", default="基于执行反馈的科研数据分析 Agent Harness 递归自我改进")
    ap.add_argument("--subtitle", default="《深度学习》期末大作业 · 文献综述与实验报告")
    ap.add_argument("--meta", default="")
    args = ap.parse_args(argv)

    doc = Document()
    setup(doc)
    add_page_number_footer(doc)

    if args.mode == "paper":
        raw = Path(args.paper).read_text(encoding="utf-8")
        marker = "<!-- ABSTRACT_END -->"
        head, body = (raw.split(marker, 1) + [""])[:2] if marker in raw else ("", raw)
        add_cover(doc, args.title, args.subtitle, [
            ("课程名称", "深度学习"),
            ("学生姓名", "（请填写）"),
            ("学　　号", "（请填写）"),
            ("专　　业", "（请填写）"),
            ("指导教师", "（请填写）"),
            ("完成日期", "2026 年 12 月 27 日"),
        ])
        if head.strip():
            render_md(doc, Path(args.paper), "论文", level_shift=-1,
                      three_line=True, text=head)
            doc.add_page_break()
        add_toc(doc)
        doc.add_page_break()
        render_md(doc, Path(args.paper), "论文", level_shift=-1,
                  three_line=True, text=body)
    else:
        add_cover(doc, args.title, args.subtitle, [
            ("课程名称", "深度学习"),
            ("学生姓名", "（请填写）"),
            ("学　　号", "（请填写）"),
            ("专　　业", "（请填写）"),
            ("完成日期", "2026 年 12 月 27 日"),
        ])
        add_toc(doc)

        part_title(doc, "第一部分　文献综述：大模型的递归自我改进（RSI）")
        render_md(doc, Path(args.review), "文献综述")

        part_title(doc, "第二部分　实验报告：三组正式对照（full 90 题）")
        render_md(doc, Path(args.report), "实验报告")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print("WROTE", out, out.stat().st_size, "B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
