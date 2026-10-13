"""Build the proposal .docx (NeurIPS-like page geometry) and a plain-text dump for checking.

Usage: python build_docx.py <out.docx> <out_dump.md>
Needs python-docx on sys.path (installed into the scratchpad with pip --target).
"""

import importlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pylib"))
sys.path.insert(0, HERE)

from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

content = importlib.import_module("content")

FONT = "Times New Roman"
MONO = "Courier New"
TEXT_W = 5.5  # inches, NeurIPS text width

# ---------------------------------------------------------------- citations
order: list[str] = []


def cite_numbers(keys):
    nums = []
    for k in keys:
        if k not in content.REFERENCES:
            raise KeyError(f"no reference for {k}")
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    return nums


def format_cite(nums):
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return "[" + ", ".join(parts) + "]"


def resolve_cites(text):
    return re.sub(r"\[@([^\]]+)\]", lambda m: format_cite(cite_numbers([k.strip() for k in m.group(1).split(",")])),
                  text)


# ---------------------------------------------------------------- markup -> runs
def parse(text):
    """Return a list of (text, style) with style = dict(bold, italic, code, script)."""
    runs, buf = [], []
    bold = italic = code = False
    script = []  # stack of 'sub' / 'sup'

    def flush():
        if buf:
            runs.append(("".join(buf), dict(bold=bold, italic=italic, code=code,
                                             script=script[-1] if script else None)))
            buf.clear()

    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            buf.append(text[i + 1])
            i += 2
            continue
        if text.startswith("**", i):
            flush(); bold = not bold; i += 2; continue
        if c == "*":
            flush(); italic = not italic; i += 1; continue
        if c == "`":
            flush(); code = not code; i += 1; continue
        if text.startswith("_{", i):
            flush(); script.append("sub"); i += 2; continue
        if text.startswith("^{", i):
            flush(); script.append("sup"); i += 2; continue
        if c == "}" and script:
            flush(); script.pop(); i += 1; continue
        buf.append(c)
        i += 1
    flush()
    assert not (bold or italic or code or script), f"unbalanced markup in: {text[:80]}"
    return runs


def plain(text):
    """Markup -> readable plain text for the dump (sub as _x, sup as ^x)."""
    out, cur, cur_script = [], [], None
    for t, st in parse(resolve_cites(text)) + [("", dict(script="end"))]:
        if st["script"] != cur_script and cur:
            seg = "".join(cur)
            out.append(seg if cur_script is None else
                       ("_" if cur_script == "sub" else "^") + (seg if len(seg) == 1 else "{" + seg + "}"))
            cur = []
        cur_script = st["script"]
        cur.append(t)
    return "".join(out)


def add_runs(par, text, size=None, base_bold=False, base_italic=False):
    for t, st in parse(resolve_cites(text)):
        r = par.add_run(t)
        r.bold = st["bold"] or base_bold or None
        r.italic = st["italic"] or base_italic or None
        if st["code"]:
            r.font.name = MONO
            r.font.size = Pt((size or 10) - 1)
        elif size:
            r.font.size = Pt(size)
        if st["script"] == "sub":
            r.font.subscript = True
        elif st["script"] == "sup":
            r.font.superscript = True
    return par


# ---------------------------------------------------------------- docx helpers
def set_cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, (sz, color) in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        borders.append(el)


def para_border(par, top=None, bottom=None):
    pPr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    for name, spec in (("top", top), ("bottom", bottom)):
        if spec:
            el = OxmlElement(f"w:{name}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(spec))
            el.set(qn("w:space"), "4")
            el.set(qn("w:color"), "000000")
            bdr.append(el)
    pPr.append(bdr)


def fmt(par, before=0, after=5.5, align=None, keep=False, indent=None, hanging=None):
    pf = par.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.0
    if align is not None:
        par.alignment = align
    if keep:
        pf.keep_with_next = True
    if indent is not None:
        pf.left_indent = Inches(indent)
    if hanging is not None:
        pf.first_line_indent = Inches(-hanging)
    return par


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = Inches(1.5)
    sec.top_margin = sec.bottom_margin = Inches(1.0)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(5.5)
    st.paragraph_format.line_spacing = 1.0
    for name, size in (("Title", 17), ("Heading 1", 12)):
        h = doc.styles[name]
        h.font.name = FONT
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.append(fonts)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if fonts.get(qn(a)) is not None:
                del fonts.attrib[qn(a)]
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------- build
def build(out_docx, out_dump):
    doc = Document()
    setup(doc)
    dump = []
    body_words = 0

    for block in content.BLOCKS:
        kind = block[0]
        if kind == "title":
            p = doc.add_paragraph(style="Title")
            fmt(p, before=0, after=14, align=WD_ALIGN_PARAGRAPH.CENTER)
            para_border(p, top=24, bottom=8)
            add_runs(p, block[1])
            dump.append(f"# {plain(block[1])}\n")
        elif kind == "authors":
            p = fmt(doc.add_paragraph(), after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
            for k, (name, _) in enumerate(content.AUTHORS):
                if k:
                    p.add_run("       ")
                r = p.add_run(name)
                r.bold = True
            p = fmt(doc.add_paragraph(), after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run("     ".join(e for _, e in content.AUTHORS))
            r.font.name = MONO
            r.font.size = Pt(9)
            p = fmt(doc.add_paragraph(), after=12, align=WD_ALIGN_PARAGRAPH.CENTER)
            add_runs(p, content.AFFIL, size=9)
            dump.append("Authors: " + ", ".join(f"{n} ({e})" for n, e in content.AUTHORS))
            dump.append(content.AFFIL + "\n")
        elif kind == "h":
            p = doc.add_paragraph(style="Heading 1")
            fmt(p, before=8, after=4, keep=True)
            add_runs(p, block[1])
            dump.append(f"\n## {plain(block[1])}\n")
        elif kind == "p":
            p = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_runs(p, block[1])
            txt = plain(block[1])
            body_words += len(txt.split())
            dump.append(txt + "\n")
        elif kind == "eq":
            p = fmt(doc.add_paragraph(), before=1, after=3)
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            add_runs(p, block[1])
            p.add_run(f"\t({block[2]})")
            txt = plain(block[1])
            body_words += len(txt.split())
            dump.append(f"    {txt}    ({block[2]})\n")
        elif kind == "figure":
            p = fmt(doc.add_paragraph(), before=2, after=2, align=WD_ALIGN_PARAGRAPH.CENTER, keep=True)
            p.add_run().add_picture(os.path.join(HERE, block[1]), width=Inches(TEXT_W))
            p = fmt(doc.add_paragraph(), after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_runs(p, block[2], size=9)
            dump.append(f"[FIGURE 1: {block[1]}]\nCaption: {plain(block[2])}\n")
        elif kind == "table":
            _, caption, header, rows, notes = block
            p = fmt(doc.add_paragraph(), before=2, after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep=True)
            add_runs(p, caption, size=9)
            widths = [2.05, 0.85, 0.85, 0.5, 1.25]
            t = doc.add_table(rows=1, cols=len(header))
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = False
            for j, h in enumerate(header):
                c = t.rows[0].cells[j]
                c.width = Inches(widths[j])
                cp = fmt(c.paragraphs[0], after=0,
                         align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
                add_runs(cp, h, size=8, base_bold=True)
                set_cell_border(c, top=(12, "000000"), bottom=(6, "000000"), left=(0, None), right=(0, None))
            dump.append("Caption: " + plain(caption))
            dump.append("| " + " | ".join(header) + " |")
            for k, row in enumerate(rows):
                cells = t.add_row().cells
                last = k == len(rows) - 1
                if row[0] == "group":
                    merged = cells[0].merge(cells[-1])
                    cp = fmt(merged.paragraphs[0], before=2, after=0)
                    add_runs(cp, row[1], size=8, base_italic=True)
                    dump.append(f"| *{plain(row[1])}* |")
                    cells_iter = [merged]
                else:
                    for j, v in enumerate(row):
                        cells[j].width = Inches(widths[j])
                        cp = fmt(cells[j].paragraphs[0], after=0,
                                 align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
                        add_runs(cp, v, size=8)
                    dump.append("| " + " | ".join(plain(v) for v in row) + " |")
                    cells_iter = cells
                for c in cells_iter:
                    set_cell_border(c, top=(0, None), left=(0, None), right=(0, None),
                                    bottom=(12, "000000") if last else (0, None))
            p = fmt(doc.add_paragraph(), before=3, after=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
            add_runs(p, notes, size=8)
            dump.append("Notes: " + plain(notes) + "\n")
        elif kind == "refs":
            p = doc.add_paragraph(style="Heading 1")
            fmt(p, before=10, after=4, keep=True)
            p.add_run("References")
            dump.append("\n## References\n")
            for n, key in enumerate(order, 1):
                p = fmt(doc.add_paragraph(), after=2, align=WD_ALIGN_PARAGRAPH.LEFT, indent=0.3, hanging=0.3)
                p.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))
                r = p.add_run(f"[{n}]\t")
                r.font.size = Pt(9)
                add_runs(p, content.REFERENCES[key], size=9)
                dump.append(f"[{n}] ({key}) {plain(content.REFERENCES[key])}")
        else:
            raise ValueError(kind)

    unused = set(content.REFERENCES) - set(order)
    doc.save(out_docx)
    with open(out_dump, "w", encoding="utf-8") as f:
        f.write("\n".join(dump) + "\n")
    print(f"saved {out_docx}; body words {body_words}; references {len(order)}; unused {sorted(unused)}")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
