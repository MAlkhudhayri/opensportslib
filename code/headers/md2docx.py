"""Render notes/paper_draft.md as a Word document.

This login node has no pandoc, LibreOffice, node or npm, so the conversion is
done directly with python-docx. Handles what the manuscript actually uses:
ATX headings, pipe tables, ordered and unordered lists, and inline bold,
italic and code. Built-in Heading styles are used so Word's navigation pane
and any table of contents pick the structure up.

    python md2docx.py [--title "..."] [-o out.docx] [input.md]
"""

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches, RGBColor

INLINE = re.compile(r"(\*\*.+?\*\*|(?<!\*)\*[^*]+?\*(?!\*)|`[^`]+?`)")
ROW = re.compile(r"^\s*\|(.+)\|\s*$")
SEP = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
ORDERED = re.compile(r"^(\d+)\.\s+")
BULLET = re.compile(r"^[-*]\s+")


def add_runs(par, text, bold=False, italic=False):
    """Write text into a paragraph, honouring **bold**, *italic* and `code`.

    Recurses, because the manuscript nests markup: a table cell reading
    ``**B3, `edges = none`**`` is bold on the outside and code on the inside,
    and a non-recursive pass emits the inner backticks literally.
    """
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            add_runs(par, piece[2:-2], True, italic)
        elif piece.startswith("`") and piece.endswith("`") and len(piece) > 2:
            r = par.add_run(piece[1:-1])
            r.bold, r.italic = bold, italic
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x40, 0x40, 0x40)
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            add_runs(par, piece[1:-1], bold, True)
        else:
            r = par.add_run(piece)
            r.bold, r.italic = bold, italic


def cells_of(line):
    return [c.strip() for c in ROW.match(line).group(1).split("|")]


def add_table(doc, rows):
    hdr, body = rows[0], rows[1:]
    t = doc.add_table(rows=len(rows), cols=len(hdr))
    t.style = "Table Grid"
    t.autofit = True
    for j, c in enumerate(hdr):
        add_runs(t.cell(0, j).paragraphs[0], c, bold=True)
    for i, row in enumerate(body, 1):
        for j in range(len(hdr)):
            add_runs(t.cell(i, j).paragraphs[0], row[j] if j < len(row) else "")
    doc.add_paragraph()


def convert(md, title=None):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Inches(1))
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(7)

    lines = md.split("\n")
    i, pending, first_h1 = 0, [], True
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("```"):
            # fenced code: verbatim, and crucially a leading # here is a shell
            # comment, not a heading
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i].rstrip()); i += 1
            i += 1
            for cl in block:
                par = doc.add_paragraph()
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.left_indent = Inches(0.25)
                r = par.add_run(cl or " ")
                r.font.name = "Consolas"
                r.font.size = Pt(9)
            doc.add_paragraph()
            continue
        if ROW.match(ln) and not SEP.match(ln):
            pending.append(cells_of(ln)); i += 1; continue
        if SEP.match(ln):
            i += 1; continue
        if pending:
            add_table(doc, pending); pending = []
        if not ln.strip() or ln.strip() == "---":
            i += 1; continue
        if ln.startswith("#"):
            lvl = len(ln) - len(ln.lstrip("#"))
            text = ln[lvl:].strip()
            if lvl == 1 and first_h1:
                first_h1 = False
                p = doc.add_heading("", level=0)
                add_runs(p, title or text)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                add_runs(doc.add_heading("", level=min(lvl, 4)), text)
            i += 1; continue
        if ORDERED.match(ln):
            add_runs(doc.add_paragraph(style="List Number"), ORDERED.sub("", ln))
            i += 1; continue
        if BULLET.match(ln):
            add_runs(doc.add_paragraph(style="List Bullet"), BULLET.sub("", ln))
            i += 1; continue
        add_runs(doc.add_paragraph(), ln)
        i += 1
    if pending:
        add_table(doc, pending)
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default="notes/paper_draft.md")
    ap.add_argument("-o", "--out", default="notes/manuscript.docx")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    d = convert(Path(a.src).read_text(), a.title)
    d.save(a.out)
    print(f"{a.src} -> {a.out}")
