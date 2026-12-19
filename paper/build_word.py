"""Builds paper/TRACE_paper.docx from paper/TRACE_paper.tex.

Needs: pip install pypandoc_binary python-docx pymupdf ; and an IEEE CSL file (ieee.csl).
Usage: python paper/build_word.py path/to/ieee.csl
Figures are converted from PDF to PNG, floats and equations are numbered in source order,
and citations are formatted by pandoc in IEEE style from trace.bib.
"""
import re, sys, shutil
from pathlib import Path
import pymupdf, pypandoc, docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = Path(__file__).resolve().parent
CSL = Path(sys.argv[1])
W = HERE / "_word"
shutil.rmtree(W, ignore_errors=True); (W / "figs").mkdir(parents=True)

tex = (HERE / "TRACE_paper.tex").read_text(encoding="utf-8")
body = tex.split("\\begin{document}")[1].split("\\end{document}")[0]

# ---- numbering of figures, tables and equations (source order, as LaTeX does) -----------------
def roman(n): return ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"][n - 1]
labels, nf, nt, ne = {}, 0, 0, 0
for m in re.finditer(r"\\begin\{(figure\*?|table|equation)\}(.*?)\\end\{\1\}", body, re.S):
    kind, inner = m.group(1), m.group(2)
    lab = re.search(r"\\label\{([^}]*)\}", inner)
    if kind.startswith("figure"): nf += 1; v = str(nf)
    elif kind == "table": nt += 1; v = roman(nt)
    else: ne += 1; v = str(ne)
    if lab: labels[lab.group(1)] = v

def fix_env(m):
    kind, inner = m.group(1), m.group(2)
    if kind == "equation":
        n = ne_counter.pop(0)
        inner = re.sub(r"\\label\{[^}]*\}\s*", "", inner).rstrip() + f" \\qquad ({n})\n"
        return "\\begin{equation}" + inner + "\\end{equation}"
    inner = re.sub(r"\\label\{[^}]*\}", "", inner)
    if kind.startswith("figure"):
        n = fig_counter.pop(0); inner = re.sub(r"\\caption\{", f"\\\\caption{{Fig. {n}. ", inner, 1)
    else:
        n = tab_counter.pop(0); inner = re.sub(r"\\caption\{", f"\\\\caption{{TABLE {n}. ", inner, 1)
    return "\\begin{figure}" + inner + "\\end{figure}" if kind.startswith("figure") else "\\begin{table}" + inner + "\\end{table}"

fig_counter = [str(i) for i in range(1, nf + 1)]
tab_counter = [roman(i) for i in range(1, nt + 1)]
ne_counter = list(range(1, ne + 1))
body = re.sub(r"\\begin\{(figure\*?|table|equation)\}(.*?)\\end\{\1\}", fix_env, body, flags=re.S)

body = re.sub(r"Eq\.~\\ref\{([^}]*)\}", lambda m: f"Eq.~({labels[m.group(1)]})", body)
body = re.sub(r"(Fig\.|Table)~\\ref\{([^}]*)\}", lambda m: f"{m.group(1)}~{labels[m.group(2)]}", body)
body = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels[m.group(1)], body)

# ---- IEEE heading numbers: I., II. for sections and A., B. for subsections ------------------------
ns_, nsub = 0, 0
def head(m):
    global ns_, nsub
    if m.group(1) == "section":
        ns_ += 1; nsub = 0; return "\\section*{" + roman(ns_) + ". " + m.group(2) + "}"
    nsub += 1; return "\\subsection*{" + "ABCDEFGHIJKLMNOP"[nsub - 1] + ". " + m.group(2) + "}"
body = re.sub(r"\\(section|subsection)\{([^}]*)\}", head, body)

# ---- figures: PDF to PNG, width mapped to the page text width ---------------------------------
def conv(m):
    opt, name = m.group(1), m.group(2)
    stem = Path(name).stem
    pdf = HERE / "figures_paper" / f"{stem}.pdf"
    png = W / "figs" / f"{stem}.png"
    pymupdf.open(pdf)[0].get_pixmap(dpi=200).save(png)
    w = re.search(r"width=([0-9.]*)\\(textwidth|columnwidth)", opt)
    frac = float(w.group(1) or 1) if w else 1.0
    frac = frac if w.group(2) == "textwidth" else frac * 0.72
    return f"\\includegraphics[width={min(frac, 0.98):.2f}\\textwidth]{{figs/{stem}.png}}"
body = re.sub(r"\\includegraphics\[([^\]]*)\]\{([^}]*)\}", conv, body)

# ---- IEEE-specific and layout commands pandoc cannot use --------------------------------------
body = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", body)
body = re.sub(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", lambda m: "\\noindent\\textit{Index Terms}: " + m.group(1).strip() + "\n", body, flags=re.S)
body = re.sub(r"\\(centering|footnotesize|small)\b", "", body)
body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", body)
body = re.sub(r"\\vspace\{[^}]*\}", "", body)
body = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", "\\\\section*{References}", body)
body = body.replace("\\maketitle", "")
title = re.search(r"\\title\{(.*?)\}\s*\\author", body, re.S).group(1)
body = re.sub(r"\\title\{.*?\}\s*\\author\{.*?\n\n", "", body, flags=re.S)
front = ("\\title{" + title + "}\n\\author{Selina Obiri Kwabea\\\\Department of Computer Science, Kwame Nkrumah University of Science and Technology (KNUST), Kumasi, Ghana\\\\"
         "Code and results: https://github.com/obirikwabea-byte/TRACE (folder xai-anti-forensics/)}\n\\date{}\n")
doc = "\\documentclass{article}\n\\begin{document}\n" + front + "\\maketitle\n" + body + "\n\\end{document}\n"
(W / "paper_for_pandoc.tex").write_text(doc, encoding="utf-8")

out = HERE / "TRACE_paper.docx"
pypandoc.convert_file(str(W / "paper_for_pandoc.tex"), "docx", format="latex", outputfile=str(out),
                      extra_args=["--citeproc", f"--bibliography={HERE / 'trace.bib'}", f"--csl={CSL}", f"--resource-path={W}",
                                  "--metadata=link-citations:false"])

# ---- styling ----------------------------------------------------------------------------------
d = docx.Document(str(out))
for s in d.sections:
    s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.9)
def setfont(style, size, bold=None, italic=None):
    f = style.font; f.name = "Times New Roman"; f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    f.color.rgb = None
for st in d.styles:
    if st.type != 1: continue
    n = st.name
    if n in ("Normal", "Body Text", "First Paragraph", "Compact", "Abstract", "Bibliography", "Footnote Text"): setfont(st, 10)
    elif n == "Title": setfont(st, 20, bold=True)
    elif n in ("Author", "Date"): setfont(st, 11)
    elif n == "Heading 1": setfont(st, 11, bold=True)
    elif n.startswith("Heading"): setfont(st, 10, bold=True, italic=True)
    elif n in ("Image Caption", "Table Caption", "Captioned Figure"): setfont(st, 9)
for p in d.paragraphs:
    sn = p.style.name
    if sn in ("Title", "Author", "Date"): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif sn in ("Body Text", "First Paragraph", "Abstract", "Compact"): p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if sn == "Heading 1": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if sn in ("Image Caption", "Table Caption", "Captioned Figure"): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p._p.xpath(".//w:drawing"): p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        if r.font.name is None and sn in ("Body Text", "First Paragraph", "Compact"): pass
def borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, sz in (("top", 8), ("bottom", 8)):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000"); b.append(e)
    tblPr.append(b)
    first = tbl.rows[0]
    for c in first.cells:
        tcPr = c._tc.get_or_add_tcPr(); bb = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); bb.append(e); tcPr.append(bb)
for t in d.tables:
    borders(t)
    t.alignment = 1
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c is not row.cells[0] else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs: r.font.size = Pt(9); r.font.name = "Times New Roman"
d.save(str(out))
print("wrote", out)
