"""Final project deck: problem, method, results and engineering impact, written as a research presentation.

Built like presentations/week10 and week11 (TA's reference deck as template). Every number comes from report/ (main.tex
and its saved outputs) or is checked in the logs under presentations/week11/evidence. Run from the repo root:

    venv/bin/python presentations/final/build_deck.py

Inline maths markup understood by every text helper (see _runs):
    ~x~     italic maths variable (Times New Roman)
    _{..}   subscript          ^{..}   superscript      (content may itself be ~italic~)
    T²      is rewritten to ~T~^{2},  τ_d  to ~τ~_{~d~}
Display equations are rendered with matplotlib mathtext in the STIX (Times-like) font, all at one size.
"""

import copy
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
FIGS = ROOT / "report" / "figs"
REF = ROOT / "references" / "Previous Project Reports" / "HPCL Project_08072026_external.pptx"
DECK = HERE / "HPCL Project_Final_Presentation.pptx"
TITLE_PT = 28
BODY = 16          # one body size for all text boxes
TBL = 14           # table cells
EQ_FS = 15         # one size for all display equations
MATH_FONT = "Times New Roman"
ASSETS.mkdir(exist_ok=True)

prs = Presentation(REF)
slides = list(prs.slides)
TITLE_SP = copy.deepcopy([s for s in slides[7].shapes if s.name == "Title 1"][0]._element)
sldIdLst = prs.slides._sldIdLst
COVER = list(sldIdLst)[0]
for sldId in list(sldIdLst)[1:]:
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)
LAYOUT = prs.slide_layouts[1]
TNR_BOLD = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", TITLE_PT)
SW = 13.333
SECTIONS = ["Motivation", "Method", "Scaling PC", "Results", "Conclusion"]


def new_slide(title_text, section=None):
    assert TNR_BOLD.getlength(title_text) < 930, f"title too long: {title_text}"
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    sp = copy.deepcopy(TITLE_SP)
    s.shapes._spTree.append(sp)
    ts = sp.findall(".//" + qn("a:t"))
    ts[0].text = title_text
    for t in ts[1:]:
        t.getparent().getparent().remove(t.getparent())
    for rpr in sp.findall(".//" + qn("a:rPr")) + sp.findall(".//" + qn("a:endParaRPr")):
        rpr.set("sz", str(TITLE_PT * 100))
    if section:
        progress(s, section)
    return s


# ----------------------------------------------------------------- text with inline maths
MATH = re.compile(r"(~[^~]+~|_\{[^}]*\}|\^\{[^}]*\})")
REPL = [("T²", "~T~^{2}"), ("τ_d", "~τ~_{~d~}")]


def _ital(tok):
    if len(tok) > 2 and tok.startswith("~") and tok.endswith("~"):
        return tok[1:-1], True
    return tok, False


def _runs(p, text, size=None, color=None, font=None):
    for a, b in REPL:
        text = text.replace(a, b)
    for i, part in enumerate(text.split("**")):
        if not part:
            continue
        for tok in MATH.split(part):
            if not tok:
                continue
            base = None
            if tok[:2] in ("_{", "^{") and tok.endswith("}"):
                base = "-25000" if tok[0] == "_" else "30000"
                tok = tok[2:-1]
            tok, ital = _ital(tok)
            if not tok:
                continue
            r = p.add_run()
            r.text = tok
            r.font.bold = True if i % 2 else None
            if ital:
                r.font.italic = True
            if ital or base:
                r.font.name = MATH_FONT
            elif font:
                r.font.name = font
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = RGBColor.from_string(color)
            if base:
                r._r.get_or_add_rPr().set("baseline", base)


def _bullet(p, indent=285750):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(indent))
    pPr.set("indent", str(-indent))
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def text_box(s, x, y, w, h, items, size=16, space=4):
    """items: str = bullet; ('H', str) = bold sub-heading; ('P', str) = plain paragraph."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for k, it in enumerate(items):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        if isinstance(it, tuple) and it[0] == "H":
            _runs(p, "**" + it[1] + "**", size=it[2] if len(it) > 2 else 20, color="1F3864")
            p.space_after = Pt(3)
            continue
        if isinstance(it, tuple) and it[0] == "P":
            _runs(p, it[1], size=size)
        else:
            _bullet(p)
            _runs(p, it, size=size)
        p.space_after = Pt(space)
    return tb


def caption(s, x, y, w, text, size=10, color="404040"):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.3))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    for k, part in enumerate(text.split("\v")):     # "\v": line break inside one paragraph
        if k:
            p.add_line_break()
        _runs(p, part, size=size, color=color)
    return tb


def picture(s, path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(s, x, y, w, rows, col_w, size=13, row_h=0.36, bold_first_col=False, align_first=PP_ALIGN.LEFT):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tb = shp.table
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tb.cell(i, j)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            txt = str(val)
            if bold_first_col and j == 0 and i > 0:
                txt = "**" + txt + "**"
            _runs(tf.paragraphs[0], txt, size=size)
            tf.paragraphs[0].alignment = align_first if j == 0 else PP_ALIGN.CENTER
    return tb


def box(s, x, y, w, h, text, fill, size=12, bold=False, color="000000", line="7F7F7F", dash=False,
        align=PP_ALIGN.CENTER, shape=MSO_SHAPE.RECTANGLE, anchor=MSO_ANCHOR.MIDDLE, bullets=False):
    shp = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        shp.line.color.rgb = RGBColor.from_string(line)
        shp.line.width = Pt(0.75)
        if dash:
            shp.line.dash_style = 4
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT if bullets else align
        if bullets:
            _bullet(p, indent=146304)
        _runs(p, ("**" + ln + "**") if (bold and i == 0) else ln, size=size, color=color)
    return shp


def arrow(s, x1, y1, x2, y2, color="404040", width=1.5, dash=False, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = 4
    if head:
        etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd")).set("type", "triangle")
    return c


def console(s, x, y, w, h, text, size=12):
    shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor.from_string("1E1E1E")
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_top = Inches(0.12)
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.name = "Consolas"
        r.font.color.rgb = RGBColor.from_string("E6E6E6")


def kpi(s, x, y, w, h, value, label, fill="DEEBF7", line="9DC3E6", vsize=26, lsize=12):
    shp = box(s, x, y, w, h, "", fill, line=line)
    tf = shp.text_frame
    _runs(tf.paragraphs[0], "**" + value + "**", size=vsize, color="1F3864")
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    p = tf.add_paragraph()
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, size=lsize, color="404040")
    return shp


def header(s, x, y, w, text, fill="2E75B6", h=0.42, size=16):
    return box(s, x, y, w, h, text, fill, size=size, bold=True, color="FFFFFF", line=None)


def takeaway(s, y, text, h=0.6, x=0.4, w=None):
    """Blue-bordered conclusion line under a figure."""
    return box(s, x, y, w or SW - 2 * x, h, text, "EAF1FB", size=BODY, line="5B9BD5", align=PP_ALIGN.LEFT)


def caution(s, x, y, w, h, text, size=BODY):
    return box(s, x, y, w, h, text, "FBE5D6", size=size, line="F4B183", align=PP_ALIGN.LEFT)


def src(s, text):
    caption(s, 0.4, 7.0, 8.3, "Source: " + text, size=10)


def progress(s, section, dark=False):
    """Small section tracker, bottom right: Motivation › Method › Scaling PC › Results › Conclusion."""
    tb = s.shapes.add_textbox(Inches(8.8), Inches(7.0), Inches(4.2), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    for i, name in enumerate(SECTIONS):
        r = p.add_run()
        r.text = name + ("" if i == len(SECTIONS) - 1 else "  ›  ")
        r.font.size = Pt(10)
        cur = name == section
        r.font.bold = True if cur else None
        if dark:
            r.font.color.rgb = RGBColor.from_string("FFFFFF" if cur else "C9D3E0")
        else:
            r.font.color.rgb = RGBColor.from_string("2E75B6" if cur else "A6A6A6")


def mix(c1, c2, f):
    """Blend hex colour c1 towards c2 by fraction f."""
    a = [int(c1[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(c2[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(x + (y - x) * f):02X}" for x, y in zip(a, b))


def blank_slide():
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    return s


def tline(s, x, y, w, h, text, size, color, font=None, align=PP_ALIGN.LEFT, space=0):
    """Free text, one paragraph per line; **bold** and inline maths markup allowed."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        _runs(p, ln, size=size, color=color, font=font)
    return tb


def grad_rect(s, x, y, w, h, color, a0=100000, a1=0, ang=0):
    """Rectangle filled with one colour whose opacity runs from a0 to a1 (1/1000 %) along angle ang (deg)."""
    shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.line.fill.background()
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    for tag in ("a:solidFill", "a:noFill", "a:gradFill"):
        for el in spPr.findall(qn(tag)):
            spPr.remove(el)
    g = etree.fromstring(
        f'<a:gradFill xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" rotWithShape="1"><a:gsLst>'
        f'<a:gs pos="0"><a:srgbClr val="{color}"><a:alpha val="{a0}"/></a:srgbClr></a:gs>'
        f'<a:gs pos="100000"><a:srgbClr val="{color}"><a:alpha val="{a1}"/></a:srgbClr></a:gs>'
        f'</a:gsLst><a:lin ang="{ang * 60000}" scaled="0"/></a:gradFill>')
    spPr.find(qn("a:prstGeom")).addnext(g)
    return shp


def divider(num, name, sub, items, icon, bg, section=None):
    """Section divider: full-colour slide, large section number, name, contents list and a section icon."""
    s = blank_slide()
    box(s, 0, 0, SW, 7.5, "", bg, line=None)
    if num:
        tline(s, 0.55, 0.35, 4.0, 2.2, f"{int(num):02d}", 110, mix(bg, "FFFFFF", 0.22), font="Times New Roman")
    box(s, 0.7, 2.75, 0.9, 0.09, "", "F4B183", line=None)
    tline(s, 0.65, 2.9, 7.6, 1.0, "**" + name + "**", 44, "FFFFFF", font="Times New Roman")
    tline(s, 0.7, 3.85, 7.2, 0.8, sub, 18, mix(bg, "FFFFFF", 0.78))
    tline(s, 0.7, 4.75, 7.2, 0.35, "**IN THIS SECTION**", 12, "F4B183")
    tline(s, 0.7, 5.1, 7.2, 1.8, "\n".join("›  " + it for it in items), 15, mix(bg, "FFFFFF", 0.9), space=3)
    box(s, 8.45, 1.45, 4.3, 4.3, "", mix(bg, "FFFFFF", 0.10), line=mix(bg, "FFFFFF", 0.25), shape=MSO_SHAPE.OVAL)
    picture(s, icon, 8.45 + 0.85, 1.45 + 0.85, w=2.6, h=2.6)
    if section:
        progress(s, section, dark=True)
    return s


def node(s, x, y, text, fill="DEEBF7", w=0.8, h=0.48, size=14, line="1F3864"):
    return box(s, x, y, w, h, text, fill, size=size, line=line, shape=MSO_SHAPE.OVAL)


def chevrons(s, y, steps, h_head=0.65, h_body=None, h_out=None, size_body=14, bw=2.35, gap=0.19, bullets=False):
    """steps: (head, fill, body, out). Returns bottom y."""
    for i, (h_, fill, what, out) in enumerate(steps):
        x = 0.4 + i * (bw + gap)
        box(s, x, y, bw, h_head, h_, fill, size=BODY, bold=True, line="1F3864",
            shape=MSO_SHAPE.PENTAGON if i < len(steps) - 1 else MSO_SHAPE.RECTANGLE)
        yy = y + h_head + 0.15
        if h_body:
            box(s, x, yy, bw, h_body, what, "FFFFFF", size=size_body, line="5B9BD5", bullets=bullets,
                anchor=MSO_ANCHOR.TOP if bullets else MSO_ANCHOR.MIDDLE)
            yy += h_body + 0.15
        if h_out:
            box(s, x, yy, bw, h_out, out, fill, size=BODY, bold=True, dash=True)
            yy += h_out
    return yy


# ----------------------------------------------------------------- display equations
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.titlelocation": "left",
                     "mathtext.fontset": "stix"})
BLUE, DARK, ORANGE, GREEN, GREY, RED = "#2E75B6", "#1F3864", "#C55A11", "#548235", "#7F7F7F", "#C00000"


def eq_img(name, lines, w_in, fs=EQ_FS, bg="#F8F8F8", head=None):
    h = 0.25 + 0.6 * len(lines) + (0.45 if head else 0)
    fig = plt.figure(figsize=(w_in, h), dpi=200)
    fig.patch.set_facecolor(bg)
    y0 = 1 - 0.22 / h
    if head:
        fig.text(0.03, y0, head, fontsize=14, fontweight="bold", va="center", family="STIXGeneral", color=DARK)
        y0 -= 0.45 / h
    for i, txt in enumerate(lines):
        fig.text(0.04, y0 - (0.6 * (i + 0.5)) / h, txt, fontsize=fs, va="center", family="STIXGeneral")
    fig.savefig(ASSETS / name, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return ASSETS / name


def pic_fit(s, path, x, y, maxw, maxh):
    w0, h0 = Image.open(path).size
    sc = min(maxw / w0, maxh / h0)
    return picture(s, path, x, y, w=w0 * sc, h=h0 * sc)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ================================================================= figures made here (deck numbers only)
def fig_pc_steps():
    pos = {"A": (0, 1), "B": (0, -1), "C": (1.4, 0), "D": (2.8, 0), "E": (4.0, 0.9)}
    names = list(pos)
    allpairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    skel = [("A", "C"), ("B", "C"), ("C", "D"), ("D", "E")]
    panels = [("1  Complete graph", allpairs, [], "10 edges"),
              ("2  Remove separated pairs", skel, [], "4 edges"),
              ("3  Orient colliders", [("C", "D"), ("D", "E")], [("A", "C"), ("B", "C")], "2 arrows"),
              ("4  Propagate", [], [("A", "C"), ("B", "C"), ("C", "D"), ("D", "E")], "4 arrows")]
    fig, axs = plt.subplots(1, 4, figsize=(12.6, 2.7), layout="constrained")
    for ax, (t, und, dirs, note) in zip(axs, panels):
        ax.set_title(t, fontsize=13, fontweight="bold", color=DARK)
        for a, b in und:
            ax.plot(*zip(pos[a], pos[b]), color=GREY, lw=1.6, zorder=1)
        for a, b in dirs:
            ax.annotate("", xy=pos[b], xytext=pos[a], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2, shrinkA=13, shrinkB=13))
        for n, (x, y) in pos.items():
            ax.scatter([x], [y], s=520, color="#DEEBF7", edgecolor=DARK, zorder=3)
            ax.text(x, y, n, ha="center", va="center", fontsize=13, fontweight="bold", zorder=4)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(-1.5, 1.5)
        ax.axis("off")
        ax.text(2.0, -1.45, note, ha="center", fontsize=12, color=GREY)
    fig.savefig(ASSETS / "pc_steps.png", dpi=200)
    plt.close(fig)
    return ASSETS / "pc_steps.png"


def fig_recall_vs_alarm():
    """Detector operating points against the chance diagonal (recall = alarm rate)."""
    pts = [("95th", 100.0, 100.0), ("97.5th", 97.4, 98.1), ("99th (used)", 78.8, 82.5), ("99.5th", 61.2, 68.2)]
    fig, ax = plt.subplots(figsize=(6.4, 4.3), layout="constrained")
    ax.fill_between([50, 102], [50, 102], 50, color="#EEEEEE", zorder=0)
    ax.plot([50, 102], [50, 102], ls="--", color=GREY, lw=1.4)
    ax.text(88, 63, "no better than chance\n(recall = alarm rate)", color=GREY, fontsize=11, ha="center")
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", color=BLUE, lw=2, ms=8, zorder=3)
    where = {"95th": (64, 101.5), "97.5th": (64, 97), "99th (used)": (57, 87), "99.5th": (51, 76)}
    for lab, a, r in pts:
        ax.annotate(f"{lab}: {r:.1f} vs {a:.1f}", xy=(a, r), xytext=where[lab], fontsize=11, color=DARK,
                    fontweight="bold" if "used" in lab else None,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkB=6))
    ax.annotate("", xy=(78.8, 82.5), xytext=(78.8, 78.8),
                arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.8))
    ax.text(79.8, 79.6, "+3.7 pts", color=ORANGE, fontsize=12, fontweight="bold")
    ax.set_xlim(50, 102)
    ax.set_ylim(50, 104)
    ax.set_xlabel("alarm rate in normal 60-min windows (%)")
    ax.set_ylabel("recall: flares flagged (%)")
    _clean(ax)
    fig.savefig(ASSETS / "recall_vs_alarm.png", dpi=200)
    plt.close(fig)
    return ASSETS / "recall_vs_alarm.png"


def fig_units():
    U = [("CCR", 35.2, 21.2), ("LOUP", 28.7, 20.1), ("SEU3", 24.0, 13.5), ("SEU2", 16.8, 10.4), ("PG", 21.1, 14.9),
         ("ISOM", 29.7, 31.8), ("PDA", 20.2, 21.3), ("DIU", 13.2, 11.1), ("ISOM_3", 13.3, 12.0), ("CDU", 8.5, 10.0),
         ("SEU1", 7.5, 5.6), ("DHT", 5.3, 4.3), ("DAK", 0.1, 1.1)]
    hi = {"CCR", "LOUP", "SEU3", "SEU2"}
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    ax.fill_between([0, 38], [0, 38], 0, color="#EEEEEE", zorder=0)
    ax.plot([0, 38], [0, 38], ls="--", color=GREY, lw=1.4)
    ax.text(23.5, 24.6, "chance line", color=GREY, fontsize=11, rotation=33)
    offs = {"PG": (0.6, -1.6), "PDA": (0.6, -1.8), "ISOM": (-4.8, 1.0), "DIU": (-3.2, 0.8), "ISOM_3": (0.6, -1.6),
            "CDU": (0.6, -1.4), "SEU1": (-3.6, 0.6), "DHT": (0.6, -1.4), "DAK": (0.6, 0.4)}
    for n, rec, alm in U:
        c = BLUE if n in hi else GREY
        ax.scatter([alm], [rec], s=70, color=c, zorder=3)
        dx, dy = offs.get(n, (0.6, 0.6))
        ax.text(alm + dx, rec + dy, n, fontsize=11, color=c, fontweight="bold" if n in hi else None)
    ax.set_xlim(0, 38)
    ax.set_ylim(0, 38)
    ax.set_xlabel("unit alarm rate in normal windows (%)  = chance level")
    ax.set_ylabel("unit recall (%)")
    _clean(ax)
    fig.savefig(ASSETS / "units_scatter.png", dpi=200)
    plt.close(fig)
    return ASSETS / "units_scatter.png"


def fig_stage():
    st = [("Correlation", 0.041), ("Level 0", 0.002), ("Level 1", 0.493), ("Levels 2 to 5", 4.024),
          ("Colliders", 0.069), ("Meek rules", 0.004)]
    fig, ax = plt.subplots(figsize=(6.0, 3.3), layout="constrained")
    y = np.arange(len(st))[::-1]
    ax.barh(y, [s[1] for s in st], color=BLUE)
    for yi, s in zip(y, st):
        ax.text(s[1] + 0.06, yi, f"{s[1]:.3f} s", va="center", fontsize=11)
    ax.set_yticks(y, [s[0] for s in st])
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("wall-clock seconds, total 4.64 s")
    _clean(ax)
    fig.savefig(ASSETS / "stage.png", dpi=200)
    plt.close(fig)
    return ASSETS / "stage.png"


def fig_edges_depth():
    lab = ["complete", "0", "1", "2", "3", "4", "5"]
    e = [32131, 29208, 8898, 1784, 1194, 1029, 984]
    fig, ax = plt.subplots(figsize=(6.0, 3.3), layout="constrained")
    ax.plot(range(7), e, "-o", color=BLUE, lw=2, ms=7)
    for i, v in enumerate(e):
        ax.text(i, v * 1.25, f"{v:,}", ha="center", fontsize=10, fontweight="bold" if i == 6 else None)
    ax.set_yscale("log")
    ax.set_ylim(500, 80000)
    ax.set_xticks(range(7), lab)
    ax.set_xlabel("after conditioning depth")
    ax.set_ylabel("edges remaining")
    _clean(ax)
    fig.savefig(ASSETS / "edges_depth.png", dpi=200)
    plt.close(fig)
    return ASSETS / "edges_depth.png"


def fig_speedup():
    rows = [("80 nodes, N = 5,000\n(6 runs)", 335.9, 546.8), ("20 nodes, N = 1,000\n(15 runs)", 34.5, 94.0)]
    fig, ax = plt.subplots(figsize=(7.0, 2.6), layout="constrained")
    for i, (lab, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=BLUE, lw=10, solid_capstyle="butt")
        ax.text(lo / 1.12, i, f"{lo:g}×", ha="right", va="center", fontsize=11)
        ax.text(hi * 1.12, i, f"{hi:g}×", ha="left", va="center", fontsize=11, fontweight="bold")
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(10, 2000)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("speed-up over causal-learn (log scale)")
    _clean(ax)
    fig.savefig(ASSETS / "speedup.png", dpi=200)
    plt.close(fig)
    return ASSETS / "speedup.png"


def fig_meek_rules():
    panels = [
        (r"R1:  $i\to j - k \;\Rightarrow\; j\to k$", {"i": (0, 0), "j": (1, 0), "k": (2, 0)},
         [], [("i", "j")], [("j", "k")]),
        (r"R2:  $i\to j\to k,\ i - k \;\Rightarrow\; i\to k$", {"i": (0, 0), "j": (1, 0.9), "k": (2, 0)},
         [], [("i", "j"), ("j", "k")], [("i", "k")]),
        (r"R3:  kite $\Rightarrow\; i\to l$", {"i": (1, 1.1), "j": (0, 0.3), "k": (2, 0.3), "l": (1, -0.5)},
         [("i", "j"), ("i", "k")], [("j", "l"), ("k", "l")], [("i", "l")]),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
    for ax, (t, pos, und, old, new) in zip(axs, panels):
        ax.set_title(t, fontsize=11, color=DARK)
        for a, b in und:
            ax.plot(*zip(pos[a], pos[b]), color=GREY, lw=1.6, zorder=1)
        for edges, col in ((old, ORANGE), (new, GREEN)):
            for a, b in edges:
                ax.annotate("", xy=pos[b], xytext=pos[a], zorder=1,
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2, shrinkA=11, shrinkB=11))
        for n, (x, y) in pos.items():
            ax.scatter([x], [y], s=330, color="#DEEBF7", edgecolor=DARK, zorder=3)
            ax.text(x, y, f"${n}$", ha="center", va="center", fontsize=13, zorder=4)
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(-0.85, 1.45)
        ax.axis("off")
    fig.savefig(ASSETS / "meek_rules.png", dpi=200)
    plt.close(fig)
    return ASSETS / "meek_rules.png"


def fig_causal_top():
    """Most frequent rank-1 drums of the causal T² ranking (report/sections/results.tex, Step 9 output)."""
    D = [("99D12", 40), ("99T06", 38), ("T-2001 naphtha stabilizer", 36), ("17T1 O/H line", 28),
         ("Nitrogen tanker header", 26), ("Chiller condenser E4091A(N)", 26), ("LPG vaporizer overhead", 24),
         ("99T02", 22)]
    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    y = np.arange(len(D))[::-1]
    ax.barh(y, [d[1] for d in D], color=BLUE)
    for yi, (_, v) in zip(y, D):
        ax.text(v + 0.6, yi, str(v), va="center", fontsize=11)
    ax.set_yticks(y, [d[0] for d in D])
    ax.set_xlim(0, 46)
    ax.set_xlabel("flares with this drum ranked first (of 1,294)")
    _clean(ax)
    fig.savefig(ASSETS / "causal_top.png", dpi=200)
    plt.close(fig)
    return ASSETS / "causal_top.png"


FLAME_BG = "1F3864"


def fig_icon(kind):
    """White line icon on a transparent background for the section dividers."""
    W, LW = "white", 7
    fig, ax = plt.subplots(figsize=(4, 4))
    fig.patch.set_alpha(0)
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    t = np.linspace(0, 2 * np.pi, 400)
    if kind == "flame":                      # motivation: a flare
        def drop(sx, sy, cx, cy, bend):
            x, y = np.sin(t) * np.sin(t / 2) ** 1.5, np.cos(t)
            x = x + bend * ((y + 1) / 2) ** 3
            return sx * x + cx, sy * y + cy
        ax.fill(*drop(0.72, 1.0, 0.08, 0.0, 0.28), color=W)
        ax.fill(*drop(0.34, 0.5, -0.42, -0.42, -0.45), color=W)
        ax.fill(*drop(0.30, 0.42, 0.06, -0.52, 0.12), color="#" + mix(FLAME_BG, "FFFFFF", 0.10))
    elif kind == "network":                  # methodology: data -> causal graph
        P = {"a": (-0.75, 0.6), "b": (-0.75, -0.6), "c": (0, 0), "d": (0.75, 0.6), "e": (0.75, -0.6)}
        for u, v in [("a", "c"), ("b", "c"), ("c", "d"), ("c", "e"), ("a", "d")]:
            ax.annotate("", xy=P[v], xytext=P[u], arrowprops=dict(arrowstyle="-|>", color=W, lw=5,
                                                                    mutation_scale=28, shrinkA=26, shrinkB=26))
        for x0, y0 in P.values():
            ax.add_patch(plt.Circle((x0, y0), 0.2, fill=False, ec=W, lw=LW))
    elif kind == "gauge":                    # scaling: speed
        a = np.linspace(np.radians(210), np.radians(-30), 200)
        ax.plot(0.95 * np.cos(a), 0.95 * np.sin(a) - 0.1, color=W, lw=LW + 2, solid_capstyle="round")
        for ang in np.linspace(210, -30, 7):
            r = np.radians(ang)
            ax.plot([0.68 * np.cos(r), 0.82 * np.cos(r)], [0.68 * np.sin(r) - 0.1, 0.82 * np.sin(r) - 0.1],
                    color=W, lw=4)
        r = np.radians(20)
        ax.plot([0, 0.72 * np.cos(r)], [-0.1, 0.72 * np.sin(r) - 0.1], color=W, lw=LW + 1, solid_capstyle="round")
        ax.add_patch(plt.Circle((0, -0.1), 0.11, color=W))
    elif kind == "bars":                     # results: evidence
        ax.plot([-0.95, -0.95, 0.95], [0.95, -0.85, -0.85], color=W, lw=LW, solid_joinstyle="round")
        for x0, hgt in zip([-0.6, -0.2, 0.2, 0.6], [0.55, 0.95, 0.75, 1.45]):
            ax.add_patch(plt.Rectangle((x0 - 0.13, -0.85), 0.26, hgt, color=W))
    elif kind == "check":                    # conclusions: verdict
        ax.add_patch(plt.Circle((0, 0), 0.95, fill=False, ec=W, lw=LW))
        ax.plot([-0.45, -0.1, 0.5], [0.0, -0.38, 0.4], color=W, lw=LW + 3, solid_capstyle="round",
                solid_joinstyle="round")
    elif kind == "layers":                   # backup: extra material
        ax.fill([-0.9, 0, 0.9, 0], [0.45, 0.85, 0.45, 0.05], color=W, ec=W, lw=LW, joinstyle="round")
        for dy in (0.0, -0.45):
            ax.plot([-0.9, 0, 0.9], [dy + 0.2, dy - 0.2, dy + 0.2], color=W, lw=LW, solid_joinstyle="round",
                    solid_capstyle="round")
    path = ASSETS / f"icon_{kind}.png"
    fig.savefig(path, dpi=150, transparent=True)
    plt.close(fig)
    return path


ICON = {k: fig_icon(k) for k in ("flame", "network", "gauge", "bars", "check", "layers")}
F_STEPS, F_RA, F_UNITS, F_STAGE = fig_pc_steps(), fig_recall_vs_alarm(), fig_units(), fig_stage()
F_EDGES, F_SPEED, F_MEEK, F_CTOP = fig_edges_depth(), fig_speedup(), fig_meek_rules(), fig_causal_top()

EQ_FLARE = eq_img("eq_flare.png", [r"$F=(f_1+f_2-f_3)\,/\,1000$   [MT/h]"], 4.6,
                  head="Refinery-wide flare flow")
EQ_FLARE_FULL = eq_img("eq_flare_full.png", [
    r"$F=(f_1+f_2-f_3)\,/\,1000$   [MT/h]",
    r"$f_1$: 509fi5201",
    r"$f_2$: LRflare + LREflare + 99fi4601",
    r"$f_3$: $\mathrm{44ft2505}\times\mathrm{509mw5101}\,/\,22.414$"], 7.0, head="Flare flow from five flare-header tags")
EQ_T2 = eq_img("eq_t2.png", [
    r"$u_i=(x_i-\mu_i)/\sigma_i,\qquad t_j=\sum_i u_i\,P_{ij}$",
    r"$\bar t_j(t)=\frac{1}{w}\sum_{r=0}^{w-1}t_j(t-r),\qquad T^2_w(t)=\sum_j(\bar t_j-\mu_{y,j})^2/s_j^2$",
    r"alarm if $T^2_w(t)>\tau_d$ for some $t$ in the 60 min before a flare"],
    7.4, head="Drum score and alarm (fitted on normal rows only)")
EQ_FZ = eq_img("eq_fz.png", [
    r"$z=\dfrac{1}{2}\ln\dfrac{1+\hat\rho_{ij\cdot S}}{1-\hat\rho_{ij\cdot S}}$",
    r"statistic $=\sqrt{N-|S|-3}\;|z|$"], 4.6)
EQ_DECOMP = eq_img("eq_decomp.png", [
    r"$T^2_w(t)=\sum_j Z_j(t)^2,\qquad Z_j=(\bar t_j-\mu_{y,j})\,/\,s_j$   (one term per drum PC)",
    r"$\beta_j=\mathbf{R}_{\mathrm{Pa},\mathrm{Pa}}^{-1}\mathbf{R}_{\mathrm{Pa},j},\qquad"
    r"\sigma^2_{j\cdot\mathrm{Pa}}=1-\beta_j^{\top}\mathbf{R}_{\mathrm{Pa},j}$",
    r"$T_{j\cdot\mathrm{Pa}}(t)=\dfrac{Z_j(t)-\sum_k\beta_{jk}\,Z_{p_k}(t)}{\sigma_{j\cdot\mathrm{Pa}}}$",
    r"rank nodes by $\max_{t\in W_e}\,T^2_{j\cdot\mathrm{Pa}}(t)\,/\,\tau_j$"],
    6.9, head="From one T² per drum to one causal term per PC (Li, Jin and Shi 2008)")
EQ_CAUSAL = eq_img("eq_causal.png", [
    r"$\beta_j=\mathbf{R}_{\mathrm{Pa},\mathrm{Pa}}^{-1}\mathbf{R}_{\mathrm{Pa},j},\qquad"
    r"\sigma^2_{j\cdot\mathrm{Pa}}=1-\beta_j^{\top}\mathbf{R}_{\mathrm{Pa},j}$",
    r"$T_{j\cdot\mathrm{Pa}}(t)=\dfrac{Z_j(t)-\sum_k\beta_{jk}\,Z_{p_k}(t)}{\sigma_{j\cdot\mathrm{Pa}}}$",
    r"rank nodes by $\max_{t\in W_e}\,T^2_{j\cdot\mathrm{Pa}}(t)\,/\,\tau_j$"],
    7.0, head="Li, Jin and Shi (2008) applied to the drum-PC graph")
EQ_VEC = eq_img("eq_vec.png", [
    r"$c_\ell=\tanh\!\left(z_{1-\alpha/2}/\sqrt{N-\ell-3}\right)$:  independent iff $|\rho_{ij\cdot S}|<c_\ell$",
    r"$\rho_{ij\cdot k}=\dfrac{r_{ij}-r_{ik}\,r_{jk}}{\sqrt{(1-r_{ik}^2)(1-r_{jk}^2)}}$  for all edges $\times$ all $k$ at once"],
    7.3, head="The test as a threshold on the correlation matrix")
EQ_MEEK = eq_img("eq_meek.png", [
    r"$D_{ij}=A_{ij}\wedge\neg A_{ji}\;(i\to j),\quad U_{ij}=A_{ij}\wedge A_{ji}\;(i - j),\quad N_{ij}=\neg(A_{ij}\vee A_{ji})$",
    r"$\mathrm{R1}:\;U\wedge(D^{\top}N>0)\;\Rightarrow\;j\to k$      ($i\to j - k$;  $i,k$ not adjacent)",
    r"$\mathrm{R2}:\;U\wedge(D\,D>0)\;\Rightarrow\;i\to k$      ($i\to j\to k$;  $i - k$)",
    r"$\mathrm{R3}:\;U_{il}\wedge\sum_{j,k}U_{ij}U_{ik}D_{jl}D_{kl}N_{jk}>0\;\Rightarrow\;i\to l$"],
    12.4, head=r"Orientation on the adjacency matrix $A$ ($p\times p$)")

# ================================================================= 1 cover
# Built from scratch; only the refinery-flare photo is reused from the template cover, which is then removed.
old_cover = prs.slides.get(int(COVER.get("id")))
photo = next(sh for sh in old_cover.shapes if sh.shape_type == 13)          # 13 = PICTURE
PHOTO = ASSETS / f"cover_photo.{photo.image.ext}"
PHOTO.write_bytes(photo.image.blob)
prs.part.drop_rel(COVER.rId)
sldIdLst.remove(COVER)

NAVY = "0E1F3A"
s = blank_slide()
box(s, 0, 0, SW, 7.5, "", NAVY, line=None)
PX, PW = 5.6, SW - 5.6
pic = picture(s, PHOTO, PX, 0, w=PW, h=7.5)
w0, h0 = Image.open(PHOTO).size
a, tgt = w0 / h0, PW / 7.5
if a > tgt:
    pic.crop_left = pic.crop_right = (1 - tgt / a) / 2
else:
    pic.crop_top = pic.crop_bottom = (1 - a / tgt) / 2
grad_rect(s, PX, 0, PW, 7.5, NAVY, 30000, 30000)                          # even tint over the photo
grad_rect(s, PX - 0.01, 0, 3.4, 7.5, NAVY, 100000, 0)                     # fade photo into the panel
box(s, 0.7, 0.95, 0.9, 0.09, "", "ED7D31", line=None)
tline(s, 0.7, 1.15, 6.0, 0.4, "**HPCL PROJECT  ·  FINAL PRESENTATION**", 14, "F4B183")
tline(s, 0.65, 1.6, 6.2, 2.4, "**Causal Discovery for Flaring Root-Cause Attribution in Refinery Process Data**", 34,
      "FFFFFF", font="Times New Roman")
tline(s, 0.7, 3.95, 5.9, 0.8, "Ranking the drums behind every flare from one year of plant data", 18, "BDD7EE")
box(s, 0.7, 4.85, 5.6, 0.02, "", "4A6490", line=None)
x = 0.7
for txt, w in [("1,294 flares", 1.55), ("301 drums", 1.35), ("984-edge causal graph", 2.45)]:
    box(s, x, 5.05, w, 0.42, txt, "1F3864", size=13, bold=True, color="FFFFFF", line="2E75B6",
        shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    x += w + 0.15
tline(s, 0.7, 5.75, 6.2, 1.4, "**Gyanendra  ·  Harsh Chavda**\nGuides: Mani Bhushan, Brijesh Kumar", 16, "FFFFFF",
      space=2)
tline(s, 0.7, 6.55, 6.4, 0.6, "Department of Chemical Engineering, Indian Institute of Technology Bombay", 12, "9DB0C8")

divider("1", "Background and Motivation", "The flaring problem, the plant data and how it was cleaned",
        ["The flaring problem", "One year of plant data", "Cleaning and flare events"],
        ICON["flame"], FLAME_BG, "Motivation")

# ================================================================= 2 agenda (before the problem slide)
s = new_slide("Agenda", "Motivation")
AGENDA = [("Background and Motivation", "1F3864",
           "The flaring problem  ·  One year of plant data on 301 drums  ·  Cleaning and flare events"),
          ("Methodology", "2F5233",
           "Pipeline overview  ·  Choice of causal method  ·  PC in brief  ·  T² decomposition"),
          ("Scaling the PC Algorithm", "3E2A5E",
           "PC-stable and vectorised PC  ·  Matrix orientation  ·  Verification against causal-learn  ·  "
           "Timing on the plant data"),
          ("Results", "8A3A0E",
           "The causal graph  ·  What to trust  ·  Detection against chance  ·  Causal root-cause ranking"),
          ("Conclusions", "1D5C63", "What was achieved and its limits  ·  Next steps")]
for i, (name, col, topics) in enumerate(AGENDA):
    y = 1.25 + i * 1.03
    box(s, 1.3, y, 11.7, 0.88, "", mix(col, "FFFFFF", 0.9), line=None)
    box(s, 0.4, y, 0.9, 0.88, f"{i + 1:02d}", col, size=24, bold=True, color="FFFFFF", line=None)
    tline(s, 1.5, y + 0.2, 3.3, 0.5, "**" + name + "**", 18, col)
    tline(s, 4.9, y + 0.12, 8.0, 0.7, topics, 14, "404040")
    tb = s.shapes[-1].text_frame
    tb.vertical_anchor = MSO_ANCHOR.MIDDLE
caption(s, 0.4, 6.5, 12.5, "Backup slides at the end: threshold sensitivity, direction stability, equations and data "
        "definitions.", size=12)

# ================================================================= 2 problem
s = new_slide("Flares waste raw material, and no record says what caused them", "Motivation")
CHAIN = ["Process upset\nin a unit", "Drum pressure\nrises", "Safety valve\n(PSV) relieves", "Gas routed to\nflare header",
         "Flare burns\nthe gas"]
for i, t in enumerate(CHAIN):
    x = 0.4 + i * 2.575
    box(s, x, 1.15, 2.2, 0.85, t, "FBE5D6" if i == 4 else "DEEBF7", size=14, bold=False, line="1F3864",
        shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    if i < 4:
        arrow(s, x + 2.22, 1.575, x + 2.555, 1.575, color="1F3864", width=2)
caption(s, 0.4, 2.02, 8, "Schematic of how a drum upset reaches the flare. Our task runs this chain backwards.", size=11)
text_box(s, 0.4, 2.45, 6.4, 3.7, [
    ("H", "Problem", BODY + 4),
    "Flaring wastes feedstock, emits combustion products and is visible to regulators.",
    "Engineers investigate each event by reading historian trends by hand; the **root cause is not recorded**.",
    ("H", "Task", BODY + 4),
    "For every flare, **rank the drums** that left normal operation before it.",
    ("P", "**Drum**: one process vessel or equipment item, monitored through the pressure and temperature "
          "measurements on it (defined on the data slide).")],
    size=BODY, space=7)
for i, (v, l) in enumerate([("1,294", "flare events in one year"), ("3.6", "flares per day, on average"),
                            ("31 %", "of days (113 of 362) with flaring"), ("126 min", "mean flare duration")]):
    kpi(s, 7.2 + (i % 2) * 3.0, 2.5 + (i // 2) * 1.2, 2.85, 1.08, v, l, vsize=24)
caution(s, 7.2, 4.95, 5.85, 1.15, "**Evaluation limit:** no ground-truth root cause exists per flare, so detection is "
        "scored against recorded events; a ranked drum cannot be certified as the true origin.", size=14)
takeaway(s, 6.3, "**Objective:** drum data → causal graph → T² detection → trace each flare to a drum.")
src(s, "report/main.tex (introduction); drum_pca_pc/outputs/flare_detection_events.csv.")

# ================================================================= 4 data
s = new_slide("We analysed one year of one-minute data on 301 drums in 13 units", "Motivation")
FUN = [("13", "refinery units"), ("301", "drums"), ("376", "pressure and temperature\nmeasurements recorded"),
       ("523,084", "one-minute rows")]
for i, (v, l) in enumerate(FUN):
    x = 0.4 + i * 3.15
    shp = box(s, x, 1.15, 2.95, 1.1, "", ["DEEBF7", "E2F0D9", "EDE2F6", "FFF2CC"][i], line="1F3864",
              shape=MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON)
    tf = shp.text_frame
    _runs(tf.paragraphs[0], "**" + v + "**", size=22, color="1F3864")
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    for ln in l.split("\n"):
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        _runs(p, ln, size=11, color="404040")
# what is a drum (schematic)
caption(s, 0.4, 2.45, 6.0, "**What is a drum?**", size=16, color="1F3864")
box(s, 0.4, 2.9, 3.2, 2.0, "", "DEEBF7", line="1F3864", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
caption(s, 0.5, 2.95, 3.0, "**Drum**, e.g. a reflux drum (schematic)", size=12, color="1F3864")
for k, (lab, c) in enumerate([("P", "2E75B6"), ("T", "C55A11"), ("P", "2E75B6")]):
    box(s, 0.65 + k * 0.95, 3.55, 0.65, 0.65, lab, "FFFFFF", size=16, bold=True, color=c, line=c, shape=MSO_SHAPE.OVAL)
caption(s, 0.5, 4.3, 3.0, "its pressure (P) and temperature (T) measurements", size=11)
arrow(s, 3.65, 3.9, 4.35, 3.9, color="1F3864", width=2)
caption(s, 3.68, 3.55, 0.7, "PCA", size=11)
node(s, 4.45, 3.35, "PC_{1}", w=0.85, h=0.48)
node(s, 4.45, 4.0, "PC_{2}", w=0.85, h=0.48)
caption(s, 5.35, 3.55, 1.2, "1 to 3 drum PCs", size=11)
text_box(s, 0.4, 5.0, 6.1, 1.2, [
    ("P", "A **drum** is one process vessel or equipment item listed in the plant's PSV sheets, together with the "
          "measurements on it. **Every later step works on drums.**")], size=14)
rows = [["Item", "Value"],
        ["Period", "22 May 2025 to 21 May 2026, 1-min grid"],
        ["Units", "SEU1, SEU2, SEU3, DIU, ISOM, ISOM_3, PDA, LOUP, PG, DHT, CCR, DAK, CDU"],
        ["Measured", "Pressure and temperature only (no control-valve data)"]]
table(s, 6.8, 2.5, 6.2, rows, [1.5, 4.7], size=13, row_h=0.5, bold_first_col=True)
pic_fit(s, EQ_FLARE, 6.8, 4.65, 2.9, 0.95)
text_box(s, 9.85, 4.6, 3.2, 1.6, [
    ("P", "~F~: refinery-wide flare flow [MT/h]"),
    ("P", "~f~_{1}, ~f~_{2}, ~f~_{3}: flows from five flare-header instruments (backup)"),
    ("P", "No flow is tied to one unit, so every flare counts for **all units**.")], size=12, space=3)
takeaway(s, 6.3, "**Scale:** 301 drums over half a million minutes: too large to inspect by hand.")
src(s, "report/main.tex (Methodology, data description); drum_pca_pc.ipynb run log.")

# ================================================================= 5 preprocessing
s = new_slide("Cleaning left 251 of 301 drums usable and defined 1,294 flares", "Motivation")
STEPS = [("1  DATA", "DEEBF7", "420 PSV-sheet drums\n301 have data\n376 measurements\nOne 1-min grid",
          "301 drums\n**523,084 rows**"),
         ("2  CLEAN", "E2F0D9", "Drop >10 % missing\nDrop constant\nDrop constant slope\nDrop negatives\n"
          "285 of 376 kept", "253 drums\n**523,084 rows**"),
         ("3  SCREEN", "EDE2F6", "Drop near-constant\nDrop flat (>99.9 % zero steps)\nNo duplicates\n"
          "282 of 285 kept", "251 drums\n**523,084 rows**"),
         ("4  FLARES", "FBE5D6", "Flow ~F~ ≥ 1.5 MT/h\nLasting at least 30 min\nRuns not merged", "1,294 events"),
         ("5  NORMAL", "FFF2CC", "Remove each flare\nRemove the 60 min before it",
          "251 drums\n**310,439 rows (59.3 %)**")]
chevrons(s, 1.2, STEPS, h_head=0.65, h_body=1.6, h_out=0.75, size_body=BODY, bullets=True)
# proportional bars: all PSV-sheet drums by fate, rows used for fitting
BW = 9.6
BARS = [("Drums (420)", [(251, "251 usable: at least one clean measurement", "2E75B6", "FFFFFF", 13, True),
                         (50, "50 lost in cleaning", "A6A6A6", "FFFFFF", 12, True),
                         (119, "119 with no data in the dataset", "D9D9D9", "000000", 12, False)], 420),
        ("Minutes", [(310439, "310,439 normal rows (59.3 %): models fitted here", "548235", "FFFFFF", 13, True),
                     (212645, "flares and 60 min before", "D9D9D9", "000000", 12, False)], 523084)]
for k, (lab, segs, tot) in enumerate(BARS):
    y = 4.65 + k * 0.62
    caption(s, 0.4, y + 0.08, 2.4, "**" + lab + "**", size=14, color="1F3864")
    x = 2.9
    for n, txt, fill, col, sz, bd in segs:
        w = BW * n / tot
        box(s, x, y, w, 0.48, txt, fill, size=sz, color=col, line=None, bold=bd)
        x += w
takeaway(s, 6.3, "**Why it matters:** an alarm limit learned from normal rows is only as good as this definition of normal.")
src(s, "drum_pca_pc/drum_pca_pc.ipynb (config, cleaning and flare-labelling cells); report/main.tex.")

divider("2", "Methodology", "How drum signals become a causal graph, an alarm and a ranking",
        ["Pipeline overview", "Choice of causal method", "PC in brief", "T² decomposition"],
        ICON["network"], "2F5233", "Method")

# ================================================================= 6 pipeline overview (moved up)
s = new_slide("One pipeline turns drum signals into a graph, an alarm and a ranking", "Method")
STEPS = [("1  DRUM PCA", "DEEBF7", "Summarise each drum's measurements by 1 to 3 principal components (≥ 80 % variance)",
          "251 usable drums\n→ 254 PCs (graph nodes)"),
         ("2  GRAPH", "E2F0D9", "Link drums: one PC-stable run over all drum PCs (Fisher-z, ~α~ = 0.01, depth ≤ 5)",
          "254 nodes\n984 edges"),
         ("3  ALARM", "FBE5D6", "Standard Hotelling T² per drum; alarm if above τ_d (99th pct. of normal rows) in the 60 min before a flare",
          "1,068 of 1,294\nflares flagged"),
         ("4  CAUSAL RANK", "FFF2CC", "Rank drum PCs by the movement their graph parents do not explain "
          "(causal T²)", "top 3 drums\nper flare")]
BW4 = (12.5 - 3 * 0.19) / 4
chevrons(s, 1.2, STEPS, h_head=0.65, h_body=1.9, h_out=0.9, bw=BW4)
box(s, 0.4 + (BW4 + 0.19), 5.0, 3 * BW4 + 2 * 0.19, 0.75,
    "**Step 4 uses the graph from step 2:** each drum PC is credited only for movement its graph parents do not "
    "explain, so blame moves towards where a deviation starts (details at the end of this section).", "F2F2F2",
    size=14, line="7F7F7F", dash=True, align=PP_ALIGN.LEFT)
takeaway(s, 6.3, "**Design:** PCA makes drums comparable; T² flags when a drum leaves normal; the graph points to its source.")
src(s, "report/main.tex (Methodology); drum_pca_pc.ipynb Steps 3 to 7 and 9.")

# ================================================================= 7 why PC
s = new_slide("We reviewed four causal methods and ran the PC family on the plant", "Method")
rows = [["Method", "Needs", "What we did"],
        ["PC", "independent samples", "Run on drum principal components"],
        ["PCMCI+", "stationarity, lagged links", "Reviewed, not run on the plant"],
        ["VAR-LiNGAM", "linear dynamics, non-Gaussian residuals", "Reviewed, not run on the plant"],
        ["Lag-specific transfer entropy", "large samples for density estimates", "Reviewed, not run on the plant"]]
table(s, 0.4, 1.15, 12.5, rows, [3.4, 4.6, 4.5], size=TBL, row_h=0.42, bold_first_col=True)
caption(s, 0.4, 3.3, 12.5, "With hundreds of drum signals over 523,084 minutes, lag-based methods were hard to apply "
        "at plant scale. **Design chosen (schematic):**", size=14)
for i, (d, pcs) in enumerate([("Drum A: measurements ~x~_{1} … ~x~_{4}", ["A1", "A2"]),
                              ("Drum B: measurements ~x~_{5} … ~x~_{7}", ["B1"]),
                              ("Drum C: measurements ~x~_{8}, ~x~_{9}", ["C1"])]):
    y = 3.75 + i * 0.75
    box(s, 0.4, y, 2.6, 0.55, d, "F2F2F2", size=13, line="7F7F7F")
    arrow(s, 3.02, y + 0.275, 3.6, y + 0.275, color="1F3864")
    caption(s, 3.0, y - 0.18, 0.7, "PCA", size=10)
    for k, pc in enumerate(pcs):
        node(s, 3.65 + k * 0.85, y + 0.04, pc[0] + "_{" + pc[1] + "}", w=0.75, h=0.46, size=13)
G = {"A1": (6.3, 3.75), "A2": (6.3, 5.3), "B1": (7.8, 4.5), "C1": (9.3, 3.75)}
NW, NH = 0.75, 0.46
for a, b in [("A1", "B1"), ("A2", "B1"), ("B1", "C1"), ("A1", "C1")]:
    (x1, y1), (x2, y2) = G[a], G[b]
    arrow(s, x1 + NW / 2, y1 + NH / 2, x2 + NW / 2, y2 + NH / 2, color="404040", width=1.5, head=False)
arrow(s, 6.3 + NW / 2, 3.75 + NH, 6.3 + NW / 2, 5.3, color="C00000", width=1.5, dash=True, head=False)
caption(s, 5.0, 4.4, 1.3, "✗ no edge\vwithin drum", size=11, color="C00000")
for n, (x, y) in G.items():
    node(s, x, y, n[0] + "_{" + n[1] + "}", fill="E2F0D9", w=NW, h=NH, size=13)
caption(s, 6.3, 5.85, 4, "one PC graph over all drum PCs", size=11)
text_box(s, 10.3, 3.7, 2.7, 2.4, [
    "A drum's own PCs are uncorrelated by construction.",
    "So a per-drum PC run is empty: **links appear only between drums**."], size=14, space=6)
takeaway(s, 6.3, "**Trade-off:** PC assumes independent samples; process data are autocorrelated. We quantify this later.")
src(s, "report/main.tex (Background, shortlisting; Methodology, joint PC algorithm).")

# ================================================================= 9 PC in brief (context; full algorithm in section 3)
s = new_slide("PC builds the graph by deleting links the data can explain away", "Method")
STEPS = [("1  START", "DEEBF7", "Link every drum PC to every other drum PC", "254 PCs\n32,131 links"),
         ("2  TEST", "E2F0D9", "Delete a link if the pair is independent given some set of other PCs",
          "984 links kept"),
         ("3  ORIENT", "EDE2F6", "Turn links into arrows where the data force a direction", "arrows:\nwhich PC drives which"),
         ("4  USE", "FFF2CC", "Each PC's parents feed the T² decomposition (next slide)", "parents\nper PC")]
BW4 = (12.5 - 3 * 0.19) / 4
chevrons(s, 1.2, STEPS, h_head=0.65, h_body=1.6, h_out=0.9, bw=BW4)
box(s, 0.4, 4.75, 12.5, 1.1,
    "**Input and settings:** standardised scores of 254 drum PCs on 31,044 normal-operation rows (every 10th "
    "normal minute); Fisher-z independence test at ~α~ = 0.01; PC-stable; conditioning sets of up to 5 PCs. "
    "Section 3 explains each step and how we made it fast.", "F2F2F2", size=BODY, line="7F7F7F", dash=True,
    align=PP_ALIGN.LEFT)
takeaway(s, 6.3, "**Why PC here:** it needs only independence tests on normal data, and its arrows say which drum's "
         "movement explains which.")
src(s, "report/main.tex (Methodology; Background); drum_pca_pc.ipynb Step 4; parallel_pc_experiment/vectorized_pc.py.")

# ================================================================= 10 T2 decomposition (causal T2)
s = new_slide("We split each drum's T² into the part its graph parents cannot explain", "Method")
pic_fit(s, EQ_DECOMP, 0.4, 1.05, 6.9, 2.75)
caption(s, 0.4, 3.9, 6.9, "**What each symbol means**", size=13, color="1F3864")
text_box(s, 0.4, 4.17, 6.9, 2.0, [
    ("P", "~Z~_{~j~}(~t~): standardised score of drum PC ~j~ (the child) at minute ~t~; its square is PC ~j~'s share of T²"),
    ("P", "Pa(~j~) = {~p~_{1}, ~p~_{2}, …}: parents of PC ~j~ in the graph; ~Z~_{~p~}_{~k~}: score of the ~k~-th parent"),
    ("P", "**R**: correlation matrix of the scores on normal rows; **R**_{Pa,Pa}: among the parents; **R**_{Pa,}_{~j~}: "
          "parents with ~j~"),
    ("P", "~β~_{~j~} = (~β~_{~j1~}, ~β~_{~j2~}, …): weights that predict ~j~ from its parents"),
    ("P", "~σ~^{2}_{~j~}_{·Pa}: variance of ~j~ the parents leave unexplained (read ‘~j~ given Pa’)"),
    ("P", "~W~_{~e~}: the 60 min before flare ~e~; τ_{~j~}: 99th percentile of T²_{~j~}_{·Pa} on normal rows")],
    size=12, space=1)
box(s, 7.6, 1.05, 5.35, 3.0,
    "**Worked example: 31 May 2025, 12:31, six minutes before flare #22**\n"
    "Child: CCR E4091B(N) PC1. Its one parent: the twin condenser E4091A(N) PC1\n"
    "**1  Plain share:** ~Z~_{B} = −2.587, so ~Z~_{B}² = 6.694 of this drum's T² of 10.23\n"
    "**2  Fit on normal rows:** ~r~ = −0.947, so ~β~ = −0.947 and ~σ~² = 1 − 0.947² = 0.104\n"
    "**3  Expected from parent:** ~β~ · ~Z~_{A} = −0.947 × 3.014 = −2.853\n"
    "**4  Unexplained:** ~T~ = (−2.587 + 2.853) / √0.104 ≈ 0.83, ~T~² ≈ 0.68 < τ_{~j~} = 11.08: not flagged\n"
    "**5  Parent:** E4091A(N) PC1 has no parents, so ~T~ = ~Z~_{A} = 3.014, ~T~² = 9.08 > τ_{~j~} = 6.37: flagged\n"
    "Plain T² points at B; the decomposition moves the blame to A, where the move started.",
    "FFFFFF", size=12, line="C55A11", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
caution(s, 7.6, 4.2, 5.35, 1.4, "The graph is made a DAG (Dor–Tarsi: 3 forced steps, 15 reversed edges). **Check on "
        "310,438 normal rows:** terms are well scaled (s.d. 1.001), but Σ terms² differs from plain T² by **13.9 %** "
        "(median), so the DAG is **not exact**. Treat the ranking as exploratory.", size=12)
takeaway(s, 6.3, "**Result:** a ranking that credits a PC only for movement its graph parents do not explain.")
src(s, "report/main.tex (Methodology, causal decomposition); drum_pca_pc/causal_t2.py; outputs/causal_t2_nodes.csv; "
       "example recomputed from raw tags.")

divider("3", "Scaling the PC Algorithm", "Making a whole-plant causal graph fast and exactly reproducible",
        ["From PC to vectorised PC", "Vectorised independence tests", "Matrix orientation", "Verification against causal-learn",
         "Timing on the plant data"], ICON["gauge"], "3E2A5E", "Scaling PC")

# ================================================================= 8 traditional PC
s = new_slide("PC starts from every possible link and removes those the data explain", "Method")
pic_fit(s, F_STEPS, 1.35, 1.0, 10.6, 2.27)
caption(s, 0.4, 3.25, 12.5, "Step 2 uses the test below. Step 3: ~i~–~k~–~j~ with ~i~, ~j~ not adjacent and ~k~ ∉ ~S~ "
        "becomes ~i~ → ~k~ ← ~j~ (a collider). Step 4 spreads directions by Meek's rules.", size=12)
# (a) hypothesis
header(s, 0.4, 3.65, 4.0, "Hypothesis for each pair ~i~, ~j~", fill="2E75B6", h=0.42, size=14)
box(s, 0.4, 4.07, 4.0, 2.05,
    "**H_{0}:** ~ρ~_{~ij·S~} = 0\n~i~ and ~j~ are independent once the set ~S~ is known: no direct link\n\n"
    "**H_{1}:** ~ρ~_{~ij·S~} ≠ 0\n~i~ and ~j~ stay dependent given ~S~: a direct link", "FFFFFF", size=13,
    line="2E75B6", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
# (b) statistic
header(s, 4.55, 3.65, 4.2, "Fisher-z test statistic", fill="2E75B6", h=0.42, size=14)
pic_fit(s, EQ_FZ, 4.55, 4.07, 4.2, 1.0)
text_box(s, 4.55, 5.07, 4.2, 1.1, [
    ("P", "~ρ̂~_{~ij·S~}: sample correlation of ~i~ and ~j~ after removing the effect of the variables in ~S~"),
    ("P", "~N~: samples (31,044); |~S~|: number of variables in ~S~")], size=11, space=2)
# (c) decision
header(s, 8.9, 3.65, 4.1, "Decision at ~α~ = 0.01", fill="C55A11", h=0.42, size=14)
box(s, 8.9, 4.07, 4.1, 2.05,
    "**Statistic > ~z~_{1−~α~/2} = 2.576**\nreject H_{0} → dependent → **keep** the edge\n\n"
    "**Statistic ≤ 2.576**\ncannot reject H_{0} → independent given ~S~ → **delete** the edge and store ~S~",
    "FFFFFF", size=13, line="C55A11", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
takeaway(s, 6.3, "**Result:** a skeleton of related variables, with arrows only where the data force them.")
src(s, "report/main.tex (Background); Spirtes et al. 2000; Meek 1995.")

# ================================================================= 11 PC versions (timeline)
s = new_slide("PC-stable fixes the order problem, and our fast PC makes it practical", "Scaling PC")
VER = [("Traditional PC", "7F7F7F", "Edges deleted as found, so later tests depend on column order",
        "Reference behaviour (causal-learn)"),
       ("PC-stable", "2E75B6", "Neighbour sets frozen at each depth: skeleton independent of column order",
        "Identical skeleton in 5 column orders"),
       ("pc_fast", "548235", "Same rules and tests as causal-learn, with array operations; depth 0 and 1 only",
        "Matched causal-learn in a lab test (no log kept)"),
       ("Vectorised PC", "C55A11", "Any depth; Meek rules as matrix operations; multi-threaded",
        "Final version: depth 5, 984-edge graph")]
for i, (h_, col, what, status) in enumerate(VER):
    x = 0.4 + i * 3.2
    header(s, x, 1.25, 2.9, h_, fill=col, h=0.55, size=BODY + 1)
    box(s, x, 1.8, 2.9, 2.0, what, "FFFFFF", size=BODY, line=col)
    box(s, x, 3.95, 2.9, 1.0, status, "F2F2F2", size=14, line=col, dash=True)
    if i < 3:
        arrow(s, x + 2.92, 2.8, x + 3.18, 2.8, color="1F3864", width=2.5)
caption(s, 0.4, 4.98, 12.5, "status in this project", size=11)
text_box(s, 0.4, 5.35, 12.5, 0.7, [
    "Arrow directions can still depend on column order when collider decisions conflict (see results and backup)."],
    size=BODY)
takeaway(s, 6.3, "**Why we built our own:** the reference orientation step grows with pairs of triangles, which does not scale here.")
src(s, "report/main.tex (Background; Algorithms); Colombo and Maathuis 2014.")

# ================================================================= 12 vectorised idea
s = new_slide("Vectorised PC replaces list searches with array and matrix operations", "Scaling PC")
pic_fit(s, EQ_VEC, 0.4, 1.15, 7.3, 2.3)
console(s, 0.4, 3.65, 3.3, 1.45, "# reference: one by one\nfor edge in edges:\n  for S in subsets:\n"
        "    test(edge, S)", size=12)
arrow(s, 3.75, 4.375, 4.25, 4.375, color="1F3864", width=2.5)
console(s, 4.3, 3.65, 3.4, 1.45, "# vectorised: all edges at once\nrho = partial_corr(R)\nremove = |rho| < c[l]",
        size=12)
caption(s, 0.4, 5.15, 7.3, "~c~_{ℓ} depends only on the depth ℓ, so it is computed once per level. PC-stable freezes the "
        "neighbour sets, so all tests of one level are independent and can run in parallel.", size=12)
STG = [("Levels 0, 1", "matrix thresholds and one array formula for every edge"),
       ("Levels 2 to 5", "partial correlation from the inverse correlation sub-matrix; edge-parallel, multi-threaded"),
       ("Near the cut-off", "tests within 10^{−7} of the threshold are re-run with the reference formula"),
       ("Orientation", "colliders, then Meek rules as boolean matrices (next slide)")]
for i, (k, v) in enumerate(STG):
    box(s, 7.9, 1.2 + i * 1.2, 1.7, 1.05, k, "DEEBF7", size=BODY, bold=True, line="9DC3E6")
    box(s, 9.65, 1.2 + i * 1.2, 3.3, 1.05, v, "FFFFFF", size=14, line="9DC3E6", align=PP_ALIGN.LEFT)
takeaway(s, 6.3, "**Idea:** same decisions as the reference, computed for all edges at once.")
src(s, "report/main.tex (Algorithms); parallel_pc_experiment/vectorized_pc.py.")

# ================================================================= 13 orientation cost
s = new_slide("Matrix orientation avoids 4×10¹¹ triangle-pair scans", "Scaling PC")
pic_fit(s, FIGS / "complexity.png", 0.4, 1.15, 6.6, 4.95)
pic_fit(s, F_MEEK, 7.2, 1.15, 5.8, 2.1)
caption(s, 7.2, 3.25, 5.8, "orange: already oriented · green: orientation the rule adds · grey: undirected", size=11)
text_box(s, 7.2, 3.6, 5.8, 2.6, [
    "R1, R2: one ~p~ × ~p~ matrix product each; R3: one per node with ≥ 2 directed parents. Equations in backup.",
    "All rules fire at once and repeat until nothing changes: ~O~(~p~^{3}) per pass.",
    "**Valid because** Meek's rules reach the same fixed point in any order when a consistent DAG extension exists "
    "(Dor–Tarsi test); otherwise causal-learn's sequential sweep is replayed."], size=14, space=6)
takeaway(s, 6.3, "**Effect:** 4.1×10¹¹ pair scans become one 254 × 254 matrix product (1.6×10⁷ steps).")
src(s, "report/main.tex (Algorithms; Appendix, correctness proof); report/figs/complexity.png.")

# ================================================================= 14 verification
s = new_slide("Vectorised PC reproduced causal-learn exactly in 21 of 21 runs", "Scaling PC")
rows = [["Synthetic suite", "Runs", "Speed-up vs causal-learn"],
        ["20 nodes, ~N~ = 1,000", "15", "34.5× to 94.0×"],
        ["80 nodes, ~N~ = 5,000", "6", "335.9× to 546.8×"],
        ["All", "21", "identical in every run"]]
table(s, 0.4, 1.2, 7.4, rows, [3.0, 1.2, 3.2], size=TBL, row_h=0.5, bold_first_col=True)
pic_fit(s, F_SPEED, 0.4, 3.35, 7.4, 2.8)
for i, (v, l) in enumerate([("21 / 21", "runs identical"), ("546.8×", "largest speed-up")]):
    kpi(s, 8.3 + i * 2.4, 1.2, 2.25, 1.25, v, l, vsize=26)
text_box(s, 8.3, 2.6, 4.7, 1.7, [
    "Equal in every run: **skeleton, separating sets and final CPDAG**.",
    "Matrix Meek path in 15 runs, sequential fallback in 6: **both branches tested**.",
    "Exact re-tests needed in one run (one test)."], size=14, space=4)
caution(s, 8.3, 4.4, 4.65, 1.75, "**Scope.** The 21 runs are synthetic. On the plant, the 984-edge graph equals our "
        "committed result; no causal-learn run there is available. The pc_fast lab match has no log.", size=13)
takeaway(s, 6.3, "**Trust:** identical decisions on every tested graph, so the faster form can replace the reference.")
src(s, "presentations/week11/evidence/compare_small_medium.log; report/main.tex (Algorithms, equivalence).")

# ================================================================= 15 plant build
s = new_slide("On the plant data the depth-5 graph is built in 4.6 seconds", "Scaling PC")
pic_fit(s, F_STAGE, 0.4, 1.15, 6.2, 3.4)
pic_fit(s, F_EDGES, 6.8, 1.15, 6.2, 3.4)
text_box(s, 0.4, 4.75, 12.5, 1.4, [
    "254 nodes, 31,044 rows, ~α~ = 0.01, depth ≤ 5: **69.6 million** conditional-independence tests (reference count).",
    "Measured on one Apple M1 laptop (8 cores), single runs: 4.64 s and 4.27 s."], size=BODY, space=5)
takeaway(s, 6.3, "**Impact:** a whole-plant graph can be rebuilt in seconds for any period or setting.")
src(s, "presentations/week11/evidence/latest_config_check.log; report/main.tex (timing and depth tables).")

divider("4", "Results", "What the graph, the detector and the rankings show on one year of data",
        ["The causal graph", "What to trust", "Detection against chance", "Detection per unit", "Causal root-cause ranking"],
        ICON["bars"], "8A3A0E", "Results")

# ================================================================= 16 graph
s = new_slide("The graph links 254 drum PCs with 984 edges, most across units", "Results")
for i, (v, l) in enumerate([("984", "edges among 254 PC nodes"), ("62 %", "of edges cross units (612 of 984)"),
                            ("7.75", "mean degree (max 16)")]):
    kpi(s, 0.4 + i * 4.25, 1.15, 4.0, 0.95, v, l, vsize=22)
pic_fit(s, FIGS / "full_graph.png", 0.4, 2.25, 6.1, 3.65)
pic_fit(s, FIGS / "unit_heatmap.png", 6.8, 2.25, 6.2, 3.65)
caption(s, 0.4, 5.92, 12.5, "965 directed / 19 undirected; no within-drum edges. Most within-unit links: CCR 74, ISOM 62, PDA 55, LOUP 54.", size=11)
takeaway(s, 6.35, "**Reading:** the plant is strongly coupled across units; no process diagram exists yet to score these links.",
         h=0.55)
src(s, "drum_pca_pc/outputs/pc_edges.csv, pc_edges_unit_by_unit.csv; report/main.tex (Results, PC graph).")

# ================================================================= 17 trust
s = new_slide("Which drums are linked is reproducible, but directions and counts are not", "Results")
header(s, 0.4, 1.15, 6.1, "✓  Solid", fill="548235")
header(s, 6.8, 1.15, 6.1, "⚠  Not yet reliable", fill="C55A11")
SOLID = [("Same links in any order", "Skeleton identical in all 5 column orders tested."),
         ("Same answer as causal-learn", "21 of 21 synthetic runs identical."),
         ("Sparse graph", "Mean degree 7.75; no isolated node.")]
OPEN = [("Directions", "39 to 79 % of directions flip with column order."),
        ("Link count", "At the 10-min step, 91.5 % of unrelated pairs test as linked; about 150 effective samples."),
        ("Depth cap", "Edges were still removed at depth 5 (1,029 → 984)."),
        ("No process check", "62 % cross-unit links not compared with a flow diagram.")]
for i, (k, v) in enumerate(SOLID):
    box(s, 0.4, 1.7 + i * 1.5, 1.9, 1.35, k, "E2F0D9", size=BODY, bold=True, line="A9D18E")
    box(s, 2.35, 1.7 + i * 1.5, 4.15, 1.35, v, "FFFFFF", size=14, line="A9D18E", align=PP_ALIGN.LEFT)
for i, (k, v) in enumerate(OPEN):
    box(s, 6.8, 1.7 + i * 1.12, 1.9, 1.0, k, "FBE5D6", size=BODY, bold=True, line="F4B183")
    box(s, 8.75, 1.7 + i * 1.12, 4.15, 1.0, v, "FFFFFF", size=14, line="F4B183", align=PP_ALIGN.LEFT)
takeaway(s, 6.3, "**Consequence:** read the graph as exploratory structure, not as proven cause and effect.")
src(s, "report/main.tex (Results, Discussion); presentations/week11/evidence/order_test.log; autocorr_sweep/metrics.csv.")

# ================================================================= 18 detection
s = new_slide("T² flags 82.5 % of flares, but also alarms in 78.8 % of normal hours", "Results")
pic_fit(s, F_RA, 0.4, 1.1, 6.6, 4.45)
for i, (v, l) in enumerate([("1,068 / 1,294", "flares with an exceedance"), ("82.5 %", "recall"),
                            ("78.8 %", "alarm rate, normal hours"), ("3.7 pts", "margin over chance")]):
    kpi(s, 7.3 + (i % 2) * 2.9, 1.2 + (i // 2) * 1.5, 2.75, 1.35, v, l, vsize=24)
text_box(s, 7.3, 4.3, 5.6, 1.9, [
    "Cause: with one 99th-percentile limit per drum, some drum nearly always exceeds it.",
    "Lead time before flares: mean **41.4 min**, against **55.3 min** for chance alarms."], size=BODY, space=6)
takeaway(s, 6.3, "**Finding:** every threshold sits just above the chance line; raising it trades recall for a small margin.")
src(s, "report/main.tex (Results, detection, sensitivity); alarm rate = 1 − TN/4,890 normal 60-min windows.")

# ================================================================= 19 per unit
s = new_slide("Four units beat their own chance level, and the rest do not", "Results")
pic_fit(s, F_UNITS, 0.4, 1.1, 7.6, 4.9)
text_box(s, 8.3, 1.3, 4.7, 4.8, [
    "Points above the dashed line beat their own chance level.",
    "**Clear margin:** CCR (35.2 vs 21.2 %), LOUP (28.7 vs 20.1 %), SEU3 (24.0 vs 13.5 %), SEU2 (16.8 vs 10.4 %).",
    "**At or below chance:** ISOM and PDA, which also give the most false-alarm episodes (2,081 and 1,145)."],
    size=BODY, space=8)
takeaway(s, 6.3, "**Reading:** the plant-wide recall is a union of weak single-drum detectors, not one sensitive drum.")
src(s, "drum_pca_pc/outputs/confusion_matrix_per_unit.csv; report/main.tex (Results, per unit).")

# ================================================================= 20 ranking
s = new_slide("The causal ranking names candidate source drums for every flare", "Results")
pic_fit(s, F_CTOP, 0.4, 1.1, 7.9, 3.7)
for i, (v, l) in enumerate([("1,294", "flares ranked, top 3 drum PCs each"),
                            ("173", "different drums ranked first"),
                            ("0.0108", "concentration of rank-1 picks (Herfindahl; uniform = 0.0040): no drum dominates")]):
    kpi(s, 8.7, 1.15 + i * 1.12, 4.25, 1.0, v, l, vsize=22)
text_box(s, 0.4, 4.9, 8.0, 1.35, [
    "For each flare, drum PCs are ordered by max T²_{~j~}_{·Pa}/τ_{~j~} over the 60 min before it: the movement "
    "their graph parents do not explain.",
    "Each ranked PC lists its graph parents, so engineers can check the drums that should explain it."],
    size=14, space=4)
caution(s, 8.7, 4.6, 4.25, 1.55, "**Not yet validated:** no flares with known causes to score against, and no "
        "chance baseline for this ranking yet.", size=13)
takeaway(s, 6.3, "**Finding:** every flare gets a short list of candidate source drums; validation needs flares with known causes.")
src(s, "drum_pca_pc/outputs/root_causes_causal.csv; notebook Step 9; report/main.tex (Results, causal ranking).")

divider("5", "Conclusions", "What was achieved, where it falls short and what comes next",
        ["Achieved and limits", "Next steps"], ICON["check"], "1D5C63", "Conclusion")

# ================================================================= 22 conclusions (scorecard)
s = new_slide("The pipeline is a reusable asset, but detection is not yet usable", "Conclusion")
header(s, 2.9, 1.15, 4.95, "✓  Achieved", fill="2E75B6")
header(s, 8.0, 1.15, 4.95, "⚠  Limits", fill="C55A11")
SC = [("1  Pipeline and detection", "End-to-end pipeline on one year of data: usable drums → 254 PC nodes → causal graph → "
       "T² alarm with chance baselines.", "Recall 82.5 % against a 78.8 % alarm rate: margin 3.7 points."),
      ("2  Vectorised PC", "Identical to causal-learn in 21 of 21 runs, up to 546.8× faster; 984-edge graph in 4.6 s.",
       "Directions unstable; Fisher-z assumes independent samples; no process flow diagram to score the graph."),
      ("3  Causal T² ranking", "Implemented on the graph; all 1,294 flares ranked with parents listed.",
       "Not validated against known causes; the DAG is not exact (13.9 % gap).")]
for i, (k, a, b) in enumerate(SC):
    y = 1.7 + i * 1.5
    box(s, 0.4, y, 2.4, 1.35, k, "DEEBF7", size=BODY, bold=True, line="9DC3E6")
    box(s, 2.9, y, 4.95, 1.35, a, "FFFFFF", size=14, line="9DC3E6", align=PP_ALIGN.LEFT)
    box(s, 8.0, y, 4.95, 1.35, b, "FFFFFF", size=14, line="F4B183", align=PP_ALIGN.LEFT)
takeaway(s, 6.3, "**Bottom line:** a fast, verified graph engine and a first causal ranking; reliable detection is the open step.")
src(s, "report/main.tex (Conclusion).")

# ================================================================= 23 next steps
s = new_slide("Three steps would test the value of the method", "Conclusion")
NEXT = [("Detector with a controlled alarm rate", "Per-drum limits corrected for multiplicity, target below 20 % alarms on "
         "normal windows, judged against chance.", "addresses: 3.7-point margin"),
        ("Validate with plant knowledge", "Score the graph against a process flow diagram, and rank-check an "
         "operator-reviewed set of flares with known causes.", "addresses: no ground truth, no PFD"),
        ("Strengthen the causal ranking", "Chance baseline and column-order stability for the causal terms; "
         "autocorrelation-aware tests; PCMCI+ and VAR-LiNGAM on the plant data.", "addresses: unstable directions, 13.9 % gap")]
for i, (k, v, a) in enumerate(NEXT):
    y = 1.3 + i * 1.65
    box(s, 0.4, y, 3.9, 1.45, f"{i + 1}. {k}", "FBE5D6", size=BODY, bold=True, line="F4B183")
    box(s, 4.35, y, 6.0, 1.45, v, "FFFFFF", size=BODY, line="F4B183", align=PP_ALIGN.LEFT)
    box(s, 10.45, y, 2.5, 1.45, a, "F2F2F2", size=13, line="F4B183", dash=True)
takeaway(s, 6.3, "**Decision needed:** a process flow diagram and a reviewed set of flares from the plant.")
src(s, "report/main.tex (Discussion, outlook; Conclusion, future work).")

divider("", "Backup Slides", "Supporting detail for questions",
        ["Threshold sensitivity", "Direction stability", "Meek rule equations", "Causal T² checks", "Flare flow definition"],
        ICON["layers"], "3A3A3A")

# ================================================================= B1 sensitivity
s = new_slide("Backup: raising the threshold buys a small margin at the cost of recall")
rows = [["~w~", "Percentile", "TP", "FP", "TN", "Recall %", "Alarm %", "Median lead (min)"],
        ["1", "99", "1,066", "2,778", "1,023", "82.4", "79.1", "55"], ["2", "95", "1,294", "744", "2", "100.0", "100.0", "60"],
        ["2", "97.5", "1,269", "1,529", "127", "98.1", "97.4", "60"], ["2", "99", "1,068", "2,710", "1,037", "82.5", "78.8", "55"],
        ["2", "99.5", "883", "2,647", "1,898", "68.2", "61.2", "48"], ["3", "99", "1,065", "2,527", "1,067", "82.3", "78.2", "55"],
        ["5", "99", "1,060", "2,208", "1,115", "81.9", "77.2", "56"]]
tb = table(s, 0.4, 1.2, 12.5, rows, [0.8, 1.7, 1.4, 1.4, 1.4, 1.8, 1.8, 2.2], size=TBL, row_h=0.55)
for j in range(len(rows[0])):
    c = tb.cell(4, j)
    c.fill.solid()
    c.fill.fore_color.rgb = RGBColor.from_string("FFE699")
caption(s, 0.4, 5.65, 12.5, "Highlighted: the setting used throughout (~w~ = 2, 99th percentile).", size=12)
text_box(s, 0.4, 5.95, 12.5, 0.5, ["Window length changes recall by less than 0.6 points, so ~w~ = 2 is not critical."],
         size=BODY)
src(s, "drum_pca_pc/outputs/sensitivity_analysis.csv; alarm = 1 − TN/4,890; subset of the 16-configuration grid.")

# ================================================================= B2 orientation stability
s = new_slide("Backup: edge directions change with column order while links do not")
rows = [["Column order", "Same links?", "Directions flipped"], ["Reversed", "yes", "79.3 % (780 of 984)"],
        ["Random 1", "yes", "47.1 %"], ["Random 2", "yes", "45.7 %"], ["Random 3", "yes", "44.2 %"],
        ["Random 4", "yes", "39.0 %"]]
table(s, 0.4, 1.2, 7.4, rows, [2.4, 2.0, 3.0], size=TBL, row_h=0.6, bold_first_col=True)
box(s, 8.1, 1.2, 4.85, 3.6, "**Cause.** Colliders from different triples can point opposite ways on one edge. The reference keeps "
    "the first orientation written, so column order decides. Conservative and majority-rule variants (Colombo and "
    "Maathuis, 2014) address this.", "DEEBF7", size=BODY, line="9DC3E6", align=PP_ALIGN.LEFT)
takeaway(s, 5.3, "**Impact on causal T²:** the decomposition depends on edge directions, so its ranking inherits this instability.", h=0.8)
src(s, "presentations/week11/evidence/order_test.log, latest_config_check.log; report/main.tex (Results).")

# ================================================================= B3 Meek equations
s = new_slide("Backup: Meek's rules R1 to R3 as boolean matrix products")
pic_fit(s, EQ_MEEK, 0.4, 1.15, 12.5, 3.3)
text_box(s, 0.4, 4.65, 12.5, 1.5, [
    "~A~: adjacency matrix (~p~ × ~p~); ~D~: directed, ~U~: undirected, ~N~: non-adjacent pairs.",
    "R1, R2: one matrix product each; R3: a product per node with ≥ 2 directed parents. Passes repeat until no change.",
    "If the pattern has no consistent DAG extension (Dor–Tarsi), the matrix pass is discarded and causal-learn's "
    "sequential sweep is replayed."], size=BODY, space=6)
src(s, "report/main.tex (Algorithms; Appendix, correctness proof).")

# ================================================================= B4 causal T2 checks
s = new_slide("Backup: checks on the causal T² terms over normal rows")
rows = [["Check on 310,438 normal rows", "Value"], ["Mean of terms (median over nodes)", "−0.0006"],
        ["Standard deviation of terms", "1.001"], ["Gap: Σ terms² vs plain T²", "13.9 % median"]]
table(s, 0.4, 1.2, 7.4, rows, [4.8, 2.6], size=TBL, row_h=0.6)
caution(s, 8.1, 1.2, 4.85, 2.4, "The terms are well scaled, but the 13.9 % gap shows the learned DAG is **not exact**. "
        "Treat the ranking as exploratory.")
src(s, "drum_pca_pc/causal_t2.py; notebook Step 9 output; report/main.tex (Methodology, causal decomposition).")

# ================================================================= B5 flare tags
s = new_slide("Backup: the flare flow is built from five flare-header tags")
pic_fit(s, EQ_FLARE_FULL, 0.4, 1.2, 7.4, 3.2)
text_box(s, 8.1, 1.2, 4.9, 3.2, [
    "One refinery-wide signal; no tag ties a flare to a single unit.",
    "Flare event: ~F~ ≥ 1.5 MT/h for at least 30 min."], size=BODY, space=6)
src(s, "report/main.tex (Methodology, data description); TA reference notebook.")

prs.save(DECK)
print("saved", DECK, "slides:", len(prs.slides))
