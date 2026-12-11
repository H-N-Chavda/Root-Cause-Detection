"""Preview ONE or a few slides without touching the main deck.

Runs the helper part of build_deck.py (template, styles, figures, equations), then builds only the slide written
below and saves it as presentations/final/test_slide.pptx. HPCL Project_Final_Presentation.pptx is never written.
Run from the repo root:

    venv/bin/python presentations/final/test.py
"""
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build_deck.py"
OUT = HERE / "test_slide.pptx"

# Times New Roman Bold is only at the macOS path build_deck.py uses; elsewhere fall back to the
# metric-compatible Liberation Serif Bold so title-length checks give the same result.
_truetype = ImageFont.truetype


def _font(path, *a, **k):
    if "Times New Roman Bold" in str(path) and not Path(path).exists():
        path = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"
    return _truetype(path, *a, **k)


ImageFont.truetype = _font

# ---- helpers only: everything in build_deck.py before the first slide ----
src = BUILD.read_text()
helpers = src[: src.index("# ================================================================= 1 cover")]
g = {"__file__": str(BUILD), "__name__": "build_deck_helpers"}
exec(compile(helpers, str(BUILD), "exec"), g)
g["prs"].part.drop_rel(g["COVER"].rId)          # remove the template cover: the preview holds one slide only
g["sldIdLst"].remove(g["COVER"])

# ---- the slide under test ------------------------------------------------------------------------------------
SLIDE = r'''
# ---- Backup: Meek's rules vectorised, worked on a 5 node example ----
import numpy as _np
NM = ["a", "b", "c", "d", "e"]
IX = {k: i for i, k in enumerate(NM)}
NAVY, GREY, GREEN, ORG, BLU = "1F3864", "8C8C8C", "548235", "FBE5D6", "DEEBF7"

def gdraw(x0, y0, directed, undirected, new=()):
    """5 node graph; positions are relative to (x0, y0); node size 0.6 x 0.45."""
    pos = {"a": (0.2, 0.0), "e": (2.2, 0.0), "b": (1.2, 0.8), "c": (0.2, 1.75), "d": (2.2, 1.75)}
    W, H = 0.6, 0.45
    def ends(p, q):
        (x1, y1), (x2, y2) = [(x0 + pos[n][0] + W / 2, y0 + pos[n][1] + H / 2) for n in (p, q)]
        dx, dy = x2 - x1, y2 - y1
        L = (dx * dx + dy * dy) ** 0.5
        r1 = 0.3 / max(abs(dx) / L / 0.3 * 0.3 / 0.3 * 0.3 + 1e-9, 1e-9)
        sh = lambda ux, uy: 1 / ((ux / (W / 2)) ** 2 + (uy / (H / 2)) ** 2) ** 0.5
        s_ = sh(dx / L, dy / L) + 0.03
        return x1 + dx / L * s_, y1 + dy / L * s_, x2 - dx / L * s_, y2 - dy / L * s_
    for p, q in undirected:
        arrow(s, *ends(p, q), color=GREY, width=2.0, head=False)
    for p, q in directed:
        arrow(s, *ends(p, q), color=NAVY, width=2.0)
    for p, q in new:
        arrow(s, *ends(p, q), color=GREEN, width=2.5)
    for n, (x, y) in pos.items():
        node(s, x0 + x, y0 + y, "**" + n + "**", fill="FFFFFF", w=W, h=H, size=BODY)

def mat(x, y, M, cw=0.42, rh=0.36, fills=None, red=()):
    rows = [[""] + NM] + [[NM[i]] + [str(int(v)) if v else "·" for v in M[i]] for i in range(5)]
    tb = table(s, x, y, cw * 6, rows, [cw] * 6, size=TBL, row_h=rh, align_first=PP_ALIGN.CENTER)
    for i in range(6):
        for j in range(6):
            c = tb.cell(i, j)
            c.fill.solid()
            f = "F2F2F2" if (i == 0 or j == 0) else (fills.get((i - 1, j - 1), "FFFFFF") if fills else "FFFFFF")
            c.fill.fore_color.rgb = RGBColor.from_string(f)
            for r_ in c.text_frame.paragraphs[0].runs:
                if i == 0 or j == 0:
                    r_.font.bold = True; r_.font.color.rgb = RGBColor.from_string(NAVY)
                if (i - 1, j - 1) in red:
                    c.fill.fore_color.rgb = RGBColor.from_string(ORG)
                    r_.font.bold = True; r_.font.color.rgb = RGBColor.from_string("C00000")
    return tb

A = _np.zeros((5, 5), int)
for p, q in [("a", "b"), ("e", "b")]:
    A[IX[p], IX[q]] = 1
for p, q in [("a", "c"), ("b", "c"), ("c", "d")]:
    A[IX[p], IX[q]] = A[IX[q], IX[p]] = 1
D = A & (1 - A.T)
U = A & A.T
N = 1 - (A | A.T); _np.fill_diagonal(N, 0)
FILL = {}
for i in range(5):
    for j in range(5):
        if D[i, j]: FILL[(i, j)] = ORG
        if U[i, j]: FILL[(i, j)] = BLU

# ======== slide 1: encoding and the three rules as matrix tests
s = new_slide("Backup: Meek's rules become products of yes/no matrices")
header(s, 0.4, 1.15, 3.3, "After colliders", h=0.45, size=BODY)
box(s, 0.4, 1.6, 3.3, 2.65, "", "FFFFFF", line="5B9BD5")
gdraw(0.6, 1.85, [("a", "b"), ("e", "b")], [("a", "c"), ("b", "c"), ("c", "d")])
header(s, 4.0, 1.15, 2.52, "Matrix A", h=0.45, size=BODY)
mat(4.0, 1.6, A, rh=0.44, fills=FILL)
box(s, 6.85, 1.15, 6.05, 3.1,
    "**Read three matrices from A**\n"
    "**D**, directed: i → j when A[i,j] = 1 and A[j,i] = 0 (orange)\n"
    "**U**, undirected: i − j when both are 1 (blue)\n"
    "**N**, not linked: both are 0, e.g. a and d\n"
    "Example: A[a,b] = 1 and A[b,a] = 0, so a → b\n"
    "A rule fires on an undirected edge when a product of these matrices is above 0 there. "
    "One product checks every edge at once.",
    "FFFFFF", size=BODY, line="5B9BD5", align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)
R = [["Rule", "Pattern in the graph", "Matrix test", "The product counts"],
     ["R1", "i → j − k, i and k not linked  ⇒  j → k", "U[j,k] and (Dᵀ N)[j,k] > 0", "nodes i that point into j and are not linked to k"],
     ["R2", "i → j → k and i − k  ⇒  i → k", "U[i,k] and (D D)[i,k] > 0", "middle nodes j on a chain i → j → k"],
     ["R3", "i − j → l ← k − i, i − l, j and k not linked  ⇒  i → l",
      "U[i,l] and Σ U[i,j] N[j,k] U[i,k] > 0 over parents j, k of l", "unlinked parent pairs of l that both touch i"]]
tb = table(s, 0.4, 4.5, 12.5, R, [0.7, 4.3, 3.9, 3.6], size=TBL, row_h=0.5, bold_first_col=True,
           align_first=PP_ALIGN.CENTER)
for j in range(4):
    c = tb.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string("2E75B6")
    for r_ in c.text_frame.paragraphs[0].runs:
        r_.font.bold = True; r_.font.color.rgb = RGBColor.from_string("FFFFFF")
src(s, "parallel_pc_experiment/vectorized_pc.py (_meek_matrix); report/main.tex (Algorithms); Meek 1995.")

# ======== slide 2: the example, pass by pass
s = new_slide("Backup: on the example, two matrix passes orient every edge")
DTN = D.T @ N
caption(s, 0.4, 1.15, 2.6, "**D** (pass 1)", size=BODY, color=NAVY)
mat(0.4, 1.55, D, fills={k: v for k, v in FILL.items() if v == ORG})
caption(s, 2.95, 2.4, 0.6, "**ᵀ ×**", size=20, color=NAVY)
caption(s, 3.5, 1.15, 2.6, "**N** (not linked)", size=BODY, color=NAVY)
mat(3.5, 1.55, N)
caption(s, 6.08, 2.4, 0.5, "**=**", size=20, color=NAVY)
caption(s, 6.6, 1.15, 3.0, "**Dᵀ N** (blue: cells in U)", size=BODY, color=NAVY)
mat(6.6, 1.55, DTN, fills={k: v for k, v in FILL.items() if v == BLU}, red=[(IX["b"], IX["c"])])
header(s, 9.5, 1.15, 3.4, "After pass 2 (green: new)", h=0.45, size=BODY)
box(s, 9.5, 1.6, 3.4, 2.65, "", "FFFFFF", line="5B9BD5")
gdraw(9.75, 1.85, [("a", "b"), ("e", "b")], [], new=[("b", "c"), ("a", "c"), ("c", "d")])
caption(s, 0.4, 3.85, 9.0, "Row b, column c is 1 (via e) and b − c is undirected, so R1 orients b → c. "
        "The other blue cells are 0.", size=14, color="404040")
P = [["Pass", "R1: Dᵀ N", "R2: D D", "R3", "Result"],
     ["1", "b − c: e → b, e and c not linked ⇒ b → c", "none (no chain yet)", "none", "1 edge oriented"],
     ["2", "c − d: b → c, b and d not linked ⇒ c → d", "a − c: a → b → c ⇒ a → c", "none", "2 edges oriented"],
     ["3", "none", "none", "none", "U is empty: stop"]]
tb = table(s, 0.4, 4.35, 12.5, P, [0.8, 4.4, 3.5, 0.9, 2.9], size=TBL, row_h=0.42, bold_first_col=True,
           align_first=PP_ALIGN.CENTER)
for j in range(5):
    c = tb.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string("2E75B6")
    for r_ in c.text_frame.paragraphs[0].runs:
        r_.font.bold = True; r_.font.color.rgb = RGBColor.from_string("FFFFFF")
takeaway(s, 6.2, "**Result:** each pass is two products for all edges at once, not a loop over every triple. "
         "If Dor–Tarsi finds no consistent DAG, we replay causal-learn's step-by-step sweep.", h=0.7)
src(s, "parallel_pc_experiment/vectorized_pc.py (_meek_matrix, _is_extendable); dummy 5 node example.")
'''
exec(SLIDE, g)
g["prs"].save(OUT)
print("saved", OUT, "slides:", len(g["prs"].slides))
