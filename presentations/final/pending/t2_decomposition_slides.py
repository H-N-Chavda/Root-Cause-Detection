# Approved T2 decomposition slides (dummy 4-drum example); paste into build_deck.py at end of section 3.

# ---- slide A: how each node's term is computed (dummy 4-drum graph) ----
s = new_slide("Each drum is scored only on the move its graph parents cannot explain", "Method")
# left: the dummy graph with learned weights
header(s, 0.4, 1.15, 3.6, "Dummy graph from normal days", h=0.5, size=BODY)
box(s, 0.4, 1.65, 3.6, 3.95, "", "FFFFFF", line="5B9BD5")
P = {"A": (1.6, 1.85), "B": (0.65, 3.05), "C": (2.55, 3.05), "D": (1.6, 4.3)}
NW, NH = 1.2, 0.7
for k_, (x_, y_) in P.items():
    node(s, x_, y_, "**" + k_ + "**", fill="FBE5D6" if k_ == "A" else "DEEBF7", w=NW, h=NH, size=BODY,
         line="C00000" if k_ == "A" else "1F3864")
def link(a, b, lab, lx, ly):
    (xa, ya), (xb, yb) = P[a], P[b]
    arrow(s, xa + NW / 2, ya + NH, xb + NW / 2, yb, color="1F3864", width=2.0)
    caption(s, lx, ly, 0.6, "**" + lab + "**", size=14, color="1F3864")
link("A", "B", "0.9", 0.75, 2.45)
link("A", "C", "0.8", 2.95, 2.45)
link("B", "D", "0.5", 0.75, 3.75)
link("C", "D", "0.4", 2.95, 3.75)
caption(s, 0.55, 5.1, 3.3, "Numbers on arrows: learned weights β", size=14, color="404040")
# right: the four steps as a table, one row per drum
ROWS = [["Drum", "Parents", "Actual Z", "Expected from parents", "Unexplained, in σ units", "Term", "Above 6.6?"],
        ["A", "none", "3.00", "0  (no parents)", "3.00 ÷ 1.00 = 3.00", "**9.00**", "**Yes**"],
        ["B", "A", "2.92", "0.9 × 3.00 = 2.70", "0.22 ÷ 0.44 = 0.50", "0.25", "No"],
        ["C", "A", "2.52", "0.8 × 3.00 = 2.40", "0.12 ÷ 0.60 = 0.20", "0.04", "No"],
        ["D", "B, C", "2.69", "0.5 × 2.92 + 0.4 × 2.52 = 2.47", "0.22 ÷ 0.55 = 0.40", "0.16", "No"]]
tb = table(s, 4.3, 1.15, 8.6, ROWS, [0.7, 0.95, 0.95, 2.35, 1.85, 0.8, 1.0], size=TBL, row_h=0.62,
           bold_first_col=True, align_first=PP_ALIGN.CENTER)
for j in range(7):
    c = tb.cell(0, j)
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string("2E75B6")
    for r_ in c.text_frame.paragraphs[0].runs:
        r_.font.bold = True; r_.font.color.rgb = RGBColor.from_string("FFFFFF")
for j in range(7):
    c = tb.cell(1, j)
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor.from_string("FBE5D6")
# the rule, in words
box(s, 4.3, 4.45, 8.6, 1.15,
    "**Each row:** term = ((actual − expected) ÷ σ)², where expected = Σ β × parent's Z\n"
    "σ = normal spread left after the parents; limit = 99th percentile of the term on normal rows",
    "F2F2F2", size=BODY, line="7F7F7F", dash=True, align=PP_ALIGN.LEFT)
takeaway(s, 5.95, "**Result:** all four drums read high, but only A moved more than its parents explain, so only A is flagged.")
src(s, "Dummy numbers for illustration; method as in drum_pca_pc/causal_t2.py (Li, Jin and Shi 2008).")

# ---- slide B: terms add up to T², blame lands on the source ----
s = new_slide("The terms add up to the overall T², so blame lands on the source drum", "Method")
PLAIN = [("A", 9.00), ("B", 8.53), ("C", 6.35), ("D", 7.24)]
CAUS = [("A", 9.00), ("B", 0.25), ("C", 0.04), ("D", 0.16)]
LIM, MAXV, PW = 6.6, 10.0, 6.05
def bars(x0, title, vals, note):
    header(s, x0, 1.15, PW, title, h=0.5, size=BODY)
    box(s, x0, 1.65, PW, 3.45, "", "FFFFFF", line="5B9BD5")
    bx, bw = x0 + 0.75, PW - 1.6
    for i, (k_, v) in enumerate(vals):
        y = 1.9 + i * 0.6
        caption(s, x0 + 0.25, y + 0.02, 0.5, "**" + k_ + "**", size=BODY, color="1F3864")
        over = v > LIM
        if v > 0.02:
            box(s, bx, y + 0.06, bw * v / MAXV, 0.36, "", "C00000" if over else "9DC3E6", line=None)
        vx = bx + bw * v / MAXV + 0.05
        if not over and abs(vx - (bx + bw * LIM / MAXV)) < 0.4:
            vx = bx + bw * LIM / MAXV + 0.1
        caption(s, vx, y + 0.02, 0.8, ("**%.2f**" if over else "%.2f") % v, size=14,
                color="C00000" if over else "404040")
    lx = bx + bw * LIM / MAXV
    arrow(s, lx, 1.8, lx, 4.25, color="404040", width=1.25, dash=True, head=False)
    caption(s, lx - 0.55, 4.22, 1.3, "limit 6.6", size=13, color="404040")
    caption(s, x0 + 0.2, 4.6, PW - 0.4, note, size=14, color="404040")
bars(0.4, "Plain view: each drum's own T²", PLAIN, "**3 of 4 flagged.** Added up = 31.1: A's upset is counted again in B, C, D.")
bars(6.85, "Causal view: each drum's term", CAUS, "**Only A flagged.** Added up = 9.46 = overall T² of all four drums.")
box(s, 0.4, 5.3, 6.05, 0.7, "**Top 3 drums** (term ÷ limit):  A 1.36  ·  B 0.04  ·  D 0.02", "DEEBF7",
    size=BODY, line="9DC3E6", align=PP_ALIGN.LEFT)
caution(s, 6.85, 5.3, 6.05, 0.7, "The sum equals T² exactly only if the graph is right; on our data the median gap is 13.9 %.")
takeaway(s, 6.2, "**Result:** the same alarm is split across drums, and the split puts the blame where the deviation starts.")
src(s, "Dummy numbers from slide before; real gap from outputs/causal_t2_nodes.csv vs plain drum T².")
