"""HAct 2, system architecture as of 2026-12-29: a vector PDF, A4 landscape. All numbers: stack/tanitad/models/hact2.py, runs2/Tp0/config.json, the RESULTS files of the package. arch.py OUT.pdf [NAVTEST.json]"""
import json, math, os, sys
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
for n, f in (("N", "NotoSans-Regular"), ("NB", "NotoSans-Bold"), ("NI", "NotoSans-Italic"), ("NBI", "NotoSans-BoldItalic")):
    pdfmetrics.registerFont(TTFont(n, HERE + f + ".ttf"))
pdfmetrics.registerFontFamily("N", normal="N", bold="NB", italic="NI", boldItalic="NBI")
W, H = 842, 595
INK, MUT, LINE, SOFT = "#16202B", "#5A6776", "#C6CED8", "#F3F5F8"
S, T, O, GOLD, PIC, DATA = "#1F6FD0", "#D2560F", "#008A6A", "#B98900", "#5A4FB0", "#7A3E8E"
TS, TT, TO = "#E7F0FC", "#FDEEE4", "#E2F5F0"
NAV = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
c = canvas.Canvas(sys.argv[1], pagesize=(W, H), pageCompression=1)
c.setTitle("HAct 2: system architecture"); c.setSubject("Hierarchical world model for driving, as of 29 December 2026"); c.setAuthor("TanitAD")
page = [0]


def y_(y): return H - y


def rect(x, y, w, h, fill=None, edge=None, r=5, lw=.8, dash=None):
    c.saveState(); c.setLineWidth(lw)
    if dash: c.setDash(*dash)
    if fill: c.setFillColor(HexColor(fill))
    if edge: c.setStrokeColor(HexColor(edge))
    c.roundRect(x, y_(y + h), w, h, r, stroke=1 if edge else 0, fill=1 if fill else 0); c.restoreState()


def text(x, y, s, size=9, col=INK, font="N", al="l"):
    c.setFillColor(HexColor(col)); c.setFont(font, size)
    (c.drawString if al == "l" else c.drawRightString if al == "r" else c.drawCentredString)(x, y_(y), s)


def para(x, y, w, s, size=9, col=INK, lead=None, al=0, h=None, mid=False):
    """text from the top edge y, wrapped to w; returns the lower edge. With h: must fit; mid centres it in h."""
    p = Paragraph(s, ParagraphStyle("p", fontName="N", fontSize=size, leading=lead or size * 1.36, textColor=HexColor(col), alignment=al)); _, ph = p.wrap(w, 2000)
    if h is not None and ph > h + .6: print(f"!! page {page[0]}: {ph:.0f} > {h:.0f} pt: {s[:70]}")
    y0 = y + (h - ph) / 2 if mid and h else y
    p.drawOn(c, x, y_(y0 + ph)); return y0 + ph


def box(x, y, w, h, title, body="", col=INK, fill="#FFFFFF", size=8, edge=None, al=0, ts=None):
    rect(x, y, w, h, fill, edge or col, 5, 1.0)
    s = (f'<font name="NB" size="{ts or size + 1.2}" color="{col}">{title}</font>' + ("<br/>" if body else "") if title else "") + body
    para(x + 7, y + 4, w - 14, s, size, INK, al=al, h=h - 8, mid=True)


def arrow(p, col=MUT, lw=1.3, dash=None, head=4.6, both=False):
    c.saveState(); c.setStrokeColor(HexColor(col)); c.setFillColor(HexColor(col)); c.setLineWidth(lw); c.setLineJoin(1)
    q = [(x, y_(y)) for x, y in p]
    def tip(a, b):
        d = math.atan2(b[1] - a[1], b[0] - a[0]); e = (b[0] - head * 1.5 * math.cos(d), b[1] - head * 1.5 * math.sin(d)); g = c.beginPath(); g.moveTo(*b)
        for s_ in (1, -1): g.lineTo(e[0] + s_ * head * .72 * math.sin(d), e[1] - s_ * head * .72 * math.cos(d))
        g.close(); c.drawPath(g, stroke=0, fill=1); return e
    end = tip(q[-2], q[-1]); start = tip(q[1], q[0]) if both else q[0]
    if dash: c.setDash(*dash)
    g = c.beginPath(); g.moveTo(*start)
    for a in q[1:-1]: g.lineTo(*a)
    g.lineTo(*end); c.drawPath(g); c.restoreState()


def line(x1, y1, x2, y2, col=LINE, lw=.8, dash=None):
    c.saveState(); c.setStrokeColor(HexColor(col)); c.setLineWidth(lw)
    if dash: c.setDash(*dash)
    c.line(x1, y_(y1), x2, y_(y2)); c.restoreState()


def dot(x, y, r, col, edge=None):
    c.saveState(); c.setFillColor(HexColor(col)); c.setStrokeColor(HexColor(edge or col)); c.circle(x, y_(y), r, stroke=1, fill=1); c.restoreState()


def table(x, y, widths, rows, size=7.8, head=True, pad=3.2, colr=None, zebra=True, styles=()):
    st = lambda b, col=INK: ParagraphStyle("t", fontName="NB" if b else "N", fontSize=size, leading=size * 1.3, textColor=HexColor(col))
    data = [[Paragraph(str(q), st(head and i == 0, "#FFFFFF" if head and i == 0 else INK)) for q in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths); s = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), pad), ("BOTTOMPADDING", (0, 0), (-1, -1), pad), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, -1), .5, HexColor(LINE))]
    if head: s.append(("BACKGROUND", (0, 0), (-1, 0), HexColor("#2B3947")))
    if zebra: s += [("BACKGROUND", (0, i), (-1, i), HexColor(SOFT)) for i in range(2 if head else 1, len(rows), 2)]
    t.setStyle(TableStyle(s + list(styles))); w, h = t.wrap(0, 0); t.drawOn(c, x, y_(y + h))
    if y + h > H - 30: print(f"!! page {page[0]}: table ends at {y + h:.0f}")
    return y + h


def new(title, sub):
    if page[0]: c.showPage()
    page[0] += 1; rect(0, 0, W, 50, "#16202B", None, 0); text(34, 32, title, 18, "#FFFFFF", "NB"); text(W - 34, 31, sub, 9, "#B9C4D0", al="r")
    text(34, H - 14, "TanitAD, HAct 2, state of 29 December 2026. Sources: hact2.py, the run's own config, the sealed cards and result files of the package 2026-12-24-hact.", 6.8, MUT); text(W - 34, H - 14, f"{page[0]} / 9", 7.5, MUT, al="r"); c.bookmarkPage(f"p{page[0]}"); c.addOutlineEntry(title, f"p{page[0]}", 0)


# ================================================================ 1 overview
new("HAct 2: system architecture", "a hierarchical world model that drives alone from one camera view")
para(34, 60, 774, "HAct 2 sees two pictures, lays them on a map of the ground in front of the car, imagines how that map changes on three clocks, sets itself a goal on each of the three levels, builds 298 plans, half of them through its own goals, "
     "and picks the plan its imagination judges best. <b>This document describes the best trained version, run Tp0 of 29 December 2026.</b> No map, no other sensor and no outside planner is needed at run time.", 9.2, h=42)
yb = 116
box(34, yb, 96, 62, "2 pictures", "now and 0.5 s ago<br/>120° wide<br/>416 x 1,024", PIC, "#F0EEFA", 7.6)
box(34, yb + 72, 96, 58, "Own motion", "speed, acceleration, yaw rate (measured)", MUT, "#FFFFFF", 7.6)
box(34, yb + 140, 96, 46, "Turn command", "left, straight, right, none", MUT, "#FFFFFF", 7.6)
box(154, yb, 106, 62, "Picture encoder", "DINOv3 ViT-L/16, blocks 1 to 14, frozen; learned corrections in the last 8", PIC, "#F0EEFA", 7.2)
box(154, yb + 72, 106, 58, "Patches", "2 x 1,664 patches,<br/>96 numbers each", PIC, "#FFFFFF", 7.6)
box(284, yb, 106, 62, "Ground map", "40 x 24 places, 2.6 to 92 m ahead, 22 m to each side", INK, "#FFFFFF", 7.4)
box(284, yb + 72, 106, 58, "Present state", "both pictures joined, 4 attention blocks, 160 numbers a place", INK, "#FFFFFF", 7.4)
arrow([(130, yb + 31), (154, yb + 31)], PIC); arrow([(207, yb + 62), (207, yb + 72)], PIC); arrow([(260, yb + 101), (272, yb + 101), (272, yb + 31), (284, yb + 31)], PIC); arrow([(337, yb + 62), (337, yb + 72)], INK)
lx, lw_ = 414, 394
for i, (nm, col, tint, clk, goal, tell) in enumerate((("STRATEGIC", S, TS, "2 s steps, 4 steps, 20 x 12 places", "goal in 6 s", "how far a good drive gets, progress of every plan"), ("TACTICAL", T, TT, "1 s steps, 6 steps, 40 x 24 places", "goal in 4 s", "dangers from 2.5 to 4 s, road users to 6 s"), ("OPERATIVE", O, TO, "0.5 s steps, 4 steps, 40 x 24 places", "goal in 2 s", "dangers and road users up to 2 s"))):
    y = yb + i * 63; rect(lx, y, lw_, 56, tint, col, 6, 1.0); text(lx + 9, y + 15, nm, 9.5, col, "NB"); text(lx + 9, y + 28, clk, 7.4, MUT)
    box(lx + 150, y + 8, 62, 40, "Goal", goal.replace("goal ", ""), col, "#FFFFFF", 7.4, al=1); box(lx + 224, y + 8, 68, 40, "World model", "imagines", col, "#FFFFFF", 7.4, al=1); para(lx + 300, y + 8, 88, tell, 7.2, h=40, mid=True); arrow([(lx + 212, y + 28), (lx + 224, y + 28)], col)
arrow([(390, yb + 101), (402, yb + 101), (402, yb + 28), (414, yb + 28)], INK); arrow([(402, yb + 91), (414, yb + 91)], INK); arrow([(402, yb + 101), (402, yb + 154), (414, yb + 154)], INK)
arrow([(130, yb + 163), (396, yb + 163), (414, yb + 163)], MUT, 1.0, (3, 2)); arrow([(130, yb + 108), (143, yb + 108), (143, yb + 163)], MUT, 1.0, (3, 2), head=3)
for i, col in ((0, S), (1, T)): arrow([(lx + 181, yb + i * 63 + 48), (lx + 181, yb + i * 63 + 71)], col, 1.6)
text(268, yb + 175, "motion and command condition every block", 7.2, MUT, "NI", "c")
y = yb + 205
box(34, y, 200, 66, "298 plans of its own", "149 paths through its three goals (3 bends, 10 paces, 5 side steps) and 149 fixed driven shapes for its speed class. 6 s each.", GOLD, "#FDF6E0", 7.8)
box(256, y, 214, 66, "Every plan is read in the imagined map", "At each time, 8 points of the car look up the map imagined for that very time, and the picture. Operative, tactical, strategic, one after the other.", INK, "#FFFFFF", 7.8)
box(492, y, 166, 66, "Score", "dangers, comfort, progress, turn command, direction, minus a price on its own doubt", INK, "#FFFFFF", 7.8)
box(680, y, 128, 66, "The picked plan", "place every 0.5 s up to 6 s, with goals, dangers and the imagined map", GOLD, "#FDF6E0", 7.8)
arrow([(234, y + 33), (256, y + 33)], INK); arrow([(470, y + 33), (492, y + 33)], INK); arrow([(658, y + 33), (680, y + 33)], GOLD); arrow([(595, yb + 182), (595, y - 8), (134, y - 8), (134, y)], GOLD, 1.2); arrow([(672, yb + 182), (672, y - 3.5), (363, y - 3.5), (363, y)], INK, 1.2)
text(300, y - 11, "goals", 7.4, GOLD, "NB"); text(690, y - 6, "imagined maps", 7.4, INK, "NB")
y += 82
yt = table(34, y, [232, 74], [["Size (million numbers)", ""], ["Picture encoder, frozen, as published", "177.13"], ["Learned corrections of the encoder", "0.88"], ["Ground map and present state", "2.00"], ["Three goal heads", "2.54"], ["Three world models", "3.14"], ["Three plan readers", "2.49"], ["Progress belief, comfort", "0.08"], ["Used in training only (own motion, later pictures)", "0.57"], ["<b>Learned in all / at run time with the encoder</b>", "<b>11.71 / 188.3</b>"]], 7.6, pad=1.9)
navrow = f"<b>{NAV['P']}</b> / <b>{NAV['B']}</b>" if NAV else "being measured tonight"
table(364, y, [226, 109, 109], [["NAVSIM v1.1 score (PDMS, 0 to 100), open loop", "alone (form P)", "plus outside planner's plans (form B)"], ["Held-back scenes D (8,424 scenes, 75 recordings): Tp0", "<b>94.84</b>", "<b>94.84</b>"], ["the same, older recipe Tf0", "94.57", "94.61"], ["Official navtest (12,146 scenes): older recipe Tf0", "<b>93.10</b>", "<b>93.32</b>"], ["Official navtest: Tp0", navrow if not NAV else f"<b>{NAV['P']}</b>", "being measured tonight" if not NAV else f"<b>{NAV['B']}</b>"], ["For comparison on navtest: Tf0 choosing only among the planner's plans", "92.12", ""], ["the outside planner alone / best published score", "85.11 / 95.3", ""]], 7.6, pad=2.3)

# ================================================================ 2 requirements
new("What is built, and what the best driver has", "requirement by requirement")
rect(34, 62, 774, 44, "#FDF6E0", GOLD, 6, 1.0)
para(46, 66, 750, "<b>Separate latent spaces, the view to 30 seconds, named manoeuvres and free cameras are all built and trained, but in two other runs, Ft0 and Jf0.</b> The best driver Tp0 has none of them in full. No single run joins them so far.", 9.4, h=36, mid=True)
Y_, N_, H_ = (f'<font color="{q}"><b>{t}</b></font>' for q, t in (("#0A7A4B", "yes"), ("#A23B2A", "no"), ("#B98900", "partly")))
e = table(34, 118, [118, 44, 296, 172, 144], [["Requirement", "Built", "Trained and tested", "In the best driver, Tp0", "In the six-camera run (approved)"],
    ["<b>A latent space of its own for every level</b>", Y_, "<b>Run Ft0:</b> 96, 64 and 32 numbers a place for operative, tactical, strategic. No collapse, and the upper levels keep what lasts. Score unchanged: -0.05 [-0.26, +0.17]. Not adopted because it brought no gain", f"{H_}: own state, clock, world model and goal per level, but all three are held against one common space of 160 numbers", N_],
    ["<b>Strategic view, 6 to 30 s</b>", Y_, "<b>Run Jf0:</b> places at 10, 20, 30 s are 8.5 / 26.2 / 47.4 m off; best guess without a picture 21.1 / 52.0 / 81.5 m. What comes next: 65.6 % right against 47.8 %", f"{N_}: the strategic goal lies at 6 s", Y_],
    ["<b>Named tactical manoeuvre</b>", Y_, "<b>Run Jf0:</b> across 5 names, along 7 names. Turns 83 and 85 % right, lane changes 0 of 94", f"{N_}: it puts out a tactical goal in 4 s, without a name", Y_],
    ["<b>Any number of cameras</b>", Y_, "<b>Run Jf0:</b> the front picture as one, two, three or five cameras: no loss (+0.13 to +0.30, not separated). With one of three missing: -0.90. Real side or rear cameras: not yet", f"{N_}: one front picture of 120°", f"{Y_}: six real cameras, any of them may be missing"],
    ["<b>Any mounting place and direction</b>", Y_, "Every picture brings its own calibration, and places are computed from it. Run Jf0 learned pieces that look in different directions, and a second car through our own data, where it was weaker. <b>Not tested:</b> the same scenes from another height or place", f"{H_}: the calibration is used, but only one setup was trained", f"{Y_}: six real mounting places"],
    ["<b>Any resolution and lens</b>", H_, "Lens errors are taken out and every picture is brought to one scale, 8.5 pixels a degree. So any camera fits in. <b>Not tested:</b> pictures that are coarser than that", f"{H_}: the same", f"{H_}: the side pictures are coarser than the front one"],
    ["<b>Learning from its own plans</b>", Y_, "<b>Run Tp0:</b> +0.27 [+0.09, +0.49], the only one of these steps that raised the score", Y_, N_]], 7.9, pad=3.6)
box(34, e + 12, 774, 62, "What follows", "One run that joins them: six cameras, view to 30 s, names, a latent space per level, and learning from its own plans. All parts exist in code. The six-camera run as approved has the cameras, the view and the names; the separate latent spaces and the own plans would have to be added, with a new launch check.", GOLD, "#FDF6E0", 8.4)

# ================================================================ 2 perception
new("1  From pictures to a map of the ground", "input, picture encoder, present state")
box(34, 66, 180, 92, "What goes in, and nothing else", "2 pictures (now, 0.5 s ago) with their camera<br/>3 numbers of own motion, measured<br/>1 turn command of 4 kinds<br/><b>No map, no lidar, no radar, no situation class, no recorded future.</b>", PIC, "#F0EEFA", 8)
box(232, 66, 274, 92, "Picture encoder", "DINOv3 ViT-L/16 as published, read after block 14 of 24. Its own weights stay frozen. In the last 8 of these blocks HAct 2 learned corrections of rank 32 to what a patch asks for and hands on (LoRA on queries and values), and how 1,024 numbers per patch become 96.", PIC, "#F0EEFA", 8)
box(524, 66, 284, 92, "Why a map of the ground", "Every place of the map is a place on the road in metres, in the car's frame of now. What stands still lies at the same spot in both pictures, what moves does not. A plan can later look at exactly the place it will drive over.", INK, "#FFFFFF", 8)
arrow([(214, 112), (232, 112)], PIC); arrow([(506, 112), (524, 112)], INK)
# the grid
gx, gy, gw, gh = 60, 196, 250, 316
rect(34, 172, 306, 384, "#FFFFFF", LINE); text(46, 189, "The ground map: 40 rows ahead, 24 columns across", 9.2, INK, "NB")
X = [2 + 1.2 * (i + .5) + .0275 * (i + .5) ** 2 for i in range(40)]; Y = [1.2 * (i + .5) + .06 * (i + .5) ** 2 for i in range(12)]; Y = [-q for q in Y[::-1]] + Y
fx = lambda yy: gx + 14 + (gw - 28) * (.5 - yy / 46); fy = lambda xx: gy + 16 + (gh - 34) * (1 - (xx + 3) / 98)
c.saveState()
for xx in X:
    for yy in Y:
        seen = abs(yy) < 1.8 * xx; dot(fx(yy), fy(xx), 1.05 if seen else .7, "#3B6FB5" if seen else "#C9D1DA")
c.restoreState(); rect(fx(1.0), fy(4.05), fx(-1.0) - fx(1.0), fy(-1.1) - fy(4.05), GOLD, None, 1.5)
for d in (0, 20, 40, 60, 80):
    line(gx + 2, fy(d), gx + 9, fy(d), MUT, .6); text(gx - 1, fy(d) + 2.6, f"{d} m", 6.8, MUT, al="r")
para(46, 516, 286, "Rows lie 1.2 m apart near the car and 3.3 m apart at 92 m; columns 1.3 to 2.5 m. Blue = seen by the 120° camera; grey places are not taught and mean nothing.", 7.8, MUT, h=34)
q = 172
for t, b, h in (("1  Every place looks into both pictures", "A place asks the picture at three heights: on the road, 0.9 m and 1.8 m above it. It gets 3 x 96 numbers and whether the camera saw it. The older picture is asked from where the car stood 0.5 s ago; that spot is computed from the measured speed, acceleration and yaw rate.", 62),
                ("2  Now, before, and the difference", "The two maps and their difference are joined: 160 numbers a place. If the older picture is missing, learned numbers stand in.", 46),
                ("3  Four attention blocks: the operative state", "Every place looks at every other (960 places). Distance is told in metres (rotary code, waves of 4 to 90 m), not in rows. Own motion and turn command shift and scale every block.", 54),
                ("4  Two more blocks lift it: tactical, strategic", "One block makes the tactical state on the same 40 x 24 places. The strategic state is pooled to 20 x 12 places, 320 times 1.5 m² become coarse fields, and passes one block of its own.", 54)):
    box(358, q, 450, h, t, b.replace(", 320 times 1.5 m² become coarse fields, and passes", " and passes"), INK, "#FFFFFF", 8.2); q += h + 13
    if t[0] != "4": arrow([(583, q - 13), (583, q)], INK)
table(358, q + 2, [96, 104, 250], [["State", "Shape", "What it is for"], [f'<font color="{O}"><b>Operative</b></font>', "160 x 40 x 24", "the next two seconds, where every metre counts"], [f'<font color="{T}"><b>Tactical</b></font>', "160 x 40 x 24", "two to six seconds: who will be where"], [f'<font color="{S}"><b>Strategic</b></font>', "160 x 20 x 12", "the way ahead and how far one should get"]], 8.4, pad=4.6)

# ================================================================ 3 hierarchy
new("2  Three levels, each with its own clock, goal and imagination", "the hierarchical world model")
x0, x1 = 176, 640; tx = lambda t: x0 + (x1 - x0) * t / 8
rect(34, 62, 620, 256, "#FFFFFF", LINE); text(46, 79, "Who looks at which second", 9.6, INK, "NB")
for t in range(9): line(tx(t), 92, tx(t), 292, "#E4E8ED", .7); text(tx(t), 305, f"{t} s" if t else "now", 7.6, MUT, al="c")
for i, (nm, col, tint, step, n, goal, rd, note) in enumerate((("STRATEGIC", S, TS, 2, 4, 6, (4, 6), "imagines 4 steps of 2 s"), ("TACTICAL", T, TT, 1, 6, 4, (2.5, 3, 3.5, 4, 5, 6), "imagines 6 steps of 1 s"), ("OPERATIVE", O, TO, .5, 4, 2, (.5, 1, 1.5, 2), "imagines 4 steps of 0.5 s"))):
    y = 98 + i * 65; text(46, y + 18, nm, 9, col, "NB"); text(46, y + 30, note, 7.2, MUT); rect(tx(0), y + 6, tx(step * n) - tx(0), 24, tint, col, 3)
    for k in range(1, n + 1): dot(tx(step * k), y + 18, 4.2, "#FFFFFF", col)
    gx_ = tx(goal); c.saveState(); c.setFillColor(HexColor(col)); p = c.beginPath(); p.moveTo(gx_, y_(y + 10)); p.lineTo(gx_ + 8, y_(y + 18)); p.lineTo(gx_, y_(y + 26)); p.lineTo(gx_ - 8, y_(y + 18)); p.close(); c.drawPath(p, stroke=0, fill=1); c.restoreState(); text(gx_, y + 3, f"goal, {goal} s", 7.4, col, "NB", "c")
    for t in rd: line(tx(t), y + 35, tx(t), y + 43, col, 2)
    text(tx(0) - 5, y + 42, "reads plans at", 6.8, MUT, al="r")
rect(666, 62, 142, 256, SOFT, None); para(676, 70, 124, '<font name="NB" size="9">How to read it</font><br/>Circle: a map the level imagines.<br/>Diamond: the time of its goal.<br/>Tick: a time at which it judges every plan.<br/><br/>The strategic map after 8 s is computed, but neither taught nor read.<br/><br/>In the planned definition the strategic level reaches 6 to 30 s and the tactical one names its manoeuvre. <b>Tp0 does not have that yet.</b> The sister run Jf0 does (pages 2 and 6).', 7.9, h=244)
box(34, 332, 248, 104, "The goal of a level", "Eight questions, formed from the higher goal, own motion and command: four look at the present map, four at the present picture, because lights and signs hang above the road.<br/>Out come 256 numbers for the lower level and, in plain units, <b>place (x, y), speed, stop or not</b>.", INK, "#FFFFFF", 8)
box(297, 332, 248, 104, "The world model of a level", "Two attention blocks that say how the map changes in one step of the level's clock, given its goal, motion and command:<br/><b>next map = map + change(map, goal, motion, command)</b><br/>rolled 4, 6 or 4 times on its own output, never on true later pictures.", INK, "#FFFFFF", 8)
box(560, 332, 248, 104, "Down and up", "Goals go down: strategic to tactical to operative. A lower level cannot change the goal it was given (no gradient goes back).<br/>Judgements go up: what the operative level found out about a plan is read by the tactical one, and so on.", INK, "#FFFFFF", 8)
text(34, 456, "What makes it a world model, compared with the JEPA family", 9.6, INK, "NB")
table(34, 463, [150, 290, 334], [["", "JEPA, H-JEPA (published idea)", "HAct 2"], ["Where it predicts", "in an abstract space of learned features, never in pixels", "the same, but the features lie on places of the ground in metres; the target is what the later picture shows there"], ["Against collapse", "a slowly moving copy of the encoder, or a spread term (LeJEPA)", "a spread term (SIGReg) and own motion that must be readable from two pictures"], ["What else it is tied to", "nothing, or actions", "road users on the imagined map, and the outcome of plans"], ["Hierarchy", "higher levels predict farther, on coarser features", "the same: 0.5, 1 and 2 s clocks; goals from above, judgements from below"]], 7.6, pad=2.1)

# ================================================================ 4 plans and pick
new("3  From goals to the picked plan", "own plans, reading them in the imagined map, the score")
box(34, 64, 246, 118, "149 plans through its own goals", "A smooth path from the car through the goals at 2, 4 and 6 s. Then variants of it:<br/>3 bends (as is, 15 % less, 15 % more sideways)<br/>10 paces (from -2.5 to +2.0 m/s² on top)<br/>5 side steps (0, 0.6 and 1.2 m to each side)", GOLD, "#FDF6E0", 8.2)
box(34, 194, 246, 66, "149 fixed shapes", "Paths people really drove, chosen from recorded drives once for every speed class of 2 m/s. The same for every scene.", GOLD, "#FDF6E0", 8.2)
box(34, 272, 246, 66, "Form B only: 149 plans of an outside planner", "103.8 million numbers more and its own fixed 120° picture. For the best version it adds nothing on D (0.00).", MUT, "#FFFFFF", 8.2)
box(298, 64, 250, 274, "How a level reads a plan", "For each of its times, the car is put where the plan has it then. <b>Eight points</b> look up<br/>&nbsp;&nbsp;1. the map <b>imagined for that time</b>,<br/>&nbsp;&nbsp;2. the present picture at that spot on the road.<br/>Six points lie on the car (corners, front, sides, rear), two ahead of it by 0.5 and 1 s of its speed.<br/><br/>With them go acceleration and curvature of the plan, own motion, and where the plan lies against the level's goal.<br/><br/>One attention block across the level's times gives:<br/><b>the chance that something goes wrong at that very step</b>, of four kinds, and one summary of the plan for the next level.<br/><br/>Other traffic is imagined once per scene and does not react to the plan. That is the assumption of the benchmark, too.", INK, "#FFFFFF", 8.2)
rect(566, 64, 242, 274, "#FFFFFF", INK, 5, 1); text(576, 81, "The score of a plan", 9.6, INK, "NB")
para(576, 88, 224, f"""<font color="{O}"><b>Operative</b></font> 0.5 to 2 s and <font color="{T}"><b>tactical</b></font> 2.5 to 4 s give the chance <b>ok</b> that nothing of a kind happens:<br/>
<b>ok = product over 8 steps of (1 - danger)</b><br/>for crash, road, distance, direction.<br/><br/><font color="{S}"><b>Strategic</b></font> gives a belief over how far a good drive gets in 4 s (40 classes of 2 m). From it follows the progress <b>EP</b> of every plan by arithmetic.<br/><br/>
<b>u = crash x road x (5 EP + 5 distance + 2 comfort) / 12</b><br/>the rule of the benchmark, on the model's own beliefs.<br/><br/><b>score = u</b><br/>&nbsp;- 0.05 if the shape does not follow the command<br/>&nbsp;- 0.05 x chance of the wrong direction<br/>&nbsp;- <b>1.6 x doubt</b>, doubt = 1 - crash x road x distance ok<br/>&nbsp;- form B: 0.006 for every metre from its own goals""", 8.1, h=246)
arrow([(280, 123), (298, 123)], INK); arrow([(280, 227), (298, 227)], INK); arrow([(280, 305), (298, 305)], MUT, 1.1, (3, 2)); arrow([(548, 200), (566, 200)], INK)
text(34, 362, "Where the numbers of the rule come from", 9.6, INK, "NB")
table(34, 369, [180, 594], [["Number", "Where from"], ["0.05 command, 0.05 direction", "set once before the first training; part of what every plan is taught against"], ["1.6 on doubt; 0.006 a metre", "chosen on R1 (2,089 scenes, 30 recordings of Las Vegas), before the held-back set D was read. Never on navtest"], ["the planner's ranking", "not used by form P or B. The older adopted form used it with weight 0.05"], ["the distance to the goal", "has no price in form P. The goals act by making the plans: that is why the pick now goes where the goals say"]], 8, pad=3)
text(34, 478, "What is the difference to a planner that puts out a path directly?", 9.6, INK, "NB")
para(34, 485, 774, "HAct 2 never puts out a path without having looked at what happens on it. Every plan gets a reason: which danger, at which half second, seen by which level. That is why a wrong pick can be traced: to a danger that was not imagined, to a goal that was off, or to a plan that was not among the 298.", 8.6, h=60)

# ================================================================ 5 outputs
new("4  What the model puts out", "the output interface, level by level")
para(34, 60, 774, "All places in metres in the car's frame of now (x ahead, y left), speeds in m/s. <b>Tp0</b> is the driver. The fields marked <b>Jf0</b> come from the sister run of 28 December, which learned the longer strategic view and the names, and drives 0.32 points worse on D.", 8.8, h=28)
S_, T_, O_ = (f'<font color="{q}"><b>{n}</b></font>' for q, n in ((S, "Strategic"), (T, "Tactical"), (O, "Operative")))
e = table(34, 94, [62, 150, 226, 60, 276], [["Level", "Output", "Meaning", "Run", "How good, measured"],
    [S_, "goal: x, y, speed, stop", "where the car should be in <b>6 s</b>", "Tp0", "Tf0: 3.2 m off where the human was, 15.0 m for driving straight on (271 navtest scenes)"],
    [S_, "belief over 40 distances", "how far a good drive gets in 4 s", "Tp0", "gives the progress of every plan"],
    [S_, "places at 10, 15, 20, 30 s, speed, own doubt", "the way ahead up to <b>30 s</b>", "<b>Jf0</b>", "8.5 / 26.2 / 47.4 m off at 10 / 20 / 30 s; the best guess without a picture 21.1 / 52.0 / 81.5 m"],
    [S_, "what comes next, in how many seconds and metres", "follow, turn left, turn right, stop", "<b>Jf0</b>", "65.6 % right against 47.8 % without a picture"],
    [S_, "light ahead and its distance", "none, red, green, yellow", "<b>Jf0</b>", "none 97.9 %, red 70.4 %, green 51.1 % right; yellow is not in the data"],
    [T_, "goal: x, y, speed, stop", "where the car should be in <b>4 s</b>", "Tp0", "Tf0: 1.5 m off (7.2 m straight on)"],
    [T_, "imagined map at 1 to 6 s", "chance of a vehicle, a person or bicycle, a fixed thing at every place", "Tp0", "average precision 0.44 after 2 s, 0.34 after 6 s (road users, Tf0)"],
    [T_, "danger at 2.5, 3, 3.5, 4 s", "leaves the road, crash, too close, wrong way; for every plan", "Tp0", "its 16 favourites are over-rated by 0.6 (crash, road) and 1.4 points (distance)"],
    [T_, "manoeuvre across", "keep, turn left, turn right, change left, change right", "<b>Jf0</b>", "keep 97.6 %, turns 82.9 and 84.5 % right; <b>lane changes 0 of 94</b>"],
    [T_, "manoeuvre along", "hold, creep, stop, follow, slow down, speed up, keep", "<b>Jf0</b>", "57 to 82 % right per name"],
    [O_, "goal: x, y, speed, stop", "where the car should be in <b>2 s</b>", "Tp0", "Tf0: 0.46 m off (1.9 m straight on)"],
    [O_, "imagined map at 0.5 to 2 s", "as tactical", "Tp0", "average precision 0.51 after 1 s (Tf0)"],
    [O_, "danger at 0.5, 1, 1.5, 2 s; comfort", "as tactical", "Tp0", ""],
    ["All", "<b>the picked plan</b>", "12 places, every 0.5 s up to 6 s", "Tp0", "page 1"]], 7.7, pad=2.5)
box(34, e + 12, 380, 74, "Used by the pick", "In form P everything the levels of Tp0 say is used: goals make the plans, maps and dangers judge them, the belief ranks what is left. The Jf0 fields are read beside it and do not steer anything today.", INK, SOFT, 8.2, edge=LINE)
box(428, e + 12, 380, 74, "Missing against the definition", "One single model that both drives best and speaks up to 30 s with names. The next training, Uf0, joins them: own spaces, the levels of Jf0, six cameras, learning from its own plans, and no own data set. It is built and tested, not trained yet.", "#A23B2A", "#FBEDEA", 8.2)

# ================================================================ 6 training
new("5  Training: what teaches which part", "losses, labels, schedule of run Tp0")
para(34, 60, 774, "At run time the model sees pictures, own motion and command. In training, recorded futures serve as labels. The three levels and the encoder's corrections are trained together.", 8.8, h=16)
e = table(34, 82, [186, 262, 88, 58, 180], [["What is taught", "Label (offline only)", "Teaches", "Weight", "Form"],
    ["Goals of the three levels", "where the human really was after 2, 4, 6 s, speed, stop", f"{O_} {T_} {S_}", "0.1 each", "distance; yes or no for stop"],
    ["Road users now and later", "recorded boxes of vehicles, people and bicycles, fixed things, now to 6 s", f"{O_} {T_}", "0.5 each", "chance per place, taken places count 3 times"],
    ["Later pictures", "what the encoder sees in the true pictures 1, 2, 4, 6 s later, laid on the ground map", f"{O_} {T_} {S_}", "0.1 each", "squared distance in feature space; the target gets no gradient (JEPA)"],
    ["When a plan goes wrong", "official scorer: first tenth of a second of crash, road, distance, direction", f"{O_} {T_}", "0.2", "step by step, up to the first failure"],
    ["How far a good drive gets", "the reference distance of the official scorer", S_, "0.05", "belief over 40 classes"],
    ["Progress / comfort of a plan", "official scorer", f"{S_} / {O_}", "0.1 / 0.05", "distance / yes or no"],
    ["Own motion between the two pictures", "measured motion", "state", "1.0", "against collapse: movement must stay readable"],
    ["Spread of the features", "none", "state", "0.0005", "against collapse (SIGReg)"]], 7.8, pad=2.7)
y = e + 14
box(34, y, 246, 132, "Plans per scene and step: 96", "48 of the outside planner (its 16 best, 32 drawn) and <b>48 of the model's own making</b> (its 16 favourites, 32 drawn), all with official labels.<br/><br/>The second half is what is new in Tp0. Its goals are pushed off a little, as they are off on new streets.", GOLD, "#FDF6E0", 8.1)
box(298, y, 246, 132, "Schedule", "82,977 scenes, 2 passes, 32 scenes a step: 5,186 steps on one Jetson AGX Thor.<br/>AdamW, rate 2e-4 (encoder corrections 1e-4), weight decay 0.02, warm-up 300 steps, then a half cosine to a twentieth.<br/>Averaged weights (0.999) are used. One training seed.<br/>Start: weights of the earlier run Mf0 at step 7,779.", INK, "#FFFFFF", 8.1)
box(562, y, 246, 132, "Guards before every run", "No start without the launch check: every declared option is really built, every loss is there and finite, every part gets a gradient, labels belong to their second, the reader rebuilds the same model, restart is exact, all tests pass.<br/>Pass marks are fixed in writing before the training starts.", INK, "#FFFFFF", 8.1)
y += 144
para(34, y, 774, f"<b>How the levels condition each other in training.</b> The strategic goal is an input of the tactical goal, the tactical one of the operative goal; each world model gets its own level's goal. Gradients do not run from a lower level back into the goal above. So {S_} learns where the drive goes, {T_} who will be in the way, {O_} the exact path, and none of them can bend the one above to its liking.", 8.6, h=60)

# ================================================================ 7 data
new("6  Training data, and our own augmented set", "what was used in which run")
rect(34, 62, 774, 58, "#F5EDF8", DATA, 6, 1.0)
para(46, 66, 750, "<b>Was our own augmented set mixed in? Yes, once, in run Jf0 on 28 December. The best model Tp0 was not trained on it.</b> Jf0 took 16 scenes of our set beside every 32 of navtrain. It learned the levels up to 30 s, but drove 0.32 points worse. Three things were new in it at once, so our data is not proven to be the cause.", 9.2, h=50, mid=True)
e = table(34, 132, [70, 226, 220, 108, 150], [["Run", "Data", "What the data taught", "Score on D", "Status"],
    ["Tf0", "navtrain: 82,977 recorded scenes, 989 recordings", "everything on page 7 but own plans", "94.17 / 94.57 / 94.61 *", "the form used until now"],
    ["<b>Tp0</b>", "<b>the same scenes</b>, plus 48 plans of its own making a scene", "the same, and to judge its own plans", "- / <b>94.84 / 94.84</b> *", "<b>best model</b>"],
    ["<b>Jf0</b>", "the same, <b>plus our augmented set: 31,738 scenes</b> from its training clips (16 beside every 32)", "from our set: goals, manoeuvres along and turns, places to 30 s, road users, later pictures, own motion. It holds no plans and no scores", "93.85 (-0.32)", "not adopted; gives the names and the 30 s view"],
    ["Zf0", "the same, plus 56,907 simulated scenes (SimScale)", "plans in scenes off the recorded path", "no gain", "not adopted"],
    ["Uf0", "navtrain, with five side and rear cameras beside the front", "every part in one model: to see around the car, own motion hidden, levels of Jf0, own spaces, own plans", "built, tested", "approved, not trained"],
    ["next", "63,135 further recorded moments, 417 recordings outside Las Vegas", "the lever with the largest measured gain (+0.55 in a small test)", "", "being downloaded; training needs a go"]], 7.9, pad=3.2)
text(34, e + 12, "* choosing among the planner's plans / alone (form P) / with all plans (form B). Only the first is comparable with Jf0's number.", 7.4, MUT)
y = e + 28
rect(34, y, 380, 128, "#FFFFFF", LINE); text(46, y + 16, "Where the 82,977 navtrain scenes were recorded", 9.2, INK, "NB")
for i, (nm, n) in enumerate((("Las Vegas", 53653), ("Boston", 11642), ("Singapore", 10286), ("Pittsburgh", 7396))):
    yy = y + 30 + i * 23; text(104, yy + 10, nm, 8.2, INK, al="r"); rect(110, yy, 230 * n / 53653, 14, "#3B6FB5", None, 2); text(116 + 230 * n / 53653, yy + 10.5, f"{100 * n / 82977:.0f} %", 8.2, INK)
box(428, y, 380, 128, "Our augmented set beside navtrain", "<b>Ours:</b> recorded drives from many cities with road users as boxes and manoeuvre names, private on our Hugging Face account. It knows 96 % of the places after 10 s and 73 % after 30 s. It names no lane change and no light, has no maps and no official scorer.<br/><b>Consequence:</b> it can teach goals and the world, not which plan is good.<br/><b>Open:</b> the same run without our set would show what it costs or brings. The six-camera run is built that way.", DATA, "#FFFFFF", 8.1)

# ================================================================ 8 results, limits
new("7  What is proven, and what is not", "evidence and limits")
e = table(34, 64, [262, 270, 242], [["Claim", "Measured", "Limits"],
    ["It drives without an outside planner", "navtest 93.10 alone against 92.12 with the planner's plans only (Tf0)" + (f"; Tp0 {NAV['P']}" if NAV else ""), "open loop: the recorded traffic does not react"],
    ["Training on its own plans helps", "+0.27 [+0.09, +0.49] on D, more than the 0.09 between two trainings of the old recipe; navtest +0.37 [+0.12, +0.62]", "one training; on a second, smaller set +0.09, not certain; keeps less room to the car ahead (0.56 m less when it brakes)"],
    ["It really uses what it imagines", "putting the present map in place of the imagined one costs the trained model 4 to 7 points; imagined road users are 15 to 33 % closer to the truth than a map that stands still", "<b>not proven that imagining pays:</b> a run trained without it came within 0.34 points [-0.04, +0.69], and the mark was +0.5. The imagined map is blurred: precision 0.34 after 6 s"],
    ["It is no copy of the car's own motion", "+24.7 [+22.2, +27.5] over a network that sees only motion and command", "it leans on the driver's braking: two of five marks failed"],
    ["Levels reach the planned definition", "Jf0: places to 30 s, what comes next, named manoeuvres beat the best guess without a picture", "no lane change named; the driver Tp0 does not have it"],
    ["Any number of cameras", "Jf0: the same picture cut into 1 to 5 cameras costs nothing (+0.13 to +0.30, not separated)", "no real side camera was in it yet"]], 8, pad=3.4)
y = e + 14
box(34, y, 380, 116, "Worse, and said openly", "Against the recorded human the picked plans of the best model are farther off than those of the older adopted form: 0.5, 1.5 and 3.2 m after 2, 4 and 6 s. It drives more briskly.<br/>It is too sure of its favourites by 0.6 to 1.4 points.<br/>The latency of the whole chain in the car is not measured yet (target 100 ms).", "#A23B2A", "#FBEDEA", 8.2)
box(428, y, 380, 116, "How the numbers were made", "Official NAVSIM v1.1 scorer. D: 8,424 scenes of 75 recordings no run was trained on. Navtest: 12,146 scenes, 136 recordings, read four times by HAct so far; no number was ever chosen on it.<br/>Brackets: 95 % interval over recordings. It says what another draw of drives would give, not another training run.", INK, SOFT, 8.2, edge=LINE)
y += 130
text(34, y + 6, "Which file is which", 9.6, INK, "NB")
table(34, y + 13, [130, 388, 256], [["", "", ""], ["Best model, Tp0", "runs2/Tp0/final.pt, sha256 7a90ead5ee7ea445, code commit 8f1e751356fe", "result: RESULTS_HACT2O.md, RESULTS_HACT2AB.md"], ["Older form, Tf0", "runs2/Tf0/final.pt, sha256 ebe40420", "result: RESULTS_HACT2U.md, RESULTS_HACT2_NAVTEST.md"], ["Level model, Jf0", "runs2/Jf0/final.pt, sha256 3194bcf6", "result: RESULTS_HACT2P.md"], ["Architecture in code", "stack/tanitad/models/hact2.py; training stack/scripts/hact2_train.py", "outputs: HACT2_OUTPUT_INTERFACES.md"]][1:], 7.8, head=False, pad=2.8)
c.save(); print("pages", page[0])
