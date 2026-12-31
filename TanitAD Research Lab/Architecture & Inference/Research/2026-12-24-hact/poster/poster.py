"""The architecture and training poster of HAct 2: one body, written as a canvas artboard and as a page to render."""
import json
import math
import os

R = "F:/TanitAD-scratch/hact/w15/poster/"
W, HH = 1680, 2376
S, T, O, INK, MUT, LINE, NEW = "#5B3A8C", "#A64B00", "#0B6E99", "#12202E", "#4A5866", "#C9D1D9", "#0A7A4B"
n = [0]


def arrow(x, y, l, d, name, col=INK, w=2, head=True):
    """(x, y) = left or top end, l = length, d = r, l, d, u"""
    n[0] += 1
    h = 2 * w if head else 0
    hor = d in "rl"
    sz = (l, 8) if hor else (8, l)
    p = {"r": f"M 0 4 L {l - h} 4", "l": f"M {l} 4 L {h} 4", "d": f"M 4 0 L 4 {l - h}", "u": f"M 4 {l} L 4 {h}"}[d]
    pos = (x, y - 4) if hor else (x - 4, y)
    defs = f'<defs><marker id="dc-arrow-head-filled-{n[0]}" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" overflow="visible"><path d="M0 0 L4 2 L0 4 Z" fill="{col}" stroke="none" style="stroke: none; fill: {col}; fill: context-stroke"/></marker></defs>' if head else ""
    me = f' marker-end="url(#dc-arrow-head-filled-{n[0]})"' if head else ""
    aria = f'role="img" aria-label="{name}"' if name else 'aria-hidden="true"'
    return (f'<svg {aria} width="{sz[0]}" height="{sz[1]}" viewBox="0 0 {sz[0]} {sz[1]}" preserveAspectRatio="none" style="position: absolute; left: {pos[0]}px; top: {pos[1]}px; width: {sz[0]}px; height: {sz[1]}px; '
            f'overflow: visible; fill: none; stroke: {col}; stroke-width: {w}; stroke-linecap: round; stroke-linejoin: round">{defs}<path d="{p}"{me}></path></svg>')


def card(x, y, w, h, txt, bg="#FFFFFF", bd=LINE, col=INK, extra=""):
    return (f'<div style="position: absolute; left: {x}px; top: {y}px; width: {w}px; height: {h}px; box-sizing: border-box; padding: 10px 12px; display: flex; align-items: center; background: {bg}; '
            f'border: 1.5px solid {bd}; border-radius: 8px; font-size: 14px; line-height: 19px; color: {col}{extra}"><span>{txt}</span></div>')


def lab(x, y, w, txt, col=MUT, al="left"):
    return f'<div style="position: absolute; left: {x}px; top: {y}px; width: {w}px; font-size: 13px; line-height: 16px; color: {col}; text-align: {al}">{txt}</div>'


def B(t, c=INK):
    return f'<b style="font-size: 16px; color: {c}">{t}</b>'


def new(t):
    return f'<b style="color: {NEW}">New:</b> {t}'


# ------------------------------------------------------------ the diagram
D, a = [], arrow
X, WD = dict(st=326, go=530, wm=836, rd=1070, sc=1342), dict(st=158, go=260, wm=188, rd=226, sc=226)
CO, BL, BW = 1326, 300, 1010                       # collector line, left edge and width of the bands
Y, LH, CH = {"S": 74, "T": 282, "O": 490}, 184, 164
tint, colr = {"S": "#EFEAF7", "T": "#FBEEE4", "O": "#E4F1F7"}, {"S": S, "T": T, "O": O}
name = {"S": "Strategic", "T": "Tactical", "O": "Operative"}
for k in "STO":
    D.append(f'<div style="position: absolute; left: {BL}px; top: {Y[k]}px; width: {BW}px; height: {LH}px; background: {tint[k]}; border-radius: 12px"></div>')
cy = {k: Y[k] + LH // 2 for k in "STO"}
inp = [(0, 118, B("Cameras, 1 to many") + "<br>Pictures of now and 0.5 s ago. " + new("each picture is a tile with its own camera data; number, order and mounting are free")),
       (158, 118, B("Picture encoder") + "<br>DINOv3 ViT-L up to block 14, 177 M weights, frozen. Learned corrections in its last 8 blocks (0.9 M). 96 numbers per patch"),
       (316, 118, B("Ground map") + "<br>40 × 24 cells, 2 to 94 m ahead, 23 m to each side. " + new("each cell asks every camera that sees it") + ", at 0, 0.9 and 1.8 m height"),
       (474, 136, B("The present") + "<br>Now, 0.5 s ago and their difference on one map. 4 attention blocks that know distances in metres. Then one map per level")]
for y, h, t in inp:
    D.append(card(0, y, 256, h, t))
for (y, h, _), nm in zip(inp[:-1], ("From cameras to the picture encoder", "From the picture encoder to the ground map", "From the ground map to the present")):
    D.append(a(128, y + h, 39, "d", nm))
D += [a(256, 542, 26, "r", "", head=False), a(282, cy["S"], cy["O"] - cy["S"], "d", "", head=False)]
for k in "STO":
    D.append(a(282, cy[k], X["st"] - 283, "r", f"From the present to the {name[k].lower()} map", colr[k]))
free = "<br>place, speed, stop or not, plus 256 free numbers"
txt = {"S": ("20 × 12 cells", B("Goal at 6 s", S) + free + "<br>" + new("places at 10, 15, 20, 30 s with its own doubt; what comes next (follow, turn, stop) and when; the light ahead"), B("World model", S) + "<br>rolls the map to 2, 4, 6 and 8 s",
             B("Reads every plan", S) + "<br>at 4 and 6 s, on the map imagined for that time.<br>Says how far the reference driver will get: the progress score"),
       "T": ("40 × 24 cells", B("Goal at 4 s", T) + free + "<br>" + new("named manoeuvre: 5 across (keep, turns, lane changes), 7 along (hold to accelerate); place at 6 s"), B("World model", T) + "<br>rolls the map to 1, 2, 3, 4, 5 and 6 s",
             B("Reads every plan", T) + "<br>at 2.5, 3, 3.5, 4, 5 and 6 s.<br>Says at which step it leaves the road, hits someone, comes too close or drives against traffic"),
       "O": ("40 × 24 cells", B("Goal at 2 s", O) + free, B("World model", O) + "<br>rolls the map to 0.5, 1, 1.5 and 2 s",
             B("Reads every plan", O) + "<br>at 0.5, 1, 1.5 and 2 s, around the car's outline.<br>Says the same four dangers per step, and comfort")}
span, clock = {"S": "6 to 30 s", "T": "2 to 6 s", "O": "up to 2 s"}, {"S": "2 s", "T": "1 s", "O": "0.5 s"}
for k in "STO":
    y, c = Y[k] + (LH - CH) // 2, colr[k]
    D += [card(X["st"], y, WD["st"], CH, f'<b style="font-size: 20px; line-height: 24px; color: #FFFFFF">{name[k]}</b><br>{span[k]}<br>map: {txt[k][0]}<br>clock: {clock[k]}', c, c, "#FFFFFF"),
          card(X["go"], y, WD["go"], CH, txt[k][1], bd=c), card(X["wm"], y, WD["wm"], CH, txt[k][2], bd=c), card(X["rd"], y, WD["rd"], CH, txt[k][3], bd=c)]
    for p, q, nm in (("st", "go", "map to goal"), ("go", "wm", "goal to world model"), ("wm", "rd", "world model to plan reading")):
        D.append(a(X[p] + WD[p], cy[k], X[q] - X[p] - WD[p] - 1, "r", f"{name[k]}: {nm}", c))
for u, d_ in (("S", "T"), ("T", "O")):
    y0, y1 = Y[u] + LH - 10, Y[d_] + 10
    D.append(a(X["go"] + 130, y0, y1 - y0 - 1, "d", f"The {name[u].lower()} goal is handed down to the {name[d_].lower()} level", colr[u], 3))
    D.append(a(X["rd"] + 113, y0 + 1, y1 - y0 - 1, "u", f"The {name[d_].lower()} verdict goes up to the {name[u].lower()} level", colr[d_], 3))
D += [lab(X["go"] + 144, Y["T"] - 20, 150, "goal, handed down", S), lab(X["go"] + 144, Y["O"] - 20, 150, "goal, handed down", T),
      lab(X["rd"] + 128, Y["T"] - 20, 90, "verdict, up", T), lab(X["rd"] + 128, Y["O"] - 20, 90, "verdict, up", O)]
D += [card(BL, 0, BW, 44, "<b>Own motion</b> (speed, acceleration, yaw rate) and <b>turn command</b> (left, straight, right, unknown) go into all three levels", "#FFFFFF", INK, extra="; justify-content: center"),
      a(BL + BW // 2, 44, 29, "d", "Own motion and turn command go to all three levels")]
D += [a(X["rd"] + WD["rd"], cy["S"], CO - X["rd"] - WD["rd"], "r", "", head=False), a(X["rd"] + WD["rd"], cy["O"], CO - X["rd"] - WD["rd"], "r", "", head=False), a(CO, cy["S"], cy["O"] - cy["S"], "d", "", head=False),
      a(X["rd"] + WD["rd"], cy["T"], X["sc"] - X["rd"] - WD["rd"] - 1, "r", "From the plan readings of all levels to the score")]
D.append(card(X["sc"], Y["T"] - 76, WD["sc"], 336, B("Score of a plan") + "<br><br>no collision × stays on the road × (5 progress + 5 distance kept + 2 comfort) / 12<br><br>less 0.05 against the turn command, less 0.05 against traffic<br><br>"
              + new("less a price per metre beyond the tactical goal") + "<br><br><b>The highest score drives.</b>", "#FFFFFF", INK))
D += [card(X["rd"] - 246, 710, 472, 76, B("Planner") + "<br>149 drives of 6 s with a ranking; 103.8 M weights, frozen. It has its own eyes: one fixed 120 degree picture", "#F1F3F5", INK),
      a(X["rd"] + 113, Y["O"] + LH - 9, 710 - Y["O"] - LH + 9, "u", "From the planner to the plan readings of all levels")]
D += [a(X["rd"] + 226, 748, X["sc"] + 113 - X["rd"] - 226, "r", "", head=False), a(X["sc"] + 113, Y["T"] + 261, 748 - Y["T"] - 261, "u", "The planner's ranking goes into the score with a small weight"),
      lab(X["sc"] - 36, 758, 220, "ranking: decides near ties", MUT)]
D.append(card(BL, 710, 500, 76, B("Training only") + "<br>Later pictures and recorded road users check every imagined map. None of it is there when the car drives", "#F1F3F5", LINE))
diagram = f'<div style="position: relative; flex: none; width: 1568px; height: 788px">{"".join(D)}</div>'


# ------------------------------------------------------------ tables
def table(cols, rows, widths):
    th = "".join(f'<th scope="col" style="width: {w}%; text-align: left; vertical-align: bottom; padding: 6px 10px; border-bottom: 2px solid {INK}; font-weight: 600">{c}</th>' for c, w in zip(cols, widths))
    cell = lambda i, c: (f'<th scope="row" style="text-align: left; font-weight: 600; ' if i == 0 else '<td style="') + f'vertical-align: top; padding: 6px 10px; border-bottom: 1px solid {LINE}">{c}' + ("</th>" if i == 0 else "</td>")
    tr = "".join("<tr>" + "".join(cell(i, c) for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<table class="t" style="width: 100%; font-size: 14px; line-height: 19px"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def yes(c=INK):
    return f'<svg role="img" aria-label="yes" width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="6" fill="{c}"></circle></svg>'


no = "<br>"
cond = table(["Block", "Pictures", "Own motion, command", "Goal from above", "Own goal", "Imagined map", "Plan", "Verdict from below"], [
    ["Present", yes(), yes(), no, no, no, no, no],
    ["Goal of a level", yes(), yes(), yes(S), no, no, no, no],
    ["World model", no, yes(), no, yes(), no, no, no],
    [f'Words of a level <span style="color: {NEW}">new</span>', no, "motion", no, yes(), no, no, no],
    ["Plan reading", yes(), "motion", no, yes(), yes(), yes(), yes(T)],
    ["Score", no, "command", no, "tactical", no, yes(), "all levels"]], [19, 11, 14, 12, 10, 12, 8, 14])
data = table(["What learns", "navtrain: 82,977 scenes of 989 recordings", "Our augmented set: 31,738 scenes of 4,534 clips", "Checked against (weight)"], [
    ["Present and road users", "recorded boxes: vehicles, people, objects", "recorded boxes: vehicles, people", "is the cell taken, now and later (0.5)"],
    ["World models", "pictures after 1, 2, 4 and 6 s", "pictures after 1, 2, 4 and 6 s", "features of the later picture (0.1); own motion read from two maps (1.0); spread of the features (0.0005)"],
    [f'<span style="color: {S}">Goals of all levels</span>', "driven path after 2, 4 and 6 s", "driven path after 2, 4 and 6 s", "place, speed, stop (0.1)"],
    [f'<span style="color: {S}">Strategic words</span> <span style="color: {NEW}">new</span>', "places at 10 to 30 s (97 to 88 % known), next event, light (red or green) from the map", "places at 10 to 30 s (96 to 73 % known), next event; no lights", "place with doubt, class, time, distance (0.05)"],
    [f'<span style="color: {T}">Tactical words</span> <span style="color: {NEW}">new</span>', "5 names across, 7 along; lane changes are 1 % of scenes", "3 names across, 7 along; no lane changes", "class, place after 6 s (0.05)"],
    [f'<span style="color: {T}">Dangers</span>, <span style="color: {O}">comfort</span>', "benchmark simulation of the 149 plans: what goes wrong, and when", "none: this set has no plans", "per step (0.2); comfort (0.05)"],
    [f'<span style="color: {S}">Progress</span>', "how far the reference driver gets in 4 s", "none", "belief over the distance (0.05); progress of each plan (0.1)"]], [15, 29, 27, 29])
jepa = table(["JEPA world models", "HAct 2", "Fit"], [
    ["Predict the features of what comes next, not its pixels", "Every level predicts later ground maps and is compared with the features of the later picture", "same"],
    ["Keep the features from collapsing. LeJEPA [1]: a spread term, no teacher", "The same spread term, plus own motion read from two maps. The target passes no gradient; no slow copy of the encoder", "close"],
    ["Several levels, each looking further ahead, goals from the top down. H-JEPA [2], hierarchical planning [3]", "Clocks of 0.5, 1 and 2 s; goals go from strategic to tactical to operative. All levels are compared with one feature space, as in [3]; in H-JEPA each level has its own. A version with own spaces is being built", "partly"],
    ["Predict under an action. V-JEPA 2-AC [4]", "The prediction gets the goal and the own motion. A plan enters where it reads the imagined map", "different"],
    ["Plan by searching for actions that reach a goal in feature space [3, 4]", "149 ready plans are scored; no search", "different"],
    ["Learn without labels", "Road users, dangers and words are taught with labels", "different"]], [40, 48, 12])
res = table(["Benchmark navtest", "Score"], [["Planner alone", "85.11"], ["HAct, first version", "89.75"], ["<b>HAct 2 today</b>", "<b>92.12</b>"], ["Human driver (published)", "94.8"], ["Best published, DriveZero", "95.3"], ["Our target", "95 or more"]], [68, 32])


def h2(t):
    return f'<h2 style="margin: 0; font-size: 25px; line-height: 30px; font-weight: 600; text-wrap: balance">{t}</h2>'


def p(t, sz=15):
    return f'<p style="margin: 0; font-size: {sz}px; line-height: {sz + 6}px">{t}</p>'


def fan(cx, cyy, r, a0, a1):
    f = lambda q: (cx + r * math.sin(math.radians(q)), cyy - r * math.cos(math.radians(q)))
    (x0, y0), (x1, y1) = f(a0), f(a1)
    return f'<path d="M {cx} {cyy} L {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1:.1f} Z" fill="{O}" fill-opacity="0.16" stroke="{O}" stroke-width="1.5"></path>'


def rig(fs, t):
    g = "".join(f'<path d="M {x} 8 V 116" stroke="{LINE}"></path>' for x in range(6, 135, 16)) + "".join(f'<path d="M 6 {y} H 134" stroke="{LINE}"></path>' for y in range(8, 117, 18))
    return (f'<div style="display: flex; flex-direction: column; gap: 6px; align-items: center"><svg role="img" aria-label="{t}" width="140" height="146" viewBox="0 0 140 146">{g}{"".join(fan(70, 122, 78, *f) for f in fs)}'
            f'<rect x="62" y="116" width="16" height="28" rx="4" fill="{INK}"></rect></svg><span style="font-size: 13px; line-height: 16px; text-align: center; width: 140px">{t}</span></div>')


rigs = ('<div style="display: flex; gap: 14px; justify-content: space-between">' + rig([(-60, 60)], "one wide camera") + rig([(-30, 30)], "one narrow camera") + rig([(-60, -15), (-22, 22), (15, 60)], "three that overlap")
        + rig([(-60, -30), (-37, -7), (-15, 15), (7, 37), (30, 60)], "five narrow ones") + "</div>")
cams = ('<ul style="margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 6px; font-size: 15px; line-height: 21px"><li>Every ground cell is projected into every camera of the scene. Those that see it are mixed by a learned weight of angle and distance.</li>'
        '<li>In half of the training steps the picture is cut into 1 to 5 cameras: narrow, overlapping, mounted lower, or with one missing. The aim: a new camera set needs no retraining. The test: two, three or five cameras may cost at most 0.5 points.</li>'
        '<li><b>Limits today:</b> the map covers only the road ahead; no side or rear pictures were in the training; the planner still needs its one 120 degree picture.</li></ul>')


def stage(k, t, s, c=INK):
    return f'<div style="flex: 1 1 0; min-width: 0; box-sizing: border-box; padding: 12px 14px; background: #FFFFFF; border: 1.5px solid {c}; border-radius: 8px; font-size: 14px; line-height: 19px"><b style="font-size: 16px; color: {c}">{k} {t}</b><br>{s}</div>'


stages = ('<div style="display: flex; gap: 12px">' + stage("1", "Ready parts", "Picture encoder as published by Meta. Our planner. Both stay frozen") + stage("2", "Young HAct 2", "3 passes over navtrain on stored picture features, 7,779 steps")
          + stage("3", "HAct 2 today", "2 more passes, 5,186 steps of 32 scenes; the encoder corrections learn too. Navtest 92.12")
          + stage("4", "Joint run, next", "Same start and same 2 passes. Each step adds 16 scenes of our set; the new words and the camera cuts come in", NEW)
          + stage("5", "Price of the goal", "Chosen after training on held-out scenes: the largest that costs at most 0.1 points", NEW) + "</div>")


def col(c, *q):
    return f'<div style="flex: {c} 1 0; min-width: 0; display: flex; flex-direction: column; gap: 12px">{"".join(q)}</div>'


def row(*q):
    return f'<div style="flex: none; display: flex; gap: 40px; align-items: flex-start">{"".join(q)}</div>'


body = f'''<div style="width: {W}px; height: {HH}px; box-sizing: border-box; padding: 52px 56px 44px; display: flex; flex-direction: column; justify-content: space-between; gap: 22px; background: #F8FAFB; color: {INK}; font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif">
<div style="display: flex; justify-content: space-between; align-items: flex-end; gap: 32px"><div style="display: flex; flex-direction: column; gap: 8px"><h1 style="margin: 0; font-size: 46px; line-height: 52px; font-weight: 600; letter-spacing: -0.5px">HAct 2: a world model on three levels that picks the drive</h1>{p("It lays the camera pictures on a map of the road, imagines how that map goes on, sets goals from the strategic level down, and scores 149 possible drives.", 17)}</div><div style="flex: none; width: 236px; font-size: 14px; line-height: 19px"><b style="color: {NEW}">New:</b> built and tested, not trained yet. All else is trained and measured. TanitAD, 27 December 2026</div></div>
{diagram}
{row(col(7, h2("Who conditions what"), cond, p("Goals flow down and are never rewritten by the level below. Verdicts flow up. The score never sees a later picture or a recorded road user.", 14)), col(6, h2("Built for any set of cameras"), rigs, cams))}
<div style="flex: none; display: flex; flex-direction: column; gap: 12px">{h2("What each part learns, and from which data")}{data}{stages}</div>
{row(col(10, h2("How it relates to JEPA world models"), jepa), col(4, h2("Where it stands"), res, p("Navtest: 12,146 real scenes, 4 s, recorded traffic that does not react. Our three values are measured by us, one training run each.", 13), p("Open: today a changed tactical goal moves the picked drive by only 5&nbsp;% of the change (271 scenes). The new price is there to fix that.", 14)))}
<div style="font-size: 13px; line-height: 17px; color: {MUT}">[1] LeJEPA, arXiv 2511.08544. [2] H-JEPA, arXiv 2610.06805. [3] Hierarchical Planning with Latent World Models, arXiv 2604.03208. [4] V-JEPA 2, arXiv 2506.09985. Weights: 293 M in all, of them 11.9 M in HAct 2 itself.</div>
</div>'''
font = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&amp;display=swap">'
css = "body{margin:0}\n.t{border-collapse:separate;border-spacing:0;overflow:clip}\n.t tbody tr:last-child>*{border-bottom:0!important}"
os.makedirs(R + "project", exist_ok=True)
with open(R + "project/Main.dc.html", "w", encoding="utf8", newline="\n") as f:
    f.write(f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HAct 2 architecture and training</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
{font}
<style>
{css}
</style>
</helmet>
{body}
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{{"$preview":{{"width":{W},"height":{HH}}}}}'>
class Component extends DCLogic {{
renderVals() {{
return {{}};
}}
}}
</script>
</body>
</html>
''')
with open(R + "poster.html", "w", encoding="utf8", newline="\n") as f:
    f.write(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>HAct 2 architecture and training</title>{font}<style>{css}\n@page{{size:{W}px {HH}px;margin:0}}</style></head><body>{body}</body></html>')
with open(R + "project/canvas.json", "w", encoding="utf8") as f:
    json.dump({"v": 3, "createdOnFiles": {"v": 1, "at": "2026-12-27T16:40:00Z"}, "title": "HAct 2 architecture and training poster", "launch": {"view": "canvas"}, "pages": [],
               "boards": {"Main.dc.html": {"x": 0, "y": 0, "w": W, "h": HH, "title": "Architecture and training"}}, "order": ["Main.dc.html"], "notes": {}, "designSystems": []}, f)
print("written", len(body))
