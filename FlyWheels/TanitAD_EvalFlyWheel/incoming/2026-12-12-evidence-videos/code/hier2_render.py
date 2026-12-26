"""hier2_render.py -- MM 4a3d05 2026-12-21: the R10-H "everything it emits" reel (PI: "I dont see the trajectory fan in the video, the detected objects
and the generated bev map, the emitted tactical and strategic goals ..., the different tactical behaviors").

Per scene, from the two diagnostic Thor re-rolls (hierx_extract.py / hierx2_extract.py checked them: plans equal the sealed roll, 0.0 m):
  camera pane    human path, R10-H / A1X-C / prior plans, R10-H's candidate fan (translucent), detection footprints, 4 s goal (diamond), 10 s position (star)
  model's view   (right, full height) the GENERATED BEV map (classes; unobserved cells dimmed), the 149-candidate fan coloured by its tactical behaviour tag,
                 the selected plan, detections (boxes), tactical goals at 2 / 4 / 6 s, the TGP 4 s goal, the strategic 10 s position
  hierarchy      STRATEGIC (route input, 10 s position) | TACTICAL (22 v7 goal tokens, 8 + 8 behaviour posteriors) | OPERATIVE (fan, selection, scores)
Honesty rules drawn on screen: the map head got no gradient in R10-H (warm-start weights); no detection reaches the head's own 0.5 presence rule (boxes
shown from 0.10, duplicates merged); 16 of the 22 goal tokens had no labels in training (greyed, never presented as decisions); no strategic-token head.
usage: hier2_render.py still --clip I --scene K --out F.png | clip --clip I --out F.mp4 | cards --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ev_render as E  # noqa: E402
import nv_render as N  # noqa: E402

G = N.G
F, FG, DIM, GOLD, RED, GT, THETA, EMA, PRIOR, EDGE, PANEL = N.F, N.FG, N.DIM, N.GOLD, N.RED, N.GT, N.THETA, N.EMA, N.PRIOR, N.EDGE, N.PANEL
W_, H_, TITLE_H = N.W_, N.H_, N.TITLE_H
CAM_W, CAM_H, CAM_S = N.CAM_W, N.CAM_H, N.CAM_S
SIDE = Path("C:/Users/Admin/r10hread_1220/hierx/pull2/hx_side")
MV_X, MV_W = 1280, 640                     # the model's-view pane: right column, full height under the title
MV_H = H_ - TITLE_H
PPM = 10.0                                 # px per metre in the model's view
ORG = (MV_X + MV_W / 2, TITLE_H + MV_H - 70)
LOW_Y = TITLE_H + CAM_H                    # hierarchy panel top
GOALS22 = ("FOLLOW_LANE", "TURN_L", "TURN_R", "YIELD_FOR_TURN_L", "YIELD_FOR_TURN_R", "YIELD", "STOP_POINT", "SPEED_BAND", "CORRIDOR_OFFSET",
           "EVADE_IN_CORRIDOR", "OVERTAKE_VEHICLE", "MERGE", "GAP_TARGET", "REACT_ON_ONCOMING", "TAKE_EXIT_L", "TAKE_EXIT_R", "TRAFFIC_LIGHT_REACT",
           "TRAFFIC_LIGHT_REACT_RED", "TRAFFIC_LIGHT_REACT_GREEN", "TRAFFIC_LIGHT_REACT_YELLOW", "LANE_CHANGE_L", "LANE_CHANGE_R")
TRAINED_GOALS = (0, 1, 2, 3, 4, 6)
GNAME = {0: "follow lane", 1: "turn left", 2: "turn right", 3: "yield, left turn", 4: "yield, right turn", 6: "stop point"}
LAT8 = ("lane keep", "lane change L", "lane change R", "abort LC", "nudge L", "nudge R", "turn left", "turn right")
LON8 = ("follow", "cruise", "yield merge", "brake to", "creep", "hold", "adapt for curve", "accelerate")
LAT3N = ("lane keep", "turn left", "turn right")
LON6N = ("follow", "cruise", "brake", "creep", "hold", "accelerate")
FANCOL = ((205, 205, 205), (80, 160, 255), (255, 196, 50))          # by the candidate's lateral tag: keep / left / right
CLS = ("car", "truck", "bus", "other veh.", "trailer", "person", "rider", "stroller", "animal", "object")
CLSCOL = ((255, 110, 110), (255, 150, 60), (255, 150, 60), (255, 120, 140), (255, 150, 60), (120, 255, 200), (120, 255, 200), (120, 255, 200),
          (200, 255, 120), (200, 200, 200))
MAPCOL = np.array([(16, 18, 22), (66, 70, 80), (215, 215, 215), (235, 225, 120), (190, 200, 255), (235, 120, 60), (160, 110, 180), (40, 62, 46)], np.uint8)
MAPNAMES = ("no class", "drivable", "lane line", "crosswalk", "arrow", "edge", "hatched", "sidewalk")
DET_SHOW = 0.10                            # v1 only (2026-12-21 morning); v2 draws the navtrain-fitted operating point below
LABELS = Path("C:/Users/Admin/r10hread_1220/detread/pull/det_labels.json")   # LOCAL ONLY: NavSim labels keyed by navtest token
DETFIT = HERE.parent / "data" / "detfit_display.json"                          # lever 1 (PREREG_DETFIT): per head NMS radius + gate
P_FLOOR = 0.05
MATCH_M = 2.0
HIT, MISS, OUTS, AGC = (90, 230, 120), (255, 170, 60), (150, 150, 150), (90, 220, 255)
GOALC = E.GOAL
STRC = E.STRC

SET = dict(E.SETS["HIER"])
SET["head"] = "R10-H on NavSim navtest: everything the model emits, level by level"
SET["card_head"] = "R10-H: everything it emits, level by level"
SET["sub"] = "camera  |  the model's own view (generated BEV map, trajectory fan, objects, goals)  |  strategic, tactical, operative outputs"
SET["title_lines"] = [
    "Each frame shows R10-H's own outputs: BEV map, 149 candidate trajectories, objects, goal tokens, behaviours, 10 s target.",
    "Not yet better than A1X-C on navtest: 83.75 vs 84.05 PDMS, paired -0.26 / -0.34, intervals include 0.",
]
SET["facts"] = [
    "Re-rolled on Thor for this reel (276 scenes, inference seed 0): the plans equal the scored navtest roll exactly, and each emitted plan is the fan candidate the selector picked.",
    "BEV map: its head got no gradient in R10-H (warm-start weights), yet 99.7 % of the human path lies on cells it calls drivable (66 % if mirrored). It is mostly drivable, sidewalk or no class: lane lines cover 0.05 % and crosswalks 0.03 % of camera-reached cells.",
    "Objects: no detection reaches the head's own presence rule of 0.5 in any scene (best 0.47, median best 0.14); boxes are drawn from 0.10 with duplicates merged. The register records the same symptom for the refcv7 box head (REFCV7-GBO-EARLY).",
    "Goal tokens: 6 of the 22 v7 tokens had labels in training and are shown as decisions; the other 16 (traffic lights, exits, lane changes, ...) are untrained and greyed. No strategic-token head exists; the strategic output is the 10 s position.",
    "Scores over all of navtest are those of the scored roll: time-to-collision and progress separated worse than A1X-C; left turns -7.2 / -5.9. One training seed, open loop; not the hierarchy verdict (that needs R10-F).",
]
if DETFIT.exists():                       # v2: the objects fact is the lever-1 read (navtrain-fitted point, frozen, read on navtest 1,000)
    _op = json.load(open(DETFIT, encoding="utf-8"))
    _b, _a = _op["box"], _op["agent"]
    SET["head"] = "R10-H on NavSim navtest: everything the model emits, level by level (v2)"
    SET["facts"][2] = (
        f"Objects (3-D box head): duplicates removed within {_b['radius_m']:g} m and a presence cut-off of {_b['gate']:.2f}, both fitted on 2,089 "
        f"navtrain scenes, never on navtest. On 1,000 navtest scenes that frozen point finds {_b['rec']:.0%} of labelled objects at "
        f"{_b['prec']:.0%} precision (AP@2m {_b['ap_raw']:.2f} -> {_b['ap_nms']:.2f}). No slot reaches the head's own 0.5 rule. Cyan rings: the "
        f"agent head the planner reads (AP {_a['ap_raw']:.2f} -> {_a['ap_nms']:.2f}); a perfect agent list moved A1's score by only +0.08 (D-EP2B-SCALE-1).")
E.SETS["HIER2"] = SET


class Data(E.Data):
    def __init__(self):
        super().__init__("HIER2")
        self.hx2 = json.load(open(HERE.parent / "data" / "hierx2_local.json", encoding="utf-8"))
        assert all(t in self.hx2 for lg in self.logs for t in self.wanted[lg]), "a clip scene has no full export"
        self.lab = json.load(open(LABELS, encoding="utf-8"))
        assert all(t in self.lab for lg in self.logs for t in self.wanted[lg]), "a clip scene has no NavSim label"
        self.op = json.load(open(DETFIT, encoding="utf-8"))
        assert self.op["box"]["outcome"].startswith("ADMITTED"), self.op["box"]["outcome"]

    def side(self, t):
        return np.load(SIDE / f"hx_{int(self.hx2[t]['hx_idx']):05d}.npz")


def lift_fine(lv):
    """0.25 m lift-valid [400, 240] -> 0.1 m [1000, 600], exactly as map_head_hires.lift_valid_to_fine (nearest-exact, factor 2.5)."""
    assert lv.shape == (400, 240), lv.shape
    ir = np.floor((np.arange(1000) + 0.5) * 0.4).astype(int)
    ic = np.floor((np.arange(600) + 0.5) * 0.4).astype(int)
    return lv[ir][:, ic]


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def softmax(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def nms_keep(p, xy, r):
    """detection_nms.centre_nms_keep's rule (det_fit.py's vectorised form, equal to the reference loop): slots below P_FLOOR kept; the
    rest in descending presence, a slot dropped iff within r of an already-kept slot."""
    hi = p >= P_FLOOR
    keep = ~hi
    cand = np.nonzero(hi)[0]
    order = cand[np.argsort(-p[cand], kind="mergesort")]
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    sup = np.zeros(len(p), bool)
    for i in order:
        if not sup[i]:
            keep[i] = True
            sup |= D[i] <= r
    return keep


def in_scope(x, y):
    return abs(math.atan2(y, x)) <= math.radians(60.0) and 2.5 < x <= 60.0 and abs(y) <= 16.0


def dets(z, op, head="box"):
    """v2: the lever-1 operating point (NMS radius + presence gate fitted on navtrain, PREREG_DETFIT), presence order."""
    p = z[head + "_presence"].astype(np.float64)
    bx = z[head + "_box"].astype(np.float64)
    k = nms_keep(p, bx[:, :2], float(op["radius_m"]))
    out = []
    for i in np.argsort(-p, kind="stable"):
        if not (k[i] and p[i] >= float(op["gate"])):
            continue
        x, y, l_, w_ = (float(v) for v in bx[i])
        out.append({"x": x, "y": y, "l": max(l_, 0.4), "w": max(w_, 0.4), "yaw": float(z[head + "_yaw"][i]), "c": int(z[head + "_cls"][i]),
                    "p": float(p[i]), "tp": False, "scope": in_scope(x, y)})
    return out


def labels(D, t, ds):
    """NavSim labels of the scene ([cx, cy, yaw, l, w, cls]); greedy match of the drawn boxes in presence order, nearest unmatched label
    within 2 m (det_score.py's matcher) -> det['tp'] and label['hit']."""
    lb = [{"x": b[0], "y": b[1], "yaw": b[2], "l": max(b[3], 0.4), "w": max(b[4], 0.4), "cls": b[5], "hit": False,
           "scope": in_scope(b[0], b[1])} for b in D.lab[t]["boxes"]]
    for o in ds:
        best, bd = None, MATCH_M
        for q in lb:
            if q["hit"]:
                continue
            dd = math.hypot(q["x"] - o["x"], q["y"] - o["y"])
            if dd <= bd:
                best, bd = q, dd
        if best is not None:
            best["hit"], o["tp"] = True, True
    return lb


def corners(o):
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    pts = []
    for dx, dy in ((o["l"] / 2, o["w"] / 2), (o["l"] / 2, -o["w"] / 2), (-o["l"] / 2, -o["w"] / 2), (-o["l"] / 2, o["w"] / 2)):
        pts.append((o["x"] + dx * c - dy * s, o["y"] + dx * s + dy * c))
    return pts


# ----------------------------------------------------------------------------------------------------------------- camera
def camera(clip, k, z, ds, lb=()):
    img = N.draw_camera(clip, k).convert("RGBA")
    t = clip.toks[k]
    cam = clip.cams[t]
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    fan, lat = z["anchor_traj"][0][:, :6], z["r8_lat3"][0]
    for j in range(fan.shape[0]):
        dn = G.densify(fan[j].astype(np.float64), step=0.8)
        c, r, v = cam.project_ground(dn)
        for a, b in G.runs(v):
            if b > a:
                d.line([(float(c[q]) * CAM_S, float(r[q]) * CAM_S) for q in range(a, b + 1)], fill=FANCOL[int(lat[j])] + (60,), width=1)
    for q_ in lb:
        if q_["scope"] and not q_["hit"]:
            c, r, v = cam.project_ground(np.asarray(corners(q_), np.float64))
            if bool(np.all(v)):
                d.polygon([(float(c[q]) * CAM_S, float(r[q]) * CAM_S) for q in range(4)], outline=MISS + (230,), width=2)
    for o in ds:
        c, r, v = cam.project_ground(np.asarray(corners(o), np.float64))
        if bool(np.all(v)):
            pts = [(float(c[q]) * CAM_S, float(r[q]) * CAM_S) for q in range(4)]
            d.polygon(pts, outline=(HIT if o["tp"] else RED) + (240,), width=3)
    img = Image.alpha_composite(img, ov).convert("RGB")
    d = ImageDraw.Draw(img)
    for xy, kind in ((clip.D.tgp[t], "goal"), (tuple(clip.D.hx[t]["str_xy10"]), "star")):
        c, r, v = cam.project_ground(np.array([xy], np.float64))
        if bool(v[0]):
            x, y = float(c[0]) * CAM_S, float(r[0]) * CAM_S
            if 0 <= x < CAM_W and 0 <= y < CAM_H:
                if kind == "goal":
                    E.diamond(d, x, y, 10)
                    d.text((x + 14, y), "goal 4 s", font=F(15, True), fill=GOALC, anchor="lm")
                else:
                    E.star(d, x, y, 11)
                    d.text((x + 14, y - 12), "10 s", font=F(15, True), fill=STRC, anchor="lm")
    return img


# ----------------------------------------------------------------------------------------------------------------- model's view
def P(x, y):
    return (ORG[0] - y * PPM, ORG[1] - x * PPM)


def mapimg(z):
    code = z["map_code"]                                    # rows: x = (a + .5) * .1 m forward; cols: y = -30 + (j + .5) * .1 m (col 0 = right)
    rgb = MAPCOL[code]
    lv = z["map_lift_valid"]
    lvf = lift_fine(lv)
    rgb = np.where(lvf[..., None], rgb, (rgb * 0.35).astype(np.uint8))
    im = Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1]))   # up = +x, left = +y
    return im.resize((int(60 * PPM), int(100 * PPM)), Image.NEAREST)


def model_view(clip, k, z, ds, lb=(), ag=()):
    D, t = clip.D, clip.toks[k]
    im = Image.new("RGB", (W_, H_), (10, 11, 14))
    m = mapimg(z)
    tl = P(100.0, 30.0)
    im.paste(m, (int(round(tl[0])), int(round(tl[1]))))
    d = ImageDraw.Draw(im, "RGBA")
    for gx in range(10, 95, 10):
        a, b = P(gx, 32), P(gx, -32)
        d.line([a, b], fill=(255, 255, 255, 26), width=1)
        d.text((MV_X + 6, a[1] - 7), f"{gx} m", font=F(11), fill=DIM)
    d.line([P(0, 0), P(92, 0)], fill=(255, 255, 255, 30), width=1)
    d.polygon([P(x, y) for x, y in ((-0.9, 0.975), (3.95, 0.975), (3.95, -0.975), (-0.9, -0.975))], fill=(90, 110, 150, 200), outline=(190, 205, 235, 255))
    for q_ in lb:                                           # NavSim labels: white = found, orange = missed (scored scope), grey = outside it
        if not (-2 <= q_["x"] <= 100 and abs(q_["y"]) <= 31):
            continue
        col = (OUTS + (110,)) if not q_["scope"] else ((235, 235, 235, 190) if q_["hit"] else MISS + (255,))
        d.polygon([P(x, y) for x, y in corners(q_)], fill=(None if q_["hit"] or not q_["scope"] else MISS + (60,)), outline=col,
                  width=(2 if q_["scope"] and not q_["hit"] else 1))
    for o in ag:                                            # the planner-facing agent head at its own fitted point
        px, py = P(o["x"], o["y"])
        d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=AGC + (230,), width=2)
    nlab = 0
    for o in ds:
        col = (HIT if o["tp"] else RED) + (255,)
        d.polygon([P(x, y) for x, y in corners(o)], outline=col, width=2)
        px, py = P(o["x"], o["y"])
        if o["tp"]:
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=HIT + (255,))
        else:
            d.line([(px - 4, py - 4), (px + 4, py + 4)], fill=RED + (255,), width=2)
            d.line([(px - 4, py + 4), (px + 4, py - 4)], fill=RED + (255,), width=2)
        if nlab < 6 and MV_X + 8 < px < W_ - 90:
            d.text((px + 9, py), f"{CLS[o['c']]} {o['p']:.2f}", font=F(11, True), fill=col, anchor="lm")
            nlab += 1
    fan, lat, sc = z["anchor_traj"][0], z["r8_lat3"][0], z["sel_score_v3"][0]
    pr = softmax(sc)
    order = np.argsort(pr)
    for j in order:
        a = int(40 + 200 * min(1.0, pr[j] / max(pr.max(), 1e-9)))
        pts = [P(0.0, 0.0)] + [P(float(x), float(y)) for x, y in fan[j][:6]]
        d.line(pts, fill=FANCOL[int(lat[j])] + (a,), width=1)
    gt = clip.human(t)[:, :2]
    for nm, xy, col, wid in (("H", gt, GT, 5), ("E", D.plan("E", t)[:, :2], EMA, 3), ("W", D.plan("W", t)[:, :2], THETA, 4)):
        d.line([P(0.0, 0.0)] + [P(float(x), float(y)) for x, y in xy], fill=col + (255,), width=wid, joint="curve")
        ex, ey = P(float(xy[-1][0]), float(xy[-1][1]))
        d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=col + (255,), outline=(0, 0, 0, 255))
    gtac = np.asarray(D.hx2[t]["hx_g_tac"], np.float64).reshape(3, 4)
    for q, lab in zip(range(3), ("2 s", "4 s", "6 s")):
        px, py = P(gtac[q, 0], gtac[q, 1])
        d.rectangle([px - 5, py - 5, px + 5, py + 5], outline=GOALC + (255,), width=2)
        d.text((px - 9, py), lab, font=F(11, True), fill=GOALC, anchor="rm")
    gx, gy = D.tgp[t]
    px, py = P(gx, gy)
    E.diamond(d, px, py, 10)
    sx, sy = D.hx[t]["str_xy10"]
    px, py = P(sx, sy)
    if MV_X + 10 <= px <= W_ - 10 and TITLE_H + 40 <= py:
        E.star(d, px, py, 12)
    else:
        ox, oy = ORG
        dx, dy = px - ox, py - oy
        cand = [1.0] + ([(MV_X + 16 - ox) / dx] if dx < 0 else []) + ([(W_ - 16 - ox) / dx] if dx > 0 else []) + ([(TITLE_H + 48 - oy) / dy] if dy < 0 else [])
        f = min(c_ for c_ in cand if c_ > 0)
        px, py = ox + dx * f, oy + dy * f
        E.star(d, px, py, 10)
        anc = "ra" if px > W_ - 140 else ("la" if px < MV_X + 140 else "ma")
        d.text((px, py + 14), f"10 s target {math.hypot(sx, sy):.0f} m (off view)", font=F(12, True), fill=STRC, anchor=anc)
    pane = im.crop((MV_X, TITLE_H, W_, H_))
    dd = ImageDraw.Draw(pane, "RGBA")
    dd.rectangle([0, 0, MV_W, 30], fill=(0, 0, 0, 190))
    dd.text((10, 15), "THE MODEL'S OWN VIEW  (generated BEV map, 10 px/m)", font=F(15, True), fill=FG, anchor="lm")
    y0 = MV_H - 96
    dd.rectangle([0, y0, MV_W, MV_H], fill=(0, 0, 0, 200))
    lx = 10
    for i, nm in ((1, "drivable"), (7, "sidewalk"), (0, "no class")):
        dd.rectangle([lx, y0 + 8, lx + 14, y0 + 22], fill=tuple(int(v) for v in MAPCOL[i]), outline=(120, 120, 120))
        dd.text((lx + 20, y0 + 15), nm, font=F(12), fill=FG, anchor="lm")
        lx += 98
    dd.text((lx + 4, y0 + 15), "dim = camera did not reach", font=F(12), fill=DIM, anchor="lm")
    lx = 10
    for i, nm in enumerate(("fan: lane keep", "turn left", "turn right")):
        dd.line([(lx, y0 + 38), (lx + 22, y0 + 38)], fill=FANCOL[i], width=3)
        dd.text((lx + 28, y0 + 38), nm, font=F(12), fill=FG, anchor="lm")
        lx += 128 if i == 0 else 100
    dd.rectangle([lx + 2, y0 + 33, lx + 12, y0 + 43], outline=GOALC, width=2)
    dd.text((lx + 18, y0 + 38), "tactical goals 2/4/6 s", font=F(12), fill=FG, anchor="lm")
    ob, oa = D.op["box"], D.op["agent"]
    lx = 10
    for kind, nm in (("hit", "box on a labelled object"), ("fp", "box on nothing"), ("miss", "labelled, missed"), ("ag", "planner's agent head")):
        if kind == "hit":
            dd.rectangle([lx, y0 + 52, lx + 14, y0 + 64], outline=HIT, width=2)
            dd.ellipse([lx + 4, y0 + 55, lx + 10, y0 + 61], fill=HIT)
        elif kind == "fp":
            dd.rectangle([lx, y0 + 52, lx + 14, y0 + 64], outline=RED, width=2)
        elif kind == "miss":
            dd.rectangle([lx, y0 + 52, lx + 14, y0 + 64], outline=MISS, fill=tuple(int(v * 0.3) for v in MISS), width=2)
        else:
            dd.ellipse([lx, y0 + 51, lx + 14, y0 + 65], outline=AGC, width=2)
        dd.text((lx + 20, y0 + 58), nm, font=F(12), fill=FG, anchor="lm")
        lx += int(dd.textlength(nm, font=F(12))) + 40
    dd.text((10, y0 + 78), f"boxes: NMS {ob['radius_m']:g} m + cut-off {ob['gate']:.2f} (agent {oa['radius_m']:g} m, {oa['gate']:.2f}), fitted on "
            f"2,089 navtrain scenes; white = NavSim label", font=F(11), fill=DIM, anchor="lm")
    return pane


# ----------------------------------------------------------------------------------------------------------------- hierarchy panel
def bar(d, x, y, w, p, label, on, col, size=13, dim=False):
    d.rectangle([x, y + 2, x + w, y + 14], fill=(34, 38, 46))
    d.rectangle([x, y + 2, x + int(w * max(0.0, min(1.0, p))), y + 14], fill=(col if not dim else (85, 90, 100)))
    d.text((x + w + 6, y + 8), f"{p:4.0%}", font=F(size, on), fill=(FG if not dim else DIM), anchor="lm")
    d.text((x - 6, y + 8), label, font=F(size, on), fill=(FG if not dim else DIM), anchor="rm")


def hier_panel(clip, k, z, ds, img):
    D, t = clip.D, clip.toks[k]
    d = ImageDraw.Draw(img)
    y0 = LOW_Y
    d.rectangle([0, y0, 1280, H_], fill=PANEL)
    for xx in (380, 860):
        d.line([(xx, y0 + 8), (xx, H_ - 8)], fill=EDGE, width=1)
    h2 = D.hx2[t]
    st = D.inp[t]["ego_statuses"][-1]
    nav = N.NAV_NAMES[int(np.argmax(st["driving_command"]))]
    sp = math.hypot(*st["ego_velocity"]) * 3.6
    # STRATEGIC
    x = 16
    d.text((x, y0 + 10), "STRATEGIC", font=F(20, True), fill=STRC)
    d.text((x + 128, y0 + 14), "where to be in 10 s", font=F(14), fill=DIM)
    sx, sy = D.hx[t]["str_xy10"]
    dist, brg = math.hypot(sx, sy), math.degrees(math.atan2(sy, sx))
    yy = y0 + 46
    for lab, val in (("route (input)", nav), ("ego speed", f"{sp:.0f} km/h"), ("10 s target", f"{sx:.0f} m ahead, {abs(sy):.0f} m {'left' if sy >= 0 else 'right'}"),
                     ("distance", f"{dist:.0f} m  ({dist / 10 * 3.6:.0f} km/h average)"), ("bearing", f"{abs(brg):.0f} deg {'left' if brg >= 0 else 'right'}")):
        d.text((x, yy), lab, font=F(14, True), fill=DIM)
        d.text((x + 112, yy), val, font=F(15, True), fill=FG)
        yy += 26
    E.star(d, x + 8, yy + 14, 9)
    d.text((x + 24, yy + 14), "white star in both views", font=F(13), fill=DIM, anchor="lm")
    yy += 40
    for ln in textwrap.wrap("R10-H has no strategic-token head: the v7 strategic tokens (FOLLOW_ROUTE, TURN_LEFT_FOLLOW_ROUTE, ...) exist only as labels. "
                            "Its strategic output is this 10 s target, fed to the tactical level.", 48):
        d.text((x, yy), ln, font=F(13), fill=DIM)
        yy += 18
    # TACTICAL
    x = 396
    d.text((x, y0 + 10), "TACTICAL", font=F(20, True), fill=GOALC)
    d.text((x + 112, y0 + 14), "goal tokens and behaviours (v7)", font=F(14), fill=DIM)
    gp = sig(h2["hx_tacv6_goal_logits"])
    yy = y0 + 42
    d.text((x, yy), "goal tokens, trained (6 of 22):", font=F(13, True), fill=DIM)
    yy += 20
    for gi in TRAINED_GOALS:
        bar(d, x + 150, yy, 150, float(gp[gi]), GNAME[gi], gp[gi] >= 0.5, GOALC)
        yy += 18
    un = [GOALS22[gi].lower().replace("_", " ") for gi in range(22) if gi not in TRAINED_GOALS and gp[gi] >= 0.5]
    txt = "untrained tokens firing (no labels, noise): " + (", ".join(un) if un else "none")
    wl = textwrap.wrap(txt, 62)
    if len(wl) > 2:
        wl = [wl[0], wl[1][:58] + " ..."]
    for ln in wl:
        d.text((x, yy + 2), ln, font=F(12), fill=(120, 126, 138))
        yy += 16
    yy += 8
    lat, lon = softmax(h2["hx_tacv6_lat_logits"]), softmax(h2["hx_tacv6_lon_logits"])
    d.text((x, yy), "lateral behaviour", font=F(13, True), fill=DIM)
    d.text((x + 232, yy), "longitudinal behaviour", font=F(13, True), fill=DIM)
    yy += 18
    for i in range(8):
        bar(d, x + 96, yy + i * 17, 70, float(lat[i]), LAT8[i], i == int(np.argmax(lat)), (110, 190, 255), size=12)
        bar(d, x + 340, yy + i * 17, 70, float(lon[i]), LON8[i], i == int(np.argmax(lon)), (255, 170, 90), size=12)
    yy += 8 * 17 + 6
    gx, gy = D.tgp[t]
    d.text((x, yy), f"4 s goal point: {gx:.1f} m ahead, {abs(gy):.1f} m {'left' if gy >= 0 else 'right'}  (cyan diamond; squares = 2 / 4 / 6 s)", font=F(13), fill=FG)
    # OPERATIVE
    x = 876
    d.text((x, y0 + 10), "OPERATIVE", font=F(20, True), fill=THETA)
    d.text((x + 134, y0 + 14), "trajectory, 0.5 to 4 s", font=F(14), fill=DIM)
    sel = int(z["sel_idx"][0])
    kind = int(z["r8_kind"].reshape(-1)[sel])
    l3, l6 = int(z["r8_lat3"][0][sel]), int(z["r8_lon6"][0][sel])
    pr = softmax(z["sel_score_v3"][0])
    ex, ey = (float(v) for v in D.plan("W", t)[-1, :2])
    yy = y0 + 44
    lines = [("fan", "149 = 117 anchors + 32 allocated"), ("selected", f"#{sel} ({'anchor' if kind == 0 else 'allocated'}), score share {pr[sel]:.0%}"),
             ("its behaviour", f"{LAT3N[l3]} + {LON6N[l6]}"), ("plan at 4 s", f"{ex:.1f} m ahead, {abs(ey):.1f} m {'left' if ey >= 0 else 'right'}"),
             ("to the goal", f"{math.hypot(ex - gx, ey - gy):.1f} m"), ("objects", objects_line(ds, D.lab_cur))]
    for lab, val in lines:
        d.text((x, yy), lab, font=F(13, True), fill=DIM)
        d.text((x + 100, yy), val, font=F(14, True), fill=FG)
        yy += 22
    yy += 6
    d.text((x, yy), "PDM score of this scene", font=F(14, True), fill=FG)
    cols = [("PDMS", 205), ("NC", 255), ("DAC", 300), ("TTC", 345), ("EP", 392)]
    for c, cx in cols:
        d.text((x + cx, yy + 22), c, font=F(12, True), fill=DIM, anchor="ra")
    yy += 40
    for a, nm in (("W", "R10-H"), ("E", "A1X-C"), ("P", "prior")):
        v = D.sc[a].loc[t]
        d.rectangle([x, yy + 3, x + 10, yy + 15], fill=E.COL[a])
        d.text((x + 16, yy), nm, font=F(14, True), fill=FG)
        for c, cx in cols:
            val = float(v[c])
            d.text((x + cx, yy), f"{val:.2f}", font=F(14, True, True), fill=(N.pdms_color(val) if c == "PDMS" else (RED if val < 0.999 and c in ("NC", "DAC") else FG)), anchor="ra")
        yy += 21
    yy += 8
    n = clip.n
    cw = 340 / n
    for a in "WE":
        d.text((x, yy + 6), "R10-H" if a == "W" else "A1X-C", font=F(11, True), fill=E.COL[a], anchor="lm")
        for i in range(n):
            d.rectangle([x + 44 + i * cw, yy, x + 44 + (i + 1) * cw - 1, yy + 12], fill=N.pdms_color(clip.pd[a][i]))
        yy += 16
    d.rectangle([x + 44 + k * cw - 1, yy - 34, x + 44 + (k + 1) * cw, yy - 2], outline=(255, 255, 255), width=2)
    d.text((x, yy + 4), f"this clip: R10-H {100 * clip.pd['W'].mean():.1f}, A1X-C {100 * clip.pd['E'].mean():.1f}; all navtest 83.8 vs 84.1", font=F(12), fill=GOLD)


def objects_line(ds, lb):
    """In the scored scope (front 120 deg, 2.5-60 m, |y| <= 16 m): boxes on a labelled object / all boxes; labelled objects found / all."""
    bs = [o for o in ds if o["scope"]]
    ls = [q for q in lb if q["scope"]]
    return f"{sum(o['tp'] for o in bs)}/{len(bs)} boxes hit, {sum(q['hit'] for q in ls)}/{len(ls)} labels found"


def compose(clip, k):
    D, t = clip.D, clip.toks[k]
    z = D.side(t)
    ds = dets(z, D.op["box"])
    lb = labels(D, t, ds)
    ag = dets(z, D.op["agent"], "agent")
    D.lab_cur = lb
    img = Image.new("RGB", (W_, H_), N.BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W_, TITLE_H], fill=(10, 12, 16))
    d.text((18, 13), SET["head"], font=F(25, True), fill=FG)
    d.text((W_ - 18, 14), f"clip {clip.li + 1} of {len(D.logs)}  |  scene {k + 1}/{clip.n}  |  t = {clip.t_s[k]:.1f} s", font=F(22, True), fill=GOLD, anchor="ra")
    img.paste(camera(clip, k, z, ds, lb), (0, TITLE_H))
    d = ImageDraw.Draw(img, "RGBA")
    d.rounded_rectangle([10, TITLE_H + 8, 330, TITLE_H + 206], radius=8, fill=(0, 0, 0, 160))
    for i, (nm, col) in enumerate((("human driver (logged)", GT), ("R10-H plan", THETA), ("A1X-C plan (best planner)", EMA), ("model-free prior", PRIOR))):
        yy = TITLE_H + 24 + i * 24
        d.line([(22, yy), (60, yy)], fill=col + (255,), width=5)
        d.text((70, yy), nm, font=F(15, True), fill=FG, anchor="lm")
    yy = TITLE_H + 24 + 4 * 24
    d.line([(22, yy), (60, yy)], fill=FANCOL[0] + (200,), width=1)
    d.text((70, yy), "R10-H candidate fan (149)", font=F(15, True), fill=FG, anchor="lm")
    yy += 24
    d.rectangle([24, yy - 7, 58, yy + 7], outline=HIT, width=3)
    d.text((70, yy), "detected, on a labelled object", font=F(15, True), fill=FG, anchor="lm")
    yy += 24
    d.rectangle([24, yy - 7, 58, yy + 7], outline=RED, width=3)
    d.text((70, yy), "detected, nothing there", font=F(15, True), fill=FG, anchor="lm")
    yy += 24
    d.rectangle([24, yy - 7, 58, yy + 7], outline=MISS, width=2)
    d.text((70, yy), "labelled object, missed", font=F(15, True), fill=FG, anchor="lm")
    st = D.inp[t]["ego_statuses"][-1]
    chip = f"route: {N.NAV_NAMES[int(np.argmax(st['driving_command']))]}   {math.hypot(*st['ego_velocity']) * 3.6:.0f} km/h"
    wch = d.textlength(chip, font=F(20, True)) + 26
    d.rounded_rectangle([CAM_W - wch - 10, TITLE_H + 8, CAM_W - 10, TITLE_H + 44], radius=8, fill=(0, 0, 0, 170))
    d.text((CAM_W - 10 - wch / 2, TITLE_H + 26), chip, font=F(20, True), fill=FG, anchor="mm")
    img.paste(model_view(clip, k, z, ds, lb, ag), (MV_X, TITLE_H))
    hier_panel(clip, k, z, ds, img)
    d = ImageDraw.Draw(img)
    d.line([(MV_X, TITLE_H), (MV_X, H_)], fill=EDGE, width=1)
    d.rectangle([0, H_ - 5, MV_X, H_], fill=(30, 34, 42))
    d.rectangle([0, H_ - 5, int(MV_X * (k + 1) / clip.n), H_], fill=GOLD)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["still", "clip", "cards"])
    ap.add_argument("--clip", type=int, default=0)
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--crf", type=int, default=16)          # v2 ("high quality", PI 2026-12-21): crf 16, preset slow
    a = ap.parse_args()
    D = Data()
    if a.mode == "still":
        compose(D.clip(a.clip), a.scene).save(a.out)
    elif a.mode == "clip":
        c = D.clip(a.clip)
        p = N.open_ffmpeg(a.out, N.FPS, a.crf, threads=3, preset="slow")
        N.write_still(p, E.clip_card(c), 3.0)
        for k in range(c.n):
            raw = np.asarray(compose(c, k), np.uint8).tobytes()
            for _ in range(int(round(N.HOLD_S * N.FPS))):
                p.stdin.write(raw)
        p.stdin.close()
        if p.wait() != 0:
            raise SystemExit("ffmpeg failed")
        print("CLIP-OK", a.out)
    else:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        clips = [D.clip(i) for i in range(len(D.logs))]
        for nm, img, sec in (("title", E.title_card(D), 10.0), ("closing", E.closing_card(D, clips), 20.0)):
            img.save(out / f"{nm}.png")
            p = N.open_ffmpeg(out / f"{nm}.mp4", N.FPS, a.crf, threads=2, preset="slow")
            N.write_still(p, img, sec)
            p.stdin.close()
            assert p.wait() == 0
        print("CARDS-OK")


if __name__ == "__main__":
    main()
