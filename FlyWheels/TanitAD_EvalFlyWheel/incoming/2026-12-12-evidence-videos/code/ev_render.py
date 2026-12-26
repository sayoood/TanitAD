"""ev_render.py -- evidence reels on NavSim navtest, from banked plans and per-token scores (MM 4a3d05 2026-12-12).  CPU only, nothing re-rolled.

Reel PROGRESS : A1X-C (84.06) vs A0 (70.15) vs refcv8 as trained (57.84) vs the human future.
Reel BEVPATH  : A1 (83.28) vs the SAME A1 with its four bev_wp gates zeroed at load (59.91) vs the model-free prior (58.66) vs the human future.
Clips: the six logs of 2026-10-21's rule (every navtest log with a contiguous run of >= 40 scenes; written before any of these arms existed).  ALL six are shown, wins and losses.
Geometry, projection and the camera / BEV panes are nv_render's (videos_navtest, 2026-10-21), imported unchanged; only arms, text panels and cards are new.
usage: ev_render.py <PROGRESS|BEVPATH> still --clip I --scene K --out F.png | clip --clip I --out F.mp4 | cards --out DIR | list
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arms as A  # noqa: E402
import nv_render as N  # noqa: E402

F, FG, DIM, GOLD, RED, GT, THETA, EMA, PRIOR, EDGE, PANEL = N.F, N.FG, N.DIM, N.GOLD, N.RED, N.GT, N.THETA, N.EMA, N.PRIOR, N.EDGE, N.PANEL
W_, H_, ROW2_Y, TITLE_H = N.W_, N.H_, N.ROW2_Y, N.TITLE_H
MEANS = json.loads((HERE.parent / "data" / "means.json").read_text(encoding="utf-8"))
TIER = ("Tier: NAVSIM v1.1 PDM score on navtest, non-reactive OPEN loop (T1-family). The plans do not drive the car; the camera shows the recorded drive. "
        "One training seed per model. Not submitted to a leaderboard.")

SETS = {
    "PROGRESS": {
        "head": "TanitAD planner progress on NavSim navtest",
        "sub": "the same scenes, planned by three generations of the model",
        "arms": {
            "W": ("A1XC", "A1X-C (best planner)", "trained on NavSim train split, to step 21,837", "A1X-C"),
            "E": ("A0", "A0 (start of that training)", "weight blend of refcv7 + refcv8, no NavSim training", "A0"),
            "P": ("R8", "refcv8 as first trained", "PhysicalAI only, zero-shot on NavSim", "refcv8"),
        },
        "title_lines": [
            "Training the refcv8 planner on NavSim's train split lifts its navtest score from 70.2 to 84.1 PDMS.",
            "Paired gain over A0: +13.9 points, 95% interval [12.7, 15.1] over 136 logs (12,146 scenes).",
        ],
        "facts": [
            "Where the gain comes from (A0 to A1X-C, x100, inference seed 0): no at-fault collision 91.8 to 97.2; stays in the drivable area 86.8 to 93.4; time-to-collision 82.9 to 92.3; progress 64.3 to 79.2.",
            "Metric families, A1X-C minus A0, all separated: LONGITUDINAL speed error -0.35 m/s, along-track -0.57 m. LATERAL cross-track -0.20 m, heading -1.6 deg. "
            "TACTICAL correct manoeuvre +8.0 points (lateral), +15.9 points (longitudinal). ADE -0.68 m.",
            "Scene by scene over all of navtest, A1X-C scores higher in 6,629 scenes, lower in 3,044 and the same in 2,473.",
            "STRATEGIC was not measured against A0. Against the previous step A1, turn-command adherence is slightly worse (-0.008 and -0.004 at the two inference seeds, 0.89 vs 0.90). Distance keeping has no lead-vehicle data in these inputs.",
            "What this does not show: closed-loop driving. And one training seed: the pre-registered verdict is BAND until a second training seed confirms it.",
        ],
    },
    "BEVPATH": {
        "head": "Does the planner use its bird's-eye-view (BEV) path?",
        "sub": "the same trained model, with its BEV-to-waypoint path switched on and off",
        "arms": {
            "W": ("A1", "A1, BEV path on", "the trained model, unchanged", "BEV on"),
            "E": ("A1KNOCK", "A1, BEV path off", "same weights, the 4 bev_wp gates set to zero", "BEV off"),
            "P": ("PRIOR", "model-free prior", "extends the past motion, no network", "prior"),
        },
        "title_lines": [
            "Yes. With the BEV path off, the same model drops from 83.3 to 59.9 PDMS: 23.4 points.",
            "That is about the level of a prior that uses no camera at all (58.7).",
        ],
        "facts": [
            "What is lost (on to off, x100, inference seed 0): stays in the drivable area 93.0 to 71.4; progress 78.6 to 56.9; no at-fault collision 97.0 to 92.6; time-to-collision 91.6 to 83.5.",
            "The drop is separated at log level and at drive level, at both inference seeds. This is a causal test: nothing is retrained, only the path is closed.",
            "What this does not show: that a better BEV feature gives a better plan. It shows that the planner depends on the path. R10-BEV, now in the launch gate, tests whether a better-trained BEV feature raises the score.",
            "A1 is the checkpoint before A1X-C, where the test was run. One training seed.",
        ],
    },
    "HIER": {
        "hier": True,
        "card_head": "R10-H and its hierarchy on NavSim navtest",
        "head": "R10-H, the newest TanitAD model, and its hierarchy on NavSim navtest",
        "sub": "R10-H (live hierarchy) vs A1X-C (best planner so far) vs a model-free prior",
        "arms": {
            "W": ("R10H", "R10-H (live hierarchy)", "A1X-C's training + the tactical goal feed", "R10-H"),
            "E": ("A1XC_T", "A1X-C (best planner)", "the reference, no live goal feed", "A1X-C"),
            "P": ("PRIOR", "model-free prior", "extends the past motion, no network", "prior"),
        },
        "title_lines": [
            "R10-H plans through its hierarchy: a 10 s position from the strategic level (white star), then a manoeuvre and a 4 s goal point from the tactical level (cyan diamond).",
            "It is not yet better than A1X-C on navtest: 83.75 vs 84.05 PDMS, paired -0.26 / -0.34, intervals include 0.",
        ],
        "facts": [
            "The hierarchy is used. Shuffling the goal point between scenes costs R10-H 21.5 / 20.7 PDMS points (A1, the same test on its own tactical input: 11.1 / 10.4). "
            "Feeding the true 4 s position instead adds only 1.3 / 1.2. Navtrain sample, 2,089 scenes, inference seeds 0 / 1.",
            "Hierarchy on the six clips: lane keep 226, turn right 35, turn left 15 scenes; cruise 183, brake 87, accelerate 6; 10 s position median 56 m. "
            "Re-rolled on Thor for this reel; plans equal the scored roll's exactly.",
            "R10-H minus A1X-C over all of navtest (x100, seeds 0 / 1): time-to-collision -0.47 / -0.46 and progress -0.33 / -0.37, separated worse; drivable area not worse. "
            "At seed 0 R10-H is higher in 3,947 scenes, lower in 3,814, equal in 4,385.",
            "Metric families: LONGITUDINAL nothing separated. LATERAL cross-track error smaller at both seeds (better). TACTICAL longitudinal decision correct -0.4 / -0.6 points (worse). "
            "STRATEGIC and distance keeping cannot be scored on NavSim.",
            "The pre-registered scene-type guard fails: left turns -7.2 / -5.9 (64 scenes), any turn -2.5 / -2.6 (223), stopped queues -1.0 / -1.5 (1,607).",
            "Not shown: closed-loop driving, or the hierarchy verdict (R10-H vs R10-F, the same training without the live goal feed, over two training seeds). One training seed.",
        ],
    },
}
GOAL = (70, 215, 255)


def diamond(d, x, y, r):
    d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=GOAL, outline=(0, 0, 0))


def draw_goal(img, clip, k):
    """R10-H's tactical goal point (seam tgp_xy, ego frame, 4 s) on the camera pane and the BEV pane."""
    t = clip.toks[k]
    gx, gy = clip.D.tgp[t]
    d = ImageDraw.Draw(img)
    c, r, v = clip.cams[t].project_ground(np.array([[gx, gy]], np.float64))
    if bool(v[0]):
        x, y = float(c[0]) * N.CAM_S, TITLE_H + float(r[0]) * N.CAM_S
        if 0 <= x < N.CAM_W and TITLE_H <= y < ROW2_Y:
            diamond(d, x, y, 11)
            d.text((x + 16, y), "goal 4 s", font=F(16, True), fill=GOAL, anchor="lm")
    bx0, by0 = N.BEV_XY
    px, py = bx0 + N.BEV_W / 2 - gy * clip.ppm, by0 + N.BEV_H - 78 - gx * clip.ppm
    if bx0 + 8 <= px <= bx0 + N.BEV_W - 8 and by0 + 28 <= py <= by0 + N.BEV_H - 30:
        diamond(d, px, py, 10)
    else:
        px, py = min(max(px, bx0 + 14), bx0 + N.BEV_W - 14), min(max(py, by0 + 34), by0 + N.BEV_H - 34)
        diamond(d, px, py, 7)
        d.text((px, py + 14), f"goal {gx:.0f} m ahead (off view)", font=F(12, True), fill=GOAL, anchor="ma")


STRC = (245, 245, 245)
LAT3 = ("LANE_KEEP", "TURN_L", "TURN_R")
LON6 = ("FOLLOW", "CRUISE", "BRAKE_TO", "CREEP", "HOLD", "ACCELERATE")
LAT3N = {"LANE_KEEP": "lane keep", "TURN_L": "turn left", "TURN_R": "turn right"}
LON6N = {"FOLLOW": "follow", "CRUISE": "cruise", "BRAKE_TO": "brake", "CREEP": "creep", "HOLD": "hold", "ACCELERATE": "accelerate"}


def star(d, x, y, r, fill=STRC):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    d.polygon(pts, fill=fill, outline=(0, 0, 0))


def draw_str(img, clip, k):
    """R10-H's strategic output decoded to the ego position 10 s ahead (refcv10_str.py), on the camera pane and the BEV pane."""
    t = clip.toks[k]
    sx, sy = clip.D.hx[t]["str_xy10"]
    d = ImageDraw.Draw(img)
    c, r, v = clip.cams[t].project_ground(np.array([[sx, sy]], np.float64))
    if bool(v[0]):
        x, y = float(c[0]) * N.CAM_S, TITLE_H + float(r[0]) * N.CAM_S
        if 0 <= x < N.CAM_W and TITLE_H <= y < ROW2_Y:
            star(d, x, y, 12)
            d.text((x + 16, y - 14), "10 s", font=F(15, True), fill=STRC, anchor="lm")
    bx0, by0 = N.BEV_XY
    ox, oy = bx0 + N.BEV_W / 2, by0 + N.BEV_H - 78
    px, py = ox - sy * clip.ppm, oy - sx * clip.ppm
    if bx0 + 8 <= px <= bx0 + N.BEV_W - 8 and by0 + 28 <= py <= by0 + N.BEV_H - 30:
        star(d, px, py, 11)
        return
    dx, dy = px - ox, py - oy
    cand = [1.0]
    if dx < 0:
        cand.append((bx0 + 14 - ox) / dx)
    if dx > 0:
        cand.append((bx0 + N.BEV_W - 14 - ox) / dx)
    if dy < 0:
        cand.append((by0 + 34 - oy) / dy)
    f = min(c_ for c_ in cand if c_ > 0)
    ex, ey = ox + dx * f, oy + dy * f
    star(d, ex, ey, 9)
    anc = "ra" if ex > bx0 + N.BEV_W - 120 else ("la" if ex < bx0 + 120 else "ma")
    d.text((ex, ey + 14), f"10 s: {math.hypot(sx, sy):.0f} m (off view)", font=F(12, True), fill=STRC, anchor=anc)


class Data(N.Data):
    def __init__(self, name):
        self.name, self.cfg, self.ema_arm = name, SETS[name], "LEGAL"
        B = A.load_bars()
        self.sc, self.plans = {}, {}
        for k, (arm, *_r) in self.cfg["arms"].items():
            a = A.ARMS[arm]
            self.sc[k] = B.read_scores_csv(a["csv"])
            z = np.load(a["seam"], allow_pickle=False)
            toks = [str(t) for t in z["token"]]
            assert len(toks) == 12146 and set(toks) == set(map(str, self.sc[k].index)), (k, "plan tokens != score tokens")
            self.plans[k] = (z["poses"], {t: i for i, t in enumerate(toks)})
            assert abs(100 * float(self.sc[k]["PDMS"].mean()) - MEANS[arm]["s0"]["PDMS"]) < 1e-3, (k, arm)
        self.inp = json.load(gzip.open(A.INP, "rt", encoding="utf-8"))["tokens"]
        self.rigs = json.load(open(N.WORK / "rigs.json"))
        self.wanted = json.load(open(N.WORK / "wanted.json"))
        self.logs = list(self.wanted.keys())
        self.n_eligible = len(self.logs)
        self.sel = {lg: {"tier": "", "rank": i + 1} for i, lg in enumerate(self.logs)}
        if self.cfg.get("hier"):
            z = np.load(A.ARMS[self.cfg["arms"]["W"][0]]["seam"], allow_pickle=False)
            self.tgp = {str(t): (float(g[0]), float(g[1])) for t, g, v in zip(z["token"], z["tgp_xy"], z["tgp_valid"]) if bool(v)}
            assert all(t in self.tgp for lg in self.logs for t in self.wanted[lg]), "a clip scene has no valid goal point"
            self.hx = json.load(open(HERE.parent / "data" / "hierx_local.json", encoding="utf-8"))
            assert all(t in self.hx for lg in self.logs for t in self.wanted[lg]), "a clip scene has no hierarchy export"


def pooled(D, a):
    return 100 * float(np.concatenate([np.array([float(D.sc[a].loc[t, "PDMS"]) for t in D.wanted[lg]]) for lg in D.logs]).mean())


def full(D, a, seed="s0"):
    m = MEANS[D.cfg["arms"][a][0]]
    return m["mean_PDMS"] if seed == "mean" else m[seed]["PDMS"]


COL = {"W": THETA, "E": EMA, "P": PRIOR}


def panel_scores(clip, k, d):
    D, t, y0 = clip.D, clip.toks[k], ROW2_Y
    d.rectangle([0, y0, 960, H_], fill=PANEL)
    d.text((24, y0 + 10), "PDM score of THIS scene", font=F(22, True), fill=FG)
    cols = [("PDMS", "total"), ("NC", "no crash"), ("DAC", "on road"), ("TTC", "time gap"), ("EP", "progress"), ("C", "comfort")]
    cx = [520, 610, 700, 790, 880, 945]
    for (c, s), x in zip(cols, cx):
        d.text((x, y0 + 40), c, font=F(18, True), fill=DIM, anchor="ra")
        d.text((x, y0 + 61), s, font=F(12), fill=DIM, anchor="ra")
    vals = {a: D.sc[a].loc[t] for a in "WEP"}
    best = max(float(vals[a]["PDMS"]) for a in vals)
    win = [a for a in vals if abs(float(vals[a]["PDMS"]) - best) < 1e-9] if best > 1e-9 else []
    ry = y0 + 88
    for a in "WEP":
        _, nm, sub, _s = D.cfg["arms"][a]
        if a in win and len(win) < 3:
            d.rounded_rectangle([10, ry - 4, 956, ry + 58], radius=8, fill=(60, 52, 18), outline=GOLD, width=3)
        d.rectangle([24, ry + 6, 40, ry + 46], fill=COL[a])
        d.text((52, ry + 2), nm, font=F(22, True), fill=FG)
        d.text((52, ry + 32), sub, font=F(14), fill=DIM)
        for (c, _), x in zip(cols, cx):
            v = float(vals[a][c])
            col = N.pdms_color(v) if c == "PDMS" else (RED if v < 0.999 and c in ("NC", "DAC") else FG)
            d.text((x, ry + 8), f"{v:.2f}", font=F(30 if c == "PDMS" else 24, True, True), fill=col, anchor="ra")
        ry += 66
    d.rectangle([24, ry + 6, 40, ry + 46], fill=GT)
    d.text((52, ry + 2), "human driver", font=F(22, True), fill=FG)
    d.text((52, ry + 32), "the logged path, shown for reference (not scored here)", font=F(14), fill=DIM)
    ry += 74
    st = D.inp[t]["ego_statuses"][-1]
    sp = math.hypot(*st["ego_velocity"])
    nav = N.NAV_NAMES[int(np.argmax(st["driving_command"]))]
    if D.cfg.get("hier"):
        gx, gy = D.tgp[t]
        ex, ey = (float(v) for v in D.plan("W", t)[-1, :2])
        hx = D.hx[t]
        la, lo = int(np.argmax(hx["lat3"])), int(np.argmax(hx["lon6"]))
        side = lambda y: f"{abs(y):.1f} m {'left' if y >= 0 else 'right'}"  # noqa: E731
        lines = [("scene", f"log {clip.log}   scene {t}   ego {sp * 3.6:.0f} km/h", DIM),
                 ("STRATEGIC", f"route {nav} (input)  ->  position in 10 s: {hx['str_xy10'][0]:.0f} m ahead, {side(hx['str_xy10'][1])}  (white star)", FG),
                 ("TACTICAL", f"{LAT3N[LAT3[la]]} {hx['lat3'][la]:.0%}, {LON6N[LON6[lo]]} {hx['lon6'][lo]:.0%}  ->  goal at 4 s: {gx:.1f} m ahead, {side(gy)}  (diamond)", GOAL),
                 ("OPERATIVE", f"R10-H plan at 4 s: {ex:.1f} m ahead, {side(ey)};  {math.hypot(ex - gx, ey - gy):.1f} m from the goal", THETA)]
        for i, (p, q, col) in enumerate(lines):
            d.text((24, ry - 6 + i * 27), p, font=F(15, True), fill=col if p != "scene" else DIM)
            d.text((140, ry - 6 + i * 27), q, font=F(16, p == "STRATEGIC" or p == "TACTICAL" or p == "OPERATIVE"), fill=FG if p != "scene" else DIM)
        return
    for i, (p, q) in enumerate([("log", clip.log), ("scene", t), ("route", f"{nav}    ego speed {sp * 3.6:.0f} km/h")]):
        d.text((24, ry + i * 26), p, font=F(15, True), fill=DIM)
        d.text((90, ry + i * 26), q, font=F(16, mono=True), fill=FG)


def panel_ribbon(clip, k, d):
    D, x0, y0 = clip.D, 960, ROW2_Y
    d.rectangle([x0, y0, W_, H_], fill=(18, 21, 27))
    d.line([(x0, y0), (x0, H_)], fill=EDGE, width=1)
    d.text((x0 + 24, y0 + 10), f"Score along this clip ({clip.n} scenes, 0.5 s apart)", font=F(22, True), fill=FG)
    lx, rx = x0 + 150, W_ - 24
    cw, ry = (rx - lx) / clip.n, y0 + 52
    for a in "WEP":
        d.rectangle([x0 + 24, ry + 10, x0 + 34, ry + 30], fill=COL[a])
        d.text((x0 + 42, ry + 21), D.cfg["arms"][a][3], font=F(16, True), fill=FG, anchor="lm")
        for i in range(clip.n):
            d.rectangle([lx + i * cw, ry, lx + (i + 1) * cw - 1.5, ry + 44], fill=N.pdms_color(clip.pd[a][i]))
        ry += 54
    d.rectangle([lx + k * cw - 2, y0 + 46, lx + (k + 1) * cw + 0.5, ry - 2], outline=(255, 255, 255), width=3)
    by = ry + 6
    for i in range(200):
        d.rectangle([lx + i * 2, by, lx + i * 2 + 2, by + 10], fill=N.pdms_color(i / 199))
    d.text((lx - 8, by + 5), "score 0", font=F(13), fill=DIM, anchor="rm")
    d.text((lx + 410, by + 5), "1", font=F(13), fill=DIM, anchor="lm")
    my = by + 34
    d.text((x0 + 24, my), "mean PDMS x100", font=F(16, True), fill=DIM)
    d.text((x0 + 24, my + 32), "this clip", font=F(18, True), fill=FG)
    d.text((x0 + 24, my + 68), "all 12,146", font=F(18, True), fill=FG)
    for j, a in enumerate("WEP"):
        xx = x0 + 270 + j * 220
        d.text((xx, my), D.cfg["arms"][a][3], font=F(17, True), fill=COL[a])
        d.text((xx, my + 26), f"{100 * clip.pd[a].mean():.1f}", font=F(28, True, True), fill=FG)
        d.text((xx, my + 62), f"{full(D, a, 'mean'):.1f}", font=F(28, True, True), fill=FG)
    dd = clip.pd["W"] - clip.pd["E"]
    nw, nl = int((dd > 1e-6).sum()), int((dd < -1e-6).sum())
    sw, se = D.cfg["arms"]["W"][3], D.cfg["arms"]["E"][3]
    bw, bl = int((dd > 0.1).sum()), int((dd < -0.1).sum())
    d.text((x0 + 24, my + 110), f"{sw} vs {se} on this clip: higher in {nw} scenes, lower in {nl}, equal in {clip.n - nw - nl}", font=F(18, True), fill=GOLD)
    d.text((x0 + 24, my + 136), f"by more than 0.1: higher in {bw}, lower in {bl}", font=F(18, True), fill=GOLD)
    yy = H_ - 80
    d.text((x0 + 24, yy), "Playback is 1.6x slow motion (scenes are 0.5 s apart, each held 0.8 s).", font=F(13), fill=DIM)
    for ln in textwrap.wrap(TIER, 122):
        yy += 18
        d.text((x0 + 24, yy), ln, font=F(13), fill=DIM)


def compose(clip, k):
    D = clip.D
    img = Image.new("RGB", (W_, H_), N.BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W_, TITLE_H], fill=(10, 12, 16))
    d.text((18, 13), D.cfg["head"], font=F(25, True), fill=FG)
    d.text((W_ - 18, 14), f"clip {clip.li + 1} of {len(D.logs)}  |  scene {k + 1}/{clip.n}  |  t = {clip.t_s[k]:.1f} s", font=F(22, True), fill=GOLD, anchor="ra")
    img.paste(N.draw_camera(clip, k), N.CAM_XY)
    d = ImageDraw.Draw(img, "RGBA")
    hier = bool(D.cfg.get("hier"))
    d.rounded_rectangle([12, TITLE_H + 10, 372 + (40 if hier else 0), TITLE_H + 138 + (56 if hier else 0)], radius=8, fill=(0, 0, 0, 150))
    for i, (nm, col, dsh) in enumerate([("human driver (logged)", GT, False)] + [(D.cfg["arms"][a][1], COL[a], a == "P") for a in "WEP"]):
        yy = TITLE_H + 30 + i * 28
        if dsh:
            N.dashed(d, [(24, yy), (68, yy)], col + (255,), 4, dash=8, gap=6)
        else:
            d.line([(24, yy), (68, yy)], fill=col + (255,), width=6)
        d.text((78, yy), nm, font=F(17, True), fill=FG, anchor="lm")
    if hier:
        yy = TITLE_H + 30 + 4 * 28
        diamond(d, 46, yy, 9)
        d.text((78, yy), "R10-H goal point (tactical, 4 s)", font=F(17, True), fill=FG, anchor="lm")
        yy += 28
        star(d, 46, yy, 10)
        d.text((78, yy), "R10-H position in 10 s (strategic)", font=F(17, True), fill=FG, anchor="lm")
    st = D.inp[clip.toks[k]]["ego_statuses"][-1]
    chip = f"route: {N.NAV_NAMES[int(np.argmax(st['driving_command']))]}   {math.hypot(*st['ego_velocity']) * 3.6:.0f} km/h"
    wch = d.textlength(chip, font=F(22, True)) + 28
    d.rounded_rectangle([N.CAM_W - wch - 12, TITLE_H + 10, N.CAM_W - 12, TITLE_H + 50], radius=8, fill=(0, 0, 0, 170))
    d.text((N.CAM_W - 12 - wch / 2, TITLE_H + 30), chip, font=F(22, True), fill=FG, anchor="mm")
    img.paste(N.draw_bev(clip, k), N.BEV_XY)
    if hier:
        draw_str(img, clip, k)
        draw_goal(img, clip, k)
    d = ImageDraw.Draw(img)
    d.line([(1280, TITLE_H), (1280, ROW2_Y)], fill=EDGE, width=1)
    panel_scores(clip, k, d)
    panel_ribbon(clip, k, d)
    d.rectangle([0, H_ - 5, W_, H_], fill=(30, 34, 42))
    d.rectangle([0, H_ - 5, int(W_ * (k + 1) / clip.n), H_], fill=GOLD)
    return img


def _tiles(d, D, y, vals, sub):
    x = (W_ - (3 * 480 + 2 * 30)) // 2
    for a in "PEW":
        d.rounded_rectangle([x, y, x + 480, y + 200], radius=14, fill=(20, 23, 30), outline=COL[a], width=5)
        d.text((x + 240, y + 36), D.cfg["arms"][a][1], font=F(27, True), fill=COL[a], anchor="mm")
        d.text((x + 240, y + 108), f"{vals[a]:.1f}", font=F(84, True, True), fill=FG, anchor="mm")
        d.text((x + 240, y + 172), sub, font=F(18), fill=DIM, anchor="mm")
        x += 510


def _wrap(d, y, txt, width, size, fill=FG, bold=False, lh=1.42, x=None):
    for ln in textwrap.wrap(txt, width):
        d.text((x if x is not None else W_ // 2, y), ln, font=F(size, bold), fill=fill, anchor="lm" if x is not None else "mm")
        y += int(size * lh)
    return y


def title_card(D):
    img, d = N.card_base()
    d.text((W_ // 2, 120), D.cfg.get("card_head", D.cfg["head"]), font=F(56, True), fill=FG, anchor="mm")
    d.text((W_ // 2, 190), D.cfg["sub"], font=F(28), fill=DIM, anchor="mm")
    y = 280
    for ln in D.cfg["title_lines"]:
        y = _wrap(d, y, ln, 88, 34, bold=ln == D.cfg["title_lines"][0]) + 14
    _tiles(d, D, 480, {a: full(D, a, "mean") for a in "WEP"}, "mean PDMS x100, all 12,146 navtest scenes")
    y = _wrap(d, 760, "Green = human driver.  Orange = " + D.cfg["arms"]["W"][1] + ".  Magenta = " + D.cfg["arms"]["E"][1] + ".  Grey dashed = " + D.cfg["arms"]["P"][1] + ".", 130, 24, bold=True)
    y = _wrap(d, y + 24, "The clips are every navtest log with at least 40 consecutive scenes: six logs, all shown, good and bad. The rule was fixed on 2026-10-21, before "
              "the newer models existed. They cover 276 scenes (2.3%) and are not a representative sample.", 140, 22, DIM)
    _wrap(d, y + 20, TIER, 150, 20, DIM)
    return img


def clip_card(clip):
    D = clip.D
    img, d = N.card_base()
    d.text((W_ // 2, 170), f"Clip {clip.li + 1} of {len(D.logs)}", font=F(56, True), fill=FG, anchor="mm")
    d.text((W_ // 2, 240), clip.log, font=F(28, mono=True), fill=DIM, anchor="mm")
    d.text((W_ // 2, 290), f"{clip.n} consecutive scenes, {clip.t_s[-1]:.0f} s of driving", font=F(28), fill=DIM, anchor="mm")
    _tiles(d, D, 390, {a: 100 * clip.pd[a].mean() for a in "WEP"}, "mean PDMS x100 on this clip")
    dl = 100 * (clip.pd["W"].mean() - clip.pd["E"].mean())
    d.text((W_ // 2, 670), f"{D.cfg['arms']['W'][3]} minus {D.cfg['arms']['E'][3]} on this clip: {dl:+.1f} points", font=F(36, True), fill=GOLD if dl >= 0 else RED, anchor="mm")
    return img


def closing_card(D, clips):
    img, d = N.card_base()
    d.text((W_ // 2, 70), "Result over the six clips and over all of navtest", font=F(44, True), fill=FG, anchor="mm")
    cols = [("clip", 110), ("log", 190), ("scenes", 900), (D.cfg["arms"]["W"][3], 1080), (D.cfg["arms"]["E"][3], 1250), (D.cfg["arms"]["P"][3], 1420), ("orange minus magenta", 1780)]
    y = 140
    for nm, x in cols:
        d.text((x, y), nm, font=F(21, True), fill=DIM, anchor="la" if nm in ("clip", "log") else "ra")
    y += 36
    for c in clips:
        v = {a: 100 * c.pd[a].mean() for a in "WEP"}
        dl = v["W"] - v["E"]
        for (nm, x), s in zip(cols, [str(c.li + 1), c.log, str(c.n), f"{v['W']:.1f}", f"{v['E']:.1f}", f"{v['P']:.1f}", f"{dl:+.1f}"]):
            d.text((x, y), s, font=F(21, mono=nm != "clip"), fill=(GOLD if dl >= 0 else RED) if nm == "orange minus magenta" else FG, anchor="la" if nm in ("clip", "log") else "ra")
        y += 34
    d.line([(90, y + 2), (W_ - 90, y + 2)], fill=EDGE, width=2)
    y += 12
    for lab, n, v in (("", "276", {a: pooled(D, a) for a in "WEP"}), ("", "12,146", {a: full(D, a, "mean") for a in "WEP"})):
        nm0 = "six clips together" if n == "276" else "all of navtest (mean of both inference seeds)"
        for (nm, x), s in zip(cols, [lab, nm0, n, f"{v['W']:.1f}", f"{v['E']:.1f}", f"{v['P']:.1f}", f"{v['W'] - v['E']:+.1f}"]):
            d.text((x, y), s, font=F(21, True, nm not in ("clip", "log")), fill=(GOLD if v["W"] - v["E"] >= 0 else RED) if nm == "orange minus magenta" else FG, anchor="la" if nm in ("clip", "log") else "ra")
        y += 34
    y += 36
    for ln in D.cfg["facts"]:
        y = _wrap(d, y, ln, 135, 23, FG, x=110) + 14
    assert y < H_ - 60, y
    _wrap(d, H_ - 52, TIER, 170, 17, DIM)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=list(SETS))
    ap.add_argument("mode", choices=["still", "clip", "cards", "list"])
    ap.add_argument("--clip", type=int, default=0)
    ap.add_argument("--scene", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()
    D = Data(a.set)
    if a.mode == "still":
        compose(D.clip(a.clip), a.scene).save(a.out)
    elif a.mode == "list":
        for i in range(len(D.logs)):
            c = D.clip(i)
            print(i, c.log, c.n, {x: round(100 * float(c.pd[x].mean()), 2) for x in "WEP"})
        print("pooled", {x: round(pooled(D, x), 2) for x in "WEP"})
    elif a.mode == "clip":
        c = D.clip(a.clip)
        p = N.open_ffmpeg(a.out, N.FPS, a.crf, threads=3)
        N.write_still(p, clip_card(c), 3.0)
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
        for nm, img, sec in (("title", title_card(D), 9.0), ("closing", closing_card(D, clips), 18.0)):
            img.save(out / f"{nm}.png")
            p = N.open_ffmpeg(out / f"{nm}.mp4", N.FPS, a.crf, threads=2)
            N.write_still(p, img, sec)
            p.stdin.close()
            assert p.wait() == 0
        print("CARDS-OK")


if __name__ == "__main__":
    main()
