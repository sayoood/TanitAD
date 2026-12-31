"""The HAct 2 evidence video. CPU only: numpy + cairo, encoded with PyAV. Everything drawn comes from vd.pkl (real test drives, the model's own outputs, official scores).
vid.py plan | still T OUT.png | part I N OUT.mp4 | join N OUT.mp4"""
import functools
import math
import os
import pickle
import sys

import numpy as np

sys.path.append("/usr/lib/python3/dist-packages")
import cairo
from PIL import Image

O = "/home/nvidia/hact/video/"
W, H, FPS = 1920, 1080, 30
BG, PANEL, ROAD, WALK, LINE, EDGE = "#0d1015", "#151a21", "#272f3a", "#1a2028", "#46515f", "#2b333e"
FG, DIM, MUTE = "#eceff4", "#a3adba", "#6c7786"
CS, CT, CO = "#338ced", "#e76624", "#00a888"                                    # strategic, tactical, operative
TOP, ROWS = 26, 343                                                              # rows of the picture that are shown (the stitching leaves ragged rims above and below)
GOLD, VIOLET, MAG, WHITE, RED, GOOD = "#ffcf3f", "#9887ef", "#e24d8b", "#ffffff", "#ef5350", "#2fbf5b"
LV = {"S": (CS, "STRATEGIC"), "T": (CT, "TACTICAL"), "O": (CO, "OPERATIVE")}
FRONT, REAR, HALF, ROAD_Z, F_REF = 4.05, -1.13, 1.15, -0.31, 488.92398517830253
CITY = {"us-pa-pittsburgh-hazelwood": "Pittsburgh", "sg-one-north": "Singapore", "us-ma-boston": "Boston", "us-nv-las-vegas-strip": "Las Vegas"}
NAV = {0: "left", 1: "straight on", 2: "right", 3: "none"}
D = pickle.load(open(O + "vd.pkl", "rb"))
C, CELLS = D["clips"], D["cells"]
IMG = np.load(O + "imgs.npy", mmap_mode="r")
VIEW = np.abs(CELLS[..., 1]) < 1.8 * CELLS[..., 0]                                   # the camera's 120 degrees: only there is the map taught, only there is it drawn


def belief(q):
    """what the map's head says [..., kinds, 40, 24] -> the chance that a vehicle, a person or a bicycle is there. Training counts "someone is here" three times, so its number q stands for the chance q / (3 - 2 q)."""
    q = q[..., :2, :, :].astype(np.float32)
    return (q / (3 - 2 * q)).max(-3) * VIEW
EX = tuple(int(v) for v in os.environ.get("EX", "7,3").split(","))              # clip and moment the explanation uses


# ---------------------------------------------------------------- drawing helpers
def rgb(h):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ramp(t, a, b):
    return ease((t - a) / max(b - a, 1e-6))


class G:
    def __init__(s, w=W, h=H, bg=BG):
        s.sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
        s.c = cairo.Context(s.sf)
        if bg:
            s.c.set_source_rgb(*rgb(bg))
            s.c.paint()

    def col(s, h, a=1.0):
        s.c.set_source_rgba(*rgb(h), a)

    def rect(s, x, y, w, h, fill, a=1.0, r=0, edge=None, lw=1.0):
        c = s.c
        c.new_path()
        if r:
            for (cx, cy, a0) in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
                c.arc(cx, cy, r, math.radians(a0), math.radians(a0 + 90))
            c.close_path()
        else:
            c.rectangle(x, y, w, h)
        if fill:
            s.col(fill, a)
            c.fill_preserve()
        if edge:
            s.col(edge, a)
            c.set_line_width(lw)
            c.stroke()
        c.new_path()

    def size(s, t, z, bold=False):
        s.c.select_font_face("Noto Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        s.c.set_font_size(z)
        return s.c.text_extents(t).x_advance

    def text(s, x, y, t, z=20, col=FG, bold=False, al="l", a=1.0, halo=False):
        w = s.size(t, z, bold)
        x = x - w if al == "r" else x - w / 2 if al == "c" else x
        if halo:
            s.c.move_to(x, y)
            s.c.text_path(t)
            s.col("#000000", 0.75 * a)
            s.c.set_line_width(z / 4.5)
            s.c.set_line_join(cairo.LINE_JOIN_ROUND)
            s.c.stroke()
        s.col(col, a)
        s.c.move_to(x, y)
        s.c.show_text(t)
        s.c.new_path()
        return w

    def para(s, x, y, t, z, w, col=DIM, lh=1.42, bold=False, a=1.0):
        for part in t.split("\n"):
            line = ""
            for word in part.split(" "):
                if line and s.size(line + " " + word, z, bold) > w:
                    s.text(x, y, line, z, col, bold, a=a)
                    y, line = y + z * lh, word
                else:
                    line = (line + " " + word).strip()
            s.text(x, y, line, z, col, bold, a=a)
            y += z * lh
        return y

    def path(s, p, close=False):
        s.c.new_path()
        for i, q in enumerate(p):
            (s.c.line_to if i else s.c.move_to)(q[0], q[1])
        if close:
            s.c.close_path()

    def line(s, p, col, lw, a=1.0, dash=None, close=False):
        if len(p) < 2:
            return
        s.path(p, close)
        s.col(col, a)
        s.c.set_line_width(lw)
        s.c.set_line_cap(cairo.LINE_CAP_BUTT if dash else cairo.LINE_CAP_ROUND)
        s.c.set_line_join(cairo.LINE_JOIN_ROUND)
        s.c.set_dash(dash or [])
        s.c.stroke()
        s.c.set_dash([])

    def fill(s, p, col, a=1.0):
        s.path(p, True)
        s.col(col, a)
        s.c.fill()

    def img(s, sf, x, y, w=None, h=None, a=1.0):
        s.c.save()
        s.c.translate(x, y)
        if w:
            s.c.scale(w / sf.get_width(), h / sf.get_height())
        s.c.set_source_surface(sf, 0, 0)
        s.c.get_source().set_filter(cairo.FILTER_BILINEAR if w else cairo.FILTER_FAST)
        s.c.rectangle(0, 0, sf.get_width(), sf.get_height())
        s.c.clip()
        s.c.paint_with_alpha(a)
        s.c.restore()

    def clip(s, x, y, w, h):
        s.c.save()
        s.c.rectangle(x, y, w, h)
        s.c.clip()

    def unclip(s):
        s.c.restore()

    def chip(s, x, y, t, z, col, fg="#ffffff", al="l", pad=9, a=1.0):
        w = s.size(t, z, True) + 2 * pad
        x = x - w if al == "r" else x - w / 2 if al == "c" else x
        s.rect(x, y - z * 1.02, w, z * 1.42, col, a, r=5)
        s.text(x + pad, y, t, z, fg, True, a=a)
        return w


def surf(rgba):
    """float or uint8 [h, w, 4] straight alpha, or uint8 [h, w, 3] -> cairo surface"""
    h, w = rgba.shape[:2]
    if rgba.shape[2] == 3:
        b = np.dstack([rgba[..., ::-1], np.full((h, w), 255, np.uint8)])
    else:
        a = rgba[..., 3:4]
        b = (np.dstack([rgba[..., 2::-1] * a, a]) * 255 + .5).astype(np.uint8)
    b = np.ascontiguousarray(b)
    return cairo.ImageSurface.create_for_data(b, cairo.FORMAT_ARGB32, w, h, 4 * w)


@functools.lru_cache(8)
def photo(i, w, h):
    return surf(np.asarray(Image.fromarray(np.asarray(IMG[i])).resize((w, h), Image.LANCZOS)))


# ---------------------------------------------------------------- geometry
def cam(m, p, z=0.0):
    """places [N, 2] (metres ahead, left) at height z above the road -> column, row in the 1024 x 416 picture, in front"""
    p = np.asarray(p, float).reshape(-1, 2)
    q = (np.column_stack([p, np.broadcast_to(np.asarray(z, float) + ROAD_Z, len(p))]) - m["t"]) @ m["R"]
    r = np.hypot(q[:, 0], q[:, 2]).clip(1e-3)
    return 511.5 + F_REF * np.arctan2(q[:, 0], q[:, 2]), 207.5 + F_REF * q[:, 1] / r, q[:, 2] > 0.3


def smooth(p, n=60):
    """a plan's points with the car's place in front, drawn through as a curve (Catmull-Rom)"""
    p = np.vstack([[0, 0], p])
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, max(2, n // (len(p) - 1)), endpoint=False)[:, None]
        a, b, c, d = q[i - 1:i + 3]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [p[-1:]])


def ribbon(p, half):
    """left and right edge of a band of the car's width along a curve"""
    d = np.gradient(p, axis=0)
    keep = np.hypot(*d.T) > 1e-3
    if keep.sum() < 2:
        return None
    p, d = p[keep], d[keep]
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(*d.T)[:, None]
    return p + half * n, p - half * n


def place(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    p = np.asarray(p, float)
    return np.stack([pose[0] + c * p[..., 0] - s * p[..., 1], pose[1] + s * p[..., 0] + c * p[..., 1]], -1)


def into(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    x, y = np.asarray(p, float)[..., 0] - pose[0], np.asarray(p, float)[..., 1] - pose[1]
    return np.stack([c * x + s * y, -s * x + c * y], -1)


def car_box(x, y, h, f=FRONT, r=REAR, w=HALF):
    return place((x, y, h), [[f, w], [f, -w], [r, -w], [r, w]])


def pose_at(cl, k, lead):
    """the recorded car ``lead`` seconds after moment k"""
    F, i = cl["frames"], cl["m"][k]["frame"] + lead / .5
    j = min(int(i), len(F) - 2)
    a = min(i - j, 1.0)
    p, q = np.array(F[j]["ego"]), np.array(F[j + 1]["ego"])
    dh = math.atan2(math.sin(q[2] - p[2]), math.cos(q[2] - p[2]))
    return np.array([*(p[:2] + a * (q[:2] - p[:2])), p[2] + a * dh])


def users_at(cl, k, lead):
    """true road users ``lead`` seconds after moment k: (box, is a vehicle, person or bicycle)"""
    F, i = cl["frames"], cl["m"][k]["frame"] + lead / .5
    j = min(int(i + 1e-6), len(F) - 1)
    a, out = i - j, []
    n = {t: q for q, t in enumerate(F[j + 1]["track"])} if j + 1 < len(F) and a > 1e-3 else {}
    for q, t in enumerate(F[j]["track"]):
        b = F[j]["box"][q].copy()
        if t in n:
            e = F[j + 1]["box"][n[t]]
            b[:2] += a * (e[:2] - b[:2])
            b[2] += a * math.atan2(math.sin(e[2] - b[2]), math.cos(e[2] - b[2]))
        out.append((b, F[j]["name"][q] in ("vehicle", "pedestrian", "bicycle")))
    return out


X0, AX, BX, AY, BY = 2.0, 1.2, 0.0275, 1.2, 0.06


def sample(f, p):
    """a ground map [40, 24] read at places [..., 2] (metres ahead, left)"""
    x, y = p[..., 0] - X0, p[..., 1]
    u = (-AX + np.sqrt(AX * AX + 4 * BX * np.maximum(x, 0))) / (2 * BX) - .5
    w = np.sign(y) * (-AY + np.sqrt(AY * AY + 4 * BY * np.abs(y))) / (2 * BY) + 12 - .5
    on = (x > -.6) & (u < 39.5) & (w > -.5) & (w < 23.5)
    on = on * np.clip((u + .5) / .8, 0, 1) * np.clip(np.minimum(w + .5, 23.5 - w) / 1.5, 0, 1)                  # soft edges: the map ends here
    u, w = u.clip(0, 38.999), w.clip(0, 22.999)
    i, j = u.astype(int), w.astype(int)
    a, b = u - i, w - j
    return ((1 - a) * (1 - b) * f[i, j] + a * (1 - b) * f[i + 1, j] + (1 - a) * b * f[i, j + 1] + a * b * f[i + 1, j + 1]) * on


def imagined(m, lead):
    """where the model says a road user is (vehicle; person or bicycle; its third layer, fixed things, is left out) ``lead`` seconds ahead: the operative level up to 2 s, the tactical one after it"""
    now, o, t = (belief(m[q]) for q in ("occ_now", "occ_O", "occ_T"))
    if lead <= 2:
        s, i = [now, *o], lead / .5
    else:
        s, i = [o[3], *t[2:]], lead - 2
    j = min(int(i), len(s) - 2)
    a = min(i - j, 1)
    return (1 - a) * s[j] + a * s[j + 1]


# ---------------------------------------------------------------- the view from above
class Bev:
    """A pane seen from above. ``view`` = place and heading (world) of what stands at the anchor, driving direction up."""

    def __init__(s, g, x, y, w, h, scale, anchor, view):
        s.g, s.x, s.y, s.w, s.h, s.k, s.v = g, x, y, w, h, scale, view
        s.cx, s.cy = x + w / 2, y + h * anchor

    def __enter__(s):
        s.g.rect(s.x, s.y, s.w, s.h, "#10141a")
        s.g.clip(s.x, s.y, s.w, s.h)
        return s

    def __exit__(s, *a):
        s.g.unclip()
        s.g.rect(s.x + .5, s.y + .5, s.w - 1, s.h - 1, None, edge=EDGE)

    def px(s, p):
        q = into(s.v, p)
        return np.stack([s.cx - q[..., 1] * s.k, s.cy - q[..., 0] * s.k], -1)

    def map(s, cl, a=1.0):
        g, c = s.g, s.g.c
        near = lambda r: (np.abs(r - s.v[:2]) < 130).all(1).any()
        for ring, col in ((cl["walk"], WALK),):
            for r in ring:
                g.fill(s.px(r), col, a)
        c.new_path()
        for r in cl["road"] + cl["road_holes"]:
            for i, q in enumerate(s.px(r)):
                (c.line_to if i else c.move_to)(q[0], q[1])
            c.close_path()
        c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        g.col(ROAD, a)
        c.fill_preserve()
        g.col("#5a6675", a)
        c.set_line_width(1.2)
        c.stroke()
        c.set_fill_rule(cairo.FILL_RULE_WINDING)
        for r in cl["cross"]:
            g.fill(s.px(r), "#8a94a3", .20 * a)
        for r in cl["lines"]:
            if near(r):
                g.line(s.px(r), LINE, 1.1, .85 * a)

    def grid(s, m_xy, pose, step=2):
        q = s.px(m_xy)
        return q[..., 0], q[..., 1]

    def raster(s, fn, step=2):
        """fn(places in the view's own frame [h, w, 2]) -> straight-alpha picture, painted into the pane"""
        yy, xx = np.mgrid[0:int(s.h / step), 0:int(s.w / step)]
        px = np.stack([(s.cy - (s.y + (yy + .5) * step)) / s.k, (s.cx - (s.x + (xx + .5) * step)) / s.k], -1)
        r = fn(px).astype(np.float32)
        s.g.img(surf(r), s.x, s.y, r.shape[1] * step, r.shape[0] * step)

    def heat(s, f, pose, a=1.0, col=MAG):
        def fn(p):
            v = sample(f, into(pose, place(s.v, p)))
            t = np.clip((v - .06) / .74, 0, 1)
            c = np.array(rgb(col)) + (t ** 2)[..., None] * (np.array([1.0, .62, .80]) - rgb(col)) * .75
            return np.dstack([c, (.10 + .85 * t) * (t > 0) * np.clip(t * 12, 0, 1) * a])
        s.raster(fn)

    def ground_picture(s, m, i, pose, a=1.0, far=60.0, step=1):
        im = np.asarray(IMG[i]).astype(np.float32) / 255

        def fn(p):
            q = into(pose, place(s.v, p)).reshape(-1, 2)
            u, v, ok = cam(m, q)
            ok &= (u > 0) & (u < 1022) & (v > 0) & (v < 414) & (q[:, 0] > 3) & (q[:, 0] < far)
            u, v = u.clip(0, 1022), v.clip(0, 414)
            j, k = u.astype(int), v.astype(int)
            e, f = (u - j)[:, None], (v - k)[:, None]
            c = (1 - e) * (1 - f) * im[k, j] + e * (1 - f) * im[k, j + 1] + (1 - e) * f * im[k + 1, j] + e * f * im[k + 1, j + 1]
            return np.dstack([c.reshape(*p.shape[:2], 3), (ok * a * np.clip((far - q[:, 0]) / 4, 0, 1)).reshape(p.shape[:2])])
        s.raster(fn, step)

    def truth(s, cl, k, lead, a=1.0):
        for b, who in users_at(cl, k, lead):
            if np.abs(b[:2] - s.v[:2]).max() > 130:
                continue
            q = place(b[:3], [[b[3] / 2, b[4] / 2], [b[3] / 2, -b[4] / 2], [-b[3] / 2, -b[4] / 2], [-b[3] / 2, b[4] / 2]])
            q = s.px(q)
            if who:
                s.g.fill(q, WHITE, .10 * a)
                s.g.line(q, WHITE, 1.8, .95 * a, close=True)
                if b[3] > 2.5:
                    s.g.line(s.px(place(b[:3], [[b[3] / 2 - .1, 0], [b[3] / 2 - 1.3, 0]])), WHITE, 1.8, .95 * a)
            else:
                s.g.line(q, "#8e99a8", 1.2, .75 * a, close=True)

    def trails(s, cl, k, lead, a=1.0):
        """how road users really moved from now to ``lead`` seconds later"""
        F, i, w = cl["frames"], cl["m"][k]["frame"], {}
        for j in range(i, min(i + int(round(lead / .5)), len(F) - 1) + 1):
            for t, n, b in zip(F[j]["track"], F[j]["name"], F[j]["box"]):
                if n in ("vehicle", "pedestrian", "bicycle"):
                    w.setdefault(t, []).append(b[:2])
        for p in w.values():
            p = np.array(p)
            if len(p) > 1 and np.hypot(*(p[-1] - p[0])) > 1:
                s.g.line(s.px(p), WHITE, 1.4, .55 * a, [2, 4])

    def car(s, pose, col, a=1.0, solid=True):
        q = s.px(car_box(*pose))
        s.g.fill(q, col, (.95 if solid else .22) * a)
        s.g.line(q, col if not solid else "#0d1015", 2.0 if not solid else 1.0, a, close=True)
        w = s.px(place(pose, [[2.6, .85], [2.6, -.85], [1.7, -.8], [1.7, .8]]))
        s.g.fill(w, "#0d1015" if solid else col, .7 * a)

    def plan(s, m, i, pose, col, half=None, lw=2.0, a=1.0, dash=None, upto=8, fill=.30):
        c = smooth(m["cand"][i][:upto])
        if half:
            r = ribbon(c, half)
            if r is not None:
                l, q = (s.px(place(pose, e)) for e in r)
                s.g.fill(np.vstack([l, q[::-1]]), col, fill * a)
                s.g.line(l, col, lw, a)
                s.g.line(q, col, lw, a)
        else:
            s.g.line(s.px(place(pose, c)), col, lw, a, dash)

    def pin(s, pose, g3, lv, a=1.0, z=15, label=True):
        t = {"S": 6, "T": 4, "O": 2}[lv]
        q = s.px(place(pose, g3[:2]))
        r = 8
        s.g.fill([(q[0], q[1] - r), (q[0] + r, q[1]), (q[0], q[1] + r), (q[0] - r, q[1])], LV[lv][0], a)
        s.g.line([(q[0], q[1] - r), (q[0] + r, q[1]), (q[0], q[1] + r), (q[0] - r, q[1])], WHITE, 1.6, a, close=True)
        if label:
            s.g.chip(q[0] + (-14 if lv == "T" else 14), q[1] + z * .36, f"{lv}  {t} s", z, LV[lv][0], a=a, pad=6, al="r" if lv == "T" else "l")


def verdicts(m):
    """per plan and level: the largest chance of leaving the road, a crash or coming too close within the level's own seconds (O up to 2 s, T from 2.5 to 4 s)"""
    p = {"O": 1 - np.prod(1 - m["haz_O"][..., :3], 1), "T": 1 - np.prod(1 - m["haz_T"][:, :4, :3], 1)}
    o, ok = p["O"].max(-1) > .5, m["score"] > -1e8
    t = (p["T"].max(-1) > .5) & ~o
    return {"O": o & ok, "T": t & ok, "keep": ~o & ~t & ok, "p": p, "n": int(ok.sum())}


def fan(b, m, pose, V, a=1.0, struck=True):
    for i in range(len(m["cand"])):
        if m["score"][i] < -1e8:
            continue
        c, q = (CO, .55) if V["O"][i] else (CT, .42) if V["T"][i] else ("#8fa0b5", .40)
        if (V["O"][i] or V["T"][i]) and not struck:
            continue
        b.g.line(b.px(place(pose, smooth(m["cand"][i][:8], 24))), c, 1.0, q * a)


# ---------------------------------------------------------------- the camera pane
def cam_line(g, m, p, x, y, k, col, lw, a=1.0, dash=None, z=0.0):
    u, v, ok = cam(m, p, z)
    run = []
    for q, r, o in zip(u, v, ok):
        if o and v.min() < 1e4:
            run.append((x + q * k, y + r * k))
        else:
            g.line(run, col, lw, a, dash)
            run = []
    g.line(run, col, lw, a, dash)


def cam_band(g, m, i, x, y, k, col, a=1.0, half=HALF * .92):
    c = smooth(m["cand"][i][:8], 90)
    c = c[c[:, 0] > 3.2] if c[-1, 0] > 5 else c
    r = ribbon(c, half) if len(c) > 3 else None
    if r is None:
        return
    e = [np.column_stack(cam(m, q)[:2]) * k + (x, y) for q in r]
    pt = np.vstack([e[0], e[1][::-1]])
    n = len(e[0])
    gr = cairo.LinearGradient(0, pt[:, 1].max(), 0, pt[:, 1].min())
    gr.add_color_stop_rgba(0, *rgb(col), .50 * a)
    gr.add_color_stop_rgba(1, *rgb(col), .30 * a)
    g.path(pt, True)
    g.c.set_source(gr)
    g.c.fill()
    for q in (pt[:n], pt[n:]):
        g.line(q, "#000000", 5, .35 * a)
        g.line(q, col, 2.8, a)


def cam_pin(g, m, g3, lv, x, y, k, w, h, a=1.0, z=17):
    u, v, ok = cam(m, [g3[:2], g3[:2]], [0.0, 1.9])
    if not ok.all():
        return
    p0, p1 = (x + u[0] * k, y + v[0] * k), (x + u[1] * k, y + v[1] * k)
    if not x + 8 < p0[0] < x + w - 8:
        return
    p1 = (p1[0], min(p1[1], p0[1] - 20) - {"S": 62, "T": 31, "O": 0}[lv] * k / 1.25)      # labels one above the other
    g.line([p0, p1], "#000000", 5, .45 * a)
    g.line([p0, p1], LV[lv][0], 3, a)
    g.c.new_path()
    g.c.save()
    g.c.translate(*p0)
    g.c.scale(1, .38)
    g.c.arc(0, 0, 11, 0, 7)
    g.c.restore()
    g.col(LV[lv][0], a)
    g.c.fill_preserve()
    g.col(WHITE, a)
    g.c.set_line_width(1.6)
    g.c.stroke()
    g.chip(p1[0], p1[1] - 3, f"{lv} {dict(S=6, T=4, O=2)[lv]} s", z, LV[lv][0], al="c", pad=7, a=a)


def camera(g, m, x, y, w, plan=1.0, pins=1.0, human=1.0, other=1.0, fan_=0.0, V=None, prev=False, alpha=1.0):
    k = w / 1024
    h, top, y = round(ROWS * k), y, y - TOP * k
    g.clip(x, top, w, h)
    g.img(photo(m["img"] - (1 if prev else 0), int(w), round(416 * k)), x, y, a=alpha)
    if fan_ and V is not None:
        for i in range(len(m["cand"])):
            if m["score"][i] < -1e8:
                continue
            col, q = (CO, .6) if V["O"][i] else (CT, .5) if V["T"][i] else ("#dfe7f1", .45)
            cam_line(g, m, smooth(m["cand"][i][:8], 24), x, y, k, col, 1.2, q * fan_)
    if human:
        t = m["log_xy"][:8][m["log_ok"][:8]]
        if len(t) > 1:
            c = smooth(t)
            cam_line(g, m, c[c[:, 0] > 3.4], x, y, k, "#000000", 5, .4 * human)
            cam_line(g, m, c[c[:, 0] > 3.4], x, y, k, WHITE, 2.6, human, [9, 7])
    if plan:
        cam_band(g, m, m["pick"], x, y, k, GOLD, plan)
    if other:
        c = smooth(m["cand"][m["planner"]][:8])
        cam_line(g, m, c[c[:, 0] > 3.4], x, y, k, "#000000", 6, .4 * other)
        cam_line(g, m, c[c[:, 0] > 3.4], x, y, k, VIOLET, 3.4, other)
    if pins:
        for i, lv in ((2, "S"), (1, "T"), (0, "O")):
            cam_pin(g, m, m["goal"][i], lv, x, y, k, w, h, pins)
    g.unclip()
    g.rect(x + .5, top + .5, w - 1, h - 1, None, edge=EDGE)
    return h


# ---------------------------------------------------------------- dashboard of a drive
CX, CY, CW, CHT = 24, 76, 1280, 436
BX_, BY_, BW, BH = 1328, 76, 568, 700
KIND = ("leaves the road", "crash", "too close", "wrong way")


def mini(g, cl, k, lead, x, y, w, h):
    m, pose = cl["m"][k], cl["frames"][cl["m"][k]["frame"]]["ego"]
    with Bev(g, x, y, w, h, 10.0 if lead <= 2 else 5.6, .94, pose) as b:
        b.map(cl, .9)
        b.heat(imagined(m, lead), pose)
        b.trails(cl, k, lead)
        b.truth(cl, k, lead)
        c = smooth(m["cand"][m["pick"]][:12], 240)
        n = len(m["cand"][0])
        j = min(int(lead * 2) - 1, n - 1)
        p, q = m["cand"][m["pick"]][j], m["cand"][m["pick"]][max(j - 1, 0)] if j else np.zeros(2)
        h_ = math.atan2(*(p - q)[::-1]) if np.hypot(*(p - q)) > .15 else 0.0
        b.g.line(b.px(place(pose, c[: max(2, int(len(c) * (j + 1) / 12))])), GOLD, 2, .8)
        b.car(np.array([*place(pose, p), pose[2] + h_]), GOLD)


def bars(g, x, y, w, p, col, n=4):
    for i in range(n):
        g.text(x, y + i * 46, KIND[i], 16, DIM)
        g.text(x + w, y + i * 46, "%.0f %%" % (100 * p[i]) if p[i] >= .01 else "< 1 %", 16, FG if p[i] < .2 else RED, p[i] >= .2, "r")
        g.rect(x, y + 7 + i * 46, w, 6, "#232b35", r=3)
        if p[i] > .012:
            g.rect(x, y + 7 + i * 46, max(6, w * p[i]), 6, col if p[i] < .2 else RED, r=3)


def cards(g, cl, k, y=528, h=528):
    m, V = cl["m"][k], verdicts(cl["m"][k])
    for j, lv in enumerate("STO"):
        x = 24 + j * 432
        col, name = LV[lv]
        g.rect(x, y, 416, h, PANEL, r=8)
        g.rect(x, y, 416, 4, col)
        g.text(x + 18, y + 36, name, 20, col, True)
        g.text(x + 398, y + 36, {"S": "2 s steps, to 6 s", "T": "1 s steps, to 6 s", "O": "0.5 s steps, to 2 s"}[lv], 15, MUTE, al="r")
    x, G3 = 24, m["goal"][2]
    g.text(x + 18, y + 72, "Goal: where the car should be in 6 s", 17, DIM)
    side = "straight" if abs(G3[1]) < .75 else "%.0f m %s" % (abs(G3[1]), "left" if G3[1] > 0 else "right")
    g.text(x + 18, y + 106, "%.0f m ahead, %s, %.0f km/h" % (max(G3[0], 0), side, max(G3[2], 0) * 3.6), 23, FG, True)
    g.text(x + 18, y + 158, "Belief: how far should it get in 4 s?", 17, DIM)
    p, bx, by, bw, bh = m["p_ref"], x + 18, y + 402, 380, 206
    top = max(p.max(), .12)
    for i in range(40):
        q = p[i] / top * bh
        if q > .8:
            g.rect(bx + i * bw / 40 + 1, by - q, bw / 40 - 2, q, CS, .95)
    g.line([(bx, by), (bx + bw, by)], EDGE, 1.2)
    for t in (0, 20, 40, 60, 80):
        g.text(bx + t / 80 * bw, by + 22, "%d" % t + (" m" if t == 80 else ""), 14, MUTE, al="l" if t == 0 else "r" if t == 80 else "c")
    q = min(m["prog"][m["pick"]], 80) / 80 * bw
    g.line([(bx + q, by), (bx + q, by - bh - 4)], GOLD, 2.5)
    g.text(bx + q + (8 if q < 260 else -8), by - bh + 6, "picked plan", 15, GOLD, al="l" if q < 260 else "r")
    g.text(x + 18, y + 474, "Ranks the plans that are left by progress", 17, DIM)
    g.text(x + 18, y + 502, "Picked plan: %.0f %% of a good drive's way" % (100 * m["ep"][m["pick"]]), 18, FG, True)
    for j, lv, lead in ((1, "T", 4), (2, "O", 2)):
        x = 24 + j * 432
        mini(g, cl, k, float(lead), x + 14, y + 52, 192, h - 66)
        g.chip(x + 22, y + 76, f"imagined, in {lead} s", 14, "#0d1015", FG, pad=6, a=.85)
        g.text(x + 222, y + 72, "Strikes out", 17, DIM)
        w = g.text(x + 222, y + 116, "%d" % V[lv].sum(), 40, LV[lv][0], True)
        g.text(x + 222 + w + 8, y + 116, "of %d plans" % V["n"], 17, DIM)
        g.text(x + 222, y + 170, "Danger, picked plan", 17, DIM)
        z = m["haz_O"][m["pick"]] if lv == "O" else m["haz_T"][m["pick"]][:4]
        bars(g, x + 222, y + 206, 178, 1 - np.prod(1 - z, 0), LV[lv][0])
        t = m["goal"][1 if lv == "T" else 0]
        g.text(x + 222, y + 430, "Goal in %d s" % lead, 17, DIM)
        g.text(x + 222, y + 460, "%.0f m ahead" % max(t[0], 0), 18, FG, True)
        g.text(x + 222, y + 488, "%.0f km/h" % (max(t[2], 0) * 3.6), 18, FG, True)


def scores(g, cl, k, y=792, h=264):
    m, x = cl["m"][k], BX_
    g.rect(x, y, BW, h, PANEL, r=8)
    g.text(x + 18, y + 34, "Official score of this moment (0 to 100)", 17, DIM)
    for j, (t, v, c) in enumerate((("HAct 2", m["s_hact"], GOLD), ("planner alone", m["s_plan"], VIOLET))):
        q = x + 18 + j * 190
        g.text(q, y + 88, "%.0f" % v, 46, c if v >= 1 else RED, True)
        g.text(q, y + 112, t, 16, DIM)
    n = ("no crash", "on the road", "keeps distance", "right direction")
    for j, (t, v) in enumerate(zip(n, (m["t_hact"][0], m["t_hact"][1], m["t_hact"][2], m["dir_hact"]))):
        q, r = x + 398, y + 62 + j * 24
        good = v > .99
        g.line([(q, r - 5), (q + 4, r - 1), (q + 11, r - 10)] if good else [(q, r - 10), (q + 10, r)], GOOD if good else RED, 2.6)
        if not good:
            g.line([(q + 10, r - 10), (q, r)], RED, 2.6)
        g.text(q + 20, r, t, 15, FG if good else RED)
    a, b, w, z = x + 52, y + 236, BW - 72, 88
    for v in (0, 50, 100):
        g.line([(a, b - v / 100 * z), (a + w, b - v / 100 * z)], EDGE, 1)
        g.text(a - 8, b - v / 100 * z + 5, "%d" % v, 13, MUTE, al="r")
    M = cl["m"]
    d = w / len(M)
    for key, c, lw in (("s_plan", VIOLET, 2.0), ("s_hact", GOLD, 2.8)):
        for part, al in ((M[: k + 1], 1.0), (M, .22)):
            pt = []
            for i, q in enumerate(part):
                pt += [(a + i * d, b - q[key] / 100 * z), (a + (i + 1) * d, b - q[key] / 100 * z)]
            g.line(pt, c, lw, al)
    g.line([(a + (k + 1) * d, b + 4), (a + (k + 1) * d, b - z - 4)], WHITE, 1.4, .8)


def header(g, ci, k, note):
    cl, m = C[ci], C[ci]["m"][k]
    g.text(24, 46, "HAct 2", 28, FG, True)
    g.text(136, 46, "real test drive %d of %d, %s" % (ci + 1, len(C), CITY[cl["city"]]), 22, DIM)
    x = 1304
    for t, v in (("speed", "%.0f km/h" % (m["v0"] * 3.6)), ("turn command", NAV[m["cmd"]]), ("time", "%.1f s" % (cl["frames"][m["frame"]]["t"] - cl["frames"][cl["m"][0]["frame"]]["t"]))):
        w = g.text(x, 46, v, 22, FG, True, "r")
        w += 8 + g.text(x - w - 8, 46, t, 17, MUTE, al="r")
        x -= w + 30
    g.text(1896, 46, note, 17, MUTE, al="r")


@functools.lru_cache(3)
def static(ci, k):
    g = G()
    cl, m = C[ci], C[ci]["m"][k]
    header(g, ci, k, "the car follows its recording, the plan doesn't steer it")
    far = np.abs(m["cand"][m["pick"]][:8] - m["cand"][m["planner"]][:8]).max() > .6
    camera(g, m, CX, CY, CW, other=1.0 if far else 0.0)
    cards(g, cl, k)
    scores(g, cl, k)
    return g.sf


def legend(g, x, y, items, z=15, gap=20):
    for t, c, kind in items:
        if kind == "band":
            g.rect(x, y - 11, 22, 11, c, .45)
            g.line([(x, y - 11), (x + 22, y - 11)], c, 2)
            g.line([(x, y), (x + 22, y)], c, 2)
        elif kind == "heat":
            g.rect(x, y - 12, 22, 13, c, .85, r=5)
        elif kind == "box":
            g.rect(x + 1, y - 11, 21, 11, None, edge=c, lw=1.8)
        else:
            g.line([(x, y - 5), (x + 22, y - 5)], c, 3 if kind == "line" else 2.4, dash=[6, 4] if kind == "dash" else None)
        x += 29 + g.text(x + 29, y, t, z, DIM) + gap


def main_bev(g, ci, k, tau, sweep=None):
    """tau: seconds since moment k (the recording runs on); sweep: seconds the model looks ahead while the recording stands"""
    cl, m = C[ci], C[ci]["m"][k]
    pose = np.array(cl["frames"][m["frame"]]["ego"])
    lead = tau if sweep is None else sweep
    ego = pose_at(cl, k, tau)
    V = verdicts(m)
    with Bev(g, BX_, BY_, BW, BH, 8.6, .84, ego) as b:
        b.map(cl)
        b.heat(imagined(m, lead), pose)
        if sweep is None:
            fan(b, m, pose, V, .9)
        b.truth(cl, k, lead)
        t = m["log_xy"][:8][m["log_ok"][:8]]
        if len(t) > 1:
            b.g.line(b.px(place(pose, smooth(t))), WHITE, 2.2, .9, [7, 6])
        if np.abs(m["cand"][m["pick"]][:8] - m["cand"][m["planner"]][:8]).max() > .6:
            b.plan(m, m["planner"], pose, VIOLET, lw=3.0)
        b.plan(m, m["pick"], pose, GOLD, half=HALF, lw=2.2, fill=.34)
        for i, lv in ((2, "S"), (1, "T"), (0, "O")):
            b.pin(pose, m["goal"][i], lv)
        if sweep is None:
            b.car(ego, WHITE)
        else:
            for i, c in ((m["planner"], VIOLET), (m["pick"], GOLD)):
                p = np.vstack([[0, 0], m["cand"][i]])
                j = min(int(sweep / .5), 11)
                a = sweep / .5 - j
                q = p[j] + a * (p[j + 1] - p[j])
                d = p[j + 1] - p[j]
                h = math.atan2(d[1], d[0]) if np.hypot(*d) > .15 else 0.0
                b.car(np.array([*place(pose, q), pose[2] + h]), c)
    g.rect(BX_ + 1, BY_ + BH - 58, BW - 2, 57, "#0d1015", .80)
    legend(g, BX_ + 12, BY_ + BH - 34, (("picked plan", GOLD, "band"), ("planner alone", VIOLET, "line"), ("human", WHITE, "dash"), ("struck out by T", CT, "line")), 14, 16)
    legend(g, BX_ + 12, BY_ + BH - 11, (("where it believes road users are", MAG, "heat"), ("where they are", WHITE, "box"), ("by O", CO, "line")), 14, 16)
    if sweep is not None:
        g.chip(BX_ + 14, BY_ + 36, "imagined:  +%.1f s" % sweep, 22, MAG)


def reason(t, name):
    n = []
    if t[1] < .5:
        n.append("leaves the road")
    if t[0] < .75:
        n.append("causes a crash")
    if t[2] < .5:
        n.append("comes too close to someone")
    return n


def caption(m):
    a, b = reason(m["t_hact"], ""), reason(m["t_plan"], "")
    tell = lambda n: " and ".join(n)
    if m["s_hact"] < 1:
        return "HAct 2 fails here", "Its plan " + (tell(a) or "scores 0") + ". Score 0; planner alone %.0f." % m["s_plan"], RED
    if b:
        return "HAct 2 avoids a mistake", "The planner alone " + tell(b) + " (score %.0f). HAct 2 picks another of its plans: %.0f." % (m["s_plan"], m["s_hact"]), GOLD
    return "HAct 2 gets further", "Same planner, another of its plans: score %.0f instead of %.0f." % (m["s_hact"], m["s_plan"]), GOLD


def note(g, m, a):
    h, t, c = caption(m)
    g.rect(CX, CY, CW, 100, "#0d1015", .88 * a)
    g.rect(CX, CY, 6, 100, c, a)
    g.text(CX + 28, CY + 43, h, 29, c, True, a=a)
    g.text(CX + 28, CY + 79, t, 22, FG, a=a)


# ---------------------------------------------------------------- segments
def seg_drive(ci, k):
    def f(t, dur):
        g = G(bg=None)
        a = ease(t / .12) if k else 1.0
        if a < 1:
            g.img(static(ci, k - 1), 0, 0)
        g.img(static(ci, k), 0, 0, a=a)
        main_bev(g, ci, k, min(t, .5))
        return g
    return f


def seg_freeze(ci, k):
    def f(t, dur):
        g = G(bg=None)
        g.img(static(ci, k), 0, 0)
        main_bev(g, ci, k, 0.0, sweep=4.0 * min(1.0, max(0.0, (t - .7) / (dur - 1.9))))
        note(g, C[ci]["m"][k], ramp(t, 0, .3) * (1 - ramp(t, dur - .25, dur)))
        return g
    return f


def seg_intro(ci):
    def f(t, dur):
        g = G(bg=None)
        g.img(static(ci, 0), 0, 0)
        main_bev(g, ci, 0, 0.0)
        a = 1 - ramp(t, dur - .4, dur)
        g.rect(0, 0, W, H, BG, .78 * a)
        cl = C[ci]
        s = cl["frames"][cl["m"][-1]["frame"]]["t"] - cl["frames"][cl["m"][0]["frame"]]["t"]
        g.text(W / 2, 470, "Drive %d of %d" % (ci + 1, len(C)), 30, GOLD, True, "c", a)
        g.text(W / 2, 550, CITY[cl["city"]], 72, FG, True, "c", a)
        g.text(W / 2, 610, "%.0f seconds, %d moments, shown at real speed" % (s, len(cl["m"])), 26, DIM, al="c", a=a)
        return g
    return f


def head(g, step, title, sub, a=1.0):
    g.text(80, 92, title, 46, FG, True, a=a)
    g.para(80, 136, sub, 25, 1720, DIM, a=a)
    for i in range(7):
        g.rect(80 + i * 62, 1034, 52, 6, GOLD if i <= step else "#2a323d", r=3)
    g.text(1840, 1042, "one real moment, %s" % CITY[C[EX[0]]["city"]], 17, MUTE, al="r")


def ex():
    cl = C[EX[0]]
    m = cl["m"][EX[1]]
    return cl, m, np.array(cl["frames"][m["frame"]]["ego"])


def seg_title(t, dur):
    g = G()
    m = C[6]["m"][3]
    g.img(photo(m["img"], 2160, 878), -120, -78 - 4 * t, a=.42)
    gr = cairo.LinearGradient(0, 60, 0, 800)
    gr.add_color_stop_rgba(0, *rgb(BG), .15)
    gr.add_color_stop_rgba(.94, *rgb(BG), 1)
    gr.add_color_stop_rgba(1, *rgb(BG), 1)
    g.c.set_source(gr)
    g.c.paint()
    a = ramp(t, .2, .9)
    g.text(120, 560, "HAct 2", 120, FG, True, a=a)
    g.text(124, 630, "A world model on three levels that decides how to drive", 42, FG, a=ramp(t, .6, 1.3))
    for i, lv in enumerate("STO"):
        q = ramp(t, 1.2 + .25 * i, 1.8 + .25 * i)
        g.rect(124 + i * 330, 690, 300, 5, LV[lv][0], q)
        g.text(124 + i * 330, 732, LV[lv][1].capitalize(), 26, LV[lv][0], True, a=q)
        g.text(124 + i * 330, 764, ("where to go", "what others will do", "the next two seconds")[i], 21, DIM, a=q)
    g.text(124, 900, "How it works, eight real test drives in four cities, and the evidence", 25, DIM, a=ramp(t, 2, 2.6))
    g.text(124, 936, "TanitAD, 27 December 2026", 21, MUTE, a=ramp(t, 2, 2.6))
    return g


def seg_e1(t, dur):
    g = G()
    cl, m, _ = ex()
    head(g, 0, "1  What it sees", "Two camera pictures half a second apart, its own motion, and the turn command. No laser scanner, no map.")
    a = ramp(t, .2, .8)
    camera(g, m, 80, 210, 1240, 0, 0, 0, 0, alpha=a)
    g.chip(98, 246, "now", 20, "#0d1015", FG, a=.85 * a)
    b = ramp(t, 1.2, 1.8)
    camera(g, m, 1360, 210, 480, 0, 0, 0, 0, prev=True, alpha=b)
    g.chip(1372, 238, "0.5 s earlier", 17, "#0d1015", FG, a=.85 * b)
    for i, (n, v) in enumerate((("own speed", "%.0f km/h" % (m["v0"] * 3.6)), ("turn command", NAV[m["cmd"]]))):
        q = ramp(t, 2.2 + .6 * i, 2.8 + .6 * i)
        g.rect(1360, 394 + i * 126, 480, 113, PANEL, q, r=8)
        g.text(1384, 430 + i * 126, n, 21, DIM, a=q)
        g.text(1384, 482 + i * 126, v, 40, FG, True, a=q)
    q = ramp(t, 3.8, 4.4)
    g.para(80, 700, "A picture encoder (DINOv3) turns each picture into 1,664 patches. Its last blocks were trained along with the world model.", 25, 1240, DIM, a=q)
    return g


def two(g, m, pose, cl, cam_kw, scale=11.0):
    camera(g, m, 80, 210, 1100, **cam_kw)
    return Bev(g, 1240, 210, 600, 780, scale, .90, pose)


def seg_e2(t, dur):
    g = G()
    cl, m, pose = ex()
    head(g, 1, "2  It lays the picture on the ground", "Every place on the road ahead looks up what the camera shows there. The result is a map seen from above.")
    far = 3 + 57 * ramp(t, 1.0, 5.2)
    with two(g, m, pose, cl, dict(plan=0, pins=0, human=0, other=0)) as b:
        b.ground_picture(m, m["img"], pose, 1.0, far)
        s = CELLS.reshape(-1, 2)
        s = s[(s[:, 0] < far)]
        for q in b.px(place(pose, s)):
            g.rect(q[0] - 1, q[1] - 1, 2.4, 2.4, CO, .9)
        b.car(pose, WHITE)
    k = 1100 / 1024
    u, v, ok = cam(m, s)
    g.clip(80, 210, 1100, 368)
    for q, r, o in zip(u, v, ok):
        if o and 0 < q < 1023 and r < 415:
            g.rect(80 + q * k - 1.3, 210 + (r - TOP) * k - 1.3, 2.8, 2.8, CO, .95)
    g.unclip()
    q = ramp(t, 5.2, 5.8)
    g.para(80, 650, "960 places, up to 94 m ahead and 23 m to each side, finer near the car. The picture from half a second earlier is laid on the same ground: what stands still lines up, what moves does not.", 25, 1080, DIM, a=q)
    return g


def seg_e3(t, dur):
    g = G()
    cl, m, pose = ex()
    head(g, 2, "3  It works out where others are", "The state of the world model is this map. It says for every place whether someone is there.")
    a, b_ = ramp(t, .6, 1.8), ramp(t, 3.4, 4.4)
    with two(g, m, pose, cl, dict(plan=0, pins=0, human=0, other=0)) as b:
        b.map(cl, a)
        b.ground_picture(m, m["img"], pose, 1 - .90 * a, 60)
        b.heat(imagined(m, 0.0), pose, a)
        b.truth(cl, EX[1], 0.0, b_)
        b.car(pose, WHITE)
    g.rect(80, 636, 26, 18, MAG, .85 * a, r=6)
    g.text(120, 653, "where the model believes someone is, from the camera alone", 25, FG, a=a)
    g.rect(81, 682, 24, 16, None, b_, edge=WHITE, lw=2)
    g.text(120, 698, "where they really were (recorded, only drawn for you)", 25, FG, a=b_)
    g.text(120, 742, "The road and its lines are also only drawn for you. The model doesn't get a map.", 21, DIM, a=b_)
    q = ramp(t, 5.0, 5.6)
    g.rect(80, 800, 1100, 150, PANEL, q, r=10)
    g.para(110, 846, "How good is it? On the eight drives in this film it is more than 50 % sure at 80 % of the vehicles up to 50 m ahead, but only at 27 % of the people and bicycles. Three in four of the places it is that sure about have a road user within 1.5 m.", 23, 1040, FG, a=q)
    return g


def seg_e4(t, dur):
    g = G()
    cl, m, pose = ex()
    head(g, 3, "4  Three levels imagine what comes next", "One world model per level, each with its own clock. Pink: imagined from the camera. White: where they really were by then.")
    s = 6.0 * min(1.0, max(0.0, (t - 1.2) / (dur - 3.2)))
    for j, (lv, step, end) in enumerate((("O", .5, 2.0), ("T", 1.0, 6.0), ("S", 2.0, 6.0))):
        x, y, w, h = 80 + j * 600, 200, 560, 640
        now = min(math.floor(s / step + 1e-6) * step, end)
        g.rect(x, y, w, 56, PANEL)
        g.rect(x, y, w, 4, LV[lv][0])
        g.text(x + 18, y + 38, LV[lv][1], 24, LV[lv][0], True)
        g.text(x + w - 18, y + 38, "+%.1f s" % now if now else "now", 25, FG, True, "r")
        if lv != "S":
            with Bev(g, x, y + 56, w, h - 56, 10.0, .92, pose) as b:
                b.map(cl)
                f = m["occ_now"] if not now else m["occ_O"][int(now * 2) - 1] if lv == "O" else m["occ_T"][int(now) - 1]
                b.heat(belief(f), pose)
                b.trails(cl, EX[1], now)
                b.truth(cl, EX[1], now)
                b.car(pose, WHITE)
        else:
            with Bev(g, x, y + 56, w, h - 56, 7.4, .92, pose) as b:
                b.map(cl)
                xy = CELLS.reshape(20, 2, 12, 2, 2).mean((1, 3)).reshape(-1, 2)
                for q in b.px(place(pose, xy)):
                    g.rect(q[0] - 3.5, q[1] - 3.5, 7, 7, CS, .30 + .10 * now / 2, r=2)
                b.pin(pose, m["goal"][2], "S", ramp(s, 5.6, 5.95), z=17)
                b.car(pose, WHITE)
        n = int(round(end / step))
        for i in range(n):
            g.rect(x + i * (w + 6) / n, y + h + 14, (w + 6) / n - 6, 8, LV[lv][0] if (i + 1) * step <= now + 1e-6 else "#2a323d", r=3)
        g.para(x, y + h + 56, {"O": "Half-second steps for the next 2 seconds.", "T": "One-second steps up to 6 seconds: what others will do. The later, the blurrier.", "S": "A coarse map in two-second steps (dots: its places). It sets the goal at 6 seconds and says how far to get; it does not mark others."}[lv], 21, w, DIM)
    return g


def seg_e5(t, dur):
    g = G()
    cl, m, pose = ex()
    head(g, 4, "5  Goals are handed down", "The strategic level sets where to be in 6 s. The tactical level turns that into 4 s, the operative one into 2 s.")
    al = [ramp(t, .6 + 1.3 * i, 1.2 + 1.3 * i) for i in range(3)]
    camera(g, m, 80, 210, 1100, plan=0, pins=0, human=0, other=0)
    g.clip(80, 210, 1100, 368)
    for a, (i, lv) in zip(al, ((2, "S"), (1, "T"), (0, "O"))):
        cam_pin(g, m, m["goal"][i], lv, 80, 210 - TOP * 1100 / 1024, 1100 / 1024, 1100, 447, a, 20)
    g.unclip()
    with Bev(g, 1240, 210, 600, 780, 11.0, .90, pose) as b:
        b.map(cl)
        b.heat(imagined(m, 0.0), pose, .8)
        p = [m["goal"][i][:2] for i in (2, 1, 0)]
        for j in range(2):
            if al[j + 1] > 0:
                q = b.px(place(pose, np.array([p[j], p[j] + (p[j + 1] - p[j]) * al[j + 1]])))
                g.line(q, WHITE, 2, .7, [5, 6])
        for a, (i, lv) in zip(al, ((2, "S"), (1, "T"), (0, "O"))):
            b.pin(pose, m["goal"][i], lv, a, 18)
        b.car(pose, WHITE)
    for a, y, (i, lv, s) in zip(al, (650, 722, 794), ((2, "S", 6), (1, "T", 4), (0, "O", 2))):
        v = m["goal"][i]
        g.chip(80, y, LV[lv][1], 20, LV[lv][0], a=a)
        side = "straight ahead" if abs(v[1]) < .75 else "%.1f m to the %s" % (abs(v[1]), "left" if v[1] > 0 else "right")
        g.text(270, y, "in %d s: %.0f m ahead, %s, at %.0f km/h" % (s, max(v[0], 0), side, max(v[2], 0) * 3.6), 27, FG, a=a)
    goal_box(g, ramp(t, 4.4, 5.0), ramp(t, 7.0, 7.6))
    return g


def goal_box(g, a, b):
    g.rect(80, 872, 1100, 142, PANEL, a, r=10)
    g.para(104, 908, "On the eight drives the goals are 2.6 m off after 6 s, 1.2 m after 4 s and 0.4 m after 2 s. Straight on at the same speed: 9.7, 4.6 and 1.3 m. The side is right in every turn, and all 11 stops are seen.", 21, 1052, FG, 1.36, a=a)
    g.text(104, 996, "Not there yet: the final pick doesn't follow the goals. It follows danger and progress.", 21, RED, a=b)


def seg_e6(t, dur):
    """the plans, who strikes them out, and the pick"""
    g = G()
    cl, m, pose = ex()
    V = verdicts(m)
    ok = np.flatnonzero(m["score"] > -1e8)
    t1, t2, t3, t4 = 3.4, 6.6, 9.8, 12.6                                          # O speaks, T speaks, S ranks, pick
    ph = sum(t >= q for q in (t1, t2, t3, t4))
    T_ = ("6  Our planner offers %d ways to drive" % len(ok), "7  The operative level strikes out", "7  The tactical level strikes out", "7  The strategic level ranks the rest", "7  The pick")[ph]
    S_ = ("The planner proposes them from the same camera. HAct 2 never draws its own path: it chooses.", "Plans that go wrong within the next 2 seconds: off the road, a crash, too close.", "Plans that go wrong between 2 and 4 seconds, against the future it imagined.",
          "By how far each plan gets, against its belief about how far a good driver gets here.", "The plan with the best overall expectation. All three verdicts count together.")[ph]
    head(g, 5 if ph == 0 else 6, T_, S_)
    n = int(len(ok) * ramp(t, .4, 2.6))
    fo, ft = 1 - ramp(t, t1 + 1.6, t2 - .3), 1 - ramp(t, t2 + 1.6, t3 - .3)
    rk = ramp(t, t3 + .3, t3 + 1.0)
    pk = ramp(t, t4, t4 + .6)
    lo, hi = np.percentile(m["ep"][V["keep"]], [5, 95]) if V["keep"].any() else (0, 1)

    def look(i):
        if V["O"][i] and t >= t1:
            return CO, .9 * fo
        if V["T"][i] and t >= t2:
            return CT, .8 * ft
        if V["keep"][i] and rk:
            e = np.clip((m["ep"][i] - lo) / max(hi - lo, 1e-3), 0, 1)
            return CS, ((1 - rk) * .5 + rk * (.10 + .8 * e)) * (1 - .55 * pk)
        return "#c9d4e2", .5
    camera(g, m, 80, 210, 1100, plan=0, pins=0, human=0, other=0)
    g.clip(80, 210, 1100, 368)
    for i in ok[:n]:
        c, a = look(i)
        if a > .01:
            cam_line(g, m, smooth(m["cand"][i][:8], 24), 80, 210 - TOP * 1100 / 1024, 1100 / 1024, c, 1.6, a)
    if pk:
        cam_band(g, m, m["pick"], 80, 210 - TOP * 1100 / 1024, 1100 / 1024, GOLD, pk)
    g.unclip()
    with Bev(g, 1240, 210, 600, 780, 11.0, .90, pose) as b:
        b.map(cl)
        lead = 0.0 if t < t1 else 2 * ramp(t, t1 + .2, t1 + 1.6) if t < t2 else 2 + 2 * ramp(t, t2 + .2, t2 + 1.6) if t < t3 else 4 * (1 - ramp(t, t3, t3 + .6))
        b.heat(imagined(m, lead), pose, .9)
        b.truth(cl, EX[1], lead, .8)
        for i in ok[:n]:
            c, a = look(i)
            if a > .01:
                g.line(b.px(place(pose, smooth(m["cand"][i][:8], 24))), c, 1.5, a)
        if pk:
            b.plan(m, m["pick"], pose, GOLD, half=HALF, lw=2.4, a=pk)
        b.car(pose, WHITE)
        if lead > .05:
            g.chip(1256, 246, "imagined:  +%.1f s" % lead, 20, MAG)
    no, nt, nk = int(V["O"].sum()), int(V["T"].sum()), int(V["keep"].sum())
    for j, (q, v, l, c, s) in enumerate(((.4, n, "plans", FG, 0), (t1, no, "struck out by the operative level", CO, t1), (t2, nt, "struck out by the tactical level", CT, t2), (t3, nk, "left for the strategic level to rank", CS, t3), (t4, 1, "picked", GOLD, t4))):
        a = ramp(t, q, q + .5)
        y = 664 + j * 62
        g.text(200, y, "%d" % (v if not s else round(v * ramp(t, q, q + 1.0))), 42, c, True, "r", a)
        g.text(222, y - 2, l, 25, FG, a=a)
    g.text(80, 1000, "Struck out: the level gives the plan more than a 50 % chance of trouble. That line is ours for this picture; the model itself multiplies all the chances.", 16, MUTE, a=ramp(t, t1, t1 + .5))
    return g


def seg_e8(t, dur):
    g = G()
    g.text(80, 92, "What is inside, and how it learned", 46, FG, True)
    a = ramp(t, .2, .8)
    g.text(80, 190, "293 million weights drive the car", 27, DIM, a=a)
    x, w = 80, 1760
    for n, v, c in (("picture encoder (DINOv3)", 177.0, "#5d6b7e"), ("planner", 103.8, VIOLET), ("three levels", 11.7, GOLD)):
        q = w * v / 292.5 * ramp(t, .4, 1.4)
        g.rect(x, 214, max(q - 4, 2), 84, c, a)
        if n != "three levels":
            g.text(x + 20, 266, "%s, %.0f M" % (n, v), 26, "#ffffff", True, a=ramp(t, 1.2, 1.6))
        x += q
    g.text(1840, 340, "three levels, 12 M", 26, GOLD, True, "r", ramp(t, 1.2, 1.6))
    R = (("82,977 real scenes", "from 989 recorded drives in four cities. None of them is in the test."), ("What others did next", "It learned the future map from what really happened up to 6 seconds later."),
         ("Which plans fail, and when", "For every plan: off the road, a crash, too close or the wrong way, at which second."), ("How far a good driver gets", "And which plan follows the turn command."))
    for i, (h, s) in enumerate(R):
        q = ramp(t, 2.0 + .8 * i, 2.6 + .8 * i)
        x, y = 80 + (i % 2) * 890, 400 + (i // 2) * 210
        g.rect(x, y, 870, 184, PANEL, q, r=10)
        g.text(x + 30, y + 64, h, 32, FG, True, a=q)
        g.para(x + 30, y + 108, s, 24, 800, DIM, a=q)
    g.text(80, 900, "When it drives, it gets none of this: only the camera, its own motion and the turn command.", 27, FG, a=ramp(t, 5.4, 6))
    return g


def seg_how(t, dur):
    g = G()
    n = sum(len(c["m"]) for c in C)
    M = np.array([[m["s_hact"], m["s_plan"]] for c in C for m in c["m"]]).mean(0)
    g.text(120, 330, "Eight real test drives", 76, FG, True, a=ramp(t, 0, .5))
    y = g.para(124, 400, "Chosen by a rule, not by how they look: every test recording with at least 40 moments in an unbroken row (six drives, a rule from October, before this model existed), plus the longest one from Las Vegas and from Boston.", 28, 1500, DIM, a=ramp(t, .4, 1))
    y = g.para(124, y + 20, "All %d moments are shown, mistakes included. On them HAct 2 scores %.1f and the planner alone %.1f. On the whole test it is 92.1 and 85.1." % (n, *M), 28, 1500, DIM, a=ramp(t, 1.4, 2))
    y = g.para(124, y + 20, "The camera pictures are real, two per second. The car follows its recording; the plan does not steer it, and the others don't react to it.", 28, 1500, DIM, a=ramp(t, 2.8, 3.4))
    return g


def seg_r1(t, dur):
    g = G()
    g.text(80, 92, "The official test: 12,146 scenes it never saw", 46, FG, True)
    g.text(80, 136, "NAVSIM navtest, official scoring program. 136 recordings, four cities. Higher is better, 100 is the most.", 25, DIM)
    B = (("Planner alone", 85.11, VIOLET, "measured by us", 1), ("Previous version (PL)", 89.75, "#8b98a9", "measured by us", 1), ("HAct 2", 92.12, GOLD, "measured by us", 1), ("Human driver", 94.8, "#8b98a9", "published", -1), ("Best published system", 95.3, "#8b98a9", "published", 1))
    x0, w, lo = 520, 1260, 80.0
    at = lambda v: x0 + (v - lo) / 20 * w
    for v in (80, 85, 90, 95, 100):
        g.line([(at(v), 200), (at(v), 612)], WHITE if v == 95 else EDGE, 2 if v == 95 else 1, .85 if v == 95 else 1, [6, 6] if v == 95 else None)
        g.text(at(v), 644, "our goal: 95" if v == 95 else "%d" % v, 20 if v == 95 else 18, FG if v == 95 else MUTE, al="c")
    for i, (n, v, c, s, d) in enumerate(B):
        y, q = 240 + i * 82, ramp(t, .4 + .3 * i, 1.4 + .3 * i)
        g.text(x0 - 40, y + 4, n, 27, FG, i == 2, "r")
        g.text(x0 - 40, y + 27, s, 16, MUTE, al="r")
        g.line([(x0, y), (x0 + w, y)], "#1d242d", 2)
        if q > 0:
            g.c.new_path()
            g.c.arc(at(lo + (v - lo) * q), y, 15 if i == 2 else 11, 0, 7)
            g.col(c)
            g.c.fill()
            z_ = at(lo + (v - lo) * q) + 26 * d
            g.rect(z_ - (8 if d > 0 else 74), y - 18, 82, 36, BG)
            g.text(at(lo + (v - lo) * q) + 26 * d, y + 11, "%.1f" % (v if q == 1 else lo + (v - lo) * q), 32, FG if i < 3 else DIM, True, "l" if d > 0 else "r")
    q = ramp(t, 3, 3.6)
    g.para(80, 728, "HAct 2 adds +7.0 points to the planner it sits on (95 % interval +6.0 to +8.0) and +2.4 to the version before (+1.8 to +2.9).", 26, 1760, FG, a=q)
    T_ = (("", "no crash", "on the road", "keeps distance", "progress", "turn command"), ("Planner alone", "97.8", "94.1", "93.8", "79.1", "89.0"), ("HAct 2", "99.1", "98.2", "96.4", "87.5", "94.6"))
    for r, row in enumerate(T_):
        for c, v in enumerate(row):
            g.text(80 if not c else 520 + c * 220, 806 + r * 44, v, 24 if r else 20, (FG if r else DIM) if c else (GOLD if r == 2 else VIOLET), r == 2, "l" if not c else "r", ramp(t, 4, 4.6))
    g.text(80, 960, "Scores: average of two runs of the planner; one training run. Intervals: other drives could have been drawn (bootstrap over recordings).", 17, MUTE, a=q)
    g.text(80, 988, "Published: human DrivoR arXiv 2601.05083; best DriveZero arXiv 2609.06055 (trained with simulated scenes). Progress and turn command in percent of scenes or of the reference.", 17, MUTE, a=q)
    return g


def seg_r2(t, dur):
    g = G()
    g.text(80, 92, "Does it use its levels and its imagination?", 46, FG, True)
    g.text(80, 136, "Each part silenced in the finished model, on 8,424 scenes from drives it never trained on (full model 94.2).", 25, DIM)
    B = (("without the operative level", -.67, CO, "-0.96 to -0.41"), ("without the tactical level", -9.85, CT, "-10.9 to -8.8"), ("without the strategic level", -1.46, CS, "-1.8 to -1.1"), ("future replaced by the present", -4.42, MAG, "-5.2 to -3.7"), ("future of another scene", -25.02, MAG, ""))
    x0, w = 560, 900
    for i, (n, v, c, s) in enumerate(B):
        y, q = 200 + i * 72, ramp(t, .4 + .3 * i, 1.4 + .3 * i)
        g.text(x0 - 24, y + 33, n, 25, FG, al="r")
        g.rect(x0, y, max(-v / 26 * w * q, 1), 46, c)
        if q > .02:
            r = g.text(x0 - v / 26 * w * q + 14, y + 33, ("%.2f" % (v * q)).replace("-", "\u2013"), 28, FG, True)
            g.text(x0 - v / 26 * w * q + 26 + r, y + 32, s.replace("-", "\u2013"), 18, MUTE, a=ramp(q, .85, 1))
    g.text(x0, 584, "points of the score lost; in grey the 95 % interval", 18, MUTE)
    a, b = ramp(t, 3.0, 3.6), ramp(t, 5.2, 5.8)
    g.rect(80, 628, 860, 230, PANEL, a, r=10)
    g.text(110, 678, "What this shows", 28, GOOD, True, a=a)
    g.para(110, 722, "The finished model relies on all three levels and on the future it imagines. Its imagined map has 36 % less error 4 seconds ahead than assuming that nobody moves, and 39 % less at 6 seconds.", 25, 800, FG, a=a)
    g.rect(980, 628, 860, 230, PANEL, b, r=10)
    g.text(1010, 678, "What it does not show", 28, RED, True, a=b)
    g.para(1010, 722, "That imagining is needed. A smaller twin trained without it from the start was only 0.3 points behind (\u20130.04 to +0.69), which is not proof. No twin with a single level has been trained yet.", 25, 800, FG, a=b)
    return g


def seg_r3(t, dur):
    g = G()
    g.text(80, 92, "Against the human drive, in four families", 46, FG, True)
    g.text(80, 136, "HAct 2 compared with the planner alone on the official test. The largest clear differences.", 25, DIM)
    R = (("STRATEGIC", CS, "Follows the turn command more often: +5.4 and +5.8 points", "End point 0.31 to 0.32 m further from the human's"),
         ("TACTICAL", CT, "Speed manoeuvre right slightly more often: +0.2 points", "none; choice of lane or turn: no clear difference"),
         ("LONGITUDINAL", "#a9b5c4", "In a stopped queue 0.5 s more time to a collision", "Speed 0.15 m/s further off; gap to the car ahead 0.5 s shorter after 2 s; following steadily, 1.7 s less time to a collision"),
         ("LATERAL", "#a9b5c4", "none; heading: no clear difference", "0.1 m further from the human's line; turning rate and curvature slightly further off"))
    g.text(420, 206, "better", 22, GOOD, True)
    g.text(1130, 206, "worse", 22, RED, True)
    for i, (n, c, p, q) in enumerate(R):
        a, y = ramp(t, .4 + .5 * i, 1 + .5 * i), 226 + i * 116
        g.rect(80, y, 1760, 104, PANEL, a, r=8)
        g.rect(80, y, 6, 104, c, a)
        g.text(110, y + 61, n, 24, c, True, a=a)
        g.para(420, y + (45 if g.size(p, 23) > 660 else 61), p, 23, 660, FG, 1.35, a=a)
        g.para(1130, y + (45 if g.size(q, 23) > 680 else 61), q, 23, 680, FG, 1.35, a=a)
    a = ramp(t, 3.2, 3.8)
    g.text(80, 744, "Limits", 28, RED, True, a=a)
    y = 786
    for s in ("The plans never steered the car, and the other road users only replay their recording.", "The strategic level reaches 6 seconds; our definition asks for 6 to 30. No level names a manoeuvre yet, and the goals don't decide the pick.", "One training run. A second one is still being trained.", "92.1 is 2.9 points short of our goal of 95. Most of the gap to the best is progress: it drives as far as the human, others go further.",
              "It is weaker in the cities it saw less of in training: Singapore 89.7, Boston 90.6, Pittsburgh 90.9, Las Vegas 95.4."):
        g.rect(84, y - 13, 9, 9, RED, a)
        g.text(110, y, s, 24, FG, a=a)
        y += 41
    g.text(80, 1000, "Two values: the planner's two runs. Heading at the goal and the map rows of the strategic family are not measured: the stored plans hold positions only.", 17, MUTE, a=a)
    return g


def seg_end(t, dur):
    g = G()
    a = ramp(t, .1, .7) * (1 - ramp(t, dur - .6, dur))
    g.text(120, 440, "HAct 2", 84, FG, True, a=a)
    g.text(124, 505, "It imagines on three levels, then chooses. 92.1 on the official test, goal 95.", 34, FG, a=a)
    g.para(124, 580, "Next: all 57,000 simulated scenes are in training now, and a test tonight decides whether 63,000 more real moments are fetched.", 27, 1500, DIM, a=a)
    return g


def timeline():
    S = [(seg_title, 5.5, "Title"), (seg_e1, 7, "1 What it sees"), (seg_e2, 8.5, "2 On the ground"), (seg_e3, 8.5, "3 Where others are"), (seg_e4, 13, "4 Imagining on three levels"), (seg_e5, 11, "5 Goals handed down"), (seg_e6, 16.5, "6 Plans and the pick"), (seg_e8, 9.5, "Inside and training"), (seg_how, 8.5, "How the drives were chosen")]
    for ci, cl in enumerate(C):
        S.append((seg_intro(ci), 2.2, "Drive %d, %s" % (ci + 1, CITY[cl["city"]])))
        M = cl["m"]
        gain = [m["s_hact"] - m["s_plan"] for m in M]
        stop = {k for k, m in enumerate(M) if m["s_hact"] < 1 and (k == 0 or M[k - 1]["s_hact"] >= 1)}
        if max(gain) >= 5:
            stop.add(int(np.argmax(gain)))
        for k in range(len(M)):
            if k in stop:
                S.append((seg_freeze(ci, k), 5.2, None))
            S.append((seg_drive(ci, k), .5, None))
    S += [(seg_r1, 13, "The official test"), (seg_r2, 14, "Levels and imagination"), (seg_r3, 15, "Four families and limits"), (seg_end, 5, "End")]
    return S


def frame(S, at, i):
    j = int(np.searchsorted(at, i, side="right")) - 1
    f, d, _ = S[j]
    return f((i - at[j]) / FPS, d)


def rgb_of(g):
    g.sf.flush()
    return np.ndarray((H, W, 4), np.uint8, g.sf.get_data())[..., 2::-1]


if __name__ == "__main__":
    S = timeline()
    n = [round(d * FPS) for _, d, _ in S]
    at = np.concatenate([[0], np.cumsum(n)])
    c = sys.argv[1]
    if c == "plan":
        print("frames", at[-1], "= %.1f s" % (at[-1] / FPS))
        for (f, d, t), a in zip(S, at):
            if t:
                print("%d:%02d  %s" % (a / FPS // 60, a / FPS % 60, t))
        for ci, cl in enumerate(C):
            print(ci, CITY[cl["city"]], "stops:", [(k, *caption(m)[:2]) for k, m in enumerate(cl["m"]) if m["s_hact"] < 1 or m["s_hact"] - m["s_plan"] == max(q["s_hact"] - q["s_plan"] for q in cl["m"]) >= 5])
    elif c == "still":
        for a, o in zip(sys.argv[2::2], sys.argv[3::2]):
            Image.fromarray(rgb_of(frame(S, at[:-1], int(float(a) * FPS)))).save(o)
    elif c == "part":
        import av
        i, N, o = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        e = np.linspace(0, at[-1] / FPS, N + 1).round().astype(int) * FPS
        e[-1] = at[-1]
        with av.open(o, "w") as f:
            v = f.add_stream("libx264", rate=FPS, options={"crf": "17", "preset": "medium", "g": "30", "threads": "2"})
            v.width, v.height, v.pix_fmt = W, H, "yuv420p"
            v.codec_context.color_primaries = v.codec_context.color_trc = v.codec_context.colorspace = 1
            for k in range(e[i], e[i + 1]):
                q = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb_of(frame(S, at[:-1], k))), format="rgb24").reformat(format="yuv420p", dst_colorspace=1)
                q.pts = k - e[i]
                for p in v.encode(q):
                    f.mux(p)
            for p in v.encode():
                f.mux(p)
        print("DONE", i, e[i + 1] - e[i])
