"""The film of the best HAct 2 (run Tp0) driving alone: eight recorded test drives, camera and view from above, goals and beliefs of the three levels, official scores. Processor only.
film.py plan | still T OUT.png ... | part I N OUT.mp4. Helpers (drawing, geometry, view from above) come from the earlier film's vid.py, read here with its folder set to video3."""
import functools, json, math, os, sys
import numpy as np
O = "/home/nvidia/hact/video3/"
sys.path.insert(0, O)
import vid as V
from vid import G, Bev, C, W, H, FPS, BG, PANEL, EDGE, FG, DIM, MUTE, CS, CT, CO, GOLD, VIOLET, MAG, WHITE, RED, GOOD, LV, HALF, CITY, NAV, TOP, ROWS, KIND, cairo, rgb, ease, ramp, photo, cam, smooth, ribbon, place, into, pose_at, belief, sample, imagined, cam_line, legend, surf, car_box
from PIL import Image

OFFICIAL = V.D["official"]
NT = json.load(open(O + "nt.json")) if os.path.exists(O + "nt.json") else None
CX, CY, CW, CHT = 24, 72, 1232, 413                       # camera
KY, KH, KX = 499, 557, (24, 512, 892)                      # cards: strategic, tactical, operative
KW = (472, 364, 364)
BX, BY, BW, BH = 1272, 72, 624, 700                       # view from above
SX, SY, SW, SH = 1272, 788, 624, 268                      # score
LAT = ("keep the lane", "turn left", "turn right", "change left", "change right")
LON = ("stand still", "creep", "stop", "follow the car", "slow down", "speed up", "keep speed")
NEXT = ("follow the road", "turn left", "turn right", "stop")
LIGHT, LC = ("no light", "red light", "green light", "yellow light"), (MUTE, "#ef5350", "#2fbf5b", "#ffcf3f")
AT = (.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6)


@functools.lru_cache(4)
def curves(ci, k):
    m = C[ci]["m"][k]
    return [smooth(c, 36) for c in m["cand"]]


@functools.lru_cache(8)
def says(ci, k):
    """per plan: which level strikes it out (a chance above one half of leaving the road, a crash or coming too close within its own seconds)"""
    m = C[ci]["m"][k]
    p = {"O": 1 - np.prod(1 - m["haz_O"][..., :3], 1), "T": 1 - np.prod(1 - m["haz_T"][:, :4, :3], 1)}
    o = p["O"].max(-1) > .5
    t = (p["T"].max(-1) > .5) & ~o
    return {"O": o, "T": t}


@functools.lru_cache(None)
def scale(ci):
    """view from above: pixels per metre, so that every pick and goal of the drive fits"""
    far = max(max(np.abs(m["cand"][m["pick"]][:, 0]).max(), m["goal"][:, 0].max(), m["log_xy"][:12][m["log_ok"][:12], 0].max(initial=0)) for m in C[ci]["m"])
    return float(np.clip((BH * .84 - 46) / (far + 5), 5.0, 9.5))


@functools.lru_cache(2)
def ground_of(key):
    """for every second pixel of the camera pane: the place on the road it shows"""
    m = next(m for c in C for m in c["m"] if rig(m) == key)
    v, u = np.mgrid[TOP:TOP + ROWS:2, 0:1024:2].astype(float)
    a = (u - 511.5) / V.F_REF
    d = np.stack([np.sin(a), (v - 207.5) / V.F_REF, np.cos(a)], -1) @ m["R"].T
    s = (V.ROAD_Z - m["t"][2]) / np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2])
    p = m["t"][:2] + s[..., None] * d[..., :2]
    return p, (d[..., 2] < -.012) & (s > 0) & (s < 75)


def rig(m):
    return tuple(np.round(np.concatenate([m["R"].ravel(), m["t"]]), 5))


def fade_line(g, m, c, x, y, k, col, lw, a=1.0, dash=None):
    c = c[c[:, 0] > 3.4]
    cam_line(g, m, c, x, y, k, "#000000", lw + 2.6, .4 * a)
    cam_line(g, m, c, x, y, k, col, lw, a, dash)


def camera(g, m):
    x, k = CX, CW / 1024
    y = CY - TOP * k
    g.clip(CX, CY, CW, CHT)
    g.img(photo(m["img"], CW, round(416 * k)), x, y)
    p, ok = ground_of(rig(m))                                                     # where it believes road users are now, laid on the road of the picture
    q = np.clip((sample(belief(m["occ_now"]), p) - .10) / .6, 0, 1) * ok
    g.img(surf(np.dstack([np.broadcast_to(np.array(rgb(MAG)), (*q.shape, 3)), .62 * q ** .8]).astype(np.float32)), x, CY, 1024 * k, ROWS * k)
    c = smooth(m["cand"][m["pick"]], 120)                                         # the picked plan to 6 s
    c = c[c[:, 0] > 3.2] if c[-1, 0] > 5 else c
    r = ribbon(c, HALF * .92) if len(c) > 3 else None
    if r is not None:
        e = [np.column_stack(cam(m, q)[:2]) * k + (x, y) for q in r]
        pt = np.vstack([e[0], e[1][::-1]])
        gr = cairo.LinearGradient(0, pt[:, 1].max(), 0, pt[:, 1].min())
        gr.add_color_stop_rgba(0, *rgb(GOLD), .46)
        gr.add_color_stop_rgba(1, *rgb(GOLD), .30)
        g.path(pt, True)
        g.c.set_source(gr)
        g.c.fill()
        for q in e:
            g.line(q, "#000000", 5, .35)
            g.line(q, GOLD, 2.8)
    t = m["log_xy"][:12][m["log_ok"][:12]]
    if len(t) > 1:
        fade_line(g, m, smooth(t), x, y, k, WHITE, 2.6, 1.0, [9, 7])
    for i, lv in ((2, "S"), (1, "T"), (0, "O")):
        V.cam_pin(g, m, m["goal"][i], lv, x, y, k, CW, CHT)
    g.rect(CX, CY + CHT - 34, CW, 34, "#0d1015", .72)
    legend(g, CX + 14, CY + CHT - 12, (("the plan it picked, 6 s", GOLD, "band"), ("what the human drove", WHITE, "dash"), ("where it believes road users are now", MAG, "heat")), 16, 26)
    xx = CX + CW - 372
    for lv, s_ in (("S", "goal in 6 s"), ("T", "in 4 s"), ("O", "in 2 s")):
        g.fill([(xx, CY + CHT - 25), (xx + 8, CY + CHT - 17), (xx, CY + CHT - 9), (xx - 8, CY + CHT - 17)], LV[lv][0])
        xx += 14 + g.text(xx + 14, CY + CHT - 12, s_, 16, DIM) + 26
    g.unclip()
    g.rect(CX + .5, CY + .5, CW - 1, CHT - 1, None, edge=EDGE)


def title(g, j, lv, right):
    x, w = KX[j], KW[j]
    col, name = LV[lv]
    g.rect(x, KY, w, KH, PANEL, r=8)
    g.rect(x, KY, w, 4, col)
    g.text(x + 16, KY + 35, name, 20, col, True)
    g.text(x + w - 16, KY + 35, right, 15, MUTE, al="r")


def goal_text(g3, speed=True):
    side = "" if abs(g3[1]) < .75 else ", %.0f m %s" % (abs(g3[1]), "left" if g3[1] > 0 else "right")
    if 1 / (1 + math.exp(-g3[3])) > .5 and g3[2] < 1.0:
        return "stop %.0f m ahead" % max(g3[0], 0) if g3[0] > 1 else "stay stopped"
    return "%.0f m ahead%s" % (max(g3[0], 0), side) + (", %.0f km/h" % (max(g3[2], 0) * 3.6) if speed else "")


@functools.lru_cache(None)
def windows(ci):
    """the 30 s map: per moment what must fit (metres ahead and to the left), eased over the neighbouring moments so that the scale never jumps -> pixels per metre, the car's place in the pane"""
    B = []
    for k, m in enumerate(C[ci]["m"]):
        h = human30(ci, k)
        p = np.vstack([[[0, 0], [45, 0]], h] + ([m["lev"]["far_xy"]] if m["lev"] else []))
        B.append([-p[:, 0].min(), p[:, 0].max(), -p[:, 1].min(), p[:, 1].max()])
    B, n = np.array(B), len(B)
    top = np.array([B[max(0, k - 5):k + 6].max(0) for k in range(n)])
    top = np.array([top[max(0, k - 5):k + 6].mean(0) for k in range(n)])
    w, h = KW[0] - 28, KH - 226 - 72 - 14
    out = []
    for a, b, c, d in top + 4:
        q = min((w - 52) / (a + b), (h - 58) / (c + d), 3.2)
        out.append((q, 26 + a * q, 34 + d * q + max(0, (h - 58 - (c + d) * q) / 2)))
    return out


def human30(ci, k):
    F, m = C[ci]["frames"], C[ci]["m"][k]
    return into(F[m["frame"]]["ego"], np.array([f["ego"][:2] for f in F[m["frame"]:m["frame"] + 61]]))


def strategic(g, ci, k):
    cl, m, x, y = C[ci], C[ci]["m"][k], KX[0], KY
    title(g, 0, "S", "steps of 2 s")
    g.text(x + 16, y + 66, "Goal: where the car should be in 6 s", 16, DIM)
    g.text(x + 16, y + 96, goal_text(m["goal"][2]), 24, FG, True)
    g.text(x + 16, y + 130, "How far a good drive gets in 4 s (its belief)", 16, DIM)
    p, bx, by, bw, bh = m["p_ref"], x + 16, y + 194, 330, 48
    top = max(p.max(), .12)
    for i in range(40):
        q = p[i] / top * bh
        if q > .7:
            g.rect(bx + i * bw / 40 + 1, by - q, bw / 40 - 2, q, CS)
    g.line([(bx, by), (bx + bw, by)], EDGE, 1.2)
    for t in (0, 20, 40, 60, 80):
        g.text(bx + t / 80 * bw, by + 17, "%d" % t + (" m" if t == 80 else ""), 13, MUTE, al="l" if t == 0 else "r" if t == 80 else "c")
    q = min(m["prog"][m["pick"]], 80) / 80 * bw
    g.line([(bx + q, by + 2), (bx + q, by - bh - 4)], GOLD, 2.5)
    g.text(x + KW[0] - 16, by - 18, "%.0f %%" % (100 * m["ep"][m["pick"]]), 26, GOLD, True, "r")
    g.text(x + KW[0] - 16, by + 2, "picked plan", 14, MUTE, al="r")
    y0 = y + 226
    g.rect(x + 1, y0, KW[0] - 2, KH - 227, "#10151c")
    g.text(x + 16, y0 + 25, "The way ahead, 6 to 30 s", 16, FG, True)
    g.text(x + KW[0] - 16, y0 + 25, "from the sister model Jf0", 14, MUTE, al="r")
    L = m["lev"]
    if L:
        n = int(L["next"].argmax())
        w = g.text(x + 16, y0 + 58, "Next: " + NEXT[n] + ("" if n == 0 else " in %.0f s, %.0f m" % (max(L["next_t"], 0), max(L["next_m"], 0))), 21, FG, True)
        g.text(x + 16 + w + 10, y0 + 58, "%.0f %%" % (100 * L["next"][n]), 16, DIM)
        i = int(L["light"].argmax())
        t = LIGHT[i] + ("" if i == 0 else ", %.0f m" % max(L["light_m"], 0))
        r = x + KW[0] - 16
        w = g.text(r, y0 + 58, t, 16, FG if i else MUTE, i > 0, "r")
        g.c.new_path()
        g.c.arc(r - w - 14, y0 + 52.5, 6.5, 0, 7)
        g.col(LC[i], 1 if i else .5)
        g.c.fill()
    pose = np.array(cl["frames"][m["frame"]]["ego"])
    mx, my, mw, mh = x + 14, y0 + 72, KW[0] - 28, KH - 226 - 72 - 14
    L_, px_, py_ = windows(ci)[k]
    with Bev(g, mx, my, mw, mh, L_, .5, (pose[0], pose[1], pose[2] + math.pi / 2)) as b:
        b.cx, b.cy = mx + px_, my + py_
        b.map(cl, .95)
        h = human30(ci, k)
        g.line(b.px(place(pose, h)), WHITE, 2.2, .95, [6, 5])
        if L:
            f = np.vstack([[0, 0], m["goal"][2][:2], L["far_xy"]])
            g.line(b.px(place(pose, f)), CS, 2.2, .8)
            for j, (p_, s_, t_) in enumerate(zip(L["far_xy"], L["far_s"], (10, 15, 20, 30))):
                c = b.px(place(pose, p_))
                g.c.new_path()
                g.c.arc(c[0], c[1], min(1.62 * math.exp(s_) * 10 * t_ * b.k, 400), 0, 7)      # its own doubt: the mean distance it expects to be off
                g.col(CS, .10)
                g.c.fill_preserve()
                g.col(CS, .45)
                g.c.set_line_width(1.1)
                g.c.stroke()
            for j, (p_, t_) in enumerate(zip(L["far_xy"], (10, 15, 20, 30))):
                c = b.px(place(pose, p_))
                g.c.new_path()
                g.c.arc(c[0], c[1], 5, 0, 7)
                g.col(CS)
                g.c.fill_preserve()
                g.col(WHITE)
                g.c.set_line_width(1.4)
                g.c.stroke()
                if t_ != 15:
                    g.text(min(c[0], mx + mw - 24), c[1] - 11, "%d s" % t_, 14, FG, True, "c", halo=True)
        b.car(pose, WHITE)
        g.c.new_path()
        g.c.arc(b.cx, b.cy, 4.5, 0, 7)
        g.col(WHITE)
        g.c.fill()
    u = 50 if L_ > 1.1 else 100
    g.line([(mx + mw - 14 - u * L_, my + mh - 12), (mx + mw - 14, my + mh - 12)], DIM, 2)
    g.text(mx + mw - 14 - u * L_ / 2, my + mh - 18, "%d m" % u, 13, DIM, al="c")


def mini(g, cl, k, lead, x, y, w, h):
    m = cl["m"][k]
    pose = np.array(cl["frames"][m["frame"]]["ego"])
    far = max(m["cand"][m["pick"]][int(lead * 2) - 1][0], 12)
    with Bev(g, x, y, w, h, float(np.clip((h * .9 - 40) / (far + 8), 4.2, 12.0)), .92, pose) as b:
        b.map(cl, .95)
        b.heat(imagined(m, lead), pose)
        b.truth(cl, k, lead)
        c = smooth(m["cand"][m["pick"]], 240)
        j = int(lead * 2) - 1
        p, q = m["cand"][m["pick"]][j], m["cand"][m["pick"]][j - 1]
        a = math.atan2(*(p - q)[::-1]) if np.hypot(*(p - q)) > .15 else 0.0
        g.line(b.px(place(pose, c[: max(2, int(len(c) * (j + 1) / 12))])), GOLD, 2, .85)
        b.car(np.array([*place(pose, p), pose[2] + a]), GOLD)
    g.chip(x + 6, y + 22, "imagined, in %d s" % lead, 13, "#0d1015", FG, pad=6, a=.85)


def bars(g, x, y, w, p, col):
    for i in range(4):
        q = y + i * 38
        g.text(x, q, KIND[i], 15, DIM)
        g.text(x + w, q, "%.0f %%" % (100 * p[i]) if p[i] >= .01 else "< 1 %", 15, FG if p[i] < .2 else RED, p[i] >= .2, "r")
        g.rect(x, q + 6, w, 5, "#232b35", r=2.5)
        if p[i] > .012:
            g.rect(x, q + 6, max(5, w * p[i]), 5, col if p[i] < .2 else RED, r=2.5)


def lower(g, ci, k, j, lv, lead):
    cl, m, x, y, w = C[ci], C[ci]["m"][k], KX[j], KY, KW[j]
    title(g, j, lv, {"T": "steps of 1 s", "O": "steps of 0.5 s"}[lv])
    g.text(x + 16, y + 66, "Goal: where the car should be in %d s" % lead, 16, DIM)
    g.text(x + 16, y + 96, goal_text(m["goal"][1 if lv == "T" else 0]), 21, FG, True)
    mini(g, cl, k, lead, x + 14, y + 114, 152, KH - 128)
    r, rw = x + 182, w - 198
    if lv == "T":
        g.text(r, y + 132, "Manoeuvre, 2 to 6 s", 16, FG, True)
        if m["lev"]:
            for i, (n, p) in enumerate(((LAT, m["lev"]["lat"]), (LON, m["lev"]["lon"]))):
                q = int(p.argmax())
                yy = y + 142 + i * 34
                g.rect(r, yy, rw, 28, "#2a1d15", r=5, edge=CT)
                g.text(r + 9, yy + 20, n[q], 16, FG, True)
                g.text(r + rw - 8, yy + 19, "%.0f %%" % (100 * p[q]), 14, DIM, al="r")
        g.text(r, y + 228, "from the sister model Jf0", 13, MUTE)
    else:
        g.text(r, y + 132, "Speed, km/h", 16, FG, True)
        v = np.concatenate([[m["v0"]], np.hypot(*np.diff(np.vstack([[0, 0], m["cand"][m["pick"]]]), axis=0).T) / .5]) * 3.6
        ok = m["log_ok"][:12]
        hu = np.concatenate([[m["v0"]], np.hypot(*np.diff(np.vstack([[0, 0], m["log_xy"][:12]]), axis=0).T) / .5]) * 3.6
        hu = hu[: 1 + (len(ok) if ok.all() else int(np.argmin(ok)))]
        top = max(20, math.ceil(max(max(q["v0"] for q in cl["m"]) * 3.6 + 8, v.max(), hu.max()) / 20) * 20)
        gx, gy, gw, gh = r + 24, y + 214, rw - 30, 66
        for s in (0, top):
            g.line([(gx, gy - s / top * gh), (gx + gw, gy - s / top * gh)], EDGE, 1)
            g.text(gx - 5, gy - s / top * gh + 5, "%d" % s, 13, MUTE, al="r")
        pt = lambda a: [(gx + (i if i < 1 else i - .5) / 11.5 * gw, gy - min(q, top) / top * gh) for i, q in enumerate(a)]
        g.line(pt(hu), WHITE, 1.8, .9, [5, 4])
        g.line(pt(v), GOLD, 2.6)
        for s in (0, 2, 4, 6):
            g.text(gx + s / 6 * gw, gy + 16, "%d" % s + (" s" if s == 6 else ""), 13, MUTE, al="c")
    S_ = says(ci, k)
    g.line([(r, y + 246), (r + rw, y + 246)], EDGE, 1)
    q = g.text(r, y + 290, "%d" % S_[lv].sum(), 36, LV[lv][0], True)
    g.text(r + q + 8, y + 277, "of 298 plans", 15, DIM)
    g.text(r + q + 8, y + 294, "struck out", 15, DIM)
    g.text(r, y + 330, "Danger, picked plan", 15, FG, True)
    z = m["haz_O"][m["pick"]] if lv == "O" else m["haz_T"][m["pick"]][:4]
    bars(g, r, y + 356, rw, 1 - np.prod(1 - z, 0), LV[lv][0])
    g.text(r, y + 520, "within %s" % ("0 to 2 s" if lv == "O" else "2 to 4 s"), 14, MUTE)


def score(g, ci, k):
    cl = C[ci]
    m, x, y = cl["m"][k], SX, SY
    g.rect(x, y, SW, SH, PANEL, r=8)
    g.text(x + 18, y + 33, "Official score of this moment, 0 to 100", 17, DIM)
    for j, (t, v, c) in enumerate((("HAct 2, alone", m["s_hact"], GOLD), ("outside planner", m["s_plan"], VIOLET))):
        q = x + 18 + j * 200
        g.text(q, y + 88, "%.0f" % v if v == v else "..", 46, c if not v < 1 else RED, True)
        g.text(q, y + 112, t, 16, DIM)
    for j, (t, v) in enumerate(zip(("no crash", "on the road", "keeps distance", "right direction"), (m["t_hact"][0], m["t_hact"][1], m["t_hact"][2], m["dir_hact"]))):
        q, r, good = x + 436, y + 40 + j * 25, v > .99
        g.line([(q, r - 5), (q + 4, r - 1), (q + 11, r - 10)] if good else [(q, r - 10), (q + 10, r)], GOOD if good else RED, 2.6)
        if not good:
            g.line([(q + 10, r - 10), (q, r)], RED, 2.6)
        g.text(q + 21, r, t, 16, FG if good else RED)
    a, b, w, z = x + 54, y + 240, SW - 74, 92
    for v in (0, 50, 100):
        g.line([(a, b - v / 100 * z), (a + w, b - v / 100 * z)], EDGE, 1)
        g.text(a - 8, b - v / 100 * z + 5, "%d" % v, 13, MUTE, al="r")
    M = cl["m"]
    d = w / len(M)
    for key, c, lw in (("s_plan", VIOLET, 2.0), ("s_hact", GOLD, 2.8)):
        if M[0][key] != M[0][key]:
            continue
        for part, al in ((M[: k + 1], 1.0), (M, .22)):
            pt = []
            for i, q in enumerate(part):
                pt += [(a + i * d, b - q[key] / 100 * z), (a + (i + 1) * d, b - q[key] / 100 * z)]
            g.line(pt, c, lw, al)
    g.line([(a + (k + 1) * d, b + 4), (a + (k + 1) * d, b - z - 4)], WHITE, 1.4, .8)


def header(g, ci, k):
    cl, m = C[ci], C[ci]["m"][k]
    w = g.text(24, 45, "HAct 2, driving alone", 27, FG, True)
    g.text(24 + w + 18, 45, "recorded test drive %d of %d, %s" % (ci + 1, len(C), CITY[cl["city"]]), 20, DIM)
    x = 1256
    for t, v in (("speed", "%.0f km/h" % (m["v0"] * 3.6)), ("turn command", NAV[m["cmd"]]), ("time", "%.1f s" % (cl["frames"][m["frame"]]["t"] - cl["frames"][cl["m"][0]["frame"]]["t"]))):
        w = g.text(x, 45, v, 20, FG, True, "r")
        w += 8 + g.text(x - w - 8, 45, t, 16, MUTE, al="r")
        x -= w + 26
    g.text(1896, 45, "The car follows its recording; the plan doesn't steer it.", 17, MUTE, al="r")


@functools.lru_cache(3)
def static(ci, k):
    g = G()
    header(g, ci, k)
    camera(g, C[ci]["m"][k])
    strategic(g, ci, k)
    lower(g, ci, k, 1, "T", 4)
    lower(g, ci, k, 2, "O", 2)
    score(g, ci, k)
    return g.sf


def above(g, ci, k, tau, sweep=None):
    """tau: seconds since moment k (the recording runs on); sweep: seconds the model looks ahead while the recording stands"""
    cl, m = C[ci], C[ci]["m"][k]
    pose = np.array(cl["frames"][m["frame"]]["ego"])
    lead = tau if sweep is None else sweep
    ego = pose_at(cl, k, tau)
    with Bev(g, BX, BY, BW, BH, scale(ci), .84, ego) as b:
        b.map(cl)
        b.heat(imagined(m, lead), pose)
        if sweep is None:
            S_ = says(ci, k)
            for i, c in enumerate(curves(ci, k)):
                col, q = (CO, .42) if S_["O"][i] else (CT, .45) if S_["T"][i] else ("#a9b6c6", .42)
                g.line(b.px(place(pose, c)), col, 1.0, q)
        b.truth(cl, k, lead)
        t = m["log_xy"][:12][m["log_ok"][:12]]
        if len(t) > 1:
            g.line(b.px(place(pose, smooth(t))), WHITE, 2.2, .95, [7, 6])
        if np.abs(m["cand"][m["pick"]][:8] - m["pl"][:8]).max() > .6:
            g.line(b.px(place(pose, smooth(m["pl"]))), VIOLET, 2.6, .95)
        c = smooth(m["cand"][m["pick"]], 90)
        r = ribbon(c, HALF)
        if r is not None:
            l, q = (b.px(place(pose, e)) for e in r)
            g.fill(np.vstack([l, q[::-1]]), GOLD, .30)
            g.line(l, GOLD, 2.2)
            g.line(q, GOLD, 2.2)
        for i, lv in ((2, "S"), (1, "T"), (0, "O")):
            b.pin(pose, m["goal"][i], lv)
        if sweep is None:
            b.car(ego, WHITE)
        else:
            for w, c in ((m["pl"], VIOLET), (m["cand"][m["pick"]], GOLD)):
                p = np.vstack([[0, 0], w])
                j = min(int(sweep / .5), 11)
                a = sweep / .5 - j
                d = p[j + 1] - p[j]
                h = math.atan2(d[1], d[0]) if np.hypot(*d) > .15 else 0.0
                b.car(np.array([*place(pose, p[j] + a * d), pose[2] + h]), c)
    g.rect(BX + 1, BY + BH - 80, BW - 2, 79, "#0d1015", .82)
    legend(g, BX + 14, BY + BH - 57, (("picked plan", GOLD, "band"), ("human", WHITE, "dash"), ("outside planner", VIOLET, "line"), ("road user, true place", WHITE, "box")), 15, 18)
    legend(g, BX + 14, BY + BH - 35, (("its other plans", "#a9b6c6", "line"), ("struck out by T", CT, "line"), ("struck out by O", CO, "line")), 15, 18)
    legend(g, BX + 14, BY + BH - 13, (("where it believes road users are", MAG, "heat"),), 15, 18)
    if sweep is None:
        g.chip(BX + 14, BY + 32, "seen from above, 298 plans of its own", 17, "#0d1015", FG, a=.85)
    else:
        g.chip(BX + 14, BY + 36, "imagined:  +%.1f s" % sweep, 24, MAG)


def reason(t, d=1.0):
    n = (["leaves the road"] if t[1] < .5 else []) + (["causes a crash"] if t[0] < .75 else []) + (["comes too close to someone"] if t[2] < .5 else [])
    return " and ".join(n)


def caption(m):
    a, b = reason(m["t_hact"]), reason(m["t_plan"])
    if m["s_hact"] < 1:
        return "HAct 2 fails here", "Its plan " + (a or "scores 0") + ". Score 0; the outside planner gets %.0f." % m["s_plan"], RED
    if m["s_plan"] < 1 and b:
        return "HAct 2 avoids a mistake", "The outside planner " + b + " (score %.0f). HAct 2's own plan gets %.0f." % (m["s_plan"], m["s_hact"]), GOLD
    if m["s_hact"] < m["s_plan"]:
        return "HAct 2 does worse", "Its own plan scores %.0f, the outside planner's %.0f%s." % (m["s_hact"], m["s_plan"], ": too careful, too slow" if m["ep"][m["pick"]] < .8 and not a else ". It " + a if a else ""), RED
    return "HAct 2 does better", "Its own plan scores %.0f, the outside planner's %.0f." % (m["s_hact"], m["s_plan"]), GOLD


def seg_drive(ci, k):
    def f(t, dur):
        g = G(bg=None)
        a = ease(t / .12) if k else 1.0
        if a < 1:
            g.img(static(ci, k - 1), 0, 0)
        g.img(static(ci, k), 0, 0, a=a)
        above(g, ci, k, min(t, .5))
        return g
    return f


def seg_freeze(ci, k):
    def f(t, dur):
        g = G(bg=None)
        g.img(static(ci, k), 0, 0)
        above(g, ci, k, 0.0, sweep=6.0 * min(1.0, max(0.0, (t - .8) / (dur - 2.0))))
        h, s, c = caption(C[ci]["m"][k])
        a = ramp(t, 0, .3) * (1 - ramp(t, dur - .25, dur))
        g.rect(CX, CY, CW, 100, "#0d1015", .90 * a)
        g.rect(CX, CY, 6, 100, c, a)
        g.text(CX + 28, CY + 43, h, 29, c, True, a=a)
        g.text(CX + 28, CY + 79, s, 22, FG, a=a)
        return g
    return f


def seg_intro(ci):
    def f(t, dur):
        g = G(bg=None)
        g.img(static(ci, 0), 0, 0)
        above(g, ci, 0, 0.0)
        a = 1 - ramp(t, dur - .4, dur)
        g.rect(0, 0, W, H, BG, .80 * a)
        cl = C[ci]
        F = cl["frames"]
        s = F[cl["m"][-1]["frame"]]["t"] - F[cl["m"][0]["frame"]]["t"]
        g.text(W / 2, 460, "Drive %d of %d" % (ci + 1, len(C)), 30, GOLD, True, "c", a)
        g.text(W / 2, 545, CITY[cl["city"]], 72, FG, True, "c", a)
        g.text(W / 2, 604, "%.0f seconds at real speed" % s, 26, DIM, al="c", a=a)
        return g
    return f


def seg_title(t, dur):
    g = G()
    g.img(photo(C[6]["m"][3]["img"], 2160, 878), -120, -78 - 4 * t, a=.42)
    gr = cairo.LinearGradient(0, 60, 0, 800)
    gr.add_color_stop_rgba(0, *rgb(BG), .15)
    gr.add_color_stop_rgba(.94, *rgb(BG), 1)
    gr.add_color_stop_rgba(1, *rgb(BG), 1)
    g.c.set_source(gr)
    g.c.paint()
    g.text(120, 560, "HAct 2 drives alone", 104, FG, True, a=ramp(t, .2, .9))
    g.text(124, 628, "One camera view, its own plans, no outside planner and no map", 40, FG, a=ramp(t, .6, 1.3))
    for i, lv in enumerate("STO"):
        q = ramp(t, 1.0 + .2 * i, 1.6 + .2 * i)
        g.rect(124 + i * 400, 688, 370, 5, LV[lv][0], q)
        g.text(124 + i * 400, 730, LV[lv][1].capitalize(), 26, LV[lv][0], True, a=q)
        g.text(124 + i * 400, 762, ("the way ahead", "what others will do, the manoeuvre", "the next two seconds")[i], 21, DIM, a=q)
    g.text(124, 896, "Best trained version, Tp0, on eight recorded test drives in four cities", 25, DIM, a=ramp(t, 1.8, 2.4))
    g.text(124, 934, "TanitAD, 29 December 2026", 21, MUTE, a=ramp(t, 1.8, 2.4))
    return g


EX = tuple(int(v) for v in os.environ.get("EX", "6,14").split(","))
READ = (((CX, CY, CW, CHT), (CX, KY + 30, CW), "What it sees", "One picture now and one from half a second ago, 120 degrees wide. The gold band is the plan it picked. The three markers are the goals its levels set. Pink on the road: where it believes other road users are."),
        ((BX, BY, BW, BH), (CX, CY + 150, CW), "Its plans, seen from above", "298 plans of its own: half of them lead through its goals, half are shapes people drove. Green ones were struck out by the operative level, orange ones by the tactical level. The map and the white boxes are for you; the model doesn't get them."),
        ((KX[0], KY, KW[0], KH), (CX, CY + 60, CW), "Strategic: where to, and how far", "On top the goal in 6 seconds and how far a good drive should get. Below, the way ahead up to 30 seconds, what comes next and the traffic light. These come from the sister model Jf0. They don't steer the pick."),
        ((KX[1], KY, KW[1], KH), (CX, CY + 60, CW), "Tactical: what others will do, which manoeuvre", "Its goal in 4 seconds, the scene it imagines for that moment, and the danger it sees from 2 to 4 seconds. The name of the manoeuvre comes from Jf0."),
        ((KX[2], KY, KW[2], KH), (CX, CY + 60, CW), "Operative: the next two seconds", "Its goal in 2 seconds, the planned speed in gold against the human's in white, the imagined scene and the danger up to 2 seconds."),
        ((SX, SY, SW, SH), (CX, CY + 60, CW), "How good was it?", "The official scoring program judges every pick: no crash, on the road, enough distance, progress, comfort. In violet the outside planner, for comparison."))


def seg_read(i):
    box, at, h, s = READ[i]

    def f(t, dur):
        g = G(bg=None)
        g.img(static(*EX), 0, 0)
        above(g, *EX, 0.0)
        a = (ramp(t, 0, .35) if i == 0 else 1.0) * (1 - ramp(t, dur - .35, dur) if i == len(READ) - 1 else 1.0)
        x, y, w, h_ = box
        for q in ((0, 0, W, y - 5), (0, y + h_ + 5, W, H - y - h_ - 5), (0, y - 5, x - 5, h_ + 10), (x + w + 5, y - 5, W - x - w - 5, h_ + 10)):
            if q[2] > 0 and q[3] > 0:
                g.rect(*q, BG, .80 * a)
        g.rect(x - 4, y - 4, w + 8, h_ + 8, None, a, r=9, edge=GOLD, lw=3)
        b = ramp(t, .1, .5) * a
        X, Y, w_ = at
        g.rect(X, Y, w_, 236, "#1b222c", .97 * b, r=10)
        g.text(X + 34, Y + 58, h, 36, FG, True, a=b)
        g.para(X + 34, Y + 106, s, 26, w_ - 68, "#d5dce5", a=b)
        g.text(X + w_ - 26, Y + 46, "%d / %d" % (i + 1, len(READ)), 18, MUTE, al="r", a=b)
        return g
    return f


def seg_table(t, dur):
    g = G()
    M = [m for c in C for m in c["m"]]
    g.text(80, 96, "The eight drives in numbers", 46, FG, True)
    g.text(80, 140, "Every recorded test moment of them, %d in all. The drives were chosen on 27 December, before this version was trained." % len(M), 24, DIM)
    X = (80, 760, 1040, 1330, 1620, 1840)
    for x, s in zip(X, ("drive", "moments", "HAct 2, alone", "outside planner", "zeros, HAct 2", "planner")):
        g.text(x, 208, s, 20, MUTE, al="l" if x == 80 else "r")
    rows = [("%d  %s" % (i + 1, CITY[c["city"]]), c["m"]) for i, c in enumerate(C)] + [("all eight", M)]
    for i, (n, q) in enumerate(rows):
        a, y, last = ramp(t, .2 + .12 * i, .7 + .12 * i), 262 + i * 56 + (14 if i == len(rows) - 1 else 0), i == len(rows) - 1
        g.line([(80, y - 37), (1840, y - 37)], WHITE if last else EDGE, 1.4 if last else 1, a)
        p, r = np.mean([m["s_hact"] for m in q]), np.mean([m["s_plan"] for m in q])
        for x, s, c in zip(X, (n, "%d" % len(q), "%.1f" % p, "%.1f" % r, "%d" % sum(m["s_hact"] < 1 for m in q), "%d" % sum(m["s_plan"] < 1 for m in q)), (FG, DIM, GOLD, VIOLET, FG, DIM)):
            g.text(x, y, s, 27, c, last or x == 1040, "l" if x == 80 else "r", a)
    a = ramp(t, 1.8, 2.4)
    if NT:
        g.rect(80, 838, 1760, 148, PANEL, a, r=10)
        g.text(112, 886, "The whole official test, navtest, 12,146 scenes", 25, FG, True, a=a)
        for j, (s, v, c) in enumerate((("HAct 2, alone", NT["P"], GOLD), ("with the outside planner's plans", NT["B"], FG), ("outside planner", "85.1", VIOLET), ("best published", "95.3", DIM), ("our goal", "95", DIM))):
            x = 112 + (0, 300, 720, 1040, 1330)[j]
            g.text(x, 940, v, 38, c, True, a=a)
            g.text(x, 968, s, 18, DIM, a=a)
    else:
        g.rect(80, 812, 1760, 168, PANEL, a, r=10)
        g.text(112, 860, "The whole official test, navtest, 12,146 scenes", 25, FG, True, a=a)
        for x, s, v, c in ((112, "this version, alone", "being measured tonight", GOLD), (640, "its predecessor Tf0, alone", "93.1", FG), (1010, "outside planner", "85.1", VIOLET), (1290, "best published", "95.3", DIM), (1560, "our goal", "95", DIM)):
            g.text(x, 916, v, 38 if len(v) < 6 else 30, c, True, a=a)
            g.text(x, 948, s, 18, DIM, a=a)
    g.text(80, 1034, "Official NAVSIM v1.1 score, average over the moments. Zeros: moments with score 0, after a crash or leaving the road. Eight drives are an example, not a measurement; the whole test is.", 17, MUTE, a=a)
    return g


def seg_limits(t, dur):
    g = G()
    g.text(80, 110, "What this film does not show", 46, FG, True)
    L = ("The car follows its recording. The plan never steers it, and other road users don't react to it.",
         "The named manoeuvre and the view to 30 seconds come from the sister model Jf0. The driver itself, Tp0, has no such output yet.",
         "Jf0 has not recognised a single lane change: 0 of 94 on held-back scenes.",
         "HAct 2 keeps less room to a braking car ahead than its predecessor, 0.56 m less on average.",
         "It sees only to the front, 120 degrees. The run with six cameras is next.")
    for i, s in enumerate(L):
        a, y = ramp(t, .3 + .5 * i, .9 + .5 * i), 220 + i * 118
        g.rect(80, y, 1760, 98, PANEL, a, r=8)
        g.rect(80, y, 6, 98, RED if i in (0, 1) else CT, a)
        g.para(122, y + (59 if g.size(s, 28) < 1680 else 42), s, 28, 1680, FG, 1.35, a=a)
    g.text(80, 900, "Each stop in the film follows a fixed rule: the start of every failure, and the largest gain and the largest loss of each drive if they are 5 points or more.", 21, DIM, a=ramp(t, 3, 3.6))
    return g


@functools.lru_cache(1)
def timeline():
    S = [(seg_title, 5.0, "Title")] + [(seg_read(i), 7.0 if i < 3 else 6.0, "How to read it" if i == 0 else None) for i in range(len(READ))]
    for ci, cl in enumerate(C):
        M = cl["m"]
        S.append((seg_intro(ci), 2.0, "Drive %d, %s" % (ci + 1, CITY[cl["city"]])))
        gain = [m["s_hact"] - m["s_plan"] for m in M]
        stop = {k for k, m in enumerate(M) if m["s_hact"] < 1 and (k == 0 or M[k - 1]["s_hact"] >= 1)}
        if max(gain) >= 5:
            stop.add(int(np.argmax(gain)))
        if min(gain) <= -5:
            stop.add(int(np.argmin(gain)))
        for k in range(len(M)):
            if k in stop:
                S.append((seg_freeze(ci, k), 5.2, None))
            S.append((seg_drive(ci, k), .5, None))
    return S + [(seg_table, 11.0, "The numbers"), (seg_limits, 10.0, "Limits")]


V.timeline = timeline
frame, rgb_of = V.frame, V.rgb_of
if __name__ == "__main__":
    S = timeline()
    n = [round(d * FPS) for _, d, _ in S]
    at = np.concatenate([[0], np.cumsum(n)])
    c = sys.argv[1]
    if c == "plan":
        print("frames", at[-1], "= %.1f s" % (at[-1] / FPS), "| official scores", OFFICIAL, "| navtest", NT)
        for (f, d, t), a in zip(S, at):
            if t:
                print("%d:%02d  %s" % (a / FPS // 60, a / FPS % 60, t))
    elif c == "at":                                                               # still of a drive's moment: at CLIP K OUT.png [freeze]
        ci, k = int(sys.argv[2]), int(sys.argv[3])
        g = seg_freeze(ci, k)(3.0, 6.0) if len(sys.argv) > 5 else seg_drive(ci, k)(.25, .5)
        Image.fromarray(rgb_of(g)).save(sys.argv[4])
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
