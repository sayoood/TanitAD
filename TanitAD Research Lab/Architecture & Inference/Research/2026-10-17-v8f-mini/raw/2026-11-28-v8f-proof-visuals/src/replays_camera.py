"""replays_camera.py -- the same four eval-141 windows as replays.py, with the logged CAMERA frames (front wide, 640x256) beside the numbers.
PRIVATE: contains raw camera frames (from D:/tanitad/data/eval141-256rb/<clip>.v2ep.pt on box 2, copied to visuals/_cam). Never goes into the git repo or a public place.
Frame map: cache step s = raw frame 2 s (HEADWAY_DEFS D2); window frame k -> raw frame 2 (ws + k)."""
import json, sys, os, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replays as RP
from replays import *
import torch
from PIL import Image

CAM = f"{OUT}/_cam"


class Cam:
    def __init__(self, J_, ci):
        self.d = torch.load(f"{CAM}/{J_['clip'][ci]}.v2ep.pt", map_location="cpu", weights_only=False)
        L = self.d["jpeg_len"].numpy(); self.off = np.r_[0, np.cumsum(L)]; self.b = self.d["jpeg_buf"].numpy().tobytes(); self.cache = {}
        assert str(self.d["clip_id"]) == str(J_["clip"][ci])

    def frame(self, i):
        i = int(min(max(i, 0), len(self.off) - 2))
        if i not in self.cache:
            self.cache = {k: v for k, v in self.cache.items() if abs(k - i) < 6}
            self.cache[i] = np.asarray(Image.open(io.BytesIO(self.b[self.off[i]:self.off[i + 1]])).convert("RGB"))
        return self.cache[i]


def scene_cam(ax, fig, t, R, idx, total, cam):
    sel = R["sel"]; n = R["n_s"]; tmax = n * DT
    ts = min(max((t - 1.0) * SPEED, 0.0), tmax)
    kind = "largest gain in minimum gap" if sel["kind"] == "best" else "COUNTER-EXAMPLE: the rule arm ends closer"
    T(ax, 4, 67.8, f"Replay {idx} of {total} (camera)  ·  eval-141 episode {sel['eid']}, window start step {sel['ws']}", size=22, weight="bold")
    T(ax, 4, 63.6, f"Rule written first: {kind} (min gap {R['ma']['min_gm']:.1f} m → {R['mb']['min_gm']:.1f} m).  Slowed to {int(SPEED*100)} %.", size=13, color=ORANGE if sel["kind"] == "counter" else INK2)
    raw = 2 * R["key"][1] + int(round(ts / 0.1))
    ax.imshow(cam.frame(raw), extent=(4, 76, 33, 61.8), aspect="auto", zorder=1, interpolation="bilinear")
    gma, gmb = interp(R["ma"]["gm"], ts, n), interp(R["mb"]["gm"], ts, n)
    ua = gma < 2 or (interp(R["ma"]["tau_m"], ts, n) < 1 and ts >= DT); ub = gmb < 2 or (interp(R["mb"]["tau_m"], ts, n) < 1 and ts >= DT)
    ax.add_patch(Rectangle((4, 33), 72, 28.8, fc="none", ec=RED if (ua or ub) else GRID, lw=4 if (ua or ub) else 1.2, zorder=3))
    T(ax, 5, 60.0, "logged front camera (what the recording shows; the model's own path differs)", size=10, color="white", weight="bold", zorder=4, bbox=dict(fc="#00000066", ec="none", pad=2))
    # HUD cards
    def card(y, col, name, gm, u, bad_txt):
        ax.add_patch(Rectangle((80, y), 44, 12.5, fc="#f3f2ee", ec=RED if u else GRID, lw=3 if u else 1.2, zorder=2))
        T(ax, 82, y + 10.2, name, size=13, color=col, weight="bold")
        T(ax, 82, y + 4.6, f"gap {gm:5.1f} m", size=24, color=RED if u else INK, weight="bold")
        T(ax, 122, y + 4.6, "CONTACT" if gm <= 0 else ("too close" if u else "ok"), size=15, color=RED if u else AQUA, weight="bold", ha="right")
    card(48.5, BLUE, "rule checks every 5th step", gma, ua, "")
    card(33.5, ORANGE, "rule checks every step", gmb, ub, "")
    kk = max(int(min(ts / DT, n)), 1)
    c_lab = R["cm"]["a"][kk]
    if RP.HEAD is None: T(ax, 80, 29.2, f"label closing speed: {c_lab:+.1f} m/s", size=12.5, color=INK2, weight="bold")
    if RP.HEAD is not None:
        h = RP.HEAD.get((R["ci"], R["key"][1] + kk))
        if h is not None:
            T(ax, 80, 30.0, "gap closing rate (negative = shrinking), logged:", size=11.5, color=INK2, weight="bold")
            T(ax, 80, 27.0, (f"label {h[1]:+.1f} m/s" if np.isfinite(h[1]) else "label: no valid lead run") + f"   ·   camera-only head {h[0]:+.1f} m/s", size=12.5, color=INK, weight="bold")
            T(ax, 80, 24.4, "T0 head, 2 seeds averaged (r 0.51 on eval-141)", size=10, color=MUTED)
    # gap chart
    x0, x1, y0, y1 = 16.0, 122.0, 6.5, 19.0
    ga, gb, gl = R["ma"]["gm"][:n + 1], R["mb"]["gm"][:n + 1], R["ma"]["gap_l"][:n + 1]
    lo = min(-3.0, np.nanmin([ga.min(), gb.min()]) - 1); hi = max(10.0, np.nanmax([ga.max(), gb.max(), gl.max()]) + 2)
    mx = lambda tt: x0 + (x1 - x0) * tt / tmax; my = lambda g: y0 + (y1 - y0) * (g - lo) / (hi - lo)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=GRID, lw=1.2))
    ax.plot([x0, x1], [my(0), my(0)], color=RED, lw=1.6, zorder=3); T(ax, x0 - 1, my(0), "0 m  contact", size=10, color=RED, ha="right")
    ax.plot([x0, x1], [my(2), my(2)], color=RED, lw=1.2, ls=(0, (4, 3)), zorder=3); T(ax, x0 - 1, my(2) + 1.4, "2 m  unsafe", size=10, color=RED, ha="right")
    T(ax, x0 + 0.5, y1 + 2.0, "gap to the lead over time (blue: every 5th step, orange: every step, dotted: logged human driver)", size=11.5, color=INK2, weight="bold")
    T(ax, x0, y0 - 1.8, "0 s", size=10, color=MUTED); T(ax, x1, y0 - 1.8, f"{tmax:.1f} s", size=10, color=MUTED, ha="right")
    nn = int(ts / DT) + 1
    for arr, col, ls in ((gl, INK2, (0, (2, 3))), (ga, BLUE, "-"), (gb, ORANGE, "-")):
        xs = [mx(i * DT) for i in range(min(nn, n + 1))]; ys = [my(v) for v in arr[:nn]]
        ax.plot(xs, ys, color=col, lw=3 if ls == "-" else 2, ls=ls, zorder=5, solid_capstyle="round")
    ax.plot([mx(ts)] * 2, [y0, y1], color=MUTED, lw=1, zorder=2)
    T(ax, 4, 1.7, "PRIVATE (raw camera frames: do not publish). Tier T1-kin/hb0.2, MEASURED (ours): row 211, seed 0, eval-141; the lead does not react. Unsafe = gap < 2 m or time gap < 1 s. Never driving performance.", size=9, color=MUTED)
    ax.set_xlim(0, W); ax.set_ylim(0, H)


def master_cam(Rs, cams):
    segs = []; tcur = 0.0
    for i, R in enumerate(Rs):
        dur = 1.0 + R["n_s"] * DT / SPEED + 2.0
        segs.append((tcur, tcur + dur, i)); tcur += dur

    def master(ax, fig, t):
        for a, b, i in segs:
            if a <= t < b:
                tl = t - a
                scene_cam(ax, fig, tl, Rs[i], i + 1, len(Rs), cams[i])
                if tl < 0.3 and a > 0: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=1 - ease(tl / 0.3), zorder=100, lw=0))
                if tl > (b - a) - 0.4: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=ease((tl - ((b - a) - 0.4)) / 0.4), zorder=100, lw=0))
                return
    return master, tcur


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--head", default=None); ap.add_argument("--frame", type=float, default=None); ap.add_argument("--out", default=f"{OUT}/PRIVATE_replays_eval141_camera.mp4")
    a = ap.parse_args()
    if a.head:
        import csv
        RP.HEAD = {(int(r["clip_index"]), int(r["frame"])): (float(r["head_closing"]), float(r["label_closing"])) for r in csv.DictReader(open(a.head))}
    Rs = [prep(s) for s in SEL]; cams = [Cam(J, R["ci"]) for R in Rs]
    master, total = master_cam(Rs, cams)
    if a.frame is not None:
        fig, canvas, ax = make_fig(); ax.clear(); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); master(ax, fig, a.frame); canvas.draw(); fig.savefig(f"{OUT}/_frame_cam.png", dpi=100)
    else:
        render(master, total, FPS, a.out)
