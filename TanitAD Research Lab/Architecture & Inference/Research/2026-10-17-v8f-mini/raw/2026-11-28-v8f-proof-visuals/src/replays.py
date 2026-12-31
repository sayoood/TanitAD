"""replays.py -- replay videos of real eval-141 lead windows, baseline against rule arm side by side.
Pair: row 211 (card ADD145), seed 0: H_RQ50K (rule every 5 steps) vs H_RQ50KE1 (rule every step). Tier T1-kin/hb0.2 (the model's own actions, logged frames, the lead does not react).
Windows chosen by REPLAY_SELECTION_RULE.md (written before any window value was read; amendment 1 recorded). No camera frames are used here (bird's-eye drawing only).
Optional: --head TABLE.csv adds the lead-speed head's closing estimate beside the label closing (columns clip_index, frame, head_closing, label_closing)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animlib import *
from matplotlib.patches import Polygon
from vcommon import *
from dist_rule import plan_path, sample_path

OUT = "F:/TanitAD-scratch/v8proof/visuals"
FPS = 24; SPEED = 0.75
J = load_join()
A = load_dump(dump_dir("e1r/pull", "H_RQ50K", 0)); B = load_dump(dump_dir("e1r/pull", "H_RQ50KE1", 0))
SEL = json.load(open(f"{OUT}/replay_selection.json"))
HEAD = None


def prep(sel):
    key = (sel["eid"], sel["ws"]); wa, wb = A[key], B[key]
    ma = window_metrics(J, wa, wa["ci"], key[1]); mb = window_metrics(J, wb, wb["ci"], key[1])
    g = wa["g"]; P, L, ext = plan_path(g)
    s_lead = ma["a_l"] + ma["gap_l"]
    n_s = ma["n_s"]
    lead = np.full((31, 2), np.nan); lead[:n_s + 1] = sample_path(P, L, ext, s_lead[:n_s + 1])
    # label closing speed of the model-ego on the lead: v_model - v_lead_along_path, smoothed over 5 steps (1 s, past only)
    out = dict(sel=sel, key=key, ma=ma, mb=mb, n_s=n_s, lead=lead, logged=np.vstack([[0, 0], g]), cm={}, ci=wa["ci"])
    vl_lead = np.full(31, np.nan)
    for k in range(1, n_s + 1):
        vl_lead[k] = ma["v_l"][k] + (ma["gap_l"][k] - ma["gap_l"][k - 1]) / DT       # lead speed along the path = logged ego speed + gap rate
    out["v_lead"] = vl_lead
    for name, m_ in (("a", ma), ("b", mb)):
        c = np.full(31, np.nan)
        for k in range(1, n_s + 1):
            c[k] = m_["v_m"][k] - vl_lead[k]
        out["cm"][name] = c
    out["path_pts"] = np.vstack([[0, 0], g, g[-1] + (g[-1] - g[-2]) / max(np.linalg.norm(g[-1] - g[-2]), 1e-6) * 25])
    allp = np.vstack([out["logged"], wa["cl"], wb["cl"], lead[:n_s + 1]]); out["bounds"] = (allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max())
    out["trk"] = [np.vstack([[0, 0], wa["cl"]]), np.vstack([[0, 0], wb["cl"]])]
    return out


def interp(arr, ts, n):
    x = min(ts / DT, n); i = int(min(np.floor(x), n - 1)) if n > 0 else 0; f = x - i
    return arr[i] * (1 - f) + arr[min(i + 1, n)] * f


def draw_car(ax, c, heading, length, width, color, z=6, alpha=1.0):
    ux, uy = np.cos(heading), np.sin(heading); nx, ny = -uy, ux
    cx, cy = c
    pts = [(cx - ux * length / 2 - nx * width / 2, cy - uy * length / 2 - ny * width / 2), (cx + ux * length / 2 - nx * width / 2, cy + uy * length / 2 - ny * width / 2),
           (cx + ux * length / 2 + nx * width / 2, cy + uy * length / 2 + ny * width / 2), (cx - ux * length / 2 + nx * width / 2, cy - uy * length / 2 + ny * width / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=SURF, lw=1.4, zorder=z, alpha=alpha))
    fr = [(cx + ux * length * 0.2 - nx * width * 0.35, cy + uy * length * 0.2 - ny * width * 0.35), (cx + ux * length * 0.4 - nx * width * 0.35, cy + uy * length * 0.4 - ny * width * 0.35),
          (cx + ux * length * 0.4 + nx * width * 0.35, cy + uy * length * 0.4 + ny * width * 0.35), (cx + ux * length * 0.2 + nx * width * 0.35, cy + uy * length * 0.2 + ny * width * 0.35)]
    ax.add_patch(Polygon(fr, closed=True, fc=SURF, ec="none", lw=0, zorder=z + 1, alpha=0.55 * alpha))


def heading_at(tr, ts, n):
    k = min(int(ts / DT) + 1, n)
    k = max(k, 1); d = tr[k] - tr[k - 1]
    return float(np.arctan2(d[1], d[0])) if np.hypot(*d) > 1e-6 else 0.0


def panel(ax, R, which, x0, x1, y0, y1, ts, color, title):
    n = R["n_s"]; s = 1.2
    cx = (x0 + x1) / 2; cy = (y0 + y1) / 2
    tr0 = R["trk"][0 if which == "a" else 1]
    me0 = interp(tr0, ts, 30); ld0 = interp(np.nan_to_num(R["lead"]), ts, n)
    camx, camy = (me0[0] + ld0[0]) / 2, (me0[1] + ld0[1]) / 2
    M = lambda p: (cx + (p[0] - camx) * s, cy + (p[1] - camy) * s)
    n_pat, n_lin = len(ax.patches), len(ax.lines)
    m_ = R["ma"] if which == "a" else R["mb"]
    k = min(ts / DT, n); gm = interp(m_["gm"], ts, n); tau = interp(m_["tau_m"], ts, n) if ts >= DT else 99
    unsafe = (gm < 2.0) or (tau < 1.0 and ts >= DT); contact = gm <= 0
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#f3f2ee", ec=RED if unsafe else GRID, lw=3 if unsafe else 1.2, zorder=0))
    # road: logged path as a wide band
    pp = np.array([M(p) for p in R["path_pts"]])
    ax.plot(pp[:, 0], pp[:, 1], color="#dcdbd5", lw=3.7 * s * 7.2, solid_capstyle="butt", zorder=1)
    ax.plot(pp[:, 0], pp[:, 1], color="#c8c7c0", lw=1.5, ls=(0, (6, 6)), zorder=2)
    tr = R["trk"][0 if which == "a" else 1]; kk = int(min(ts / DT, n)); seg = np.array([M(p) for p in tr[:kk + 1]] + [M(interp(tr, ts, 30))])
    ax.plot(seg[:, 0], seg[:, 1], color=color, lw=3, zorder=4, alpha=0.9)
    lg = R["logged"]; lp = M(interp(lg, ts, 30)); ax.add_patch(Circle(lp, 0.9, fc="none", ec=INK2, lw=1.8, zorder=5))
    car_len, car_w = 4.5 * s, 1.9 * s
    me = interp(tr, ts, 30); heading = heading_at(tr, ts, 30)
    ld = interp(np.nan_to_num(R["lead"]), ts, n)
    lh = heading_at(np.nan_to_num(R["lead"]), ts, n)
    ccol = RED if unsafe else color
    draw_car(ax, M(ld), lh, car_len, car_w, INK2, z=6)
    draw_car(ax, M(me), heading, car_len, car_w, ccol, z=7)
    # gap bracket between the two car centres
    ax.plot([M(me)[0], M(ld)[0]], [M(me)[1], M(ld)[1]], color=RED if unsafe else MUTED, lw=2, ls=(0, (3, 2)), zorder=5)
    clip = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=ax.transData)
    for art in ax.patches[n_pat:] + ax.lines[n_lin:]:
        if art is not ax.patches[n_pat]: art.set_clip_path(clip)
    T(ax, x0 + 1.5, y1 - 2.0, title, size=13, color=color, weight="bold")
    T(ax, x1 - 1.5, y1 - 2.0, f"gap {gm:5.1f} m", size=15, color=RED if unsafe else INK, weight="bold", ha="right")
    if contact: T(ax, cx, y0 + 3.2, "CONTACT", size=22, color=RED, weight="bold", ha="center")
    elif unsafe: T(ax, cx, y0 + 3.2, "too close", size=16, color=RED, weight="bold", ha="center")
    return gm, unsafe


def scene_replay(ax, fig, t, R, idx, total):
    sel = R["sel"]; n = R["n_s"]; tmax = n * DT
    ts = min(max((t - 1.0) * SPEED, 0.0), tmax)
    kind = "largest gain in minimum gap" if sel["kind"] == "best" else "COUNTER-EXAMPLE: the rule arm ends closer"
    T(ax, 4, 67.8, f"Replay {idx} of {total}  ·  eval-141 episode {sel['eid']}, window start step {sel['ws']}", size=22, weight="bold")
    T(ax, 4, 63.2, f"Selected by the rule written first: {kind} (min gap: {R['ma']['min_gm']:.1f} m → {R['mb']['min_gm']:.1f} m).  Slowed to {int(SPEED*100)} %.", size=13, color=ORANGE if sel["kind"] == "counter" else INK2)
    panel(ax, R, "a", 4, 62, 34, 59, ts, BLUE, "rule checks every 5th step")
    panel(ax, R, "b", 66, 124, 34, 59, ts, ORANGE, "rule checks every step")
    # gap chart
    x0, x1, y0, y1 = 16.0, 122.0, 8.5, 28.0
    ga, gb, gl = R["ma"]["gm"][:n + 1], R["mb"]["gm"][:n + 1], R["ma"]["gap_l"][:n + 1]
    lo = min(-3.0, np.nanmin([ga.min(), gb.min()]) - 1); hi = max(10.0, np.nanmax([ga.max(), gb.max(), gl.max()]) + 2)
    mx = lambda tt: x0 + (x1 - x0) * tt / tmax; my = lambda g: y0 + (y1 - y0) * (g - lo) / (hi - lo)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=GRID, lw=1.2))
    ax.plot([x0, x1], [my(0), my(0)], color=RED, lw=1.6, zorder=3); T(ax, x0 - 1, my(0), "0 m  contact", size=10, color=RED, ha="right")
    ax.plot([x0, x1], [my(2), my(2)], color=RED, lw=1.2, ls=(0, (4, 3)), zorder=3); T(ax, x0 - 1, my(2) + 1.7, "2 m  unsafe", size=10, color=RED, ha="right")
    T(ax, x0 + 0.5, y1 + 1.9, "gap to the lead over time (blue: every 5th step, orange: every step, dotted: the logged human driver)", size=11.5, color=INK2, weight="bold")
    T(ax, x0, y0 - 1.8, "0 s", size=10, color=MUTED); T(ax, x1, y0 - 1.8, f"{tmax:.1f} s", size=10, color=MUTED, ha="right")
    nn = int(ts / DT) + 1
    for arr, col, ls in ((gl, INK2, (0, (2, 3))), (ga, BLUE, "-"), (gb, ORANGE, "-")):
        xs = [mx(i * DT) for i in range(min(nn, n + 1))]; ys = [my(v) for v in arr[:nn]]
        ax.plot(xs, ys, color=col, lw=3 if ls == "-" else 2, ls=ls, zorder=5, solid_capstyle="round")
    ax.plot([mx(ts)] * 2, [y0, y1], color=MUTED, lw=1, zorder=2)
    # closing speed text
    kk = int(min(ts / DT, n)); kk = max(kk, 1)
    c_lab = R["cm"]["a"][kk]
    txt = f"label closing speed of the baseline car on the lead: {c_lab:+.1f} m/s  (positive: gap shrinking)"
    if HEAD is not None:
        h = HEAD.get((R["ci"], R["key"][1] + kk))
        if h is not None:
            txt = "closing rate of the gap (negative = shrinking), logged recording:  "
            txt += f"label {h[1]:+.1f} m/s" if np.isfinite(h[1]) else "label: no valid lead run"
            txt += f"    ·    camera-only head {h[0]:+.1f} m/s  (T0 head, 2 seeds averaged; r 0.51 on eval-141)"
    T(ax, 4, 4.6, txt, size=11.5, color=INK2)
    T(ax, 4, 1.7, "T1-kin/hb0.2 · MEASURED (ours) · row 211, seed 0, eval-141 · the lead does not react · red = unsafe (gap < 2 m or time gap < 1 s) · cars 4.5 m long · not driving performance", size=9, color=MUTED)
    if t < 1.0: pass


def master_factory(Rs):
    segs = []; tcur = 0.0
    segs.append((tcur, tcur + 5.0, "title")); tcur += 5.0
    for i, R in enumerate(Rs):
        dur = 1.0 + R["n_s"] * DT / SPEED + 2.0
        segs.append((tcur, tcur + dur, i)); tcur += dur
    segs.append((tcur, tcur + 5.0, "end")); tcur += 5.0

    def title(ax, fig, t):
        T(ax, 8, 52, "REPLAYS FROM THE EVALUATION SET", size=14, color=BLUE, weight="bold", alpha=fade(t, 0.1))
        T(ax, 8, 41, "Four real moments behind a lead car,\nwith and without the second look", size=32, weight="bold", alpha=fade(t, 0.4, 0.8), linespacing=1.2)
        T(ax, 8, 24, "Blue: the rule checks the gap every 5th step.  Orange: it checks at every step.\nBoth drive by the model's own commands over the same logged recording; the lead does not react.\nThe windows were chosen by a rule written down before any was looked at:\nthe three with the largest gain in minimum gap, and one counter-example where the rule arm ends closer.", size=14, color=INK2, linespacing=1.6, alpha=fade(t, 1.8))
        T(ax, 8, 8, "Tier T1-kin/hb0.2 · MEASURED (ours) · row 211, model seed 0, eval-141 · never driving performance on a real road", size=11, color=MUTED, alpha=fade(t, 2.2))

    def end(ax, fig, t):
        T(ax, 8, 50, "What to take from this", size=28, weight="bold", alpha=fade(t, 0.1))
        T(ax, 8, 38, "Three of the four moments end with a larger gap when the rule looks at every step.\nThe fourth shows the cost: the rule arm ends closer than the baseline.\nAcross all 642 lead windows (three seeds) the contact rate fell from 3.6 % to 1.2 %\nand falling more than 10 m behind rose by 1.0 point (row 211).", size=16, color=INK, linespacing=1.6, alpha=fade(t, 0.8))
        T(ax, 8, 16, "Four windows are an illustration, not evidence: the evidence is the rate over all windows, on the posters.", size=13, color=INK2, alpha=fade(t, 2.0), weight="bold")

    def master(ax, fig, t):
        for a, b, what in segs:
            if a <= t < b:
                tl = t - a
                if what == "title": title(ax, fig, tl)
                elif what == "end": end(ax, fig, tl)
                else: scene_replay(ax, fig, tl, Rs[what], what + 1, len(Rs))
                if tl < 0.3 and a > 0: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=1 - ease(tl / 0.3), zorder=100, lw=0))
                if tl > (b - a) - 0.4: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=ease((tl - ((b - a) - 0.4)) / 0.4), zorder=100, lw=0))
                return
    return master, tcur


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--head", default=None); ap.add_argument("--out", default=f"{OUT}/replays_eval141_row211.mp4"); ap.add_argument("--frame", type=float, default=None)
    a = ap.parse_args()
    if a.head:
        import csv
        HEAD = {(int(r["clip_index"]), int(r["frame"])): (float(r["head_closing"]), float(r["label_closing"])) for r in csv.DictReader(open(a.head))}
    Rs = [prep(s) for s in SEL]
    summ = [dict(kind=R["sel"]["kind"], eid=R["sel"]["eid"], ws=R["sel"]["ws"], n_scored_steps=R["n_s"], min_gap_baseline_m=round(R["ma"]["min_gm"], 2), min_gap_everystep_m=round(R["mb"]["min_gm"], 2),
                 contact_baseline=R["ma"]["contact_m"], contact_everystep=R["mb"]["contact_m"], unsafe_baseline=R["ma"]["unsafe_m"], unsafe_everystep=R["mb"]["unsafe_m"], logged_unsafe=R["ma"]["unsafe_l"]) for R in Rs]
    json.dump(summ, open(f"{OUT}/replay_windows_summary.json", "w"), indent=1)
    for s in summ: print(s)
    master, total = master_factory(Rs)
    if a.frame is not None:
        fig, canvas, ax = make_fig(); ax.clear(); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off"); master(ax, fig, a.frame); canvas.draw(); fig.savefig(f"{OUT}/_frame.png", dpi=100)
    else:
        render(master, total, FPS, a.out)
