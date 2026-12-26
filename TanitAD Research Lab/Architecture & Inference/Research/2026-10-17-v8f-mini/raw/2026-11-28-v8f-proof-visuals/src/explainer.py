"""explainer.py -- motion graphic: how the distance rule works, and why acting every step catches a closing lead earlier.
ILLUSTRATION with made-up numbers for scenes 1-4 (toysim.py applies dist_rule.py's cap and floor); scene 5 numbers are read from the result JSONs."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animlib import *
import toysim

RC = "F:/TanitAD-scratch/v8proof/rulefc"; OUT = "F:/TanitAD-scratch/v8proof/visuals"
FPS = 24
D210 = json.load(open(f"{RC}/read/READ_RULEFC10K.json")); D211 = json.load(open(f"{RC}/e1r/read/READ_RULEE1R10K.json")); D213 = json.load(open(f"{RC}/e1a/read/READ_RULEE1A10K.json"))
pc = lambda v: float(np.mean(v)) * 100
U0, U1 = pc(D210["levels"]["H_RLcK"]["U"]), pc(D210["levels"]["H_RLcE1FC"]["U"])
C0, C1 = pc(D211["levels"]["H_RQ50K"]["C"]), pc(D211["levels"]["H_RQ50KE1"]["C"])
A0, A1 = pc(D213["levels"]["H_RQ50K_P30"]["C"]), pc(D213["levels"]["H_RQ50KE1_P30"]["C"])
FP = [D210["pairs"]["E1"]["headway"]["F"]["pooled"] * 100, D210["pairs"]["E1FC"]["headway"]["F"]["pooled"] * 100, D211["pairs"]["RE1"]["headway"]["F"]["pooled"] * 100, D213["pair"]["headway"]["F"]["pooled"] * 100]

LEN = 4.5
SCEN = dict(brake=-3.0, v_lead_min=0.0, brake_step=6, gap0=26.0)
SIM5, SIM1 = toysim.run(5, **SCEN), toysim.run(1, **SCEN)
SW = 3.0  # scene-start times
S2, S3, S4, S5, END = 4.0, 14.0, 32.0, 54.0, 66.0

# sweep (toy) for the honest caption of scene 4
def sweep():
    n = c5 = c1 = 0
    for b in (-3, -3.5, -4, -5):
        for bs in range(1, 12):
            for g in (22, 24, 26, 28, 30):
                a = toysim.run(5, brake=b, v_lead_min=0, brake_step=bs, gap0=g)["gap"].min(); c = toysim.run(1, brake=b, v_lead_min=0, brake_step=bs, gap0=g)["gap"].min()
                n += 1; c5 += a <= 0; c1 += c <= 0
    return n, c5, c1
SWEEP = sweep()


def chrome(ax, t, title, sub=None, foot="Illustration with made-up numbers. The rule is the one in dist_rule.py: D = 3 m, τ = 1.2 s, braking limit 6 m/s²."):
    T(ax, 6, 67.5, title, size=26, weight="bold", alpha=fade(t, 0.0, 0.5))
    if sub: T(ax, 6, 62.6, sub, size=15, color=INK2, alpha=fade(t, 0.3, 0.6))
    T(ax, 6, 2.2, foot, size=10, color=MUTED)


# ------------------------------------------------------------------ scene 1: title
def scene1(ax, fig, t):
    T(ax, 8, 50, "TANITAD  ·  V8 PROOF FORK", size=15, color=BLUE, weight="bold", alpha=fade(t, 0.1))
    T(ax, 8, 38, "How the distance rule keeps\na safe gap behind a lead car", size=40, weight="bold", alpha=fade(t, 0.4, 0.8), va="center", linespacing=1.2)
    T(ax, 8, 22, "A short explainer.  Scenes 1–4 are an illustration with made-up numbers;\nthe real, measured results are in scene 5 and on the two posters.", size=15, color=INK2, alpha=fade(t, 1.6), linespacing=1.5)
    lane(ax, 9, 0, W, half=3.0, scroll=-t * 14)
    car(ax, 20 + 4 * t, 9, 8, BLUE, width=3.6); car(ax, 38 + 4 * t, 9, 8, INK2, width=3.6)


# ------------------------------------------------------------------ scene 2: the cast
def scene2(ax, fig, t):
    S = 1.45; yl = 33
    chrome(ax, t, "The cast: own car, lead car, gap, closing speed")
    x_ego = 12; ef = x_ego + LEN * S
    # lead braking from local t = 6.5 s
    gap = 24.0
    v_e = 14.0; v_l = 14.0
    tb = t - 6.0
    if tb > 0:
        tt = min(tb, 3.0); v_l = 14.0 - 1.5 * tt; gap = 24.0 - 0.75 * tt ** 2
    close = v_e - v_l
    lane(ax, yl, 0, W, scroll=-(t * 14 * S) % 8)
    xl = ef + gap * S
    car(ax, x_ego, yl, LEN * S, BLUE, width=3.4)
    car(ax, xl, yl, LEN * S, INK2, width=3.4, braking=(tb > 0))
    a = fade(t, 0.8); T(ax, x_ego + LEN * S / 2, yl + 7, "own car", size=17, color=BLUE, weight="bold", ha="center", alpha=a)
    a = fade(t, 2.0); T(ax, xl + LEN * S / 2, yl + 7, "lead car", size=17, color=INK2, weight="bold", ha="center", alpha=a)
    a = fade(t, 3.2)
    if a > 0: bracket(ax, ef, xl, yl - 7.2, ORANGE, f"gap = {gap:4.1f} m", size=17, alpha=a);
    a = fade(t, 3.2)
    T(ax, 6, 16, "• The gap is the free road between the two bumpers.", size=15, alpha=a)
    a = fade(t, 5.0)
    T(ax, 6, 12.2, "• The lead car can slow down. Then the gap starts to shrink.", size=15, alpha=a)
    if tb > 0:
        a = fade(t, 6.4)
        T(ax, 6, 8.4, f"• Closing speed = how fast the gap shrinks  =  {close:4.1f} m/s", size=15, color=RED if close > 1 else INK, alpha=a, weight="bold")
        ax.add_patch(FancyArrowPatch((xl + LEN * S + 1, yl), (xl + LEN * S + 1 + max(close, 0) * 2.2, yl), arrowstyle="-|>", mutation_scale=18, color=RED, lw=3, zorder=8)) if close > 0.3 else None
    if t > 8.5: T(ax, 6, 8.4, "", size=1)


# ------------------------------------------------------------------ scene 3: the cap
G0, VL, VW = 26.0, 6.0, 14.0
PROJ = toysim.project(G0, VL, VW, VW)
VP = np.diff(np.r_[0, PROJ]) / toysim.DT                      # speed of the projected plan
CAP = np.array([G0 + VL * toysim.DT * i - max(toysim.D, toysim.TAU * (VP[i - 2] if i > 1 else VW)) for i in range(1, 31)])
WISH = VW * toysim.DT * np.arange(1, 31)


def scene3(ax, fig, t):
    chrome(ax, t, "The rule: never plan to go past the cap", "Every 0.2 s the model plans 6 s ahead (30 steps) and wants to keep its own speed. The rule trims that plan.")
    yl = 41; S = 1.22; ef = 19.0; X = lambda m: ef + m * S
    lane(ax, yl, 0, W, scroll=0)
    car(ax, ef - LEN * S, yl, LEN * S, BLUE, width=3.4)
    car(ax, X(G0), yl, LEN * S, INK2, width=3.4)
    T(ax, X(G0) + 2.5, yl + 7, "lead (now)", size=12, color=INK2, ha="center", weight="bold")
    steps = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
    # phase 1: the wish
    for k, i in enumerate(steps):
        a = fade(t, 1.0 + 0.18 * k, 0.4)
        if a > 0: ax.add_patch(Circle((X(WISH[i - 1]), yl), 1.0, fc="none", ec=BLUE, lw=2.2, alpha=a, zorder=7))
    T(ax, 6, yl + 12, "blue rings: the plan as the model wants it (steps 3, 6, … 30)", size=12, color=BLUE, ha="left", alpha=fade(t, 3.0))
    # phase 2: the lead's imagined future
    for lab, i in (("in 2 s", 10), ("in 4 s", 20), ("in 6 s", 30)):
        a = fade(t, 3.6 + 0.5 * (i // 10 - 1), 0.5)
        xg = X(G0 + VL * toysim.DT * i)
        car(ax, xg, yl, LEN * S, INK2, width=3.4, alpha=0.35 * a, z=3)
        T(ax, xg + LEN * S / 2, yl + 7, lab, size=12, color=INK2, ha="center", alpha=a)
    # phase 3: margin and cap
    for i in (10, 20, 30):
        a = fade(t, 8.2 + 0.4 * (i // 10 - 1), 0.5)
        xg = X(G0 + VL * toysim.DT * i); xc = X(CAP[i - 1])
        if a > 0:
            bracket(ax, xc, xg, yl - 5.4 if i != 20 else yl - 5.4, RED, None, alpha=a)
            ax.plot([xc, xc], [yl - 3, yl + 3], color=RED, lw=3, alpha=a, zorder=8)
            T(ax, xc, yl - 8.4, "cap", size=12, color=RED, ha="center", alpha=a, weight="bold")
    # phase 4: the trim
    p = ease(prog(t, 11.2, 13.6))
    for k, i in enumerate(steps):
        xw, xn = WISH[i - 1], PROJ[i - 1]
        a = fade(t, 11.0, 0.3)
        if a > 0:
            x = X(xw + (xn - xw) * p)
            trimmed = xn < xw - 0.05
            ax.add_patch(Circle((x, yl), 1.0, fc=(ORANGE if (trimmed and p > 0.02) else BLUE), ec=SURF, lw=1.2, alpha=a, zorder=9))
    T(ax, 122, yl + 12, "orange: after the rule, every step is at or behind its cap", size=12, color=ORANGE, ha="right", alpha=fade(t, 13.4), weight="bold")
    # formula
    yf = 24
    parts = [("a_cap(i)  =  ", INK, 1), ("g0", BLUE, fade(t, 1.0)), ("  +  ", INK, fade(t, 3.6)), ("v_lead · dt · i", INK2, fade(t, 3.6)), ("  −  ", INK, fade(t, 8.2)), ("max( D , τ · v_prev )", RED, fade(t, 8.2))]
    rich_line(ax, fig, 6, yf, parts, size=24, weight="bold")
    T(ax, 6, yf - 4.6, "g0: the gap now", size=13, color=BLUE, alpha=fade(t, 1.0))
    T(ax, 36, yf - 4.6, "v_lead · dt · i: where the lead will be\nafter i steps (assumed: keeps its speed)", size=13, color=INK2, alpha=fade(t, 3.6), va="top", linespacing=1.3)
    T(ax, 82, yf - 4.6, "safety margin: at least D = 3 m, or τ = 1.2 s\nof the car's own speed", size=13, color=RED, alpha=fade(t, 8.2), va="top", linespacing=1.3)
    T(ax, 6, 9.0, "The plan may not pass a_cap(i), and it may not brake harder than 6 m/s² (a floor, so the rule never asks for the impossible).", size=14, alpha=fade(t, 12.8), weight="bold")


# ------------------------------------------------------------------ scene 4: every 5th step vs every step
def interp(arr, ts):
    x = ts / toysim.DT; i = int(min(np.floor(x), len(arr) - 2)); f = min(x - i, 1.0)
    return arr[i] * (1 - f) + arr[i + 1] * f


def scene4(ax, fig, t):
    chrome(ax, t, "Looking more often catches a closing lead sooner", "Same car, same lead, same rule. Only how often the rule looks at the gap differs. (Slowed to half speed.)",
           foot=f"Toy example, made-up numbers. In a sweep of {SWEEP[0]} such toy cases the gap reached zero in {SWEEP[1]} when checking every 5th step and in {SWEEP[2]} when checking every step. Real measured rates: scene 5.")
    ts = max(0.0, min(9.0, (t - 2.5) * 0.5))
    S = 1.9
    lanes = [(52.0, SIM5, BLUE, "checks the gap every 5th step (1 s)", 5), (36.0, SIM1, ORANGE, "checks the gap at every step (0.2 s)", 1)]
    for y, sim, col, lab, every in lanes:
        T(ax, 6, y + 6.3, lab, size=15, color=col, weight="bold", alpha=fade(t, 0.8))
        lane(ax, y, 0, W, half=3.4, scroll=-(interp(sim["ego_x"], ts) * S) % 8)
        gap = interp(sim["gap"], ts); v_l = interp(sim["v_lead"], ts)
        ef = 14 + LEN * S
        car(ax, 14, y, LEN * S, col, width=3.2)
        braking = ts >= SCEN["brake_step"] * 0.2 and v_l > 0.05
        xl = ef + gap * S
        car(ax, xl, y, LEN * S, INK2, width=3.2, braking=braking, z=4 if gap < 0 else 5)
        if gap <= 0:
            T(ax, 76, y, "CONTACT", size=22, color=RED, weight="bold", ha="center", alpha=0.95)
        elif gap < 2:
            T(ax, 76, y, "too close (< 2 m)", size=16, color=RED, weight="bold", ha="center")
        T(ax, 122, y + 6.3, f"gap {gap:5.1f} m", size=15, color=INK, ha="right", weight="bold")
        # check ticks
        for c in sim["checks"]:
            if c * toysim.DT <= ts:
                age = ts - c * toysim.DT
                ax.plot([14 + c * toysim.DT * 8.5] * 2, [y - 5.8, y - 4.4], color=col, lw=2 if every > 1 else 3, alpha=1.0 if age > 0.3 else 1.0, zorder=7)
        T(ax, 6, y - 5.1, "looks:", size=10, color=MUTED, ha="left")
    if ts >= SCEN["brake_step"] * 0.2: T(ax, 92, 58.3, "lead starts braking", size=14, color=RED, weight="bold", ha="center")
    # gap chart
    x0, x1, y0, y1 = 22.0, 116.0, 6.0, 24.0
    mx = lambda tt: x0 + (x1 - x0) * tt / 9.0
    my = lambda g: y0 + (y1 - y0) * (g + 4.0) / 32.0
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=GRID, lw=1.2))
    ax.plot([x0, x1], [my(0), my(0)], color=RED, lw=1.6, zorder=3); T(ax, x0 - 1, my(0), "0 m: contact", size=10, color=RED, ha="right")
    ax.plot([x0, x1], [my(2), my(2)], color=RED, lw=1.2, ls=(0, (4, 3)), zorder=3); T(ax, x0 - 1, my(2) + 1.6, "2 m: unsafe", size=10, color=RED, ha="right")
    T(ax, x0 - 1, my(26), "26 m", size=10, color=MUTED, ha="right"); T(ax, x1, y0 - 1.6, "9 s", size=10, color=MUTED, ha="right"); T(ax, x0, y0 - 1.6, "0 s", size=10, color=MUTED, ha="left")
    T(ax, x0 + 1, y1 + 1.8, "gap to the lead over time", size=12, color=INK2, weight="bold")
    n = int(ts / toysim.DT) + 1
    for sim, col in ((SIM5, BLUE), (SIM1, ORANGE)):
        xs = [mx(i * toysim.DT) for i in range(n)]; ys = [my(g) for g in sim["gap"][:n]]
        ax.plot(xs, ys, color=col, lw=3, zorder=5, solid_capstyle="round")
        ax.add_patch(Circle((xs[-1], ys[-1]), 0.55, fc=col, ec=SURF, lw=1.5, zorder=6))
    if ts >= 8.99: T(ax, 100, 27.5, f"lowest gap:  every 5th = {SIM5['gap'].min():.1f} m   ·   every step = {SIM1['gap'].min():.1f} m", size=12, color=INK, ha="center", weight="bold")


# ------------------------------------------------------------------ scene 5: measured results
def scene5(ax, fig, t):
    chrome(ax, t, "What we measured", "Replays of logged recordings, the model on its own actions (T1-kin). The lead car does not react. Not a real road.",
           foot="MEASURED (ours), tier T1-kin/hb0.2, eval-141, 3 model seeds. Rows 210, 211, 213 of GOALS_AND_CLAIMS.md; files rulefc/read/READ_RULEFC10K.json, e1r/read/READ_RULEE1R10K.json, e1a/read/READ_RULEE1A10K.json.")
    cards = [("unsafe moments", f"{U0:.1f} %  →  {U1:.1f} %", "check every step + forecast the lead's speed (row 210)"),
             ("contact with the lead", f"{C0:.1f} %  →  {C1:.1f} %", "check every step instead of every 5th (row 211)"),
             ("contact, after 6 s of own driving", f"{A0:.1f} %  →  {A1:.1f} %", "check every step instead of every 5th (row 213)")]
    for k, (head, num, sub) in enumerate(cards):
        y = 49 - k * 13.2; a = fade(t, 1.0 + 1.3 * k, 0.6)
        T(ax, 8, y + 3.8, head, size=15, color=INK2, alpha=a)
        T(ax, 8, y - 0.8, num, size=34, color=ORANGE, weight="bold", alpha=a)
        T(ax, 70, y - 0.8, sub, size=14, color=INK, alpha=a)
    a = fade(t, 5.5, 0.6)
    T(ax, 8, 11.5, f"The price: a few more windows end up more than 10 m behind the logged driver (+{min(FP):.1f} to +{max(FP):.1f} points).", size=15, color=INK, weight="bold", alpha=a)
    T(ax, 8, 7.0, "A safety margin costs some progress. The second look and the forecast help; they are not a driving test.", size=14, color=INK2, alpha=a)


SCENES = [(0.0, S2, scene1), (S2, S3, scene2), (S3, S4, scene3), (S4, S5, scene4), (S5, END, scene5)]


def master(ax, fig, t):
    for a, b, fn in SCENES:
        if a <= t < b:
            fn(ax, fig, t - a)
            if t - a > (b - a) - 0.4: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=ease((t - a - ((b - a) - 0.4)) / 0.4), zorder=100, lw=0))
            if t - a < 0.3 and a > 0: ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, alpha=1 - ease((t - a) / 0.3), zorder=100, lw=0))
            return


if __name__ == "__main__":
    dur = END if len(sys.argv) < 2 else float(sys.argv[1])
    render(master, dur, FPS, f"{OUT}/explainer_distance_rule.mp4")
