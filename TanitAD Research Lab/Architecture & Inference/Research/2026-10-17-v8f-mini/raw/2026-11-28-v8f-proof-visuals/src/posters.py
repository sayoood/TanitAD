import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import numpy as np
RC = "F:/TanitAD-scratch/v8proof/rulefc"; OUT = "F:/TanitAD-scratch/v8proof/visuals"
m = lambda v: float(np.mean(v)) * 100
d210 = json.load(open(f"{RC}/read/READ_RULEFC10K.json")); d211 = json.load(open(f"{RC}/e1r/read/READ_RULEE1R10K.json")); d213 = json.load(open(f"{RC}/e1a/read/READ_RULEE1A10K.json"))
L10, L11, L13 = d210["levels"], d211["levels"], d213["levels"]
P210, P211, P213 = d210["pairs"], d211["pairs"]["RE1"]["headway"], d213["pair"]["headway"]


def seeds(ax, x, vals, c):
    ax.scatter([x + o for o in (-0.09, 0, 0.09)], [v * 100 for v in vals], s=26, color=SURF, edgecolor=c, linewidth=1.6, zorder=4)


def bars(ax, xs, groups, colors, w=0.62):
    for x, (vals, c) in zip(xs, zip(groups, colors)):
        ax.bar(x, m(vals), width=w, color=c, zorder=3, linewidth=0)
        seeds(ax, x, vals, INK2)
        ax.text(x, max(m(vals), max(vals) * 100) + ax.get_ylim()[1] * 0.03, f"{m(vals):.1f}", ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)


def style(ax, ymax, ylabel):
    ax.set_ylim(0, ymax); ax.set_facecolor(SURF)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", colors=INK2, labelsize=11, length=0); ax.tick_params(axis="x", length=0, labelsize=12, colors=INK)
    ax.set_ylabel(ylabel, color=INK2, fontsize=11)


def header(fig, kicker, title, sub):
    fig.text(0.06, 0.965, kicker, fontsize=13, color=BLUE, fontweight="bold")
    fig.text(0.06, 0.94, title, fontsize=30, color=INK, fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.06, 0.865, sub, fontsize=14.5, color=INK2, va="top", linespacing=1.45)


def footer(fig, lines):
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.105, 0.105], color=GRID, lw=1.5))
    fig.text(0.06, 0.095, lines, fontsize=8.8, color=INK2, va="top", linespacing=1.5)


def plain(fig, y, text, size=14):
    fig.text(0.06, y, text, fontsize=size, color=INK, va="top", linespacing=1.5)


# ---------------------------------------------------------------- poster 1: the distance rule
fig = plt.figure(figsize=(12, 16), facecolor=SURF)
header(fig, "TANITAD  ·  V8 PROOF FORK  ·  RESULT 1 OF 2", "Looking at the car ahead more often\nkeeps our model from tailgating",
       "A rule slows the planned speed when the gap to the car in front is small.\nChecking it at every step (not every 5th) and forecasting the lead's speed makes it catch a closing car sooner.")
axA = fig.add_axes([0.09, 0.575, 0.38, 0.20])
style(axA, 5.2, "windows with an unsafe moment (%)")
arms = [("rule of\nrecord", L10["H_RLcK"]["U"], BLUE), ("every\nstep", L10["H_RLcE1"]["U"], ORANGE), ("+ lead\nforecast", L10["H_RLcFC"]["U"], ORANGE), ("both", L10["H_RLcE1FC"]["U"], ORANGE)]
xs = np.arange(4); bars(axA, xs, [a[1] for a in arms], [a[2] for a in arms], 0.62)
axA.set_xticks(xs); axA.set_xticklabels([a[0] for a in arms], fontsize=10.5)
axA.set_title("A. Unsafe moments (row 210)", loc="left", fontsize=13, color=INK, fontweight="bold", pad=12)
axB = fig.add_axes([0.58, 0.575, 0.36, 0.20]); style(axB, 15.5, "windows with contact (%)")
xs = [0, 1, 3, 4]
bars(axB, xs, [L11["H_RQ50K"]["C"], L11["H_RQ50KE1"]["C"], L13["H_RQ50K_P30"]["C"], L13["H_RQ50KE1_P30"]["C"]], [BLUE, ORANGE, BLUE, ORANGE], 0.8)
axB.set_xticks(xs); axB.set_xticklabels(["every 5\nsteps", "every\nstep", "every 5\nsteps", "every\nstep"], fontsize=10.5)
fig.text(0.58 + 0.36 * 0.2, 0.505, "from a standing start\n(row 211)", ha="center", fontsize=10.5, color=INK2)
fig.text(0.58 + 0.36 * 0.75, 0.505, "after 6 s of its own\ndriving (row 213)", ha="center", fontsize=10.5, color=INK2)
axB.set_title("B. Contact with the lead (rows 211, 213)", loc="left", fontsize=13, color=INK, fontweight="bold", pad=12)
fig.text(0.09, 0.505, "A: label form (reference).  B: vision-reader form.", fontsize=10, color=INK2)
# panel C: cost
axC = fig.add_axes([0.32, 0.275, 0.62, 0.15]); axC.set_facecolor(SURF)
rows = [("Row 210  every step", P210["E1"]["headway"]["F"]), ("Row 210  step + forecast", P210["E1FC"]["headway"]["F"]), ("Row 211  every step (reader)", P211["F"]), ("Row 213  every step (aged)", P213["F"])]
ys = np.arange(len(rows))[::-1]
for y, (lab, r) in zip(ys, rows):
    lo, hi, mid = r["interval"][0] * 100, r["interval"][1] * 100, r["pooled"] * 100
    axC.plot([lo, hi], [y, y], color=ORANGE, lw=3, solid_capstyle="round", zorder=3); axC.scatter([mid], [y], s=70, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=4)
    axC.text(-0.05, y, lab, ha="right", va="center", fontsize=11.5, color=INK); axC.text(hi + 0.06, y, f"+{mid:.1f} pts  [{lo:.1f}, {hi:.1f}]", va="center", fontsize=11, color=INK2)
axC.set_xlim(0, 3.6); axC.set_ylim(-0.6, len(rows) - 0.4); axC.set_yticks([]); axC.xaxis.grid(True, color=GRID, zorder=0); axC.set_axisbelow(True)
for s in ("left", "bottom"): axC.spines[s].set_visible(False)
axC.tick_params(axis="x", labelsize=10.5, colors=INK2, length=0)
axC.set_xlabel("extra windows ending > 10 m behind the logged driver (percentage points, 95 % interval)", fontsize=10.5, color=INK2)
fig.text(0.09, 0.455, "C. The price: the car sometimes lets the lead drive away and falls behind", fontsize=13, color=INK, fontweight="bold")
fig.text(0.06, 0.20, "How to read it", fontsize=13, color=BLUE, fontweight="bold")
plain(fig, 0.185, "• Each window is 6 seconds of the model driving by its own commands over a logged recording with a car ahead.\n"
      "• Unsafe = closer than 2 m, or less than 1 s behind. Contact = the gap reaches zero. Dots are the three trained models; bars their mean.\n"
      "• Checking the gap at every step (orange) instead of every 5th (blue) lowers both, in every one of the three models.\n"
      "• It is not free: a few more windows end up more than 10 m behind where the logged driver was. Safety is bought with some speed.", 11.6)
footer(fig, "TIER T1-kin/hb0.2: the model's own actions drive a simple motion model over logged camera frames; the lead car does NOT react. A diagnostic, never driving performance on a real road.\n"
       "EVIDENCE CLASS: MEASURED (ours), eval-141 set, 3 model seeds, paired episode-cluster bootstrap (answers: another draw of episodes). Rows H-V8F-PROOF-210/211/213 of GOALS_AND_CLAIMS.md.\n"
       "SOURCE: F:/TanitAD-scratch/v8proof/rulefc/{read/READ_RULEFC10K.json, e1r/read/READ_RULEE1R10K.json, e1a/read/READ_RULEE1A10K.json}. Windows with a lead: 642; aged grid: 1,271.")
fig.savefig(f"{OUT}/poster1_distance_rule.png", dpi=150, facecolor=SURF); fig.savefig(f"{OUT}/poster1_distance_rule.pdf", facecolor=SURF); plt.close(fig)

# ---------------------------------------------------------------- poster 2: the lead-speed head
LS = {k: json.load(open(f"{RC}/leadspeed/{k}/FULL.json")) for k in ("box2_full", "box2_rep149", "box2_all", "box2_all149")}
def get(keys, split, q): return [LS[k][split][q] for k in keys]
small, big = ("box2_full", "box2_rep149"), ("box2_all", "box2_all149")
fig = plt.figure(figsize=(12, 16), facecolor=SURF)
header(fig, "TANITAD  ·  V8 PROOF FORK  ·  RESULT 2 OF 2", "A camera-only head learns how fast\nthe car ahead is closing in, with more data",
       "Can the model see, from the camera alone, whether the lead is closing in?\nr is how well its guess lines up with the truth: 0 is no relation, 1 is perfect. The bar to clear was 0.30.")


def panel(ax, split, title):
    style(ax, 0.62, "r with the true value (higher is better)")
    xs = [0, 1, 3, 4]; data = [(get(small, split, "S"), BLUE), (get(big, split, "S"), ORANGE), (get(small, split, "A"), BLUE), (get(big, split, "A"), ORANGE)]
    for x, (v, c) in zip(xs, data):
        ax.bar(x, np.mean(v), width=0.8, color=c, zorder=3, linewidth=0)
        ax.scatter([x - 0.1, x + 0.1], v, s=30, color=SURF, edgecolor=INK2, linewidth=1.6, zorder=4)
        ax.text(x, max(v) + 0.025, f"{np.mean(v):.2f}", ha="center", fontsize=14, fontweight="bold", color=INK)
    ax.axhline(0.30, color=RED, lw=1.6, ls=(0, (5, 3)), zorder=5); ax.text(4.7, 0.315, "bar 0.30", color=RED, fontsize=11, ha="right", fontweight="bold")
    ax.set_xticks([0.5, 3.5]); ax.set_xticklabels(["closing speed\n(is the gap shrinking?)", "acceleration\n(is the lead braking?)"], fontsize=10.5)
    ax.set_xlim(-0.7, 4.8)
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=12)


panel(fig.add_axes([0.09, 0.52, 0.38, 0.27]), "held_out", "A. 443 clips the head never saw")
panel(fig.add_axes([0.58, 0.52, 0.36, 0.27]), "eval141", "B. The 141 evaluation clips")
fig.text(0.09, 0.46, "■", color=BLUE, fontsize=14, va="center"); fig.text(0.115, 0.46, "trained on 1,500 clips (2 seeds)", fontsize=12, color=INK, va="center")
fig.text(0.50, 0.46, "■", color=ORANGE, fontsize=14, va="center"); fig.text(0.525, 0.46, "trained on all 3,984 clips (2 seeds)", fontsize=12, color=INK, va="center")
h1 = np.mean(get(small, "held_out", "S")); h2 = np.mean(get(big, "held_out", "S")); e1 = np.mean(get(small, "eval141", "S")); e2 = np.mean(get(big, "eval141", "S"))
sp_h = abs(np.diff(get(small, "held_out", "S"))[0]); sp_e = abs(np.diff(get(small, "eval141", "S"))[0])
fig.text(0.06, 0.425, "What it means", fontsize=13, color=BLUE, fontweight="bold")
plain(fig, 0.41, f"• More training clips help the closing-speed read: on unseen clips r moves from {h1:.2f} to {h2:.2f}, which clears the 0.30 bar.\n"
      f"• Caveat: on the 141 evaluation clips the gain is {e2-e1:+.2f}, but two seeds trained on the SAME 1,500 clips already differ by {sp_e:.2f} there,\n"
      f"   so the gain is {(e2-e1)/sp_e:.1f}x the seed spread. On unseen clips it is {(h2-h1)/sp_h:.1f}x ({h2-h1:+.2f} against {sp_h:.2f}). Clear on one set, not on the other.\n"
      f"• The lead's acceleration is NOT read: r stays near 0.2 (bar 0.30). The next rule arm uses only the closing speed.\n"
      "• This says what the camera features allow, not what a driving model does with them.", 11.6)
ax = fig.add_axes([0.32, 0.17, 0.62, 0.12]); ax.set_facecolor(SURF)
for y, (lab, keys, c) in zip([1, 0], [("trained on 1,500 clips", small, BLUE), ("trained on 3,984 clips", big, ORANGE)]):
    v = get(keys, "eval141", "gap_mae_m")
    ax.barh(y, np.mean(v), height=0.55, color=c, zorder=3); ax.scatter(v, [y, y], s=30, color=SURF, edgecolor=INK2, linewidth=1.6, zorder=4)
    ax.text(max(v) + 0.2, y, f"{np.mean(v):.1f} m", va="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(-0.15, y, lab, ha="right", va="center", fontsize=11.5, color=INK)
ax.set_xlim(0, 8.5); ax.set_yticks([]); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ("left", "bottom"): ax.spines[s].set_visible(False)
ax.tick_params(axis="x", labelsize=10.5, colors=INK2, length=0)
fig.text(0.06, 0.31, "C. Distance to the lead: average error on the 141 evaluation clips (m, lower is better)", fontsize=13, color=INK, fontweight="bold")
footer(fig, "TIER T0: a small head reading cached camera tokens of logged frames. A diagnostic of what the tokens allow, NOT driving performance.\n"
       "EVIDENCE CLASS: MEASURED (ours). Bars: mean of two training seeds (148, 149); dots: each seed. Held-out n = 11,623 frames (closing), 10,325 (acceleration); eval-141 n = 3,430 and 3,035.\n"
       "SOURCE: F:/TanitAD-scratch/v8proof/rulefc/leadspeed/{box2_full,box2_rep149,box2_all,box2_all149}/FULL.json. Rows H-V8F-PROOF-215, 216, 217 of GOALS_AND_CLAIMS.md.")
fig.savefig(f"{OUT}/poster2_vision_lead_speed_head.png", dpi=150, facecolor=SURF); fig.savefig(f"{OUT}/poster2_vision_lead_speed_head.pdf", facecolor=SURF); plt.close(fig)
print("ok", h1, h2, e1, e2, sp_h, sp_e)
