# make_fig_encforest.py -- paper v12: forest plot of the paired contrasts of card ADD175 (distance-supervised encoder arms minus the frozen encoder E0) with note N1's third seed.
# No number is typed here: every value is read from RESULT_ADD175_N1.json (tier T0, family LONGITUDINAL; paired clip-cluster bootstrap, 2,000 resamples).
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = "C:/Users/Admin/v8proof_runs/add175/n1/RESULT_ADD175_N1.json"
r = json.load(open(SRC, encoding="utf-8"))["contrast_vs_E0"]
ARMS = (("E1_s0", "E1, encoder seed 0"), ("E1_s1", "E1, encoder seed 1"), ("E1_s2", "E1, encoder seed 2 (note N1)"), ("EP_s0", "EP, permuted labels"))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"seed0": "#2a78d6", "seed1": "#143f7d"}
fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=200)
for i, (k, lab) in enumerate(ARMS):
    for j, s in enumerate(("seed0", "seed1")):
        c = r[k][s]
        y = -i + (0.14 if j == 0 else -0.14)
        ax.plot([c["ci"][0], c["ci"][1]], [y, y], color=COL[s], lw=1.6, solid_capstyle="butt")
        ax.plot([c["delta"]], [y], marker="o", ms=3.6, color=COL[s], mfc=COL[s] if k != "EP_s0" else "white")
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks([-i for i in range(len(ARMS))])
ax.set_yticklabels([a[1] for a in ARMS], fontsize=6.5)
ax.set_xlabel(r"contrast against the frozen encoder, $\Delta R^2$", fontsize=6.5)
ax.tick_params(axis="x", labelsize=6.5)
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.plot([], [], color=COL["seed0"], lw=1.6, marker="o", ms=3.6, label="read seed 0")
ax.plot([], [], color=COL["seed1"], lw=1.6, marker="o", ms=3.6, label="read seed 1")
ax.legend(fontsize=6, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "fig_encforest.pdf"))
fig.savefig(os.path.join(HERE, "figs", "fig_encforest.png"))
print("ok figure")
