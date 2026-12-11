from pcommon import *
from matplotlib.patches import FancyBboxPatch
W = J(WUA); B = J(A164)
cols = ["L1", "L2", "L3", "TOK-MEAN"]
colname = ["L1  (0.2 s)", "L2  (0.4 s)", "L3  (0.8 s)", "encoder tokens"]


def norm(lab):
    u = lab.upper()
    if u.startswith("ENCODED"): return "ENCODED"
    if u.startswith("PARTIAL"): return "PARTIAL"
    if u.startswith("NOT"): return "NOT"
    return "NOT VALID"


def a1(var, src="A1"):
    return [norm(W[src][f"{c}|{var}"]["label"]) for c in cols]


def near(binname):
    out = []
    for c in cols:
        out.append(norm(B["cells"][f"EVAL-{binname}|{c}"]["label"]))
    return out


def far_both():
    out = []
    for c in cols:
        l = {norm(B["cells"][f"EVAL-{b}|{c}"]["label"]) for b in ("MID", "FAR")}
        out.append("NOT" if l == {"NOT"} else "MIXED")
    return out


rows = [
    ("Is there a lead car?", "lead present", a1("lead_present"), True),
    ("How far is it, under 30 m?", "lead gap, under 30 m", near("NEAR"), True),
    ("How far is it, 30 m and beyond?", "lead gap, 30 m and beyond", far_both(), False),
    ("Where is the nearest agent?", "nearest agent position", a1("ag1_pos"), True),
    ("Where is the 2nd agent?", "2nd agent position", a1("ag2_pos"), True),
    ("How fast is the lead closing?", "lead closing speed", a1("lead_closing", "A1_tlin"), False),
    ("Is the lead speeding up or braking?", "lead relative acceleration", a1("lead_rel_acc", "A1_tlin"), False),
    ("Will the gap change in the next 2 s?", "gap change over 2 s", a1("gap_change_2s", "A1_tlin"), False),
]
COL = {"ENCODED": (AQUA, "#ffffff"), "PARTIAL": (AMBER, "#ffffff"), "NOT": ("#ecebe6", INK2), "NOT VALID": ("#ecebe6", INK2), "MIXED": (AMBER, "#ffffff")}
assert all(r[2][1] in ("ENCODED", "PARTIAL", "NOT") for r in rows[:1])

fig = plt.figure(figsize=(12, 16), facecolor=SURF)
header(fig, "TANITAD  ·  V8 PROOF FORK  ·  RESULT 4  ·  WORLD UNDERSTANDING CARD ADD155, ROWS 221 TO 247",
       "What the model knows about the road ahead",
       "The model's internal state knows where the lead and the nearest agents are, and how far the lead is when it is under 30 m.\nIt does not know how they move: closing speed and braking are not in the state at any level.")
ax = fig.add_axes([0.0, 0.34, 1.0, 0.43]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
x0, cw, lw_ = 0.40, 0.135, 0.34
top = 0.93; rh = 0.108
for j, cn in enumerate(colname):
    ax.text(x0 + j * cw + cw / 2 - 0.005, top + 0.03, cn, ha="center", va="center", fontsize=11, color=INK, fontweight="bold")
for i, (q, nm, cells, good) in enumerate(rows):
    y = top - (i + 1) * rh + 0.01
    ax.text(0.06, y + rh / 2 + 0.008, q, ha="left", va="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(0.06, y + rh / 2 - 0.022, nm, ha="left", va="center", fontsize=9.5, color=MUTED)
    for j, c in enumerate(cells):
        fc, tc = COL[c]
        ax.add_patch(FancyBboxPatch((x0 + j * cw, y + 0.012), cw - 0.012, rh - 0.03, boxstyle="round,pad=0,rounding_size=0.008", fc=fc, ec="none"))
        ax.text(x0 + j * cw + (cw - 0.012) / 2, y + rh / 2 - 0.003, c if c != "MIXED" else "MIXED", ha="center", va="center", fontsize=11.5, color=tc, fontweight="bold")
# separators between known and not known
ysep = top - 5 * rh + 0.007
ax.plot([0.20, 0.94], [ysep] * 2, color=MUTED, lw=1.2, ls=(0, (4, 3)))
ax.text(0.06, top + 0.03, "WHERE THINGS ARE", fontsize=9.5, color=MUTED, fontweight="bold", va="center")
ax.text(0.06, ysep - 0.008, "HOW THEY MOVE", fontsize=9.5, color=MUTED, fontweight="bold", va="center")

# imagination and use strip
a5 = W["A5"]["FINAL"]; a2 = W["A2"]["IMAG-L1"]["label"]; a3 = W["A3"]["L1|k10|lead_gap"]["label"]; a4 = W["A4"]["L1|k10|lon|lead_gap"]["label"]
fig.text(0.06, 0.329, "And does the model use it, or imagine it forward?", fontsize=13, color=INK, fontweight="bold")
sl = [("Planner reads the lead's image cells", a5, AQUA if a5 == "USED" else MUTED),
      ("Imagined lead gap vs the ego's own acceleration (A4)", a4, RED),
      ("Imagined lead gap, skill over copying the present (A3, 1 to 6 s)", a3, MUTED),
      ("Imagined lead gap tells apart ego-matched pairs (A2)", a2, MUTED)]
for i, (t, lab, c) in enumerate(sl):
    y = 0.302 - i * 0.027
    fig.text(0.06, y, t, fontsize=11, color=INK, va="center")
    fig.add_artist(FancyBboxPatch((0.62, y - 0.009), 0.15, 0.018, boxstyle="round,pad=0,rounding_size=0.004", fc=c, ec="none", transform=fig.transFigure))
    fig.text(0.695, y, lab, fontsize=10.5, color="#ffffff" if c != "#ecebe6" else INK2, ha="center", va="center", fontweight="bold")
fig.text(0.06, 0.19, "How to read it", fontsize=13, color=BLUE, fontweight="bold")
plain(fig, 0.176, "• ENCODED: a linear read of that level's state finds the variable beyond what ego motion alone explains, above the card's bar and above shuffled-label controls.\n"
      "  PARTIAL: some, below the bar.  NOT: not found.  The levels L1, L2, L3 are the model's state at 0.2, 0.4 and 0.8 s.\n"
      "• Lead gap: encoded under 30 m at every level (row 241); from 30 m out no linear read of this frozen encoder finds it (rows 241 to 247).\n"
      "• Closing speed, the lead's acceleration and the 2 s gap change are NOT found at any level, also with 1 s of state history.\n"
      "• What the model uses: the lead's own image cells (masking them changes the plan); what it does not do is imagine the lead forward.", 10.4)
footer(fig, "TIER T0: world-model diagnostics on logged frames. They are NOT driving performance on a real road.\n"
       "EVIDENCE CLASS: MEASURED (ours), eval-141 (141 clips, 68 with a lead), stage B RH_s0..s2, linear probes, 95 % episode-cluster bootstrap.\n"
       "SOURCES: F:/TanitAD-scratch/v8proof/wua/results/WUA_CARD.json (A1, A1_tlin, A2 to A5),\n"
       "wua/add164/results/RESULT_ADD164.json (lead gap by distance); wua/WORLD_UNDERSTANDING_CARD_SUMMARY.md.")
fig.savefig(f"{OUT}/poster4_world_understanding.png", dpi=150, facecolor=SURF); fig.savefig(f"{OUT}/poster4_world_understanding.pdf", facecolor=SURF); plt.close(fig)
for r in rows: print(r[1], r[2])
print(a5, a4, a3, a2)
