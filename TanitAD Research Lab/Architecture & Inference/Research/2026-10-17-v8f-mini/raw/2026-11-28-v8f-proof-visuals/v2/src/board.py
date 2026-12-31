from pcommon import *
import textwrap
from matplotlib.patches import FancyBboxPatch, Rectangle
m = lambda v: float(np.mean(v)) * 100
d210 = J(f"{RC}/read/READ_RULEFC10K.json"); d211 = J(f"{RC}/e1r/read/READ_RULEE1R10K.json"); d213 = J(f"{RC}/e1a/read/READ_RULEE1A10K.json")
L10, L11, L13 = d210["levels"], d211["levels"], d213["levels"]
P211, P213 = d211["pairs"]["RE1"]["headway"], d213["pair"]["headway"]
LS = {k: J(f"{RC}/leadspeed/{k}/FULL.json") for k in ("box2_full", "box2_rep149", "box2_all", "box2_all149")}
small, big = ("box2_full", "box2_rep149"), ("box2_all", "box2_all149")
g = lambda keys, sp, q: float(np.mean([LS[k][sp][q] for k in keys]))
W_, B_ = J(WUA), J(A164)
N = J(A175N); C = N["contrast_vs_E0"]
near_d = [ps["delta"] for k, v in B_["cells"].items() if k.startswith("EVAL-NEAR") for ps in v["per_seed"]]
ag1 = [ps["delta"] for ps in W_["A1"]["L1|ag1_pos"]["per_seed"]]
lp = [ps["delta"] for c in ("L1", "L2", "L3") for ps in W_["A1"][f"{c}|lead_present"]["per_seed"]]
gains = [C[a][s]["delta"] for a in ("E1_s0", "E1_s1", "E1_s2") for s in ("seed0", "seed1")]
ep = [C["EP_s0"][s]["delta"] for s in ("seed0", "seed1")]
tok = lambda lab: lab.split()[0]
l1 = [W_["A1"]["L1|lead_present"]["label"], B_["cells"]["EVAL-NEAR|L1"]["label"], B_["cells"]["EVAL-MID|L1"]["label"],
      W_["A1"]["L1|ag1_pos"]["label"], W_["A1"]["L1|ag2_pos"]["label"]] + [W_["A1_tlin"][f"L1|{v}"]["label"] for v in ("lead_closing", "lead_rel_acc", "gap_change_2s")]
n_enc = sum(x.upper().startswith("ENCODED") for x in l1)
closing_labels = {W_["A1_tlin"][f"{c}|lead_closing"]["label"].split()[0] for c in ("L1", "L2", "L3")}
assert closing_labels == {"NOT-ENCODED"}

fig = plt.figure(figsize=(12, 16), facecolor=SURF)
header(fig, "TANITAD  ·  V8 PROOF FORK  ·  ACHIEVEMENTS BOARD  ·  2026-12-05",
       "What the proof programme has shown so far",
       "One tile per positive result, with its tier. Each tile also names what it does not show.\nNumbers are read from the result files named at the foot of each tile.")
tiles = []


def tile(y, h, kicker, title, tier, body, big_txt, big_sub, src, color):
    ax = fig.add_axes([0.06, y, 0.88, h]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02", fc="#f4f3ef", ec=GRID, lw=1.2))
    ax.add_patch(Rectangle((0, 0.0), 0.012, 1, fc=color, ec="none"))
    ax.text(0.03, 0.88, kicker, fontsize=10.5, color=color, fontweight="bold", va="center")
    ax.text(0.03, 0.74, title, fontsize=17, color=INK, fontweight="bold", va="center")
    ax.text(0.97, 0.88, tier, fontsize=10.5, color=INK2, fontweight="bold", va="center", ha="right")
    body = chr(10).join(textwrap.fill(par, 82) for par in body.split(chr(10)))
    ax.text(0.03, 0.40, body, fontsize=10.2, color=INK, va="center", linespacing=1.5)
    ax.text(0.80, 0.50, big_txt, fontsize=26, color=color, fontweight="bold", va="center", ha="center")
    ax.text(0.80, 0.24, big_sub, fontsize=9.6, color=INK2, va="center", ha="center", linespacing=1.4)
    ax.text(0.03, 0.07, src, fontsize=8, color=MUTED, va="center")
    return ax


H_ = 0.150
y0 = 0.655
tile(y0, H_, "RESULT 1  ·  ROWS 210, 211, 213", "The distance rule", "T1-kin/hb0.2  ·  MEASURED",
     f"Checking the gap at every step (and forecasting the lead) lowers unsafe moments from {m(L10['H_RLcK']['U']):.1f} % to {m(L10['H_RLcE1FC']['U']):.1f} %,\n"
     f"contact from {m(L11['H_RQ50K']['C']):.1f} % to {m(L11['H_RQ50KE1']['C']):.1f} %, and contact after 6 s of own driving from {m(L13['H_RQ50K_P30']['C']):.1f} % to {m(L13['H_RQ50KE1_P30']['C']):.1f} %.\n"
     f"Price: {P211['F']['pooled']*100:+.1f} points of windows ending more than 10 m behind (row 211).\nThe lead car does not react; not driving performance on a real road.",
     f"{m(L11['H_RQ50K']['C']):.1f} to {m(L11['H_RQ50KE1']['C']):.1f} %", "contact, row 211\n3 model seeds", "rulefc/read/READ_RULEFC10K.json, e1r/read/READ_RULEE1R10K.json, e1a/read/READ_RULEE1A10K.json", BLUE)
tile(y0 - (H_ + 0.008), H_, "RESULT 2  ·  ROWS 215 TO 217", "A camera-only head reads the lead's closing speed", "T0  ·  MEASURED",
     f"On 443 unseen clips the correlation r moves from {g(small, 'held_out', 'S'):.2f} to {g(big, 'held_out', 'S'):.2f} when trained on 3,984 clips instead of 1,500 (bar 0.30).\n"
     f"On the 141 evaluation clips it moves from {g(small, 'eval141', 'S'):.2f} to {g(big, 'eval141', 'S'):.2f}; the gain there is within about the seed spread.\n"
     f"The lead's acceleration is not read: r {g(big, 'held_out', 'A'):.2f} on unseen clips (bar 0.30).\nA diagnostic of camera tokens on logged frames.",
     f"r {g(big, 'held_out', 'S'):.2f}", "closing speed, unseen clips\n2 training seeds", "rulefc/leadspeed/{box2_full,box2_rep149,box2_all,box2_all149}/FULL.json", ORANGE)
tile(y0 - 2 * (H_ + 0.008), H_, "RESULT 3  ·  ROWS 221 TO 247", "World understanding: what the model knows", "T0  ·  MEASURED",
     f"The state carries whether a lead exists (ENCODED at L1, L2, L3 and tokens; gain over ego motion {min(lp):+.2f} to {max(lp):+.2f}) and the lead's\n"
     f"distance under 30 m (evaluation clips, gain {min(near_d):+.2f} to {max(near_d):+.2f}); the planner reads the lead's image cells (A5: {W_['A5']['FINAL']}).\n"
     f"It does not carry how the lead moves: closing speed reads NOT-ENCODED at every level, and from 30 m out no linear read finds the distance.",
     f"{n_enc} of {len(l1)}", "variables read ENCODED at L1\n(see poster 4)", "wua/results/WUA_CARD.json, wua/add164/results/RESULT_ADD164.json", AQUA)
tile(y0 - 3 * (H_ + 0.008), H_, "RESULT 4  ·  ROW 253 AND NOTE N1", "Fine-tuning the encoder makes distance readable", "T0  ·  MEASURED",
     f"With a distance loss on a small adapter, the 30 to 60 m lead distance becomes readable on all three encoder seeds: gain over the frozen\n"
     f"encoder {min(gains):+.2f} to {max(gains):+.2f} R², lower bounds above zero at both read seeds; the shuffled-label control reads {ep[0]:+.3f} and {ep[1]:+.3f}.\n"
     f"Ego speed is kept for E1. Row 253's verdict stays {N['verdict']['outcome']}; note N1 reads {N['N1']['reading']}.",
     f"{min(gains):+.2f} to {max(gains):+.2f}", "gain in read R² over E0\n3 encoder seeds, 2 read seeds", "C:/Users/Admin/v8proof_runs/add175/RESULT_ADD175.json, n1/RESULT_ADD175_N1.json", RED if False else "#8a5fd6")
footer(fig, "TIERS: T1-kin/hb0.2 = the model's own actions drive a kinematic rollout over logged camera frames, the lead car does not react. T0 = a diagnostic on logged camera frames.\n"
       "NEITHER TIER IS DRIVING PERFORMANCE ON A REAL ROAD. EVIDENCE CLASS: MEASURED (ours). Intervals, where shown, are 95 % paired bootstraps (episode-cluster for T1-kin rows, clip-cluster for row 253).\n"
       "Row numbers are rows H-V8F-PROOF-nnn of GOALS_AND_CLAIMS.md. Posters 1 to 4 carry the full figures.")
fig.savefig(f"{OUT}/achievements_board.png", dpi=150, facecolor=SURF); plt.close(fig)
print(min(lp), max(lp), min(near_d), max(near_d), ag1, g(big, "held_out", "A"))
