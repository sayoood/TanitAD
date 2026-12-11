from pcommon import *
R, N = J(A175), J(A175N)
C, F, RC_ = N["contrast_vs_E0"], N["f1_vs_E0"], N["read_cells"]
names = N["names_MID"]
e1 = ["E1_s0", "E1_s1", "E1_s2"]
gains = [C[a][s]["delta"] for a in e1 for s in ("seed0", "seed1")]
g_lo, g_hi = min(gains), max(gains)
e0r = [RC_["E0"]["r2_full"], RC_["E0"]["seed1"]["r2_full"]]
e1r = [RC_[a]["r2_full"] if s == "seed0" else RC_[a]["seed1"]["r2_full"] for a in e1 for s in ("seed0", "seed1")]
ok_all = all(C[a][s]["ci"][0] > 0 for a in e1 for s in ("seed0", "seed1"))
assert ok_all and N["N1"]["reading"] == "N1-REPLICATES" and R["verdict"]["outcome"] == "UNDECIDED"
fig = plt.figure(figsize=(12, 16), facecolor=SURF)
header(fig, "TANITAD  ·  V8 PROOF FORK  ·  RESULT 3  ·  CARD ADD175, ROW 253 AND NOTE N1",
       "Training the camera encoder with a distance\nloss makes mid-range distance readable",
       f"The frozen encoder cannot show how far the car ahead is at 30 to 60 m: the read scores R² {e0r[0]:+.3f} and {e0r[1]:+.3f} (about zero).\n"
       f"With the encoder fine-tuned on a distance loss, all 3 encoder seeds read it (R² {min(e1r):+.2f} to {max(e1r):+.2f}), ego speed kept.")
# ---- panel A: forest of gains
fig.text(0.06, 0.793, "A. Gain in read R² over the frozen encoder E0, per encoder seed and read seed (95 % paired clip bootstrap)", fontsize=12.5, color=INK, fontweight="bold")
ax = fig.add_axes([0.36, 0.555, 0.34, 0.21]); ax.set_facecolor(SURF)
rows = [(f"E1 encoder seed {a[-1]}", s, C[a][s], ORANGE) for a in e1 for s in ("seed0", "seed1")] + [("EP control", s, C["EP_s0"][s], GREY) for s in ("seed0", "seed1")]
ys = np.arange(len(rows))[::-1].astype(float)
ys = ys - np.array([0.0 if i < 6 else 0.0 for i in range(len(rows))])
for y, (lab, s, r, c) in zip(ys, rows):
    lo, hi, mid = r["ci"][0], r["ci"][1], r["delta"]
    ax.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="round", zorder=3); ax.scatter([mid], [y], s=70, color=c, edgecolor=SURF, linewidth=2, zorder=4)
    ax.text(-0.065, y, f"{lab} · read seed {s[-1]}", ha="right", va="center", fontsize=10.5, color=INK)
    ax.text(0.405, y, f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]", va="center", fontsize=9.6, color=INK2)
ax.axvline(0, color=MUTED, lw=1.2, zorder=2)
ax.set_xlim(-0.06, 0.40); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_yticks([]); ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ("left", "bottom"): ax.spines[s].set_visible(False)
ax.tick_params(axis="x", labelsize=10, colors=INK2, length=0)
ax.set_xlabel("gain in out-of-fold R² of the lead-distance read vs E0 (same rows)", fontsize=10, color=INK2)
# ---- panel B: names
fig.text(0.06, 0.505, "B. The name each arm got, exactly as read (rule of card ADD173 section 4)", fontsize=12.5, color=INK, fontweight="bold")
fig.text(0.06, 0.482, "arm", fontsize=10, color=MUTED, fontweight="bold"); fig.text(0.20, 0.482, "name as read", fontsize=10, color=MUTED, fontweight="bold")
fig.text(0.62, 0.482, "read R², read seed 0 / 1", fontsize=10, color=MUTED, fontweight="bold")
for i, a in enumerate(["E0", "E1_s0", "E1_s1", "E1_s2", "EP_s0"]):
    y = 0.462 - i * 0.021
    nm = names[a]; col = AQUA if nm.endswith("ENCODED") else (INK2)
    lab = {"E0": "E0 frozen", "E1_s0": "E1 seed 0", "E1_s1": "E1 seed 1", "E1_s2": "E1 seed 2", "EP_s0": "EP control"}[a]
    fig.text(0.06, y, lab, fontsize=11, color=INK, va="center")
    fig.text(0.20, y, nm, fontsize=11, color=col, va="center", fontweight="bold", family="monospace")
    fig.text(0.62, y, f"{RC_[a]['r2_full']:+.3f} / {RC_[a]['seed1']['r2_full']:+.3f}", fontsize=11, color=INK, va="center")
fig.text(0.06, 0.352, "ENCODED and WITHHELD are the names as the rule granted them. E1 seed 1 reads WITHHELD (the name was not granted) and still gains at both read seeds.",
         fontsize=9.6, color=INK2, va="center")
# ---- panel C: forgetting guard
fig.text(0.06, 0.322, "C. Forgetting check f1: change in ego-speed read R² vs E0 (95 % interval; ego speed read from the same tokens)", fontsize=12.5, color=INK, fontweight="bold")
ax2 = fig.add_axes([0.36, 0.205, 0.34, 0.095]); ax2.set_facecolor(SURF)
rr = [(f"E1 encoder seed {a[-1]}", F[a]["ego_speed"], ORANGE, F[a]["ego_speed"]["FORGETS"]) for a in e1] + [("EP control", F["EP_s0"]["ego_speed"], GREY, F["EP_s0"]["ego_speed"]["FORGETS"])]
yy = np.arange(len(rr))[::-1].astype(float)
for y, (lab, r, c, fg) in zip(yy, rr):
    lo, hi = r["ci"]; mid = r["delta"]
    ax2.plot([lo, hi], [y, y], color=c, lw=3, solid_capstyle="round", zorder=3); ax2.scatter([mid], [y], s=70, color=c, edgecolor=SURF, linewidth=2, zorder=4)
    ax2.text(-0.165, y, lab, ha="right", va="center", fontsize=10.5, color=INK)
    ax2.text(0.085, y, f"{mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]  forgets: {'yes' if fg else 'no'}", va="center", fontsize=9.6, color=INK2)
ax2.axvline(0, color=MUTED, lw=1.2, zorder=2)
ax2.set_xlim(-0.16, 0.08); ax2.set_ylim(-0.6, len(rr) - 0.4); ax2.set_yticks([]); ax2.xaxis.grid(True, color=GRID, zorder=0); ax2.set_axisbelow(True)
for s in ("left", "bottom"): ax2.spines[s].set_visible(False)
ax2.tick_params(axis="x", labelsize=10, colors=INK2, length=0)
fig.text(0.06, 0.178, "How to read it", fontsize=13, color=BLUE, fontweight="bold")
ep = C["EP_s0"]
plain(fig, 0.163, f"• E0 is the deployed frozen encoder. E1 is the same encoder with a small low-rank adapter trained only to predict the lead's distance.\n  EP is the control: same images and steps, distance labels shuffled across clips. EP's gain over E0 is {ep['seed0']['delta']:+.3f} and {ep['seed1']['delta']:+.3f}: zero.\n"
      f"• All three E1 seeds gain {g_lo:+.2f} to {g_hi:+.2f} R², lower bounds above zero at both read seeds. EP lowers ego-speed R² ({F['EP_s0']['ego_speed']['delta']:+.3f}), so it is a control only.\n"
      f"• Honest status: row 253's verdict stays {R['verdict']['outcome']} (it needs ENCODED at both of its seeds; seed 1 reads WITHHELD). Note N1 reads {N['N1']['reading']}.", 10.2)
footer(fig, "TIER T0: a perception diagnostic (a read of camera tokens on logged frames). It is NOT driving performance on a real road. No driving model was trained or changed.\n"
       "EVIDENCE CLASS: MEASURED (ours). Intervals: 95 % paired clip bootstrap (B 2,000, same resamples for both arms), 292 clips in the 30 to 60 m bin; it answers\n"
       "'another draw of clips', so the three encoder seeds speak for training variance. SOURCES: C:/Users/Admin/v8proof_runs/add175/RESULT_ADD175.json (row 253),\n"
       "n1/RESULT_ADD175_N1.json (note N1); cards PREREG_V8F_PROOF_ADD175.md and PREREG_V8F_PROOF_ADD175_N1.md.")
fig.savefig(f"{OUT}/poster3_encoder_distance.png", dpi=150, facecolor=SURF); fig.savefig(f"{OUT}/poster3_encoder_distance.pdf", facecolor=SURF); plt.close(fig)
print("ok", g_lo, g_hi, e0r, e1r)
