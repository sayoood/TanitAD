import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = sys.argv[1]; d = json.load(open(src)); c = d["curve"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
cols = {"real": "#2b6cb0", "planted_B": "#b7791f"}
for ax, seed in zip(axes, ("seed0", "seed1")):
    for lab in ("real", "planted_B"):
        xs, ms = [], []
        for f in sorted({float(k.split("|")[1]) for k in c if k.startswith(seed)}):
            ds = [v[lab]["delta"] for k, v in c.items() if k.startswith(f"{seed}|") and float(k.split("|")[1]) == f]
            ax.scatter([f * 100] * len(ds), ds, s=14, color=cols[lab], alpha=0.45)
            xs.append(f * 100); ms.append(np.mean(ds))
        ax.plot(xs, ms, "-o", color=cols[lab], lw=2, ms=5, label={"real": "real label (lead gap)", "planted_B": "planted-B control (share 0.20)"}[lab])
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_title(f"MID-DEP-8x20, {seed.replace('seed', 'seed ')}"); ax.set_xlabel("training clips per fold (% of 146-clip pool)"); ax.grid(alpha=0.25)
axes[0].set_ylabel("ΔR² of the read over the EGO ridge"); axes[0].legend(loc="lower right", fontsize=8)
fig.suptitle("ADD173 stage 1 learning curve (T0, MEASURED; dots = clip draws, line = mean). Stage 2 doubles the clips.", fontsize=10)
fig.text(0.01, 0.01, f"source: {src.split('v8proof/')[-1]}  (card PREREG_V8F_PROOF_ADD173.md, row 250)", fontsize=7, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig("add173_curve.png", dpi=150)
for seed in ("seed0", "seed1"):
    print(seed, {k.split("|", 1)[1]: round(v["real"]["delta"], 4) for k, v in c.items() if k.startswith(seed)})
