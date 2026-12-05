"""Motion graphic for poster 3. Scenes 1-2 are an ILLUSTRATION (labelled on screen); scenes 3-5 read RESULT_ADD175_N1.json."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animlib import *
from pcommon import J, A175N, OUT, AMBER, GREY
N = J(A175N)
C, F, RCL = N["contrast_vs_E0"], N["f1_vs_E0"], N["read_cells"]
E1 = ["E1_s0", "E1_s1", "E1_s2"]
DUR, FPS = 42.0, 20
BOX = "#ecebe6"


def box(ax, x, y, w, h, fc=BOX, ec=MUTED, lw=1.6, a=1.0, z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, alpha=a, zorder=z))


def arrow(ax, x0, y0, x1, y1, c=INK2, a=1.0, lw=2.4):
    if a <= 0.02: return
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=lw, color=c, alpha=a, zorder=6))


def pipeline(ax, t, a, tuned, read_txt, read_col):
    """camera -> encoder -> tokens -> distance read; a = overall alpha."""
    y = 38
    box(ax, 6, y - 6, 20, 12, a=a); T(ax, 16, y + 1.5, "camera", 15, INK, a, "center", weight="bold"); T(ax, 16, y - 2.5, "front frame", 11, INK2, a, "center")
    arrow(ax, 26.5, y, 34, y, a=a)
    ec = ORANGE if tuned else BLUE
    box(ax, 34.5, y - 7, 28, 14, fc="#ffffff", ec=ec, lw=2.6, a=a)
    T(ax, 48.5, y + 3.2, "camera encoder", 15, INK, a, "center", weight="bold")
    T(ax, 48.5, y - 2.0, "adapter trained on distance" if tuned else "FROZEN", 11.5, ec, a, "center", weight="bold")
    arrow(ax, 63, y, 70, y, a=a)
    box(ax, 70.5, y - 6, 20, 12, a=a); T(ax, 80.5, y + 1.5, "tokens", 15, INK, a, "center", weight="bold"); T(ax, 80.5, y - 2.5, "8 x 20 grid", 11, INK2, a, "center")
    arrow(ax, 91, y, 98, y, a=a)
    box(ax, 98.5, y - 7, 24, 14, fc="#ffffff", ec=read_col, lw=2.6, a=a)
    T(ax, 110.5, y + 3.2, "distance read", 15, INK, a, "center", weight="bold"); T(ax, 110.5, y - 2.0, read_txt, 12, read_col, a, "center", weight="bold")


def scene(ax, fig, t):
    ax.add_patch(Rectangle((0, 0), W, H, fc=SURF, ec="none", zorder=0))
    T(ax, 4, 67.5, "Can the model see how far the car ahead is?", 24, INK, 1, weight="bold")
    # ---- scene 1: 0-10 frozen
    if t < 10.5:
        a = fade(t, 0.3) * (1 - prog(t, 10.0, 10.5))
        lane(ax, 14, 6, 122, half=5)
        car(ax, 12, 14, 14, BLUE, 3.4, a); car(ax, 12 + 24 + 22 * ease(prog(t, 2, 6)), 14, 14, ORANGE, 3.4, a)
        T(ax, 80, 22, "lead car at 30 to 60 m", 13, INK2, a, "center")
        pipeline(ax, t, a, False, "R² about 0", RED)
        T(ax, 64, 53, "The deployed encoder is frozen. From its tokens the read cannot tell how far a lead 30 to 60 m away is.", 14.5, INK, fade(t, 3.5), "center")
        T(ax, 64, 49, f"Measured: R² {RCL['E0']['r2_full']:+.3f} and {RCL['E0']['seed1']['r2_full']:+.3f} at two read seeds.", 14, RED, fade(t, 5.5), "center", weight="bold")
        T(ax, 4, 3, "ILLUSTRATION: the cars are a drawing; the two R² values are measured (row 253, E0).", 11, MUTED, a)
    # ---- scene 2: 10-18 fine-tune
    if 10 <= t < 18.5:
        a = fade(t, 10.2) * (1 - prog(t, 18.0, 18.5))
        lane(ax, 14, 6, 122, half=5)
        car(ax, 12, 14, 14, BLUE, 3.4, a); car(ax, 58, 14, 14, ORANGE, 3.4, a)
        pipeline(ax, t, a, t > 12.5, "learning" if t < 16 else "readable", ORANGE if t > 12.5 else RED)
        T(ax, 64, 53, "Fine-tune the encoder with a small adapter, trained only on the true distance to the lead.", 14.5, INK, fade(t, 11), "center")
        # loss arrow from true distance back to the encoder
        la = fade(t, 12.5) * (1 - prog(t, 18.0, 18.5))
        ax.plot([110, 110, 48.5, 48.5], [26, 24, 24, 29.5], color=ORANGE, lw=2.4, alpha=la, zorder=6, ls=(0, (4, 3)))
        arrow(ax, 48.5, 27.5, 48.5, 30.5, ORANGE, la)
        T(ax, 80, 21, "distance loss: true distance minus read", 12.5, ORANGE, la, "center", weight="bold")
        T(ax, 64, 46, "The control EP gets the same images and steps with shuffled distances.", 13.5, INK2, fade(t, 15), "center")
        T(ax, 4, 3, "ILLUSTRATION: a schematic of the recipe in card ADD175, not a measurement.", 11, MUTED, a)
    # ---- scene 3: 18-31 three seeds
    if 18 <= t < 31.5:
        a = fade(t, 18.3) * (1 - prog(t, 31.0, 31.5))
        T(ax, 4, 60.5, "Three encoder seeds, read at two read seeds: gain in R² over the frozen encoder", 15.5, INK2, a, weight="bold")
        x0, gx = 22.0, 215.0
        base = 12.0
        ax.plot([x0, x0 + 0.5 * 1000 * 0.001 + 90], [base, base], color=MUTED, lw=1.4, alpha=a, zorder=3)
        scale = 85.0
        for i, arm in enumerate(E1 + ["EP_s0"]):
            tt = 19.3 + i * 1.8
            g = ease(prog(t, tt, tt + 1.4))
            col = ORANGE if arm != "EP_s0" else GREY
            for k, s in enumerate(("seed0", "seed1")):
                r = C[arm][s]; xx = x0 + i * 24 + k * 8
                hh = max(r["delta"], 0.0) * scale
                ax.add_patch(Rectangle((xx, base), 6.5, hh * g + 0.0001, fc=col, ec="none", alpha=a, zorder=4))
                if g > 0.98:
                    ax.plot([xx + 3.25] * 2, [base + max(r["ci"][0], 0) * scale, base + r["ci"][1] * scale], color=INK, lw=1.8, alpha=a * fade(t, tt + 1.4, 0.4), zorder=6)
                    T(ax, xx + 3.25, base + max(r["ci"][1], 0.0) * scale + 2.4, f"{r['delta']:+.2f}", 11, INK, a * fade(t, tt + 1.4, 0.4), "center", weight="bold")
            T(ax, x0 + i * 24 + 7.25, base - 3.0, {"E1_s0": "E1 seed 0", "E1_s1": "E1 seed 1", "E1_s2": "E1 seed 2", "EP_s0": "EP control"}[arm], 12, INK, a, "center")
            nm = N["names_MID"][arm].split("-")[-1]
            T(ax, x0 + i * 24 + 7.25, base - 6.4, nm, 10.5, AQUA if nm == "ENCODED" else MUTED, a * fade(t, tt + 1.4, 0.4), "center", weight="bold")
        T(ax, x0 + 7.25 + 30, base - 9.8, "names as read in the result file", 10, MUTED, a, "center")
        T(ax, 112, 45, "Lines: 95 % paired\nclip bootstrap.\nBars: read seed 0\n(left), read seed 1\n(right).", 11.5, INK2, a * fade(t, 25), "center")
        T(ax, 64, 66, "", 1)
    # ---- scene 4: 31-38 forgetting + status
    if 31 <= t < 39:
        a = fade(t, 31.3) * (1 - prog(t, 38.6, 39.0))
        T(ax, 4, 58, "Does it forget what the tokens already held?", 17, INK, a, weight="bold")
        for i, arm in enumerate(E1):
            r = F[arm]["ego_speed"]
            T(ax, 6, 50 - i * 6.5, f"{arm.replace('_s', ' seed ')}: ego-speed R² change {r['delta']:+.3f}  [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]   forgets: {'yes' if r['FORGETS'] else 'no'}", 14.5, INK, a * fade(t, 32 + i * 0.8), weight="bold")
        T(ax, 6, 29, "Ego speed read from the tokens is unchanged for all three E1 seeds.", 14.5, INK2, a * fade(t, 35))
        T(ax, 6, 22, f"Row 253 verdict: {N['verdict']['outcome']}.   Note N1: {N['N1']['reading']}.", 17, ORANGE, a * fade(t, 36), weight="bold")
    # ---- scene 5: 39-42 stamp
    if t >= 38.8:
        a = fade(t, 38.9, 0.5)
        T(ax, 64, 42, "Training the camera encoder with a distance loss makes mid-range distance readable", 17.5, INK, a, "center", weight="bold")
        T(ax, 64, 36, "on three of three seeds, without forgetting ego speed.", 17.5, INK, a, "center", weight="bold")
        T(ax, 64, 26, "TIER T0, MEASURED: a read of camera tokens on logged frames. Not driving performance on a real road.", 12.5, INK2, a, "center")
        T(ax, 64, 22, "Source: RESULT_ADD175.json (row 253) and RESULT_ADD175_N1.json (note N1). Intervals: 95 % paired clip bootstrap.", 11.5, MUTED, a, "center")


if __name__ == "__main__":
    render(scene, DUR, FPS, f"{OUT}/explainer_encoder_distance.mp4")
