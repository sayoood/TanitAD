"""animlib.py -- tiny frame renderer: a scene function draws onto a 128 x 72 data-unit axes (1280 x 720 px), frames are piped to ffmpeg (libx264)."""
import subprocess, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.backends.backend_agg import FigureCanvasAgg
import imageio_ffmpeg

W, H = 128.0, 72.0
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def make_fig(px_w=1280, px_h=720, dpi=100):
    fig = plt.figure(figsize=(px_w / dpi, px_h / dpi), dpi=dpi, facecolor=SURF)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, canvas, ax


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


def prog(t, t0, t1):
    return min(max((t - t0) / (t1 - t0), 0.0), 1.0)


def fade(t, t0, dur=0.6):
    return ease(prog(t, t0, t0 + dur))


def T(ax, x, y, s, size=16, color=INK, alpha=1.0, ha="left", va="center", weight="normal", **kw):
    if alpha <= 0.01: return None
    return ax.text(x, y, s, fontsize=size, color=color, alpha=alpha, ha=ha, va=va, fontweight=weight, **kw)


def rich_line(ax, fig, x, y, parts, size=20, alpha=1.0, weight="normal"):
    """parts: list of (text, color, alpha). Places pieces left to right by measured width."""
    r = fig.canvas.get_renderer(); cx = x
    inv = ax.transData.inverted()
    for s, c, a in parts:
        t = ax.text(cx, y, s, fontsize=size, color=c, alpha=a * alpha, ha="left", va="center", fontweight=weight)
        bb = t.get_window_extent(r); x0 = inv.transform((bb.x0, bb.y0))[0]; x1 = inv.transform((bb.x1, bb.y0))[0]
        cx += (x1 - x0)
        if a <= 0.01: t.set_visible(False)
    return cx


def car(ax, x, y, length, color, width=3.0, alpha=1.0, braking=False, label=None, z=5):
    """top-down car, x = rear bumper, y = centre of lane (data units)."""
    ax.add_patch(FancyBboxPatch((x, y - width / 2), length, width, boxstyle="round,pad=0,rounding_size=0.8", fc=color, ec=SURF, lw=1.5, alpha=alpha, zorder=z))
    ax.add_patch(Rectangle((x + length * 0.62, y - width * 0.36), length * 0.2, width * 0.72, fc=SURF, alpha=0.55 * alpha, zorder=z + 1, lw=0))
    if braking:
        ax.add_patch(Rectangle((x, y - width * 0.4), length * 0.07, width * 0.8, fc=RED, zorder=z + 2, lw=0))


def lane(ax, y, x0, x1, half=3.6, scroll=0.0):
    ax.add_patch(Rectangle((x0, y - half), x1 - x0, 2 * half, fc="#ecebe6", ec="none", zorder=1))
    ax.plot([x0, x1], [y - half, y - half], color=MUTED, lw=1.2, zorder=2); ax.plot([x0, x1], [y + half, y + half], color=MUTED, lw=1.2, zorder=2)
    d = 8.0; k0 = int((x0 - scroll) // d) - 1
    for k in range(k0, k0 + int((x1 - x0) / d) + 3):
        xs = k * d + scroll
        a, b = max(xs, x0), min(xs + 4.0, x1)
        if b > a: ax.plot([a, b], [y, y], color="#cfcec8", lw=2, zorder=2)


def bracket(ax, xa, xb, y, color, label=None, size=15, alpha=1.0, tick=1.2):
    ax.plot([xa, xa, xb, xb], [y - tick, y, y, y - tick], color=color, lw=2.2, alpha=alpha, zorder=6, solid_capstyle="round")
    if label: T(ax, (xa + xb) / 2, y + 2.2, label, size=size, color=color, ha="center", alpha=alpha, weight="bold")


def render(scene, duration, fps, path, progress=True):
    fig, canvas, ax = make_fig()
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", str(fps), "-i", "-",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(duration * fps)
    for i in range(n):
        t = i / fps
        ax.clear(); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
        scene(ax, fig, t)
        canvas.draw()
        p.stdin.write(np.asarray(canvas.buffer_rgba()).tobytes())
        if progress and i % (fps * 5) == 0: print(f"  {path} t={t:.0f}/{duration:.0f}s", flush=True)
    p.stdin.close(); p.wait(); plt.close(fig)
    print("wrote", path, os.path.getsize(path) // 1024, "KB")
