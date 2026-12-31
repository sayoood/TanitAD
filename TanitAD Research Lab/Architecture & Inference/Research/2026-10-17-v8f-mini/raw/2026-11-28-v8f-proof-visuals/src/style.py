import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
names = {f.name for f in fm.fontManager.ttflist}
FONT = "Segoe UI" if "Segoe UI" in names else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# validated reference palette (dataviz skill, light mode): slot 1 blue = baseline, slot 2 orange = new rule
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#85847f", "#e3e2dd"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
