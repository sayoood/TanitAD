"""pcommon.py -- helpers copied from the pack-1 posters.py (header / footer / plain / style) plus loaders for the v2 sources."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *
import numpy as np
OUT = "F:/TanitAD-scratch/v8proof/visuals/v2"
A175 = "C:/Users/Admin/v8proof_runs/add175/RESULT_ADD175.json"
A175N = "C:/Users/Admin/v8proof_runs/add175/n1/RESULT_ADD175_N1.json"
WUA = "F:/TanitAD-scratch/v8proof/wua/results/WUA_CARD.json"
A164 = "F:/TanitAD-scratch/v8proof/wua/add164/results/RESULT_ADD164.json"
RC = "F:/TanitAD-scratch/v8proof/rulefc"
GREY = "#b9b8b2"
AMBER = "#d9a21b"

def J(p): return json.load(open(p))

def style(ax, ylabel=None):
    ax.set_facecolor(SURF); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", colors=INK2, labelsize=11, length=0); ax.tick_params(axis="x", length=0, labelsize=12, colors=INK)
    if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=11)

def header(fig, kicker, title, sub):
    fig.text(0.06, 0.965, kicker, fontsize=13, color=BLUE, fontweight="bold")
    fig.text(0.06, 0.94, title, fontsize=30, color=INK, fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.06, 0.865, sub, fontsize=14.5, color=INK2, va="top", linespacing=1.45)

def footer(fig, lines):
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.105, 0.105], color=GRID, lw=1.5))
    fig.text(0.06, 0.095, lines, fontsize=8.8, color=INK2, va="top", linespacing=1.5)

def plain(fig, y, text, size=14):
    fig.text(0.06, y, text, fontsize=size, color=INK, va="top", linespacing=1.5)
