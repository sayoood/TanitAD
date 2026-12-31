#!/usr/bin/env python3
"""The launch gate of the HAct 2 trainer. Suite check, pass file and argv rules are ``hact_gate.py``'s (and through it ``launch_gate.py``'s); this file adds the profiles and the checks of the second version.

    hact2_gate.py suite  --tree T --baseline B --commit C --want-tree SHA --out DIR                 G-SUITE, CPU only, shared by all arms of one commit
    hact2_gate.py run    --profile h2-W0 --argv-file F --tree T --commit C --want-tree SHA --suite DIR/G-SUITE.json --out DIR      (a run that looks around: also --held-out D.npz,R1.npz)
    hact2_gate.py exec   --pass-file F --argv-file F            verify, then the trainer on exactly that argv

Seven checks, each also with a fault planted on purpose; a fault that is not caught FAILS the gate."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import sys
import tarfile
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STACK = os.path.dirname(HERE)
for _p in (HERE, STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hact2_around as AR  # noqa: E402
import hact2_free as FR  # noqa: E402
import hact2_train as TR  # noqa: E402
import hact_gate as G  # noqa: E402
import launch_gate as L  # noqa: E402
from tanitad.models import hact2 as H  # noqa: E402
from tanitad.models import vehicle as V  # noqa: E402

result, CHECKS = G.result, G.CHECKS
RECIPE = {"k-free": "0", "around": "0.0", "back": "0", "hide": "0.0", "w-spread": "0.0", "cams": "0.0", "w-far": "0.0", "w-man": "0.0", "p-goal": "0.0", "own": "0", "d": "160", "wm-depth": "2", "enc-depth": "4", "p-cmd": "0.05", "p-dir": "0.05", "p-hum": "0.01", "base-drop": "0.5", "w-sel": "1.0", "w-haz": "0.2", "w-occ": "0.5", "w-jepa": "0.1", "w-goal": "0.1", "w-ref": "0.05", "w-sig": "0.0005", "w-idm": "1.0", "path": "drawn", "ahead": "middle", "w-gap": "0.0", "mirror": "0.0", "turn": "0.0", "shift": "0.0", "drop": "0.0", "older": "0", "eye-rank": "0", "eye-blocks": "0", "eye-lr": "0.0", "start": "none", "truth": "0", "soft": "0.0",
          "batch": "32", "k-top": "16", "k-rand": "32", "lr": "0.0003", "wd": "0.02", "warmup": "300", "clip": "1.0", "ema": "0.999", "precision": "bf16", "device": "cuda"}
#: W = the world model at three clocks; C = the matched control that reads the present map at every future place; P and Q = the same pair without the levels' free correction (they speak only through what they predict; no price on the distance to the human, because no part of the score can answer it); M and N = P and Q without the planning loss (every belief is taught by its own label only); G and H = M and N that also learn the room a plan leaves; D and K = M and N on the drive the car makes of a plan, E = G on that drive; a = the 25,163 scenes of the first version, f = all training scenes
MAP, LEFT_OUT = {"mirror": "0.5", "turn": "10.0", "shift": "2.0"}, {"drop": "0.1"}      # against learning scenes by heart: how a training scene is laid out, and values left out
PROFILES = {f"h2-{n}{sz}{s}": {"expect": dict(RECIPE, future=fut, say=say, seed=str(s), passes=p, **more), "max_hours": h, "scenes": sc}
            for n, fut, say, more in (("W", "imagined", "free", {}), ("C", "copy", "free", {}), ("P", "imagined", "factors", {"p-hum": "0.0"}), ("Q", "copy", "factors", {"p-hum": "0.0"}),
                                     ("M", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0"}), ("N", "copy", "factors", {"p-hum": "0.0", "w-sel": "0.0"}),
                                     ("G", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", "ahead": "corners", "w-gap": "0.2"}), ("H", "copy", "factors", {"p-hum": "0.0", "w-sel": "0.0", "ahead": "corners", "w-gap": "0.2"}),
                                     ("D", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", "path": "driven"}), ("K", "copy", "factors", {"p-hum": "0.0", "w-sel": "0.0", "path": "driven"}),
                                     ("E", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", "path": "driven", "ahead": "corners", "w-gap": "0.2"}),
                                     ("R", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", **MAP, **LEFT_OUT}), ("U", "copy", "factors", {"p-hum": "0.0", "w-sel": "0.0", **MAP, **LEFT_OUT}),
                                     ("S", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", **MAP}), ("V", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", **LEFT_OUT}),
                                     ("L", "imagined", "factors", {"p-hum": "0.0", "w-sel": "0.0", "older": "2"}), ("Y", "copy", "factors", {"p-hum": "0.0", "w-sel": "0.0", "older": "2"})) for sz, p, h, sc in (("a", "10", 3.0, (25000, 25400)), ("f", "8", 9.0, (75000, 90000))) for s in (0, 1)}
#: T goes on from the full run M after three of its eight passes (its averaged weights) for two more passes over all training scenes while the picture encoder learns, too; B does the same with the encoder left as published
START = "8c01f5a718fb17e8"
#: weight of the term that keeps a level's own space spread out, as the card seals it
SPREAD = "0.002"
PROFILES.update({f"h2-{n}f{s}": {"expect": dict(RECIPE, future="imagined", say="factors", seed=str(s), passes="2", **{"p-hum": "0.0", "w-sel": "0.0", "lr": "0.0002", "start": START}, **more), "max_hours": h, "scenes": (75000, 90000)}
                 for n, more, h in (("T", {"eye-rank": "32", "eye-blocks": "8", "eye-lr": "0.0001"}, 11.0), ("B", {}, 2.0)) for s in (0, 1)})
#: Z and A = T and B with the simulated scenes as a third pack
PROFILES.update({f"h2-{n}f{s}": {**PROFILES[f"h2-{of}f{s}"], "max_hours": h, "scenes": (130000, 141000)} for n, of, h in (("Z", "T", 15.0), ("A", "B", 4.0)) for s in (0, 1)})
#: X = B with the first twenty archives of simulated scenes only
PROFILES.update({f"h2-Xf{s}": {**PROFILES[f"h2-Bf{s}"], "max_hours": 4.0, "scenes": (99000, 102000)} for s in (0, 1)})
#: O = B that is also given where road users are, on one half of the drives (0 or 1): a teacher, never a car; I = B that learns four fifths of how a plan ends and how far the reference gets from the teacher that did not train on that drive
PROFILES.update({f"h2-Of{s}": {"expect": dict(PROFILES[f"h2-Bf{s}"]["expect"], truth="1"), "max_hours": 1.5, "scenes": (37000, 46000)} for s in (0, 1)})
PROFILES.update({f"h2-If{s}": {**PROFILES[f"h2-Bf{s}"], "expect": dict(PROFILES[f"h2-Bf{s}"]["expect"], soft="0.8"), "max_hours": 2.5} for s in (0, 1)})
#: J = T whose pictures come as a set of cameras, cut into another set in half of the steps, whose upper levels say more (strategic 6 to 30 s, named manoeuvres), with 16 scenes of our augmented set beside every 32: everything T learns from stays
PROFILES.update({f"h2-Jf{s}": {**PROFILES[f"h2-Tf{s}"], "expect": dict(PROFILES[f"h2-Tf{s}"]["expect"], **{"cams": "0.5", "w-far": "0.05", "w-man": "0.05", "own": "16"}), "max_hours": 15.0} for s in (0, 1)})
#: F = every level predicts in a latent space of its own: Fj on the recipe of J, Ft on that of T; the card's rule says which of the two runs
PROFILES.update({f"h2-F{of.lower()}{s}": {**PROFILES[f"h2-{of}f{s}"], "expect": dict(PROFILES[f"h2-{of}f{s}"]["expect"], **{"w-spread": SPREAD}), "max_hours": h} for of, h in (("J", 16.0), ("T", 12.0)) for s in (0, 1)})
#: V = card H-HACT2-23, arm Vf0: T with six cameras around the car, rows of the ground map behind it, its own motion hidden in part of the scenes and the levels of J (from navtrain only). It takes over the names h2-Vf0
#: and h2-Vf1 from the arm that only left values out (``h2-V``, full size), which this gate therefore no longer starts
PROFILES.update({f"h2-Vf{s}": {**PROFILES[f"h2-Tf{s}"], "expect": dict(PROFILES[f"h2-Tf{s}"]["expect"], **{"around": "0.7", "back": "20", "hide": "0.5", "cams": "0.5", "w-far": "0.05", "w-man": "0.05"}), "max_hours": 26.0} for s in (0, 1)})
#: the card's other mix of cameras, for steps that would take more than 14 s: a quarter of them with all six, three tenths with a random part, the rest with today's picture
PROFILES.update({f"h2-Vf{s}-short": {**PROFILES[f"h2-Vf{s}"], "expect": dict(PROFILES[f"h2-Vf{s}"]["expect"], around="0.55")} for s in (0, 1)})
#: Tp = card H-HACT2-25: T that also learns how 48 plans of HAct 2's own making end, beside the planner's 48
PROFILES.update({f"h2-Tp{s}": {**PROFILES[f"h2-Tf{s}"], "expect": dict(PROFILES[f"h2-Tf{s}"]["expect"], **{"k-free": "48"}), "max_hours": 13.0} for s in (0, 1)})
#: Uf = card H-HACT2-28, the arm that has every part: V, with a latent space of its own per level (F) and 48 plans of its own making (Tp). It takes over the names h2-Uf0 and h2-Uf1 from the copy control of R (``h2-U``, full size),
#: which this gate therefore no longer starts; ``-short`` is V's other mix of cameras
PROFILES.update({f"h2-Uf{s}{q}": {**PROFILES[f"h2-Vf{s}{q}"], "expect": dict(PROFILES[f"h2-Vf{s}{q}"]["expect"], **{"w-spread": SPREAD, "k-free": "48"}), "max_hours": 30.0} for s in (0, 1) for q in ("", "-short")})
#: Np and Nu = card H-HACT2-21: Tp and Uf with the further moments of known recordings outside Las Vegas as a third pack (front pictures only); no option differs from the twin's
PROFILES.update({f"h2-{n}{s}": {**PROFILES[f"h2-{of}{s}"], "max_hours": h, "scenes": (138000, 146200)} for n, of, h in (("Np", "Tp", 20.0), ("Nu", "Uf", 30.0)) for s in (0, 1)})
#: Ug = card H-HACT2-29: Uf goes on learning from the averaged weights the joined run Uf0 ended with, on the scenes of Nu (``-known``: on the scenes Uf0 had); no other option differs from Uf's
START_UG = "f83981f0d2b2ac8d"
PROFILES.update({f"h2-Ug{s}{q}": {**PROFILES[f"h2-{of}{s}"], "expect": dict(PROFILES[f"h2-{of}{s}"]["expect"], start=START_UG)} for s in (0, 1) for q, of in (("", "Nu"), ("-known", "Uf"))})
#: what no lever sets, as literals, so that a changed default is seen
MODEL = dict(d_cell=96, dp=256, nx=40, ny=24, n_nav=4, n_ego=3, tau=0.25)
CLOCKS = {"SAY_SCALE": 4.5, "SAY_KEY": 0.05, "CLOCK": (0.5, 1.0, 2.0), "ROLL": (4, 6, 4), "READ_T": ((0.5, 1.0, 1.5, 2.0), (2.5, 3.0, 3.5, 4.0, 5.0, 6.0), (4.0, 6.0)), "FRAME_T": (-0.5, 0.0, 1.0, 2.0, 4.0, 6.0), "OLDER_T": (-1.0, -1.5)}
WEIGHTS = {"w_sel": ("sel",), "w_haz": ("haz",), "w_ref": ("ref",), "w_goal": ("goal_O", "goal_T", "goal_S"), "w_occ": ("occ_now", "occ_O", "occ_T", "keep_O", "keep_T", "keep_S"), "w_jepa": ("see_O", "see_T", "see_S"), "w_sig": ("sig",), "w_idm": ("idm",), "w_gap": ("gap",), "w_far": ("far", "next", "light"), "w_man": ("lat", "lon", "six"), "w_spread": ("spread_O", "spread_T", "spread_S")}
FIXED = {"com": 0.05, "prog": 0.1}
TERMS = {"imagined": tuple(FIXED) + sum(WEIGHTS.values(), ())}
TERMS["copy"] = tuple(t for t in TERMS["imagined"] if t not in ("occ_O", "occ_T") and not t.startswith(("see_", "spread_", "keep_")))
LIVE_STEPS = 60


def terms_of(c: TR.FitConfig) -> tuple:
    """The loss terms an arm must show; the room around a plan exists only in the arms that teach it."""
    out = tuple(t for t in TERMS[c.future] if (t != "gap" or c.w_gap > 0) and (t not in WEIGHTS["w_far"] or c.w_far > 0) and (t not in WEIGHTS["w_man"] or c.w_man > 0) and (not t.startswith(("spread_", "keep_")) or c.w_spread > 0))
    return out + tuple("own_" + t for t in out if c.own and t in OWN_TERMS)


OWN_TERMS = sum((WEIGHTS[k] for k in ("w_goal", "w_occ", "w_jepa", "w_sig", "w_idm", "w_far", "w_man", "w_spread")), ())      # what scenes without plans teach
NONE = ("none",) * 7                                                       # start file, encoder, a teacher's beliefs, labels of the levels, scenes of our own set, lists of side pictures, plans of its own making


def sources(a) -> tuple:
    return a.start_file, a.weights, a.soft_file, a.levels, a.own_pack, a.around_files, a.free_plans


def scenes(c: TR.FitConfig, packs: str, cells: str, device: str, src: tuple, limit: int = 0, look: bool = True, **k):
    """The data as the trainer builds it for this configuration."""
    d = TR.Scenes(packs, cells, device, limit=limit, older=c.older, pictures=src[1] if c.eye_rank and look else "none", truth=c.truth, soft=src[2] if c.soft else "none", levels=src[3] if c.w_far or c.w_man else "none", cams=c.cams > 0,
                  around=src[5] if c.around or c.back else "none", back=c.back, free=src[6] if c.k_free else "none", **k)
    d.own = TR.Own(src[4], device, limit=200 if limit else 0) if c.own else None
    return d


def around_seen(m, opt, ema, d, c: TR.FitConfig):
    """``around`` off one real step that looks all around: did the side tiles of every scene that has side pictures reach the model; the shares of the three kinds of steps off the rule itself. 0 = no side tile is seen."""
    st = next((q for q in range(400) if TR.cameras(c, q)[0] == "six"), None) if c.around else 0
    if st is None:
        return "no step looks all around"
    got, ls, kept, loss = [], getattr(m, "look_set", None), [], m.loss
    if ls is None:
        return 0.0
    m.look_set = lambda t, k, f=None: (got.append(int(t["side"].sum()) if "side" in t else 0), ls(t, k, f))[1]
    m.loss = lambda q: (kept.append(q), loss(q))[1]
    try:
        TR.train_step(m, opt, ema, d, c, st)
    finally:
        del m.look_set, m.loss
    if not got or not got[0]:
        return 0.0
    if c.back:                                                             # the road users far behind reach the loss: without them it is another number
        q, two = kept[0], []
        for z in (q, {**q, "rear": {**q["rear"], "box_ok": torch.zeros_like(q["rear"]["box_ok"])}}):
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                two.append(float(m.loss(z)["m_side_occ_now"]))
        if two[0] == two[1]:
            return "the road users far behind reach no loss"
    ep, i = divmod(st, d.n // c.batch)
    rows = TR.order(d.n, c, ep)[i * c.batch:(i + 1) * c.batch].numpy()
    want = int((d.around.where[rows] >= 0).sum()) if d.around is not None else 0
    kinds = [TR.cameras(c, q)[0] for q in range(6000)]
    six, part = kinds.count("six") / len(kinds), kinds.count("part") / len(kinds)
    if got[0] != want:
        return f"{got[0]} side tiles seen where the scenes have {want}"
    return c.around if abs(six - (c.around - TR.PART)) < 0.025 and abs(part - TR.PART) < 0.025 else round(six + part, 3)


def new_levers(m, opt, ema, d, c: TR.FitConfig) -> dict:
    """``own`` and ``cams`` off one real step whose pictures are cut: how many scenes of the other set teach, at what weight, and into how many cameras each picture really went; the share of such steps off the rule itself."""
    if not c.own and not c.cams:
        return {"own": 0, "cams": 0.0}
    today = lambda q: TR.cameras(c, q)[0] == "today"
    st = next(q for q in range(2000) if today(q) and len(TR.layout(c, q)) > 2) if c.cams else 0
    n, tiles, kept, wl, ls = [], [], {}, m.world_loss, getattr(m, "look_set", None)
    m.world_loss = lambda q, *h: (n.append(len(q["ego"])), wl(q, *h))[1]
    m.look_set = lambda t, k, f=None: (tiles.append((len(t["scene"]), len(torch.unique(t["scene"])))), ls(t, k, f))[1]
    try:
        TR.train_step(m, opt, ema, d, c, st, lambda mm, lo, q: kept.update(lo=lo))
    finally:
        del m.world_loss, m.look_set
    lo, v = {k: float(x.detach()) for k, x in kept["lo"].items() if k != "out"}, {}
    part = lambda p: sum(getattr(c, w) * sum(lo.get(p + t, 0.0) for t in ts) for w, ts in WEIGHTS.items())
    fits = abs(part("") + sum(w * lo[t] for t, w in FIXED.items()) + sum(n) / c.batch * part("own_") - lo["total"]) < 2e-3 * max(1.0, abs(lo["total"]))
    v["own"] = sum(n) if fits else f"{sum(n)}, at another weight than ours"
    share = float(np.mean([TR.layout(c, q) != TR.FULL for q in range(10000) if today(q)][:3000]))
    v["cams"] = 0.0 if not hasattr(m, "cams") else c.cams if abs(share - c.cams) < 0.03 and tiles and all(a == len(TR.layout(c, st)) * b for a, b in tiles) else round(share, 3)
    return v


def free_seen(m, opt, ema, d, c: TR.FitConfig):
    """``k_free`` off one real step: how many plans stand behind the planner's in what the loss reads, and whether they are plans of that scene's own list, each with its own labels and without a planner's ranking."""
    kept, loss = [], m.loss
    m.loss = lambda q: (kept.append(q), loss(q))[1]
    try:
        TR.train_step(m, opt, ema, d, c, 0)
    finally:
        del m.loss
    b, n = kept[0], kept[0]["base"].shape[1] - c.k_top - c.k_rand
    if n <= 0 or d.free is None:
        return n
    rows, at = TR.order(d.n, c, 0)[: c.batch].to(d.device), slice(-n, None)
    same = (b["cand"][:, at, None] == d.free["cand"][rows][:, None]).all(-1).all(-1)                      # [B, n, all of the scene's]
    if not bool(same.any(-1).all()):
        return f"{n} plans, not all of the scene's own list"
    for k in ("pdms", "t_fail", "prog", "ddc", "off_cmd", "terms"):         # some plan of the list with this path has exactly these labels
        v, w = b[k][:, at, None], d.free[k][rows][:, None].to(b[k])
        eq = v == w
        same = same & (eq.flatten(3).all(-1) if eq.dim() > 3 else eq)
    if not bool(same.any(-1).all()) or bool(b["base"][:, at].any()) or not bool((b["cand_ok"][:, at] == 1).all()):
        return f"{n} plans with other labels, or with a planner's ranking"
    i = same.int().argmax(-1)
    best = d.free["key"][rows].topk(n // 3, -1).values
    more = (i[:, :, None] == i[:, None]).sum(-1) > same.sum(-1)            # a plan stands here more often than in the list, which itself holds exact copies: on 1 of 32 real scenes 48 plans drawn rightly were 42 different ones
    if not torch.equal(d.free["key"][rows].gather(1, i[:, : n // 3]), best) or bool(more.any()):
        return f"{n} plans, the first third not the best, or plans twice"
    return n


SAY_PARTS = ("res.", "w_cmd.", "mix")


def argv_refusals(prof: dict, argv: list, tap: str) -> list:
    """The first version's rules on this trainer's options. The encoder block is the card's, given to the gate by its own argument."""
    old = G.TR
    try:
        G.TR = TR
        return G.argv_refusals({"expect": {**prof["expect"], "tap": tap}}, argv)
    finally:
        G.TR = old


def check_hyg(fit_cls=TR.FitConfig, model_cls=H.HAct2Config) -> dict:
    old = G.TR
    try:
        G.TR = TR
        return G.check_hyg(fit_cls, model_cls)
    finally:
        G.TR = old


# ------------------------------------------------------------------------------------------------ G-DVB
def price(m, b: dict, what: str) -> float:
    """What one broken wish costs, read off the loss: two plans of equal true score, the pick (its key is far ahead) breaks the wish, the other does not."""
    q = {k: v[:1] for k, v in b.items() if torch.is_tensor(v)}
    if "cams" in b:                                                        # the first scene's cameras
        q["cams"] = {k: v[b["cams"]["scene"] == 0] for k, v in b["cams"].items()}
    for k in ("cand", "base", "off_cmd", "pdms", "ddc", "t_fail", "prog", "com", "cand_ok", *(("soft_haz",) if "soft_haz" in q else ())):      # everything a scene holds per plan, a teacher's beliefs too
        q[k] = q[k][:, :1].repeat(1, 2, *[1] * (q[k].dim() - 2)).clone()
    q["base"], q["cand_ok"] = q["base"].new_tensor([[300.0, -300.0]]), torch.ones_like(q["cand_ok"])
    q["off_cmd"], q["ddc"], q["log_ok"] = torch.zeros_like(q["off_cmd"]), torch.ones_like(q["ddc"]), torch.ones_like(q["log_ok"])
    q["log_xy"] = q["log_xy"].clone()
    q["log_xy"][:, 7] = q["cand"][:, 0, 7]
    if what == "p_cmd":
        q["off_cmd"][:, 0] = 1
    elif what == "p_dir":
        q["ddc"][:, 0] = 0
    else:
        q["cand"][:, 0, 7, 1] += 4.0
    keep, m.cfg.base_drop = m.cfg.base_drop, 0.0                           # the pick must stay put; hidden rankings are measured on their own
    hide, m.cfg.hide = m.cfg.hide, 0.0                                     # and so is the hidden motion
    v = float(m.loss(q)["sel"])
    m.cfg.base_drop, m.cfg.hide = keep, hide
    return round(v / (4.0 if what == "p_hum" else 1.0), 5)


def laid_out(q: dict, pose: torch.Tensor, path: str) -> list:
    """For every scene in which the plans spread: was it mirrored, how far was its map turned (degrees) and moved (metres)? Read off the places where the model followed the plans, against the plans it was given."""
    p = q["cand"].float() if path == "drawn" else V.driven(q["cand"].float(), q["ego"][:, 0].float() * 10, q["ego"][:, 1].float() * 3)[..., :2]
    out = []
    for a, b in zip(p.flatten(1, 2).double(), pose[..., :2].flatten(1, 2).double()):
        if float(a[:, 0].std()) < 3 or float(a[:, 1].std()) < 0.5:
            continue                                                       # the car stands, or all plans go straight on: a mirror changes nothing there
        fits = []
        for flip in (1.0, -1.0):
            x = a * a.new_tensor([1.0, flip])
            u, v = x - x.mean(0), b - b.mean(0)
            t = torch.atan2((u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum(), (u * v).sum())
            rot = lambda z: torch.stack([torch.cos(t) * z[..., 0] - torch.sin(t) * z[..., 1], torch.sin(t) * z[..., 0] + torch.cos(t) * z[..., 1]], -1)
            fits.append((float((rot(u) - v).norm(dim=-1).mean()), flip < 0, abs(float(torch.rad2deg(t))), float((b.mean(0) - rot(x.mean(0))).abs().max())))
        out.append(min(fits)[1:])
    return out


def eyes_built(m, d, c: TR.FitConfig) -> tuple:
    """(rank, blocks) of the corrections as they really reach the encoder: with corrections put in by hand, the outputs of which blocks change?"""
    vit, seen = TR.encoder(d.pictures, c.tap, d.device), {}
    im = TR.Steps(d, c)[0][1][:2]
    h = [k.register_forward_hook(lambda mod, i, o, j=j: seen.setdefault(j, []).append(o.detach().clone())) for j, k in enumerate(vit.blocks)]
    with torch.no_grad():
        keep = m.eyes.b.clone()
        m.eyes.b.zero_()
        a = TR.look(m.eyes, vit, im)
        m.eyes.b.copy_(torch.randn(keep.shape, generator=torch.Generator().manual_seed(0)).to(keep) * 0.05)
        b = TR.look(m.eyes, vit, im)
        m.eyes.b.copy_(keep)
    for k in h:
        k.remove()
    ch = [j for j in seen if not torch.equal(*seen[j])]
    n = len(vit.blocks)
    return (m.eyes.a.shape[2], n - ch[0]) if ch and ch == list(range(ch[0], n)) and not torch.equal(a, b) else (0, 0)


def measure(c: TR.FitConfig, packs: str, cells: str, device: str, n: int = 200, src: tuple = NONE) -> dict:
    """What a run with this configuration really does, read off built objects and real steps -- never off the configuration."""
    d = scenes(c, packs, cells, device, src, max(n, 3 * c.batch))
    bld = lambda q, dev=device: TR.build(q, dev, src[0] if q.start != "none" else "none", d.basis)
    m, opt, ema = bld(c)
    v, total = {}, TR.steps_total(d.n, c)
    init = [p.detach().cpu() for p in m.parameters()]
    same = [s for s in range(4) if all(torch.equal(a, b) for a, b in zip(bld(dataclasses.replace(c, seed=s), "cpu")[0].parameters(), init))]
    head = {k: x.cpu() for k, x in m.state_dict().items() if not k.startswith(("eyes.", "truth.", "cams.", "far.", "man.", "space.", "keep.", "no_ego"))}
    eq = lambda w: all(torch.equal(x, w[k]) for k, x in head.items())

    def parent():                                                          # a parent with fewer rows behind the car lies in the last rows of ``pos`` and ``pos_s``
        k = torch.load(src[0], map_location="cpu", weights_only=False)
        return TR.grown(k["ema"], head, c.back - k["hact2"].get("back", 0))
    v["start"] = "none" if eq(bld(dataclasses.replace(c, start="none"), "cpu")[0].state_dict()) else TR.sha16(src[0]) if src[0] != "none" and eq(parent()) else "neither"
    if v["start"] not in ("none", "neither") and len(same) > 1:             # every weight comes from the file: the seed shows in the order of the scenes alone
        same = [s for s in same if torch.equal(TR.order(d.n, c, 0), TR.order(d.n, dataclasses.replace(c, seed=s), 0))]
    v["seed"] = same[0] if len(same) == 1 and torch.equal(TR.order(d.n, c, 0), TR.order(d.n, dataclasses.replace(c, seed=same[0]), 0)) else None
    v["d"], v["enc_depth"], v["wm_depth"] = m.pos.shape[0], len(m.enc), len(m.wm[0].blocks) if len({len(w.blocks) for w in m.wm}) == 1 else None
    rows_ = m.pos.shape[1]                                                  # rows of the ground map as built: all of them must say the same
    v["back"] = rows_ - MODEL["nx"] if m.cell_xy.shape[0] == rows_ == 2 * m.pos_s.shape[1] else "the maps do not have one number of rows"
    v["tap"] = d.rec["tap"]
    v["passes"] = total // (d.n // c.batch)
    peak = max(range(0, 2000), key=lambda s: TR.lr_at(s, 10 ** 6, c))
    v["warmup"] = peak if TR.lr_at(peak, 10 ** 6, c) == TR.lr_at(peak - 1, 10 ** 6, c) or peak else None
    v["warmup"] = next(s for s in range(2000) if TR.lr_at(s, 10 ** 6, c) >= TR.lr_at(peak, 10 ** 6, c)) + 1
    seen, types = {}, set()
    hook = m.fuse.register_forward_hook(lambda mod, i, o: types.add(o.dtype))
    before = {k: p.clone() for k, p in ema.items()}

    def look(mm, lo, step):
        norm = lambda own: float(torch.sqrt(sum([p.grad.float().pow(2).sum() for n_, p in mm.named_parameters() if p.grad is not None and n_.startswith("eyes.") == own] or [torch.zeros(())])))
        seen["lo"], seen["g"], seen["ge"] = lo, norm(False), norm(True)
    big = 10 ** 6 // (d.n // c.batch) * (d.n // c.batch)                    # far beyond the averaging's ramp; the learning rate is read from its rule below
    TR.train_step(m, opt, ema, d, c, big, look)
    hook.remove()
    v["precision"] = {torch.bfloat16: "bf16", torch.float32: "fp32"}.get(next(iter(types)) if len(types) == 1 else None)
    v["batch"] = int(seen["lo"]["out"]["score"].shape[0])
    own = [g for g in opt.param_groups if "scale" in g]
    v["eye_lr"] = 0.0 if not own else c.lr * own[0]["lr"] / opt.param_groups[0]["lr"] if len(own) == 1 and [id(p) for p in own[0]["params"]] == [id(p) for p in m.eyes.parameters()] else None
    v["eye_rank"], v["eye_blocks"] = eyes_built(m, d, c) if hasattr(m, "eyes") else (0, 0)
    v["lr"], v["wd"] = max(TR.lr_at(s, 10 ** 6, c) for s in range(2000)), opt.param_groups[0]["weight_decay"]
    k = "fuse.weight"
    p = m.state_dict()[k]
    v["ema"] = round(1 - ((ema[k] - before[k]).double().abs().sum() / (p - before[k]).double().abs().sum()).item(), 4)
    rows = torch.arange(min(64, d.n), device=device)
    cols = d.choose(rows, c.k_top, c.k_rand, torch.Generator(device=device).manual_seed(0))
    srt, lead = d.key[rows].argsort(-1, descending=True), 0
    while lead < cols.shape[1] and torch.equal(cols[:, lead], srt[:, lead]):
        lead += 1
    v["k_top"], v["k_rand"] = lead, cols.shape[1] - lead
    if bool((cols.sort(-1).values.diff(dim=-1) == 0).any()) or not bool(d.ok[rows].gather(1, cols).all()):
        v["k_rand"] = None                                                 # a plan twice, or one the planner had dropped
    m, opt, ema = bld(c)
    v.update(new_levers(m, opt, ema, d, c))
    m, opt, ema = bld(c)
    v["around"] = around_seen(m, opt, ema, d, c) if c.around else 0.0
    m, opt, ema = bld(c)
    v["k_free"] = free_seen(m, opt, ema, d, c)
    m, opt, ema = bld(c)
    nf = 2 if c.future == "copy" else len(H.FRAME_T)
    with torch.no_grad():
        X, y, hid, laid, left, gone = [], [], [], [], [], []
        hooks = [w.register_forward_hook(lambda mod, i, o: left.append((int(((o == 0) & (i[0] != 0)).sum()), int((i[0] != 0).sum())))) for w in m.modules() if isinstance(w, torch.nn.Dropout)]
        for i in range(20 if not c.w_far + c.w_man + c.w_spread else 32):               # the weight of every term: total against the terms on 20 (32) small batches
            torch.manual_seed(i)
            q = d.batch(torch.arange(i * 6, i * 6 + 6, device=device) % d.n, d.choose(torch.arange(i * 6, i * 6 + 6, device=device) % d.n, 2, 4, torch.Generator(device=device).manual_seed(i)), nf)
            q["pdms"], q["prog"] = q["pdms"] * (0.2 + 0.05 * i), q["prog"] * (1 + 0.1 * i)
            lo = m.loss(q)
            hid += (lo["out"]["base"].abs().amax(-1) == 0).tolist()
            gone += lo["out"]["hidden"].tolist() if "hidden" in lo["out"] else [[False, False]] * len(lo["out"]["base"])
            laid += laid_out(q, lo["out"]["pose"], c.path)
            f = {t: float(lo[t].double()) for t in lo if t != "out"}
            X.append([sum(f.get(t, 0.0) for t in ts) for ts in WEIGHTS.values()])
            y.append(f["total"] - sum(w * f[t] for t, w in FIXED.items()))
        X, y = np.array(X), np.array(y)
        live = np.abs(X).max(0) > 0
        w = np.zeros(len(WEIGHTS))
        s = np.abs(X[:, live]).max(0)
        w[live] = np.linalg.lstsq(X[:, live] / s, y, rcond=None)[0] / s
        v.update({k: float(np.round(x, 7)) if ok else getattr(c, k) for k, x, ok in zip(WEIGHTS, w, live)})
        v["base_drop"] = c.base_drop if abs(np.mean(hid) - c.base_drop) < 0.15 and (c.base_drop > 0 or not any(hid)) else round(float(np.mean(hid)), 3)      # 120 scenes
        for h in hooks:
            h.remove()
        near = lambda want, have, tol: want if abs(have - want) <= tol and (want > 0 or have < 1e-6) else round(float(have), 4)
        v["mirror"] = near(c.mirror, np.mean([q[0] for q in laid]), 0.2 if 0 < c.mirror < 1 else 0.0) if len(laid) >= 40 else None
        v["drop"] = near(c.drop, sum(q[0] for q in left) / max(sum(q[1] for q in left), 1), 0.01) if left else None
        for k, i in (("turn", 1), ("shift", 2)):                           # drawn evenly up to the declared size: the largest of so many draws lies just below it
            top = max((q[i] for q in laid), default=-1.0)
            want = getattr(c, k)
            v[k] = want if (0.85 * want <= top <= 1.001 * want + 1e-3 if want else 0 <= top < 1e-3) else round(top, 4)
        for what in ("p_cmd", "p_dir", "p_hum"):
            v[what] = price(m, q, what)
        m.eval()                                                           # from here on the model as it is read: nothing left out
        o = m.score(**TR.score_inputs(q))
        v["hide"] = 0.0                                                    # shares of the scenes without speed and without acceleration, and do the learned numbers reach the scores?
        g = np.array(gone, float)
        if hasattr(m, "no_ego") or g.any():
            all_ = torch.ones(len(q["ego"]), 2, dtype=torch.bool, device=device)
            reach = False
            if hasattr(m, "no_ego"):
                a = m.score(**TR.score_inputs(q), no_ego_of=all_)["score"]
                m.no_ego.add_(1.0)
                reach = not torch.equal(a, m.score(**TR.score_inputs(q), no_ego_of=all_)["score"])
                m.no_ego.sub_(1.0)
            sv, sa = g.mean(0)
            v["hide"] = c.hide if reach and abs(sa - c.hide) < 0.15 and abs(sv - c.hide / 2) < 0.12 else f"speed hidden in {sv:.3f}, acceleration in {sa:.3f} of the scenes, learned numbers reach the scores: {reach}"
        x = H.SAY_SCALE * (o["u"] - m.cfg.p_cmd * q["off_cmd"] - m.cfg.p_dir * (1 - o["ok"][..., 3]) - m.cfg.p_hum * (o["pose"][:, :, 7, :2].float() - o["goal"][1][:, None, :2].float()).norm(dim=-1).clamp_max(10) + H.SAY_KEY * q["base"]) - o["score"]
        y = ((o["pose"][:, :, 7, :2].float() - o["goal"][1][:, None, :2].float()).norm(dim=-1) - 1.0 - 0.1 * o["goal"][1][:, None, :2].float().norm(dim=-1)).clamp(0, 10)
        v["p_goal"] = 0.0 if c.say == "free" else round(float((x * y).sum() / (y * y).sum() / H.SAY_SCALE), 4) if float(y.max()) > 0.2 else "no plan leaves the goal, not measured"
        lab, tea = float(lo.get("m_haz_label", 0.0)), float(lo.get("m_haz_teacher", 0.0))
        v["soft"] = round((float(lo["haz"]) - lab) / (tea - lab), 4) if "m_haz_teacher" in lo and abs(tea - lab) > 1e-4 else 0.0      # how far the loss lies from the labels' towards the teacher's
        v["truth"] = 0                                                     # does what is told about road users reach the scores? (its last layer starts at 0, so it is opened by hand)
        if hasattr(m, "truth"):
            keep = m.truth[2].weight.clone()
            m.truth[2].weight.add_(0.1)
            v["truth"] = int(not torch.equal(m.score(**TR.score_inputs(q))["score"], m.score(**TR.score_inputs({**q, "truth": torch.zeros_like(q["truth"])}))["score"]))
            m.truth[2].weight.copy_(keep)
        v["older"] = 0                                                     # how many older pictures, taken away one by one, change what the model thinks of the plans
        for j in range(q["has_old"].shape[1] if "has_old" in q else 0):
            less = q["has_old"].clone()
            less[:, j] = False
            v["older"] += int(not torch.equal(m.score(**TR.score_inputs({**q, "has_old": less}))["score"], o["score"]))
        own = V.driven(q["cand"].float(), q["ego"][:, 0].float() * 10, q["ego"][:, 1].float() * 3)      # the reader's own spelling of the two inputs; ``test_vehicle`` holds the drive against NAVSIM's simulator
        v["path"] = "drawn" if torch.equal(o["pose"][..., :2], q["cand"].to(o["pose"])) else "driven" if torch.equal(o["pose"], own.to(o["pose"])) else "neither"
        v["future"] = "copy" if all(torch.equal(f[:, h], z) for f, z in zip(o["fut"], o["z"]) for h in range(f.shape[1])) else "imagined"
        frozen = {n for n, p in m.named_parameters() if not p.requires_grad}
        keep = {n: p.detach().clone() for n, p in m.named_parameters() if n.startswith(SAY_PARTS)}
        for n, p in m.named_parameters():                                  # what the free correction holds is changed: only an arm that uses it scores otherwise
            if n in keep:
                p.add_(0.7)
        x = m.score(**TR.score_inputs(q))["score"]
        for n, p in m.named_parameters():
            if n in keep:
                p.copy_(keep[n])
        v["say"] = "factors" if torch.equal(x, o["score"]) else "free"
        pts = []                                                           # the places a plan really looks at, caught on their way into the map; three lines ahead of the car or one
        old_uv = H.ground_uv
        H.ground_uv = lambda p, *r: (pts.append(p.detach()), old_uv(p, *r))[1]
        try:
            m.score(**TR.score_inputs(q))
        finally:
            H.ground_uv = old_uv
        i = int(o["pose"][:, :, 0, 3].argmax())                            # the fastest plan, first step of O
        at, pz = pts[0].flatten(0, 1)[i, 0], o["pose"].flatten(0, 1)[i, 0].float()
        lead = (at - pz[:2]) @ torch.stack([torch.cos(pz[2]), torch.sin(pz[2])])
        side = (at - pz[:2]) @ torch.stack([-torch.sin(pz[2]), torch.cos(pz[2])])
        far = lead > H.FRONT + 0.25 * float(pz[3])
        v["ahead"] = {(2, 1): "middle", (6, 3): "corners"}.get((int(far.sum()), len(set(np.round(side[far].cpu().numpy(), 2) + 0.0)))) if float(pz[3]) > 0.5 else "the car stands, not measured"
        dead = (("wm.", "see.") if v["future"] == "copy" else ("see.",) if hasattr(m, "space") else ()) + (SAY_PARTS if v["say"] == "factors" else ())
        if frozen != {n for n, _ in m.named_parameters() if dead and n.startswith(dead)}:
            v["future"] = f"{v['future']} with the wrong frozen parts"
        v["_steps"] = [f.shape[1] for f in o["fut"]]
    m.train()
    whole = m.loss
    m.loss = lambda q: (lambda r: {**r, "total": r["total"] * 1e4})(whole(q))     # the clip shows only on a gradient above it
    out = TR.train_step(m, opt, ema, d, c, 1, look)
    v["clip"] = round(seen["g"], 3) if float(out["grad_norm"]) > seen["g"] + 1e-3 and (not c.eye_rank or abs(seen["ge"] - seen["g"]) < 1e-2) else None
    v["_model"] = {k: getattr(m.cfg, k) for k in MODEL}
    return v


ALT = dict(k_free=24, around=0.45, back=0, hide=0.0, w_spread=0.004, cams=0.2, w_far=0.1, w_man=0.1, p_goal=0.02, own=8, soft=0.4, eye_rank=8, eye_blocks=3, eye_lr=3e-4, start="none", d=128, wm_depth=1, enc_depth=3, p_cmd=0.0, p_dir=0.0, p_hum=0.02, base_drop=0.0, w_sel=0.5, w_haz=0.1, w_occ=0.25, w_jepa=0.05, w_goal=0.05, w_ref=0.1, w_sig=0.001, w_idm=0.0, w_gap=0.1, mirror=1.0, turn=5.0, shift=1.0, drop=0.3, tap="x", seed=3, passes=9, batch=16, k_top=8, k_rand=8, lr=1e-3, wd=0.0, warmup=100,
           clip=0.5, ema=0.99, precision="fp32")


NOT_WITH = {"truth": ("mirror", "turn", "shift", "older"), "soft": ("mirror", "turn", "shift"), "cams": ("mirror", "older", "truth"), "w_spread": ("future",), "back": ("truth",), "hide": ("path", "older")}      # what the model refuses beside a teacher's map or a teacher's beliefs, or beside levels with spaces of their own; its refusals name the teacher, or imagination, or the hidden motion


def compare(declared: TR.FitConfig, got: dict) -> list:
    why = []
    for f in dataclasses.fields(TR.FitConfig):
        want, have = getattr(declared, f.name), got.get(f.name, "NOT MEASURED")
        ok = have == want
        if f.name == "ema":
            ok = isinstance(have, float) and abs(have - want) <= 0.1 * (1 - want) + 1e-4
        elif f.type == "float" and isinstance(have, (int, float)):
            ok = abs(have - want) <= 0.03 * abs(want) + 1e-6
        if not ok:
            why.append(f"{f.name}: declared {want}, built {have}")
    why += [f"model value {k}: {v} is not the card's {MODEL[k]}" for k, v in got["_model"].items() if v != MODEL[k]]
    why += [f"{k} is {getattr(H, k)}, the card says {v}" for k, v in CLOCKS.items() if getattr(H, k) != v]
    return why + ([] if got["_steps"] == list(CLOCKS["ROLL"]) else [f"steps rolled {got['_steps']}"])


def from_the_beginning(name: str, c: TR.FitConfig, start_file: str) -> dict:
    """What else changes when a fault is planted in ``name``: a checkpoint of another model is refused by the loader, so a fault in the model is planted in a run from the beginning. One in the picture encoder's corrections is
    planted on the checkpoint, unless that brings corrections of its own (their size is then settled)."""
    if name not in TR.MODEL or c.start == "none":
        return {}
    if name.startswith("eye_") and (start_file == "none" or not any(k.startswith("eyes.") for k in torch.load(start_file, map_location="cpu", weights_only=False)["ema"])):
        return {}
    return {"start": "none"}


def check_dvb(c: TR.FitConfig, packs: str, cells: str, device: str, src: tuple = NONE) -> tuple[dict, dict]:
    got = measure(c, packs, cells, device, src=src)
    ev = result("G-DVB", compare(c, got), {"built": {k: v for k, v in got.items() if k != "_model"}, "model": got["_model"]})
    miss = []
    named = all("older" in np.load(p).files for p in packs.split(","))
    for f in dataclasses.fields(TR.FitConfig):
        if f.name == "older" and not named:
            continue                                                       # this pack names no older pictures: a model that wants them cannot be built on it (the loader refuses)
        if f.name in ("cams", "w_far", "w_man", "own", "around", "back", "hide", "k_free") and not getattr(c, f.name) or f.name == "p_goal" and c.say == "free":
            continue                                                       # without the files they need the trainer refuses such a run; the free say refuses the price
        if f.name in ("eye_rank", "eye_blocks", "eye_lr") and not c.eye_rank or f.name == "start" and c.start == "none" or f.name == "soft" and not c.soft:
            continue                                                       # without the encoder's folder or a checkpoint such a run cannot be built (the trainer refuses); the profiles that have them plant all four
        a = {**ALT, "truth": 1 - c.truth, "older": 0 if c.older else 2, "future": "copy" if c.future == "imagined" else "imagined", "say": "free" if c.say == "factors" else "factors", "path": "drawn" if c.path == "driven" else "driven", "ahead": "middle" if c.ahead == "corners" else "corners"}[f.name]
        fresh = from_the_beginning(f.name, c, src[0])
        if f.name == "tap" or (f.name == "w_jepa" and c.future == "copy"):
            continue                                                       # the block comes from the cell file (planted below); without imagination the term does not exist
        if any(getattr(c, k) and f.name in v for k, v in NOT_WITH.items()):   # such a run cannot be built: the refusal is what must be seen, by name, and nothing else counts for it
            try:
                measure(dataclasses.replace(c, **{f.name: a}, **fresh), packs, cells, device, 100, src)
                miss.append(f"{f.name} built as {a} beside what excludes it was not refused")
            except ValueError as e:
                if "teacher" not in str(e) and "imagination" not in str(e) and "hidden motion" not in str(e):
                    raise
            continue
        if not any(w.startswith(f.name + ":") for w in compare(c, measure(dataclasses.replace(c, **{f.name: a}, **fresh), packs, cells, device, 100, src))):
            miss.append(f"{f.name} built as {a} was not seen")
    if not any(w.startswith("tap:") for w in compare(dataclasses.replace(c, tap="x"), got)):
        miss.append("another encoder block was not seen")
    return ev, {"planted": "each lever built with another value than declared", "caught": not miss, "missed": miss}


# ------------------------------------------------------------------------------------------------ G-LIVE
def tally(m, c: TR.FitConfig, g: dict, frozen: dict) -> None:
    """The size of the gradient of every parameter, added up in ``g`` (trained) or ``frozen``; with rows behind the car also that of those rows alone, which are new weights inside ``pos`` and ``pos_s``."""
    for n, p in m.named_parameters():
        d = g if p.requires_grad else frozen
        d[n] = d.get(n, 0.0) + (float(p.grad.abs().sum()) if p.grad is not None else 0.0)
    for n, rows in (("pos", c.back), ("pos_s", c.back // 2)):
        if rows:
            p = getattr(m, n)
            k = f"{n} (the rows behind)"
            g[k] = g.get(k, 0.0) + (float(p.grad[:, :rows].abs().sum()) if p.grad is not None else 0.0)


def cut_off_new(m, back: int) -> None:
    """Planted fault: the rows behind the car and the "not given" numbers take no gradient."""
    def none_behind(rows):
        def hook(g):
            g = g.clone()
            g[:, :rows] = 0
            return g
        return hook
    if back:
        m.pos.register_hook(none_behind(back))
        m.pos_s.register_hook(none_behind(back // 2))
    if hasattr(m, "no_ego"):
        m.no_ego.register_hook(lambda g: g * 0)


def live(a, c: TR.FitConfig, steps: int = LIVE_STEPS, mutate: str | None = None) -> tuple[dict, str]:
    """A real-data smoke of the real loop: every loss term present and finite, every trained parameter reached by a gradient, frozen ones by none."""
    out = tempfile.mkdtemp(prefix="live_", dir=a.out)
    b = argparse.Namespace(**{**vars(a.args), "out": out, "probe_steps": steps})
    g, terms, frozen = {}, {}, {}

    def look(m, lo, step):
        for k, v in lo.items():
            if k != "out":
                terms.setdefault(k, []).append(float(v.detach()))
        tally(m, c, g, frozen)
    old = H.HAct2.loss, TR.build, TR.see
    batch_ = TR.Scenes.batch
    try:
        if mutate == "blind":                                              # the encoder looks, but learns nothing from it
            deaf = lambda r: {**r, "cells": r["cells"].detach(), **({"cams": {**r["cams"], "cells": r["cams"]["cells"].detach()}} if "cams" in r else {}), **({"own": deaf(r["own"])} if "own" in r else {})}
            TR.see = lambda *q: deaf(old[2](*q))
        if mutate == "term":                                               # the failure times leave the loss, and nothing says so
            def loss(self, q):
                lo = old[0](self, q)
                lo["total"] = lo["total"] - self.cfg.w_haz * lo.pop("haz")
                return lo
            H.HAct2.loss = loss
        if mutate == "dead":                                               # a trained part that no loss reaches
            def bld(*q):
                m, opt, ema = old[1](*q)
                f = m.idm.forward
                m.idm.forward = lambda *x: f(*x).detach()
                return m, opt, ema
            TR.build = bld
        if mutate == "norear":                                             # the road users far behind are left out of the batches
            def bare(self, *q, **k):
                out = batch_(self, *q, **k)
                out.pop("rear", None)
                return out
            TR.Scenes.batch = bare
        if mutate == "newdead":                                            # the new weights take no gradient
            def cut_new(*q):
                m, opt, ema = old[1](*q)
                cut_off_new(m, c.back)
                return m, opt, ema
            TR.build = cut_new
        try:
            r = TR.run(b, look)
        except SystemExit as e:
            if mutate != "norear":
                raise
            return result("G-LIVE", [str(e)], {}), ""
    finally:
        H.HAct2.loss, TR.build, TR.see = old
        TR.Scenes.batch = batch_
    why = [f"loss term {k} is absent" for k in terms_of(c) if k not in terms]
    why += [f"undeclared loss term {k}" for k in terms if k not in terms_of(c) + ("total",) and not k.startswith("m_")]
    why += [f"{k} is not finite" for k, v in terms.items() if not np.isfinite(v).all()]
    mute = set()                                                           # our own set names no light: its term must then be there and stay 0
    if c.own:
        with np.load(a.args.own_pack) as z:
            mute = {"own_light"} if (z["light"] < 0).all() else set()
    why += [f"loss term {k} is {'not ' if k in mute else ''}0 on every step" for k in terms_of(c) if k in terms and bool(np.any(terms[k])) == (k in mute)]
    why += [f"no gradient reaches {n}" for n, v in g.items() if not v > 0]
    why += [f"a frozen part took a gradient: {n}" for n, v in frozen.items() if v != 0.0]
    if c.future == "copy" and not frozen:
        why.append("the arm without imagination has no frozen part")
    n_sc = sum(len(np.load(p)["token"]) for p in a.args.packs.split(","))
    n_steps = TR.steps_total(n_sc, c)
    if not a.prof["scenes"][0] <= n_sc <= a.prof["scenes"][1]:
        why.append(f"{n_sc} scenes are not the profile's {a.prof['scenes']}")
    det = {"terms_first_last": {k: [round(v[0], 5), round(v[-1], 5)] for k, v in terms.items()}, "trained_tensors": len(g), "frozen_tensors": len(frozen), "s_per_step": round(r["s_per_step"], 4), "scenes": n_sc,
           "steps": n_steps, "projected_hours": round(r["s_per_step"] * n_steps / 3600, 2), "smallest_gradient_sum": min(g.values())}
    if mutate is None and det["projected_hours"] > a.prof["max_hours"]:
        why.append(f"projected {det['projected_hours']} h is above the {a.prof['max_hours']} h this run may take")
    p = os.path.join(out, "probe.pt")
    if mutate is not None:
        os.remove(p)
    return result("G-LIVE", why, det), p


# ------------------------------------------------------------------------------------------------ G-CLOCK
def check_clock(P: dict, relabel, keys: list, index: dict) -> dict:
    """Paths, places, boxes, failure times and true scores belong to the scene and to the time they claim."""
    why, n = [], len(P["token"])
    ok = P["log_ok"][:, :8].astype(bool)
    d = np.linalg.norm(P["log_xy"][:, :8] - P["human"][:, :, :2], axis=-1)[ok]
    if not float(np.nanquantile(d, 0.999)) < 0.1:
        why.append(f"the driven path is {np.nanquantile(d, 0.999):.2f} m from the devkit's human path (99.9 %)")
    for h, j in ((2, 1), (3, 3), (4, 7), (5, 11)):                          # the car's place at 1, 2, 4, 6 s, from the log's poses, against the driven path
        w = P["pose_ok"][:, h] & P["log_ok"][:, j].astype(bool)
        if not w.any():                                                     # a simulated record ends 4 s after t0
            if j < 8 or not str(index[str(P["token"][0])]["log"]).startswith("sim:"):
                why.append(f"no scene has a place for frame {h}")
            continue
        e = float(np.abs(P["pose"][w, h, :2] - P["log_xy"][w, j]).max())
        if e > 0.01:
            why.append(f"the place of frame {h} is {e:.2f} m off")
    bad = 0
    for i in np.random.default_rng(2).choice(n, min(4000, n), replace=False):
        r = index[str(P["token"][i])]
        bad += sum(P["frames"][i, h] >= 0 and tuple(keys[P["frames"][i, h]]) != (r["log"], r["pos"] + j) for h, j in enumerate((-1, 0, 2, 4, 8, 12)))
    if bad:
        why.append(f"{bad} frames are another log or time")
    t, f = P["terms"], P["t_fail"]
    if ((f[..., 0] < 255) != (t[..., 1] < 1)).any() or ((f[..., 1] < 255) != (t[..., 0] < 1)).any() or ((f[..., 2] < 255) != (t[..., 2] < 1)).any():
        why.append("failure times and true scores disagree")
    m = (t[..., 0] * t[..., 1]).astype(np.float64)
    q, r = P["prog"] * m, P["ref"][:, None].astype(np.float64)
    ep = np.where(np.maximum(q, r) > 5, q / np.maximum(np.maximum(q, r), 1e-9), (m != 0) * 1.0)
    if np.abs(ep - t[..., 4]).max() > 2e-3:
        why.append(f"progress and reference distance do not give the true progress score (off by {np.abs(ep - t[..., 4]).max():.3f})")
    # a road user that moves in the boxes and hits a plan: the first time a plan's collision is recorded, some box must be close to the car
    i = np.random.default_rng(0).choice(n, min(40, n), replace=False)
    dy = float(np.nan_to_num(np.abs(relabel(P, i) - t[i]), nan=9.0).max())
    if dy > 1e-6:
        why.append(f"scoring {len(i)} scenes again gives other scores (up to {dy:.3f})")
    near = contact(P)
    if not near["share"] > 0.9:                                             # 0.974 (R2) and 0.985 (R1) measured; with the next scene's road users 0.49 and 0.68
        why.append(f"only {near['share']:.3f} of the recorded collisions have a road user at the car at that time")
    return result("G-CLOCK", why, {"driven_vs_devkit_q999_m": float(np.nanquantile(d, 0.999)), "rescored_scenes": len(i), "rescored_max_difference": dy, "collisions": near})


def _side_of(job: tuple) -> list:
    """One recording of :func:`check_side`: what is wrong with its scenes ``rows`` of a list, read off the recording and the archives themselves and not through the program that made the list."""
    f, tars, items = job
    with open(f, "rb") as h:
        q = pickle.load(h)
    at, why = {x["token"]: k for k, x in enumerate(q)}, []
    for tok, where, pics, rear, cut in items:
        k = at.get(tok)
        if k is None:
            why.append("a scene is not in its recording")
            continue
        for fr, j in ((1, k), (0, k - 1)):
            for c, name in enumerate(AR.CAMS):
                if where[fr, c] < 0:
                    continue
                path, cam, calib, tar, off, size = pics[fr, c]
                if j < 0 or abs((q[k]["timestamp"] - q[j]["timestamp"]) / 1e6 - (0.0 if fr else 0.5)) > 0.06 or cam != c or path != str(q[j]["cams"]["CAM_" + name]["data_path"]):
                    why.append(f"a picture is not {name} " + ("at t0" if fr else "0.5 s before"))
                    continue
                e = q[j]["cams"]["CAM_" + name]
                if np.abs(np.concatenate([np.asarray(e["cam_intrinsic"], float)[[0, 1, 0, 1], [0, 1, 2, 2]], np.asarray(e["distortion"], float).ravel(), np.asarray(e["sensor2lidar_rotation"], float).ravel(), np.asarray(e["sensor2lidar_translation"], float).ravel()]) - calib).max() > 1e-9:
                    why.append(f"the calibration is not that of {name}")
                with open(tars[tar], "rb") as h:                            # the member's own header stands right before its bytes
                    h.seek(off - 512)
                    m = tarfile.TarInfo.frombuf(h.read(512), "utf-8", "surrogateescape")
                if not m.name.endswith("/" + path) or m.size != size:
                    why.append("the archive holds another picture at that place")
        if cut == 0:                                                        # who stands behind at t0: straight from the recording's boxes, which are in the car's frame of that moment
            b = np.asarray(q[k]["anns"]["gt_boxes"], float).reshape(-1, 7)[:, :2]
            b = b[(b[:, 0] > -45) & (b[:, 0] <= -12) & (np.abs(b[:, 1]) < 30)]
            r = rear.astype(float)
            if len(b) != len(r) or len(b) and max(np.abs(b[:, None] - r[None]).max(-1).min(1).max(), np.abs(b[:, None] - r[None]).max(-1).min(0).max()) > 0.05:
                why.append("the road users behind are not the recording's")
    return why


def front_only(z) -> bool:
    """A list that says its scenes have front pictures only, and holds to it: no archive, no picture, no scene with one."""
    return "front_only" in z.files and bool(z["front_only"]) and not len(z["tars"]) and not len(z["pic_off"]) and bool((z["where"] < 0).all())


def check_side(files: str, packs: str, logs: str | None = None, change=None, n: int = 24, each: int = 12) -> list:
    """Side pictures and road users behind belong to the scene, the camera and the time they claim, for ``each`` scenes of ``n`` recordings of every list. ``change``: a function that spoils a list before it is looked at."""
    why, g, jobs = [], np.random.default_rng(6), []
    for f, p in zip(files.split(","), packs.split(",")):
        with np.load(f) as z, np.load(p) as P:
            bare = front_only(z)
            if not np.array_equal(z["token"], P["token"]):
                why.append(f"the list {f} is not that of the pack {p}")
                continue
            q, log, tars = {k: z[k] for k in ("token", "where", "pic_path", "pic_cam", "pic_calib", "pic_tar", "pic_off", "pic_size", "rear_box", "rear_ok", "rear_cut")}, P["log"].astype(str), [str(x) for x in z["tars"]]
        if change is not None:
            q = change(q)
        names = np.unique(log)
        for name in g.choice(names, min(n, len(names)), replace=False):
            rows, items = np.flatnonzero(log == name), []
            for i in g.choice(rows, min(each, len(rows)), replace=False):
                w = q["where"][i]
                items.append((str(q["token"][i]), w, {(fr, c): (str(q["pic_path"][w[fr, c]]), int(q["pic_cam"][w[fr, c]]), q["pic_calib"][w[fr, c]], int(q["pic_tar"][w[fr, c]]), int(q["pic_off"][w[fr, c]]), int(q["pic_size"][w[fr, c]]))
                                                      for fr in (0, 1) for c in range(len(AR.CAMS)) if w[fr, c] >= 0}, q["rear_box"][i][q["rear_ok"][i, :, 0], 0, :2], int(q["rear_cut"][i])))
            jobs.append((os.path.join(logs or AR.LOGS, name + ".pkl"), tars, items))
        if not bare and not (q["where"][:, 1] >= 0).any():
            why.append(f"the list {f} names no picture of t0")
    for job in jobs:
        why += _side_of(job)
    return sorted(set(why))


def _early(q: dict) -> dict:
    return {**q, "where": q["where"][:, ::-1]}


def _turned(q: dict) -> dict:
    return {**q, "where": q["where"][:, :, [0, 1, 3, 2, 4]]}


def _moved(q: dict) -> dict:
    return {**q, "pic_off": np.roll(q["pic_off"], 1), "pic_size": np.roll(q["pic_size"], 1), "pic_tar": np.roll(q["pic_tar"], 1)}


def _front_as_rear(q: dict) -> dict:
    b = q["rear_box"].copy()
    b[..., 0] *= -1
    return {**q, "rear_box": b}


SIDE_FAULTS = {"side pictures: that of 0.5 s before as the present one": _early, "side pictures: left as right": _turned, "side pictures: the bytes of another picture": _moved, "road users behind as if they stood ahead": _front_as_rear}


def check_older(P: dict, keys: list, index: dict) -> list:
    """The two older pictures are this drive's, 1.0 and 1.5 s before t0, and the car's place then fits its measured motion."""
    if "older" not in P:
        return []
    why, there = [], P["older"] >= 0
    bad = 0
    for i in np.random.default_rng(3).choice(len(there), min(4000, len(there)), replace=False):
        r = index[str(P["token"][i])]
        bad += sum(there[i, h] and tuple(keys[P["older"][i, h]]) != (r["log"], r["pos"] + j) for h, j in enumerate((-2, -3)))
    if bad:
        why.append(f"{bad} older frames are another log or time")
    ego = torch.from_numpy(np.stack([P["v0"] / 10, P["a0"] / 3, P["yr"] / 0.3], -1).astype(np.float32))
    for h, t in enumerate((1.0, 1.5)):
        w = there[:, h] & (P["v0"] > 3)
        e = np.linalg.norm(H.past_pose(ego, t).numpy()[w, :2] - P["older_pose"][w, h, :2], axis=-1) if w.any() else np.array([9.0])
        if np.median(e) > 0.35 * t:                                        # 0.14 to 0.30 m measured; the other picture's place is metres away
            why.append(f"the car's place {t} s ago is {np.median(e):.2f} m from where its motion puts it")
    if there.mean() < 0.3:
        why.append(f"only {there.mean():.2f} of the older pictures are there")
    return why


def contact(P: dict, k: int = 1500) -> dict:
    """At the half second nearest to a plan's first recorded collision: distance from the car's middle to the nearest road user's box, against the reach of the car."""
    from tanitad.models.hact import resample_matrix
    R = resample_matrix().double().numpy()
    s, j = np.nonzero(P["t_fail"][..., 1] < 41)
    if not len(s):
        return {"n": 0, "share": 0.0}
    o = np.random.default_rng(1).choice(len(s), min(k, len(s)), replace=False)
    hit = 0
    for a, b in zip(s[o], j[o]):
        h = int(np.clip(round(P["t_fail"][a, b, 1] / 5), 0, 8))
        xy = np.concatenate([np.zeros((1, 2)), R @ P["fan"][a, b].astype(np.float64)])
        d = np.diff(xy, axis=0)[max(h - 1, 0)]
        u = d / max(np.linalg.norm(d), 1e-6) if np.linalg.norm(d) > 0.1 else np.array([1.0, 0.0])
        mid = xy[h] + 1.46 * u                                              # middle of the car, 5.2 m x 2.3 m
        B, w = P["box"][a, :, h].astype(np.float64), P["box_ok"][a, :, h]
        if w.any():
            c, si, e = np.cos(B[w, 2]), np.sin(B[w, 2]), mid - B[w, :2]
            q = np.hypot(np.maximum(np.abs(c * e[:, 0] + si * e[:, 1]) - B[w, 3] / 2, 0), np.maximum(np.abs(-si * e[:, 0] + c * e[:, 1]) - B[w, 4] / 2, 0))
            hit += q.min() < 2.85 + 1.0 + 0.25 * np.linalg.norm(d) * 2 * 0.5
    return {"n": len(o), "share": round(hit / len(o), 4)}


def clock_faults(P: dict) -> dict:
    r = np.roll(np.arange(len(P["token"])), 1)
    f = P["frames"].copy()
    f[:, 2] = P["frames"][:, 3]
    return {"the 2 s frame in the 1 s slot": {**P, "frames": f}, "driven path of the next scene": {**P, "human": P["human"][r]}, "scores of the next scene": {**P, "terms": P["terms"][r]},
            "road users of the next scene": {**P, "box": P["box"][r], "box_ok": P["box_ok"][r], "box_t": P["box_t"][r]}, "reference distance of the next scene": {**P, "ref": P["ref"][r]}}


def check_cells(cells: str, weights: str, items: list, rows: np.ndarray, shift: int = 0) -> list:
    """The cell file holds the pictures it claims: some frames are read and encoded again."""
    import hact_data as D
    import hact2_data as D2
    st = TR.cells_record(cells)
    fr = D2.frames([(tuple(k), tuple(v)) for k, v in items])
    if st.get("only_pictures"):                                             # nothing stored to compare with: the pictures are there, whole, and not all alike (whose they are is check_pictures' matter)
        im = [fr[int(i) + shift][1].float() for i in rows]
        return [] if all(x.shape == (416, 1024, 3) and float(x.std()) > 5 for x in im) and len({float(x.mean()) for x in im}) > len(im) // 2 else ["a picture is missing, empty or always the same"]
    f, q = np.load(cells, mmap_mode="r"), np.load(os.path.join(os.path.dirname(cells), "basis.npz"))
    m = D2.encoder(weights, st["tap"]).cuda().to(torch.bfloat16)
    mean, std = torch.tensor(D.MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(D.STD).view(1, 3, 1, 1).cuda()
    e = []
    with torch.inference_mode():
        for i in rows:
            im = fr[int(i)][1][None]
            y = m.forward_features(((im.permute(0, 3, 1, 2).cuda().float() / 255 - mean) / std).to(torch.bfloat16))[:, -26 * 64:].float()
            y = D.reduced(y, *(torch.from_numpy(q[k]).cuda() for k in ("mu", "v", "sd")))[0].cpu().numpy()
            e.append(np.corrcoef(y.ravel(), f[int(i) + shift].astype(np.float32).ravel())[0, 1])
    return [] if min(e) > 0.995 else [f"a frame encoded again does not match its row (correlation {min(e):.3f})"]


def check_own(c: TR.FitConfig, args, P: dict | None = None) -> list:
    """The scenes of our own set and the labels of the levels fit the driven paths they belong to: each picture is the scene's clip at its time, the places at 1, 2, 4, 6 s and the driven path are the same, and the place after 10 s lies where a car can be
    that was at the driven place two seconds before."""
    why = []

    def reach(name, xy8, ok8, v8, far, ok):
        w = ok8 & ok
        d = np.linalg.norm(far[w] - xy8[w], axis=-1) if w.any() else np.array([99.0])
        far_off = float((d > 2 * v8[w] + 9.0).mean()) if w.any() else 1.0    # 2 s at most 4.5 m/s faster
        if far_off > 0.01 or w.mean() < 0.3:
            why.append(f"{name}: {far_off:.3f} of the places after 10 s do not follow from those after 8 s ({w.mean():.2f} known)")
    if P is None:
        for p, f in zip(args.packs.split(","), args.levels.split(",")):
            if f != "-":
                with np.load(p) as z, np.load(f) as q:
                    v = np.linalg.norm(z["log_xy"][:, 15] - z["log_xy"][:, 14], axis=-1) / 0.5
                    reach(os.path.basename(f), z["log_xy"][:, 15], z["log_ok"][:, 15].astype(bool), v, q["far_xy"][:, 0], q["far_ok"][:, 0])
    if c.own:
        z = dict(np.load(args.own_pack)) if P is None else P
        it = TR.Own(args.own_pack, "cpu", limit=1).items
        for h, j in ((2, 1), (3, 3), (4, 7), (5, 11)):
            w = z["log_ok"][:, j] & (z["frames"][:, h] >= 0)
            if not w.any() or np.abs(z["pose"][w, h, :2] - z["log_xy"][w, j]).max() > 0.3:
                why.append(f"own scenes: the place of frame {h} is not on the driven path")
        bad = 0
        for i in np.random.default_rng(5).choice(len(z["token"]), min(3000, len(z["token"])), replace=False):
            clip, k = str(z["token"][i]).split(":")
            bad += sum(z["frames"][i, h] >= 0 and (it[z["frames"][i, h]][0][0] != "own:" + clip or abs(it[z["frames"][i, h]][0][1] - int(k) - 5 * q) > 1 or it[z["frames"][i, h]][1][2] != it[z["frames"][i, h]][0][1]) for h, q in enumerate((-1, 0, 2, 4, 8, 12)))
        if bad:
            why.append(f"own scenes: {bad} pictures are another clip or time")
        v = z["log_v"][:, 15] if "log_v" in z else np.linalg.norm(z["log_xy"][:, 15] - z["log_xy"][:, 14], axis=-1) / 0.5
        reach("own scenes", z["log_xy"][:, 15], z["log_ok"][:, 15].astype(bool), v, z["far_xy"][:, 0], z["far_ok"][:, 0])
    return why


def to_compare(frames: list, held: list) -> list:
    """Which four pictures of a step are encoded again: the first two present ones (frame 1) and the last two of the others; those with stored numbers (``held``) go first, since the numbers of some packs are not kept."""
    at = range(len(frames))
    return sorted((j for j in at if frames[j] == 1), key=lambda j: not held[j])[:2] + sorted((j for j in reversed(at) if frames[j] != 1), key=lambda j: not held[j])[:2]


def learned_eyes(start_file: str) -> dict:
    """What the picture encoder of the start file has learned; empty if that run left the encoder as published."""
    return {} if start_file == "none" else {k[5:]: v for k, v in torch.load(start_file, map_location="cpu", weights_only=False)["ema"].items() if k.startswith("eyes.")}


def as_published(eyes, basis: str):
    """The encoder the stored numbers were made with: nothing learned, the directions of the stored files."""
    q = H.Eyes(eyes.a.shape[2], eyes.a.shape[0], eyes.out.shape[1], eyes.out.shape[0])
    with np.load(basis) as z:
        q.begin(*(torch.from_numpy(z[k]) for k in ("mu", "v", "sd")))
    return q.to(eyes.a.device)


def check_pictures(c: TR.FitConfig, args, index: dict, slip: bool = False, foreign: bool = False) -> list:
    """What the encoder looks at while it learns: at three steps every picture is the scene's own at the time its place in the batch says, and before anything is learned it gives the numbers of the stored file.
    A run that goes on from one whose encoder has learned starts with that encoder, which must not give the stored numbers any more: there the start is compared with the start file number for number, and the pictures are looked at
    without what was learned. ``foreign`` plants an encoder that is not the start file's."""
    import hact2_data as D2
    src = sources(args)
    d = scenes(c, args.packs, args.cells, args.device, src, stored=False)
    if slip:
        d.where = np.where((d.where >= 0) & (np.roll(d.where, 1, 1) >= 0), np.roll(d.where, 1, 1), d.where)
    m, st, why = TR.build(c, args.device, args.start_file, d.basis)[0], TR.Steps(d, c), []
    eyes, own = m.eyes, learned_eyes(args.start_file)
    if own:
        if foreign:
            with torch.no_grad():
                eyes.b[0, 0, 0] += 1e-3
        now = {k: v.cpu() for k, v in eyes.state_dict().items()}
        if set(now) != set(own) or any(not torch.equal(now[k], v.float()) for k, v in own.items()):
            why.append("the encoder at its start is not the one the start file holds")
        eyes = as_published(eyes, d.basis)
    files = [(np.load(q, mmap_mode="r") if os.path.exists(q) else None, {tuple(k): i for i, (k, _) in enumerate(json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"])}) for q in args.cells.split(",")]
    n, bad, like, kinds, real = TR.steps_total(d.n, c), 0, [], set(), 0
    for k in (0, n // 2, n - 1):
        k_, im, at = st[k][:3]
        im, at = im[at[:, 0] < c.batch], at[at[:, 0] < c.batch]              # the pictures of our own set are :func:`check_own`'s
        ep, i = divmod(k, d.n // c.batch)
        rows = TR.order(d.n, c, ep)[i * c.batch:(i + 1) * c.batch].numpy()
        want = [(index[str(d.token[rows[s]])]["log"], index[str(d.token[rows[s]])]["pos"] + D2.STEPS[f]) for s, f in at.tolist()]
        bad += sum(d.items[d.where[rows[s], f]][0] != w for (s, f), w in zip(at.tolist(), want))
        kinds |= {f for _, f in at.tolist()}
        t = to_compare(at[:, 1].tolist(), [any(f is not None and w in ix for f, ix in files) for w in want])
        with torch.no_grad():
            y = TR.look(eyes, TR.encoder(args.weights, c.tap, args.device), im[t]).cpu().numpy()
        for j, q in zip(t, y):
            like += [np.corrcoef(q.ravel(), f[ix[want[j]]].astype(np.float32).ravel())[0, 1] if f is not None else 1.0 for f, ix in files if want[j] in ix][:1]
            real += any(f is not None and want[j] in ix for f, ix in files)
    if bad:
        why.append(f"{bad} pictures are another log or time than their place in the batch")
    if len(like) != 12 or min(like) < 0.995 or real < 4:
        why.append(f"the encoder at its start does not give the stored numbers ({len(like)} compared, likeness down to {min(like, default=0):.3f})")
    if kinds != set(range(len(D2.STEPS))):
        why.append(f"only the frames {sorted(kinds)} are looked at")
    return why


def check_soft(args, swap: bool = False, slip: int = 0) -> list:
    """The teachers' beliefs: no scene was judged by a teacher that trained on its drive, and what they believe fits how the plans of that very scene ended."""
    P = [np.load(p) for p in args.packs.split(",")]
    log, tf, key = (np.concatenate([p[k] for p in P]) for k in ("log", "t_fail", "key"))
    with np.load(args.soft_file) as z:
        by, haz, own = 1 - z["by"] if swap else z["by"], z["haz"], [z["drives0"], z["drives1"]]
    why = [f"teacher {j} judged {n} scenes of drives it trained on" for j in (0, 1) if (n := int(np.isin(log[by == j].astype(str), own[j]).sum()))]
    i = np.random.default_rng(4).choice(len(log), min(2000, len(log)), replace=False)
    m = torch.from_numpy(np.isfinite(key[i])).float()
    f = lambda j: float(H.HAct2.hazard_loss([(x := torch.from_numpy(haz[j % len(haz)].astype(np.float32)))[:, :, :4], x[:, :, 4:]], torch.from_numpy(tf[i].astype(np.int64)), m))
    a, b = f(i + slip), f(i + 5000)
    return why + ([] if a < 0.8 * b else [f"the beliefs fit their scenes ({a:.3f}) no better than others ({b:.3f})"])


def check_free(files: str, packs: str, relabel, change=None, n: int = 40) -> list:
    """The plans of its own making belong to their scenes: their labels to each other, to the pack's reference driver, to NAVSIM's scorer run again, and to the road users the pack holds. ``change``: a planted fault."""
    why = []
    if len(files.split(",")) != len(packs.split(",")):
        return ["one file of free plans per pack"]
    for f, p in zip(files.split(","), packs.split(",")):
        with np.load(f) as z, np.load(p) as q:
            F, P = {k: z[k] for k in z.files}, {k: q[k] for k in ("token", "log", "ref", "cmd", "box", "box_ok")}
        F = change(F) if change else F
        why += [f"{os.path.basename(f)}: {w}" for w in FR.refusals(P, F)]
        i = np.random.default_rng(5).choice(len(P["token"]), min(n, len(P["token"])), replace=False)
        dy = float(np.nan_to_num(np.abs(relabel({**P, "fan": F["fan"]}, i) - F["terms"][i]), nan=9.0).max())
        if dy > 1e-6:
            why.append(f"{os.path.basename(f)}: scoring {len(i)} scenes again gives other scores (up to {dy:.3f})")
        near = contact({**P, "fan": F["fan"], "t_fail": F["t_fail"]})
        if not near["share"] > 0.9:
            why.append(f"{os.path.basename(f)}: only {near['share']:.3f} of the recorded collisions have a road user at the car at that time")
    return why


def _roll(F: dict, names: tuple, axis: int) -> dict:
    return {**F, **{k: np.roll(F[k], 1, axis) for k in names}}


FREE_FAULTS = {"own plans: the labels of the next scene": lambda F: _roll(F, FR.COLS, 0), "own plans: the plans of the next scene": lambda F: _roll(F, ("fan",), 0), "own plans: each with the labels of the plan beside it": lambda F: _roll(F, ("terms", "t_fail", "ddc", "prog"), 1)}


def with_simulated(index: dict, packs: str, cells: str) -> dict:
    """``index`` (token -> drive and place in it) with the simulated scenes of these packs. They have no place in a recorded drive; their pictures carry the scene's own name, whether they are stored as pictures or as numbers per patch.
    A scene that is in neither stays unknown, and the check stops on it."""
    out = dict(index)
    for p, q in zip(packs.split(","), cells.split(",")):
        own = {k[0] for k, _ in json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"]}
        out.update({t: {"log": "sim:" + t, "pos": 0} for t in map(str, np.load(p)["token"]) if "sim:" + t in own})
    return out


def relabeller():
    f = G.relabeller()
    return f


# ------------------------------------------------------------------------------------------------ G-EVAL, G-CKPT
def c_batch(k: dict) -> int:
    return 3 * k["fit"]["batch"]


def check_eval(probe: str, a, perturb: bool = False) -> dict:
    """The reader's loader rebuilds the trained model: same configuration, same scores bit for bit; without HAct the planner's own pick comes out."""
    k = torch.load(probe, map_location="cpu", weights_only=False)
    ref = H.HAct2(TR.model_config(TR.FitConfig(**k["fit"])))
    ref.load_state_dict(k["ema"], strict=True)
    ref = ref.to(a.args.device).eval()
    m, _ = TR.load_model(probe, a.args.device)
    if perturb:
        with torch.no_grad():
            m.read[1].haz.weight.add_(1e-2)
            if hasattr(m, "eyes"):
                m.eyes.b.add_(1e-2)
    d = TR.Scenes(a.args.packs, a.args.cells, a.args.device, limit=8, older=m.cfg.older, truth=m.cfg.truth, cams=m.cfg.cams > 0)
    s = [TR.infer(q, d) for q in (ref, m)]
    why = [] if all(np.array_equal(s[0][q], s[1][q]) for q in s[0]) else ["the reader's model does not give the trainer's scores"]
    if m.built_levers() != ref.built_levers():
        why.append("the reader builds another model")
    if m.cfg.eye_rank:                                                     # the finished run's encoder as `feats --eyes` takes it, against the trainer's own
        t = scenes(TR.FitConfig(**k["fit"]), a.args.packs, a.args.cells, a.args.device, sources(a.args), c_batch(k))
        im, vit = TR.Steps(t, TR.FitConfig(**k["fit"]))[0][1][:4], TR.encoder(a.args.weights, k["fit"]["tap"], a.args.device)
        with torch.no_grad():
            x, y = TR.look(ref.eyes, vit, im), TR.look(m.eyes if perturb else TR.eyes_of(probe, a.args.device)[0], vit, im)
            ref.eyes.b.zero_()
            if not torch.equal(x, y):
                why.append("the reader's encoder does not give the trainer's numbers per patch")
            if torch.equal(x, TR.look(ref.eyes, vit, im)):
                why.append("the encoder of the smoke learned nothing")
    b = torch.where(d.ok, d.base.double(), float("-inf")).cpu().numpy()
    if not np.array_equal(b.argmax(1), np.load(a.args.packs.split(",")[0])["pick"][: d.n]):
        why.append("the pick without HAct is not the planner's pick")
    if np.array_equal(np.where(np.isfinite(b), s[0]["score"], 0), np.where(np.isfinite(b), b, 0)):
        why.append("the smoke's model changes no score, so this check saw nothing")
    return result("G-EVAL", why)


def check_ckpt(c: TR.FitConfig, packs: str, cells: str, forget_opt: bool = False, src: tuple = NONE) -> dict:
    """Two steps in one go against one, save, load, one: the same weights bit for bit (CPU, full precision, four scenes per step)."""
    c = dataclasses.replace(c, batch=4, k_top=3, k_rand=3, precision="fp32", warmup=2, passes=2, own=min(c.own, 2), k_free=min(c.k_free, 3))
    d, end = scenes(c, packs, cells, "cpu", src, 10), []
    with tempfile.TemporaryDirectory() as td:
        for split in (False, True):
            m, opt, ema = TR.build(c, "cpu", src[0], d.basis)
            for s in range(2):
                if split and s == 1:
                    p = os.path.join(td, "c.pt")
                    TR.save(p, m, opt, ema, c, s, d.rec)
                    k = torch.load(p, weights_only=False)
                    m, opt, ema = TR.build(dataclasses.replace(c, seed=c.seed + 5), "cpu", src[0], d.basis)
                    m.load_state_dict(k["model"])
                    if not forget_opt:
                        opt.load_state_dict(k["opt"])
                    ema = k["ema"]
                TR.train_step(m, opt, ema, d, c, s)
            end.append({**{"m." + n: v.clone() for n, v in m.state_dict().items()}, **{"e." + n: v.clone() for n, v in ema.items()}})
    bad = [n for n in end[0] if not torch.equal(end[0][n], end[1][n])]
    return result("G-CKPT", [f"{len(bad)} tensors differ after a restart, e.g. {bad[0]}"] if bad else [], {"tensors": len(end[0])})


# ------------------------------------------------------------------------------------------------ the pass file
def data_print(args) -> dict:
    files, extra = {f"pack{i}": p for i, p in enumerate(args.packs.split(","))}, {}
    for i, c in enumerate(args.cells.split(",")):
        d = os.path.dirname(c)
        files.update({f"{k.split('.')[0]}{i}": os.path.join(d, k) for k in ("rig.npy", "state.json", "basis.npz")})
        if TR.cells_record(c).get("only_pictures"):                          # no numbers per patch are stored: the list of pictures and every file they lie in stand in their place
            it = [v for _, v in json.load(open(os.path.join(d, "frames.json"), encoding="utf-8"))["items"]]
            own = sorted({v[1] for v in it if v[0] == "file"})
            files.update({f"frames{i}": os.path.join(d, "frames.json"), **{f"pictures{i}.{n}{e}": q + e for n, q in enumerate(own) for e in (".bin", ".npz")}})
            if any(v[0] != "file" for v in it):                             # pictures in the files of the official scenes, one per scene: bound by name, size and time of writing
                import hact_data as D
                st = [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in sorted({D.v2ep(v[1]) for v in it if v[0] != "file"})]
                extra[f"scene_files{i}"] = {"path": os.path.dirname(st[0][0]), "bytes": sum(q[1] for q in st), "sha256": hashlib.sha256(json.dumps(st).encode()).hexdigest()}
        else:
            files[f"cells{i}"] = c
    files.update({"start": args.start_file} if args.start_file != "none" else {})
    files.update({"soft": args.soft_file} if args.soft_file != "none" else {})
    files.update({f"levels{i}": p for i, p in enumerate(args.levels.split(",")) if p not in ("none", "-")})
    files.update({f"free{i}": p for i, p in enumerate(args.free_plans.split(",")) if p != "none"})
    if args.around_files != "none":                                        # the lists by checksum; the archives they point into are some 27 GB: bound by name, size and time of writing
        lists = args.around_files.split(",")
        files.update({f"around{i}": p for i, p in enumerate(lists)})
        tars = []
        for p in lists:
            with np.load(p) as z:
                tars += [str(x) for x in z["tars"]]
        st = [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in sorted(set(tars))]
        extra["around_archives"] = {"path": os.path.dirname(st[0][0]) if st else "", "bytes": sum(q[1] for q in st), "sha256": hashlib.sha256(json.dumps(st).encode()).hexdigest()}
    if args.own_pack != "none":                                            # the clips themselves are 366 GB: bound by name, size and time of writing
        o = TR.Own(args.own_pack, "cpu", limit=1)
        clips = sorted({v[1] for _, v in o.items})
        st = [(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in clips]
        extra["own_clips"] = {"path": os.path.dirname(clips[0]), "bytes": sum(q[1] for q in st), "sha256": hashlib.sha256(json.dumps(st).encode()).hexdigest()}
        files.update({"own": args.own_pack, "own_frames": TR.own_list(args.own_pack), "own_rig": os.path.join(os.path.dirname(args.own_pack), "rig.npy")})
    files.update({"encoder": os.path.join(args.weights, "model.safetensors")} if args.weights != "none" else {})
    return {**{k: {"path": f, "bytes": os.path.getsize(f), "sha256": L.sha256_file(f)} for k, f in files.items()}, **extra}


def around_refusals(files: str, held_out: str, packs: str, back: int = 0) -> list:
    """Why these lists of side pictures may not be trained on: rows behind the car without any list (no road users far behind), a list built without all its archives (but for one that says its scenes have front pictures only and names none), not one list per pack, no list with side pictures, a scene of D or R1 among
    the scenes of a list or of a training pack."""
    if files == "none":
        return ["rows behind the car without the road users recorded far behind (--around-files)"] if back else []
    if not held_out or len(held_out.split(",")) < 2:
        return ["--held-out must name the packs of D and of R1"]
    kept = set()
    for p in held_out.split(","):
        with np.load(p) as z:
            kept |= set(map(str, z["token"].tolist()))
    why = [] if len(files.split(",")) == len(packs.split(",")) else ["one list of side pictures per pack"]
    bare = []
    for f in files.split(","):
        with np.load(f) as z:
            bare.append(front_only(z))
            if ("complete" not in z.files or not bool(z["complete"])) and not front_only(z):
                why.append(f"the list {f} is partial: archives were not there when it was built")
            if back and "rear_box" not in z.files:
                why.append(f"the list {f} holds no road users behind: the new rows would learn an empty road")
            n = len(kept & set(map(str, z["token"].tolist())))
        if n:
            why.append(f"{n} scenes of D or R1 are in the list {f}")
    if all(bare):
        why.append("no list names a side picture")
    for p in packs.split(","):
        with np.load(p) as z:
            n = len(kept & set(map(str, z["token"].tolist())))
        if n:
            why.append(f"{n} scenes of D or R1 are in the training pack {p}")
    return why


def cmd_run(a) -> int:
    a.prof, argv = PROFILES[a.profile], L.load_argv_file(a.argv_file)
    os.makedirs(a.out, exist_ok=True)
    why0 = argv_refusals(a.prof, argv, a.tap)
    if why0:
        print("ZZHACTGATE-REFUSED " + " | ".join(why0))
        return 3
    tsha = L.tree_digest(L.tree_manifest(os.path.dirname(STACK)))
    if tsha != a.want_tree or os.path.realpath(a.tree) != os.path.realpath(os.path.dirname(STACK)):
        print(f"ZZHACTGATE-REFUSED this gate runs from tree {tsha[:12]}, the commit's tree is {a.want_tree[:12]}")
        return 3
    a.args = TR.parser().parse_args(argv)
    c, pk, ce, dev, src = TR.fit_config(a.args), a.args.packs, a.args.cells, a.args.device, sources(a.args)
    why0 = around_refusals(a.args.around_files, a.held_out, pk, c.back)
    if why0:
        print("ZZHACTGATE-REFUSED " + " | ".join(why0))
        return 3
    E, F, t0, probe = {}, {}, time.time(), {}

    def do(name, fn):
        t = time.time()
        try:
            E[name], F[name] = fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- a check that could not run is not a pass
            E[name], F[name] = result(name, [f"did not run: {type(e).__name__}: {str(e)[:300]}"]), {"caught": False}
        E[name]["wall_s"] = round(time.time() - t, 1)
        print(f"[hact2 gate] {name} {E[name]['status']} | planted fault caught: {F[name].get('caught')} | {E[name]['reasons'][:3]} {F[name].get('missed') or ''}", flush=True)

    def g_hyg():
        ev = check_hyg()
        if os.path.exists(os.path.join(a.args.out, "final.pt")):
            ev = result("G-HYG", ev["reasons"] + ["the run folder already holds a finished model"])
        return ev, {"planted": "a configuration that takes anything", "caught": check_hyg(G.LaxFit)["status"] == "FAIL"}

    def g_live():
        ev, probe["p"] = live(a, c, 24 if c.eye_rank else LIVE_STEPS)
        red = {k: live(a, c, s, k)[0]["reasons"] for k, s in (("term", 6), ("dead", 6 if c.eye_rank else 12)) + ((("blind", 4),) if c.eye_rank else ()) + ((("newdead", 6),) if c.back or c.hide else ()) + ((("norear", 2),) if c.back else ())}
        new = [f"reaches {n} (the rows behind)" for n in ("pos", "pos_s") if c.back] + ["reaches no_ego"] * bool(c.hide)
        return ev, {"planted": "the failure times dropped; a head that no loss reaches", "reasons": {k: v[:3] for k, v in red.items()},
                    "caught": any("term haz" in x for x in red["term"]) and any("idm" in x for x in red["dead"]) and (not c.eye_rank or any("reaches eyes." in x for x in red["blind"]))
                    and all(any(w in x for x in red["newdead"]) for w in new) and (not c.back or any("ZZREFUSE_rear" in x for x in red["norear"]))}

    def g_clock():
        import hact_data as D
        rl, idx = relabeller(), D.token_index()
        idx = with_simulated(idx, pk, ce)
        why, det, got = [], {}, {}
        packs, cf = pk.split(","), ce.split(",")
        for i, p in enumerate(packs):
            q = cf[min(i, len(cf) - 1)]
            items = json.load(open(os.path.join(os.path.dirname(q), "frames.json"), encoding="utf-8"))["items"]
            P, keys = dict(np.load(p)), [k for k, _ in items]
            ev = check_clock(P, rl, keys, idx)
            why, det[os.path.basename(p)] = why + ev["reasons"] + (check_older(P, keys, idx) if c.older else []), ev["details"]
            rows = np.random.default_rng(1).choice(P["frames"][P["frames"] >= 0], 12, replace=False)
            why += check_cells(q, a.weights, items, rows)
            if i == 0:
                got = {k: check_clock(x, rl, keys, idx)["reasons"] for k, x in clock_faults(P).items()}
                if c.older:
                    got["the two older pictures exchanged"] = check_older({**P, "older": P["older"][:, ::-1]}, keys, idx)
                    got["the places of the two exchanged"] = check_older({**P, "older_pose": P["older_pose"][:, ::-1]}, keys, idx)
                got["pictures one row off"] = check_cells(q, a.weights, items, np.minimum(rows, len(items) - 2), 1)
        if c.eye_rank:
            why += check_pictures(c, a.args, idx)
            got["the pictures of a scene each half a second or more too early"] = check_pictures(c, a.args, idx, True)
            if learned_eyes(a.args.start_file):
                got["an encoder that is not the start file's"] = check_pictures(c, a.args, idx, foreign=True)
        if c.around or c.back:
            why += check_side(a.args.around_files, pk)
            got.update({k: check_side(a.args.around_files, pk, change=f, n=6, each=6) for k, f in SIDE_FAULTS.items()})
        if c.k_free:
            why += check_free(a.args.free_plans, pk, rl)
            got.update({k: check_free(a.args.free_plans, pk, rl, change=f, n=6) for k, f in FREE_FAULTS.items()})
        if c.w_far or c.w_man or c.own:
            why += check_own(c, a.args)
            if c.own:
                z = dict(np.load(a.args.own_pack))
                q, f = np.roll(np.arange(len(z["token"])), 1), z["frames"].copy()
                f[:, 2] = z["frames"][:, 3]
                got.update({"own scenes: the 2 s picture in the 1 s slot": check_own(c, a.args, {**z, "frames": f}), "own scenes: the way of the next scene": check_own(c, a.args, {**z, "far_xy": z["far_xy"][q], "far_ok": z["far_ok"][q]}),
                            "own scenes: driven path of the next scene": check_own(c, a.args, {**z, "log_xy": z["log_xy"][q], "log_ok": z["log_ok"][q]})})
        if c.soft:
            why += check_soft(a.args)
            got["a teacher judges the drives it trained on"], got["the beliefs of another scene"] = check_soft(a.args, swap=True), check_soft(a.args, slip=1000)
        return result("G-CLOCK", why, det), {"planted": list(got), "caught": all(got.values()), "reasons": got}
    do("G-HYG", g_hyg)
    do("G-DVB", lambda: check_dvb(c, pk, ce, dev, src))
    do("G-LIVE", g_live)
    do("G-CLOCK", g_clock)
    do("G-EVAL", lambda: (check_eval(probe["p"], a), {"planted": "one changed weight", "caught": check_eval(probe["p"], a, True)["status"] == "FAIL"}))
    if "p" in probe:
        os.remove(probe["p"])
    do("G-CKPT", lambda: (check_ckpt(c, pk, ce, src=src), {"planted": "a restart that forgets the optimiser", "caught": check_ckpt(c, pk, ce, True, src)["status"] == "FAIL"}))
    s = L.read_json(a.suite)
    if s.get("commit") != a.commit or s.get("tree_sha256") != tsha:
        s = result("G-SUITE", ["the suite record belongs to another commit or tree"])
    E["G-SUITE"], F["G-SUITE"] = {k: s.get(k) for k in ("check", "status", "reasons", "utc")}, s.get("planted", {"caught": False})
    reasons = [f"{k}: {r}" for k in CHECKS for r in E[k]["reasons"]] + [f"{k}: the planted fault was not caught" for k in CHECKS if not F[k].get("caught")]
    verdict = "PASS" if not reasons and all(E[k]["status"] == "PASS" for k in CHECKS) else "FAIL"
    key = L.load_key(None, create=True, forbid_under=[a.tree])
    tok = {"schema": L.GATE_SCHEMA, "kind": "launch-gate-token", "runner": "hact2_gate", "verdict": verdict, "checks": L.scrub(E), "planted_faults": L.scrub(F), "reasons": reasons,
           "binding": {"profile": a.profile, "commit": a.commit, "tree": os.path.realpath(a.tree), "tree_sha256": tsha, "argv": argv, "argv_sha256": L.argv_sha256(argv), "data": data_print(a.args)},
           "host": L._host(), "created_utc": L.utc_now(), "wall_s": round(time.time() - t0), "key_id": L.key_id(key)}
    tok = json.loads(json.dumps(tok, default=str))
    tok["hmac_sha256"] = L.sign(tok, key)
    p = L.write_json(os.path.join(a.out, f"{verdict}_{a.commit[:12]}_{a.profile}.json"), tok)
    print(f"ZZHACTGATE-{verdict}-{a.profile} {p} " + " | ".join(reasons[:6]))
    return 0 if verdict == "PASS" else 1


def token_refusals(path: str, argv: list) -> list:
    """Why this argv may not start from this pass file (empty = it may). Everything the file binds is measured again."""
    if not path or not os.path.isfile(path):
        return ["no pass file"]
    t, key = L.read_json(path), L.load_key(None, create=False)
    why, b = [], t.get("binding") or {}
    if t.get("runner") != "hact2_gate" or t.get("kind") != "launch-gate-token":
        why.append("not a pass file of this gate")
    if not L.signature_ok(t, key):
        why.append("the signature does not verify")
    if t.get("verdict") != "PASS":
        why.append(f"verdict {t.get('verdict')}")
    if b.get("argv") != argv or b.get("argv_sha256") != L.argv_sha256(argv):
        why.append("another argv")
    if L.tree_digest(L.tree_manifest(os.path.dirname(STACK))) != b.get("tree_sha256"):
        why.append("another code tree")
    if not why:
        got = data_print(TR.parser().parse_args(argv))
        why += [f"the data file {k} changed" for k in got if got[k] != (b.get("data") or {}).get(k)]
    return why


def cmd_exec(a) -> int:
    argv = L.load_argv_file(a.argv_file)
    why = token_refusals(a.pass_file, argv)
    if why:
        print("ZZHACTGATE-REFUSED " + " | ".join(why))
        return 5
    print("ZZHACTGATE-MATCH", flush=True)
    os.environ["HACT_GATE_TOKEN"] = os.path.realpath(a.pass_file)
    os.execv(sys.executable, [sys.executable, os.path.join(HERE, "hact2_train.py"), *argv])
    return 99


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("suite")
    for f in ("tree", "baseline", "commit", "want-tree", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--workers", type=int, default=5)
    p = sp.add_parser("run")
    p.add_argument("--profile", required=True, choices=sorted(PROFILES))
    for f in ("argv-file", "tree", "commit", "want-tree", "suite", "out", "weights", "tap"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--held-out", default="", help="the packs of D and R1, comma separated: none of their scenes may stand in the lists of side pictures")
    p = sp.add_parser("exec")
    p.add_argument("--pass-file", required=True)
    p.add_argument("--argv-file", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "suite":
        G.OWN = ("test_hact2", "test_hact2p", "test_hact2s", "test_hact2x", "test_hact2_around", "test_hact2_levels", "test_hact2_own", "test_hact2_free", "test_hact2_every", "test_hact2_goes_on", "test_hact2_gate", "test_vehicle", "test_hact", "test_hact_train", "test_hact_navtest")
        return G.cmd_suite(a)
    return {"run": cmd_run, "exec": cmd_exec}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
