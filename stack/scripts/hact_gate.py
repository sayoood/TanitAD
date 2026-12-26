#!/usr/bin/env python3
"""The launch gate of the HAct trainer. It IMPORTS ``launch_gate.py`` (argv and tree hashes, the host key, the signed pass file) and adds its own profiles and checks, as
L7-NS-4's gate did; ``launch_gate.py`` itself is not edited, so no other arm's records move.

    hact_gate.py suite  --tree T --baseline B --commit C --want-tree SHA --out DIR                 G-SUITE, CPU only, shared by all arms of one commit
    hact_gate.py run    --profile hact-A0 --argv-file F --tree T --commit C --want-tree SHA --suite DIR/G-SUITE.json --out DIR
    hact_gate.py exec   --pass-file F --argv-file F            verify, then the trainer on exactly that argv

Seven checks: G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE. Each also runs with a fault planted on purpose; a fault that is not caught FAILS the gate.
``--want-tree`` is the tree hash computed from git on another machine, so "the shipped tree is the commit" is checked, not claimed."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
STACK = os.path.dirname(HERE)
for _p in (HERE, STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hact_train as TR  # noqa: E402
import launch_gate as L  # noqa: E402
from tanitad.models import hact as H  # noqa: E402

CHECKS = ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-SUITE")
RECIPE = {"w-fut": "1.0", "w-lead": "0.3", "base-drop": "0.5", "passes": "10", "batch": "32", "k-top": "16", "k-rand": "16", "lr": "0.0002", "wd": "0.01", "warmup": "200",
          "clip": "1.0", "ema": "0.999", "precision": "bf16", "device": "cuda"}
#: arm + training seed -> the literals the argv must carry, and the hours one run may take (card sec. 8: A 1.7 h, B and X 0.4 h, with room for a slower machine)
#: V = B with a finer view of the same frames (PREREG_HACT_VIEW.md); its cap keeps two runs inside the hours the PI approved
#: P = B plus the encoder's 26 x 64 cells along every plan's path; PL = P with the world-model terms weighted down (PREREG_HACT_PATH.md). Its weight: the pull of these terms on the shared layers
#: equals the pull of planning there, measured on the finished runs of arm B before the card was sealed (ratio 778, 12 batches, 2 seeds: read/WREG.json)
W_REG_PL = "0.0013"
PROFILES = {f"hact-{n}{s}": {"expect": dict(RECIPE, future=fut, seed=str(s), grid=grid, path=path, **{"shuffle-scores": sh, "w-reg": reg}), "max_hours": hrs}
            for n, seeds, fut, sh, hrs, grid, path, reg in (("A", (0, 1), "imagined", "0", 2.6, "4x10", "off", "1.0"), ("B", (0, 1), "copy", "0", 1.0, "4x10", "off", "1.0"),
                                                            ("X", (0,), "copy", "1", 1.0, "4x10", "off", "1.0"), ("V", (0, 1), "copy", "0", 2.0, "8x20", "off", "1.0"),
                                                            ("P", (0, 1), "copy", "0", 2.0, "4x10", "26x64", "1.0"), ("PL", (0, 1), "copy", "0", 2.0, "4x10", "26x64", W_REG_PL)) for s in seeds}
#: which steps of the plan (0 = 0.5 s) the operative, tactical and strategic level read along the path: the card's 0 to 2 s, 0 to 6 s, 4.5 to 6 s
PATH_STEPS = [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [8, 9, 10, 11]]
#: the card: "all other values as the defaults of HActConfig" -- as literals, so that a changed default is seen (the grid is a lever: its literal is in the profile)
MODEL = dict(d_in=1024, d=256, d_act=64, depth=2, heads=4, ff=512, k_knots=12, h_o=4, h_s_route=1, h_train=(6, 6, 3), n_nav=4, n_ego=3, lam=(1.0, 1.0, 1.0), tau=0.25,
             plan_init=True, w_sel=1.0, w_sub=0.2, w_intent=0.1, down_detach=True, sig_proj=256, sig_max=2048, d_path=96)
#: weights of the world-model terms before the lever --w-reg
REG = dict(beta=0.08, gamma=100.0, act_sigreg=0.005)
LOSS_TERMS = {"copy": ("sel", "sub", "lead", "sig_O", "sig_T", "sig_S", "idm_O", "idm_T", "idm_S", "asig_T", "asig_S", "int_O", "int_T", "int_S")}
LOSS_TERMS["imagined"] = LOSS_TERMS["copy"] + ("fut_O", "fut_T", "fut_S", "fut_route")
LIVE_STEPS = 60
OWN = ("test_hact", "test_hact_train")
#: repo-wide checks that walk the tree through a helper, so the search in ``census`` does not find them (list of the earlier landings)
ALSO = ("test_launch_gate", "test_launch_gate_e1rig_e1rec2", "test_launch_gate_pinned_split", "test_argoverse2", "test_comma2k19", "test_comma2k19_contract", "test_lake", "test_lake_enrich",
        "test_nuscenes", "test_r10scr_prelaunch", "test_rl_refcv3_used_path_guard", "test_v8f_lora_shape")


def result(check: str, why: list, details: dict | None = None) -> dict:
    return {"check": check, "status": "FAIL" if why else "PASS", "reasons": why, "details": details or {}}


# ------------------------------------------------------------------------------------------------ argv
def argv_refusals(prof: dict, argv: list) -> list:
    pairs = L.flag_pairs(argv)
    flags = [f.lstrip("-") for f, _ in pairs]
    known = list(TR.PATHS) + [f.name.replace("_", "-") for f in dataclasses.fields(TR.FitConfig)] + ["device"]
    out = [f"--{f} is not named" for f in known if f not in flags] + [f"--{f} is not a launch option" for f in flags if f not in known]
    out += [f"--{f} twice" for f in sorted(set(flags)) if flags.count(f) > 1]
    out += [f"option --{f} has no literal in the profile" for f in known if f not in prof["expect"] and f not in TR.PATHS]
    for f, v in pairs:
        k = f.lstrip("-")
        if k in prof["expect"] and v != [prof["expect"][k]]:
            out.append(f"--{k} {v} is not the card's {prof['expect'][k]}")
    return out


# ------------------------------------------------------------------------------------------------ G-HYG
def check_hyg(fit_cls=TR.FitConfig, model_cls=H.HActConfig) -> dict:
    good = {f.name: {"str": "x", "int": 1, "float": 1.0}[f.type] for f in dataclasses.fields(TR.FitConfig)}
    why = []
    for bad, what in (({**good, "undeclared": 1}, "an unknown lever"), ({k: v for k, v in good.items() if k != "lr"}, "a missing lever")):
        try:
            fit_cls.from_dict(bad)
            why.append(f"FitConfig accepted {what}")
        except (ValueError, TypeError):
            pass
    for obj in (fit_cls.from_dict(good), model_cls()):
        try:
            setattr(obj, "undeclared", 1)
            why.append(f"{type(obj).__name__} took an undeclared attribute")
        except (AttributeError, TypeError):
            pass
    return result("G-HYG", why)


class LaxFit:
    """The planted fault of G-HYG: a configuration that takes anything."""

    def __init__(self, **k):
        self.__dict__.update(k)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


# ------------------------------------------------------------------------------------------------ G-DVB
def built_grid(m) -> str:
    """Rows x columns as the fresh model holds them: the first half of its position code is the row's, so it is constant along one row and changes at the next."""
    p = m.pos[0].detach()
    same = (p[:, : p.shape[1] // 2] == p[0, : p.shape[1] // 2]).all(-1)
    cols = int(same.sum())
    ok = bool(same[:cols].all()) and len(p) % cols == 0 and m.n_tok == (len(p), len(p) // 2, len(p) // 4) and [len(q) for q in m.pos] == list(m.n_tok)
    return f"{len(p) // cols}x{cols}" if ok else "?"


def built_path(m, d) -> str:
    """Rows x columns of the cells the model reads along the plans: "off" when it has no such reading; the cells count only if changing them changes what every level says."""
    b = d.batch(torch.arange(2, device=d.device), torch.arange(4, device=d.device).expand(2, 4))
    if "cells" not in b:
        return "off"
    say = lambda cells: m.score(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool(), b["nav"], b["ego"], b["cand"], b["base"], cells=cells, rig=b["rig"])["sub"]
    with torch.no_grad():
        x, y = say(b["cells"]), say(b["cells"].flip(0))
    if any(torch.equal(x[k], y[k]) for k in ("DAC", "NC", "EP")):           # one sub-score of each level
        return "a level that reads no cells"
    if m.built_levers()["path_steps"] != PATH_STEPS:
        return "other stretches of the plan"
    return "%dx%d" % tuple(b["cells"].shape[-2:])


def measure(c: TR.FitConfig, pack: str, feats: str, device: str, pfeats: str = "none", n: int = 600) -> dict:
    """What a run with this configuration really does, read off built objects and one real step -- never off the configuration."""
    d = TR.Scenes(pack, feats, device, c.shuffle_scores, limit=max(n, 2 * c.batch), pfeats="none" if c.path == "off" else pfeats)
    raw = np.load(pack)["terms"][: d.n]
    m, opt, ema = TR.build(c, device)
    v = {}
    init = [p.detach().cpu() for p in m.parameters()]
    same = [s for s in range(6) if all(torch.equal(a, b) for a, b in zip(TR.build(dataclasses.replace(c, seed=s), "cpu")[0].parameters(), init))]
    v["seed"] = same[0] if len(same) == 1 and torch.equal(TR.order(d.n, c, 0), TR.order(d.n, dataclasses.replace(c, seed=same[0]), 0)) else None
    t = d.terms.cpu().numpy()
    v["shuffle_scores"] = 0 if np.array_equal(t, raw) else (1 if np.array_equal(np.sort(t[..., 4], 1), np.sort(raw[..., 4], 1)) else None)
    v["grid"] = built_grid(m)
    if TR.feats_grid(feats) != v["grid"]:
        v["grid"] += f" on features of {TR.feats_grid(feats)}"
    v["path"] = built_path(m, d)
    v["passes"] = TR.steps_total(d.n, c) // (d.n // c.batch)
    v["warmup"] = round(TR.lr_at(10 ** 9, c) / TR.lr_at(0, c))
    seen, types = {}, set()
    hook = m.act_in.register_forward_hook(lambda mod, i, o: types.add(o.dtype))
    before = {k: p.clone() for k, p in ema.items()}

    def look(mm, lo, step):
        seen["lo"], seen["g"] = lo, float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in mm.parameters() if p.grad is not None)))
    big = 10 ** 6 // (d.n // c.batch) * (d.n // c.batch)                    # a step far beyond the warm-ups, at the start of a pass
    out = TR.train_step(m, opt, ema, d, c, big, look)
    hook.remove()
    lo = seen["lo"]
    v["precision"] = {torch.bfloat16: "bf16", torch.float32: "fp32"}.get(next(iter(types)) if len(types) == 1 else None)
    v["batch"] = int(lo["out"]["score"].shape[0])
    v["lr"], v["wd"] = opt.param_groups[0]["lr"], opt.param_groups[0]["weight_decay"]
    k = "act_in.weight"
    p = m.state_dict()[k]
    v["ema"] = round(1 - ((ema[k] - before[k]).double().abs().sum() / (p - before[k]).double().abs().sum()).item(), 4)
    rows = torch.arange(min(64, d.n), device=device)
    cols = d.choose(rows, c.k_top, c.k_rand, torch.Generator(device=device).manual_seed(0))
    srt = d.key[rows].argsort(-1, descending=True)
    lead = 0
    while lead < cols.shape[1] and torch.equal(cols[:, lead], srt[:, lead]):
        lead += 1
    v["k_top"], v["k_rand"] = lead, cols.shape[1] - lead
    if bool((cols.sort(-1).values.diff(dim=-1) == 0).any()) or not bool(d.ok[rows].gather(1, cols).all()):
        v["k_rand"] = None                                                 # a plan twice, or one the planner had dropped
    # what the loss weighs: the total minus everything the card fixes, divided by the raw term
    s = lambda q: float(lo[q].detach().double()) if q in lo else 0.0
    cfg = m.cfg
    reg = sum(REG["beta"] * s(f"sig_{q}") + REG["gamma"] * s(f"idm_{q}") for q in "OTS") + REG["act_sigreg"] * (s("asig_T") + s("asig_S"))
    fut = s("fut_O") + s("fut_T") + s("fut_S") + s("fut_route")
    total = s("total") - s("sel") - 0.2 * s("sub") - sum(0.1 * s(f"int_{q}") for q in "OTS")
    v["w_reg"] = round((total - c.w_lead * s("lead") - c.w_fut * fut) / reg, 6)
    total -= c.w_reg * reg
    v["w_lead"] = round((total - c.w_fut * fut) / s("lead"), 2) if s("lead") else 0.0
    v["w_fut"] = round((total - c.w_lead * s("lead")) / fut, 1) if fut else cfg.w_fut[0]
    b = d.batch(torch.arange(1, device=device), torch.arange(2, device=device)[None])
    with torch.no_grad():
        z = m.states(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool())
        e = m.actions(H.plan_actions(b["cand"][:, 0], b["ego"][:, 0] * 10))
        f = m.imagine(z, e, m.plan_code(e[0]), z[0].mean(1), b["ego"], cfg.future)
        v["future"] = "copy" if all(torch.equal(q[:, h], z[j]) for j, q in enumerate(f) for h in range(q.shape[1])) else "imagined"
        frozen = {q for q, p in m.named_parameters() if not p.requires_grad}
        if frozen != ({q for q, _ in m.named_parameters() if q.startswith(("wm.", "route."))} if v["future"] == "copy" else set()):
            v["future"] = f"{v['future']} with the wrong frozen parts"
        x = d.batch(torch.arange(256, device=device) % d.n, torch.arange(2, device=device).expand(256, 2))
        torch.manual_seed(1)
        with torch.autocast(device.split(":")[0], torch.bfloat16):
            hid = (m.loss(x)["out"]["base"].abs().amax(-1) == 0).float().mean().item()
    v["base_drop"] = c.base_drop if abs(hid - c.base_drop) < 0.12 and (c.base_drop > 0 or hid == 0) else round(hid, 3)
    # the clip shows only on a gradient above it, and an arm with light world-model terms may stay below: one more step with the loss multiplied
    whole = m.loss
    m.loss = lambda q: (lambda r: {**r, "total": r["total"] * 1e4})(whole(q))
    out = TR.train_step(m, opt, ema, d, c, big, look)
    del m.loss
    v["clip"] = round(seen["g"], 3) if float(out["grad_norm"]) > seen["g"] + 1e-3 else None
    v["_model"] = {q: (tuple(w) if isinstance(w, list) else w) for q, w in dataclasses.asdict(cfg).items()}
    return v


#: G-DVB's planted faults: every lever once BUILT with this value while the card's is declared
ALT = {"w_fut": 0.0, "w_lead": 0.6, "base_drop": 0.0, "seed": 3, "passes": 9, "batch": 16, "k_top": 8, "k_rand": 8, "lr": 1e-3, "wd": 0.0, "warmup": 100, "clip": 0.5, "ema": 0.99,
       "precision": "fp32"}


def compare(declared: TR.FitConfig, got: dict) -> list:
    why = []
    for f in dataclasses.fields(TR.FitConfig):
        want, have = getattr(declared, f.name), got.get(f.name, "NOT MEASURED")
        ok = have == want
        if f.name == "ema":
            ok = isinstance(have, float) and abs(have - want) <= 0.1 * (1 - want) + 1e-4
        elif f.type == "float" and isinstance(have, (int, float)) and not (f.name == "w_fut" and declared.future == "copy"):
            ok = abs(have - want) <= 0.02 * abs(want)
        if not ok:
            why.append(f"{f.name}: declared {want}, built {have}")
    levers = {**MODEL, "grid": TR.grid_of(declared.grid), "future": declared.future, "w_fut": (declared.w_fut,) * 3, "w_lead": declared.w_lead, "base_drop": declared.base_drop,
              "path": (0, 0) if declared.path == "off" else TR.grid_of(declared.path), "beta": (REG["beta"] * declared.w_reg,) * 3, "gamma": (REG["gamma"] * declared.w_reg,) * 3,
              "act_sigreg": REG["act_sigreg"] * declared.w_reg}
    return why + [f"model value {k}: {v} is not the card's {levers.get(k, 'NO LITERAL')}" for k, v in got["_model"].items() if v != levers.get(k, "NO LITERAL")]


def check_dvb(c: TR.FitConfig, pack: str, feats: str, device: str, pfeats: str = "none") -> tuple[dict, dict]:
    got = measure(c, pack, feats, device, pfeats)
    ev = result("G-DVB", compare(c, got), {"built": {k: v for k, v in got.items() if k != "_model"}, "model": got["_model"]})
    r, q = TR.grid_of(c.grid)
    alt = {**ALT, "future": "copy" if c.future == "imagined" else "imagined", "shuffle_scores": 1 - c.shuffle_scores, "grid": f"{4 if r == 8 else 8}x{r * q // (4 if r == 8 else 8)}"}      # as many cells in another shape: nothing would crash
    alt.update({"path": "off" if c.path != "off" else "26x64", "w_reg": 1.0 if c.w_reg != 1.0 else 0.5})
    if c.future == "copy":
        alt["w_fut"] = 0.5
    miss = []
    for f in dataclasses.fields(TR.FitConfig):
        try:
            bad = compare(c, measure(dataclasses.replace(c, **{f.name: alt[f.name]}), pack, feats, device, pfeats))
        except ValueError:                                                  # an arm without patch file: a model that reads cells cannot run a step at all
            bad = ["path: the model asks for cells"] if f.name == "path" and pfeats == "none" else []
        if not any(w.startswith(f.name + ":") for w in bad):
            miss.append(f"{f.name} built as {alt[f.name]} was not seen")
    return ev, {"planted": "each lever built with another value than declared", "caught": not miss, "missed": miss}


# ------------------------------------------------------------------------------------------------ G-LIVE
def live(a, c: TR.FitConfig, steps: int = LIVE_STEPS, mutate: str | None = None) -> tuple[dict, str]:
    """A real-data smoke of the real loop: every loss term present and finite, every trained parameter reached by a gradient, frozen ones by none."""
    out = tempfile.mkdtemp(prefix="live_", dir=a.out)
    b = argparse.Namespace(**{**vars(a.args), "out": out, "probe_steps": steps})
    g, terms, frozen = {}, {}, {}

    def look(m, lo, step):
        for k, v in lo.items():
            if k != "out":
                terms.setdefault(k, []).append(float(v.detach()))
        for n, p in m.named_parameters():
            d = g if p.requires_grad else frozen
            d[n] = d.get(n, 0.0) + (float(p.grad.abs().sum()) if p.grad is not None else 0.0)
    old = H.HAct.loss, TR.build
    try:
        if mutate == "term":                                               # the lead term leaves the loss, and nothing says so
            def loss(self, q):
                lo = old[0](self, q)
                lo["total"] = lo["total"] - self.cfg.w_lead * lo.pop("lead")
                return lo
            H.HAct.loss = loss
        if mutate == "dead":                                               # a trained part that no loss reaches
            def bld(cc, dev):
                m, opt, ema = old[1](cc, dev)
                f = m.idm[1].forward
                m.idm[1].forward = lambda *x: f(*x).detach()
                return m, opt, ema
            TR.build = bld
        r = TR.run(b, look)
    finally:
        H.HAct.loss, TR.build = old
    why = [f"loss term {k} is absent" for k in LOSS_TERMS[c.future] if k not in terms]
    why += [f"undeclared loss term {k}" for k in terms if k not in LOSS_TERMS[c.future] + ("total", "m_response") and not k.startswith(("m_skill_", "m_jump_"))]
    why += [f"{k} is not finite" for k, v in terms.items() if not np.isfinite(v).all()]
    why += [f"loss term {k} is 0 on every step" for k in LOSS_TERMS[c.future] if k in terms and not np.any(terms[k])]
    why += [f"no gradient reaches {n}" for n, v in g.items() if not v > 0]
    why += [f"a frozen part took a gradient: {n}" for n, v in frozen.items() if v != 0.0]
    if c.future == "copy" and not frozen:
        why.append("the arm without imagination has no frozen part")
    n_steps = TR.steps_total(len(np.load(a.args.pack)["token"]), c)
    det = {"terms_first_last": {k: [round(v[0], 5), round(v[-1], 5)] for k, v in terms.items()}, "trained_tensors": len(g), "frozen_tensors": len(frozen), "s_per_step": round(r["s_per_step"], 4),
           "steps": n_steps, "projected_hours": round(r["s_per_step"] * n_steps / 3600, 2), "smallest_gradient_sum": min(g.values())}
    if mutate is None and det["projected_hours"] > a.prof["max_hours"]:
        why.append(f"projected {det['projected_hours']} h is above the {a.prof['max_hours']} h this run may take")
    p = os.path.join(out, "probe.pt")
    if mutate is not None:
        os.remove(p)
    return result("G-LIVE", why, det), p


# ------------------------------------------------------------------------------------------------ G-CLOCK
def check_clock(P: dict, ts: np.ndarray, relabel) -> dict:
    """Frames, driven path, lead and true scores belong to the scene and to the time they claim."""
    why, fr = [], P["frames"]
    n, j = fr.shape
    t = np.where(fr >= 0, ts[np.maximum(fr, 0)], -1)
    off, st = (t - P["t_us"][:, None]) / 1e6 - 0.5 * (np.arange(j) - 1), t > 0
    worst = float(np.abs(off[st]).max())
    if worst > 0.06 or st.sum() < 1.5 * n:
        why.append(f"a frame is {worst:.2f} s off its slot ({int(st.sum())} stamped frames)")
    ok = P["log_ok"][:, :8].astype(bool)
    d = np.linalg.norm(P["log_xy"][:, :8] - P["human"][:, :, :2], axis=-1)[ok]
    q = float(np.nanquantile(d, 0.999))
    if not q < 0.1:
        why.append(f"the driven path is {q:.2f} m from the devkit's human path (99.9 %)")
    g = P["lead_grid"][:, :, [0, 2, 4, 6, 8]]                               # every tracked vehicle at 0, 1, 2, 3, 4 s
    keep = P["lead_ok"][:, :5].astype(bool) & ~P["lead_truncated"].astype(bool)[:, None]
    e = np.nan_to_num(np.linalg.norm(g - P["lead"][:, None, :5], axis=-1), nan=1e3).min(1)[keep]
    if not (e.max() < 1e-3 and P["lead_ok"][:, 0].mean() > 0.05):
        why.append(f"the lead is not one of the scene's vehicles (off by up to {e.max():.2f} m)")
    i = np.random.default_rng(0).choice(n, min(40, n), replace=False)
    dy = float(np.nan_to_num(np.abs(relabel(P, i) - P["terms"][i]), nan=9.0).max())
    if dy > 1e-6:
        why.append(f"scoring {len(i)} scenes again gives other scores (up to {dy:.3f})")
    return result("G-CLOCK", why, {"stamped_frames": int(st.sum()), "worst_s": worst, "driven_vs_devkit_q999_m": q, "lead_labels": int(keep.sum()), "rescored_scenes": len(i),
                                   "rescored_max_difference": dy})


def check_places(frames: np.ndarray, feats, pfeats, basis: dict, rig: np.ndarray, now: np.ndarray) -> list:
    """The patch file and the camera file belong to the frames the cell file holds: averaging a frame's patches gives its cells (the reduction is linear), and every camera looks ahead."""
    import hact_data as D
    cells = D.reduced(torch.from_numpy(np.stack([np.array(feats[i]) for i in frames])).float(), *(torch.from_numpy(np.asarray(basis[k])) for k in ("mu", "v", "sd")))
    patch = D.cells_of(torch.from_numpy(np.stack([np.array(pfeats[i]) for i in frames])).float(), {40: (4, 10), 160: (8, 20)}[cells.shape[1]])
    why, e = [], float((cells - patch).abs().max())
    if e > 0.02:
        why.append(f"patches and cells of one row are different frames (off by up to {e:.2f})")
    R, t = rig[now, :9].reshape(-1, 3, 3), rig[now, 9:]                    # columns: right = -y, down = -z, ahead = +x of the vehicle
    if not (len(rig) == len(feats) == len(pfeats) and np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() < 1e-4 and R[:, 0, 2].min() > 0.98 and R[:, 1, 0].max() < -0.98
            and R[:, 2, 1].max() < -0.98 and 1.0 < t[:, 0].min() and t[:, 0].max() < 2.5 and np.abs(t[:, 1]).max() < 0.3 and 1.0 < t[:, 2].min() and t[:, 2].max() < 2.5):
        why.append("a camera record does not look ahead from the windscreen")
    return why


def places_faults(kw: dict) -> dict:
    r = kw["rig"].copy()
    r[:, :9] = kw["rig"][:, :9].reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)
    return {"patches of the next frame": {**kw, "pfeats": Shifted(kw["pfeats"])}, "camera rotation the wrong way round": {**kw, "rig": r}}


class Shifted:
    """A file read one row too late."""

    def __init__(self, a):
        self.a = a

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return self.a[(i + 1) % len(self.a)]


def clock_faults(P: dict) -> dict:
    r = np.roll(np.arange(len(P["token"])), 1)
    sh = P["frames"].copy()
    sh[:, 1:] = P["frames"][:, :-1]
    return {"frames one step late": {**P, "frames": sh}, "driven path of the next scene": {**P, "human": P["human"][r]}, "lead of the next scene": {**P, "lead": P["lead"][r]},
            "scores of the next scene": {**P, "terms": P["terms"][r]}}


def relabeller():
    """The training labeller itself on the packed plans; needs the machine's NAVSIM worker environment (without it the check cannot run and the gate fails)."""
    need = [os.environ.get(k, "") for k in ("HACT_LABEL_PYTHON", "HACT_LABEL_CODE", "HACT_METRIC_CACHE")]
    if not all(p and os.path.exists(p) for p in need):
        raise RuntimeError("HACT_LABEL_PYTHON, HACT_LABEL_CODE or HACT_METRIC_CACHE does not exist")

    def f(P, rows):
        import glob
        from tanitad.refs import refcv10_labeller as RL
        lab = RL.OnlineLabeller(backend="pdm", workers=8, code_dir=need[1], python=need[0], n_cand=149, max_fail_frac=0.0, min_sets_for_fail_check=1)
        metas = [{"log_name": str(P["log"][i]), "token": str(P["token"][i]), "path": glob.glob(f"{need[2]}/{P['log'][i]}/*/{P['token'][i]}/metric_cache.pkl")[0]} for i in rows]
        y, mk, _ = lab.label(metas, P["fan"][rows].astype(np.float64))
        lab.close()
        return np.where(mk[:, None, None] > 0, y, np.nan)
    return f


# ------------------------------------------------------------------------------------------------ G-EVAL, G-CKPT
def check_eval(probe: str, a, perturb: bool = False) -> dict:
    """The reader's loader rebuilds the trained model: same configuration, same scores bit for bit, same picks."""
    import hact_read as RD
    k = torch.load(probe, map_location="cpu", weights_only=False)
    ref = H.HAct(TR.model_config(TR.FitConfig(**k["fit"])))
    ref.load_state_dict(k["ema"], strict=True)
    ref = ref.to(a.args.device).eval()
    m, _ = TR.load_model(probe, a.args.device)
    if perturb:
        with torch.no_grad():
            m.sc[1].res.weight.add_(1e-3)
    d = TR.Scenes(a.args.pack, a.args.feats, a.args.device, limit=8, pfeats=getattr(a.args, "pfeats", "none"))
    b = d.batch(torch.arange(d.n, device=a.args.device))
    s = []
    with torch.inference_mode(), torch.autocast(a.args.device.split(":")[0], torch.bfloat16):
        for q in (ref, m):
            s.append(q.score(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool(), b["nav"], b["ego"], b["cand"], b["base"], cells=b.get("cells"), rig=b.get("rig")))
    res = [torch.stack([q["res"][n].float() for n in H.LEVELS], -1).cpu().numpy() for q in s]
    key = d.key.cpu().numpy()
    why = [] if torch.equal(s[0]["score"], s[1]["score"]) and np.array_equal(RD.pick(key, res[0]), RD.pick(key, res[1])) else ["the reader's model does not give the trainer's scores"]
    if m.built_levers() != ref.built_levers():
        why.append("the reader builds another model")
    if not np.abs(res[0]).max() > 0:
        why.append("the smoke's model changes no score, so this check saw nothing")
    if not np.array_equal(RD.pick(key, None), np.load(a.args.pack)["pick"][: d.n]):
        why.append("the reader's pick without HAct is not the planner's pick")
    return result("G-EVAL", why, {"largest_residual": float(np.abs(res[0]).max())})


def check_ckpt(c: TR.FitConfig, pack: str, feats: str, forget_opt: bool = False, pfeats: str = "none") -> dict:
    """Six steps in one go against three, save, load, three: the same weights bit for bit (CPU, full precision, four scenes per step)."""
    c = dataclasses.replace(c, batch=4, k_top=3, k_rand=3, precision="fp32", warmup=2, passes=3)
    d = TR.Scenes(pack, feats, "cpu", c.shuffle_scores, limit=10, pfeats=pfeats)
    end = []
    with tempfile.TemporaryDirectory() as td:
        for split in (False, True):
            m, opt, ema = TR.build(c, "cpu")
            for s in range(6):
                if split and s == 3:
                    p = os.path.join(td, "c.pt")
                    TR.save(p, m, opt, ema, c, s)
                    k = torch.load(p, weights_only=False)
                    m, opt, ema = TR.build(dataclasses.replace(c, seed=c.seed + 5), "cpu")
                    m.load_state_dict(k["model"])
                    if not forget_opt:
                        opt.load_state_dict(k["opt"])
                    ema = k["ema"]
                TR.train_step(m, opt, ema, d, c, s)
            end.append({**{"m." + n: v.clone() for n, v in m.state_dict().items()}, **{"e." + n: v.clone() for n, v in ema.items()}})
    bad = [n for n in end[0] if not torch.equal(end[0][n], end[1][n])]
    return result("G-CKPT", [f"{len(bad)} tensors differ after a restart, e.g. {bad[0]}"] if bad else [], {"tensors": len(end[0])})


# ------------------------------------------------------------------------------------------------ G-SUITE
def census(tree: str) -> list:
    """The repo-wide tests: test files that walk the source tree, so a new file can turn them red."""
    d, out = os.path.join(tree, "stack", "tests"), []
    for f in sorted(os.listdir(d)):
        if f.startswith("test_") and f.endswith(".py") and f[:-3] not in OWN:
            with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                s = fh.read()
            if re.search(r"glob\(\s*f?[\"'][^\"']*\*[^\"']*\.py[\"']|os\.walk\(|git\W+ls-files", s) or f[:-3] in ALSO:
                out.append(f[:-3])
    return out


def pytest_file(tree: str, name: str) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join([os.path.join(tree, "stack"), os.environ.get("HACT_PYTEST_DIR", "")]))
    for k in ("TANITAD_REPO", "R8_LAUNCH_TREE", "HACT_GATE_TOKEN"):
        env.pop(k, None)
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{name}.py"], cwd=os.path.join(tree, "stack"), env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=1500)
    except subprocess.TimeoutExpired:
        return {"rc": "timeout", "red": [], "last": "no result in 1500 s"}
    red = sorted({re.sub(r" - .*", "", x) for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))})
    return {"rc": r.returncode, "red": red, "last": (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1][:160]}


def judge_suite(own: dict, cand: dict, base: dict) -> list:
    """Our own files must be green; a repo-wide file may only fail as it already failed on the parent."""
    why = [f"{f}: {v['last']}" for f, v in own.items() if v["rc"] != 0 or "passed" not in v["last"]]
    for f, v in cand.items():
        new = [x for x in v["red"] if x not in base[f]["red"]]
        if new or (v["rc"] != base[f]["rc"] and v["rc"] != 0):
            why.append(f"{f}: new failures {new[:3]} ({v['last']} | parent {base[f]['last']})")
    return why


def cmd_suite(a) -> int:
    tsha = L.tree_digest(L.tree_manifest(a.tree))
    if tsha != a.want_tree:
        print(f"ZZHACTGATE-REFUSED tree {tsha[:12]} is not the commit's {a.want_tree[:12]}")
        return 3
    files = census(a.tree)
    jobs = [("own", a.tree, f) for f in OWN] + [(k, t, f) for f in files for k, t in (("cand", a.tree), ("base", a.baseline))]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        got = list(ex.map(lambda j: pytest_file(j[1], j[2]), jobs))
    R = {"own": {}, "cand": {}, "base": {}}
    for (k, _, f), r in zip(jobs, got):
        R[k][f] = r
    why = judge_suite(R["own"], R["cand"], R["base"])
    planted = {**R["cand"], files[0]: {"rc": 1, "red": ["FAILED tests/planted.py::test_red"], "last": "1 failed"}}
    ev = result("G-SUITE", why, R)
    ev["planted"] = {"planted": "a new red test", "caught": len(judge_suite(R["own"], planted, R["base"])) > len([w for w in why if not w.startswith(files[0])])}
    ev.update({"commit": a.commit, "tree_sha256": tsha, "utc": L.utc_now(), "host": L._host(), "repo_wide_files": len(files)})
    L.write_json(os.path.join(a.out, "G-SUITE.json"), ev)
    print(f"ZZHACTGATE-SUITE-{ev['status']} own {len(OWN)} repo-wide {len(files)} " + " | ".join(why[:5]))
    return 0 if ev["status"] == "PASS" else 1


# ------------------------------------------------------------------------------------------------ the pass file
def data_print(args) -> dict:
    files = {"pack": args.pack, "feats": args.feats}
    if args.pfeats != "none":
        files.update({"pfeats": args.pfeats, "rig": os.path.join(os.path.dirname(args.pfeats), "rig.npy")})
    return {k: {"path": f, "bytes": os.path.getsize(f), "sha256": L.sha256_file(f)} for k, f in files.items()}


def cmd_run(a) -> int:
    a.prof, argv = PROFILES[a.profile], L.load_argv_file(a.argv_file)
    os.makedirs(a.out, exist_ok=True)
    why0 = argv_refusals(a.prof, argv)
    if why0:
        print("ZZHACTGATE-REFUSED " + " | ".join(why0))
        return 3
    tsha = L.tree_digest(L.tree_manifest(os.path.dirname(STACK)))
    if tsha != a.want_tree or os.path.realpath(a.tree) != os.path.realpath(os.path.dirname(STACK)):
        print(f"ZZHACTGATE-REFUSED this gate runs from tree {tsha[:12]}, the commit's tree is {a.want_tree[:12]}")
        return 3
    a.args = TR.parser().parse_args(argv)
    c, pk, ft, dev, pf = TR.fit_config(a.args), a.args.pack, a.args.feats, a.args.device, a.args.pfeats
    E, F, t0, probe = {}, {}, time.time(), {}

    def do(name, fn):
        t = time.time()
        try:
            E[name], F[name] = fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- a check that could not run is not a pass
            E[name], F[name] = result(name, [f"did not run: {type(e).__name__}: {str(e)[:300]}"]), {"caught": False}
        E[name]["wall_s"] = round(time.time() - t, 1)
        print(f"[hact gate] {name} {E[name]['status']} | planted fault caught: {F[name].get('caught')} | {E[name]['reasons'][:3]} {F[name].get('missed') or ''}", flush=True)

    def g_hyg():
        ev = check_hyg()
        if os.path.exists(os.path.join(a.args.out, "final.pt")):
            ev = result("G-HYG", ev["reasons"] + ["the run folder already holds a finished model"])
        return ev, {"planted": "a configuration that takes anything", "caught": check_hyg(LaxFit)["status"] == "FAIL"}

    def g_live():
        ev, probe["p"] = live(a, c)
        red = {k: live(a, c, s, k)[0]["reasons"] for k, s in (("term", 6), ("dead", LIVE_STEPS))}
        return ev, {"planted": "the lead term dropped; an inverse-dynamics head that no loss reaches", "reasons": {k: v[:3] for k, v in red.items()},
                    "caught": any("term lead" in x for x in red["term"]) and any("idm.1" in x for x in red["dead"])}

    def g_clock():
        P, rl = dict(np.load(pk)), relabeller()
        ts = np.load(os.path.join(os.path.dirname(ft), "feats_ts.npy"))
        got = {k: check_clock(q, ts, rl)["reasons"] for k, q in clock_faults(P).items()}
        ev = check_clock(P, ts, rl)
        if pf != "none":
            q = os.path.dirname(pf)
            now = np.random.default_rng(1).choice(P["frames"][:, 1], min(48, len(P["frames"])), replace=False)
            kw = dict(frames=now, feats=np.load(ft, mmap_mode="r"), pfeats=np.load(pf, mmap_mode="r"), basis=dict(np.load(os.path.join(q, "basis.npz"))), rig=np.load(os.path.join(q, "rig.npy")),
                      now=P["frames"][:, 1])
            ev = result("G-CLOCK", ev["reasons"] + check_places(**kw), {**ev["details"], "patch_frames_checked": len(now)})
            got.update({k: check_places(**v) for k, v in places_faults(kw).items()})
        return ev, {"planted": list(got), "caught": all(got.values()), "reasons": got}
    do("G-HYG", g_hyg)
    do("G-DVB", lambda: check_dvb(c, pk, ft, dev, pf))
    do("G-LIVE", g_live)
    do("G-CLOCK", g_clock)
    do("G-EVAL", lambda: (check_eval(probe["p"], a), {"planted": "one changed weight", "caught": check_eval(probe["p"], a, True)["status"] == "FAIL"}))
    if "p" in probe:
        os.remove(probe["p"])                                              # the smoke's model (0.2 GB) has served
    do("G-CKPT", lambda: (check_ckpt(c, pk, ft, pfeats=pf), {"planted": "a restart that forgets the optimiser", "caught": check_ckpt(c, pk, ft, True, pf)["status"] == "FAIL"}))
    s = L.read_json(a.suite)
    if s.get("commit") != a.commit or s.get("tree_sha256") != tsha:
        s = result("G-SUITE", ["the suite record belongs to another commit or tree"])
    E["G-SUITE"], F["G-SUITE"] = {k: s.get(k) for k in ("check", "status", "reasons", "utc")}, s.get("planted", {"caught": False})
    reasons = [f"{k}: {r}" for k in CHECKS for r in E[k]["reasons"]] + [f"{k}: the planted fault was not caught" for k in CHECKS if not F[k].get("caught")]
    verdict = "PASS" if not reasons and all(E[k]["status"] == "PASS" for k in CHECKS) else "FAIL"
    key = L.load_key(None, create=True, forbid_under=[a.tree])
    tok = {"schema": L.GATE_SCHEMA, "kind": "launch-gate-token", "runner": "hact_gate", "verdict": verdict, "checks": L.scrub(E), "planted_faults": L.scrub(F), "reasons": reasons,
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
    t = L.read_json(path)
    key = L.load_key(None, create=False)
    why, b = [], t.get("binding") or {}
    if t.get("runner") != "hact_gate" or t.get("kind") != "launch-gate-token":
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
    os.execv(sys.executable, [sys.executable, os.path.join(HERE, "hact_train.py"), *argv])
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
    for f in ("argv-file", "tree", "commit", "want-tree", "suite", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("exec")
    p.add_argument("--pass-file", required=True)
    p.add_argument("--argv-file", required=True)
    a = ap.parse_args(argv)
    return {"suite": cmd_suite, "run": cmd_run, "exec": cmd_exec}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
