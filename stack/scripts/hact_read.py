#!/usr/bin/env python3
"""Reads the HAct test by its sealed card (``PREREG_HACT.md`` sec. 4 to 6).

    hact_read.py infer --ckpt F|untrained --pack P --feats F --out X.npz --device cuda      residual of every plan at every level, the same on foreign futures, world-model reads
    hact_read.py read  --work DIR --taniteval DIR --out DIR                                   bars, controls, hierarchy, four families, outcome
    hact_read.py view  --work DIR --taniteval DIR --out DIR                                   the finer view (``PREREG_HACT_VIEW.md``): arm V against arm B and the planner
    hact_read.py path  --work DIR --taniteval DIR --out DIR                                   reading along the path (``PREREG_HACT_PATH.md``): arms P and PL against arm B and the planner
    hact_read.py seam  --work DIR --set nts0 --run PL0|planner --like SEAM --out F.npz         the picked plans as the official scorer reads them
    hact_read.py navtest --work DIR --train-work DIR --taniteval DIR --banked CSV CSV --official DIR --out DIR      navtest (``PREREG_HACT_NAVTEST.md``): arm PL against the planner

A pick is the best kept plan by ``key (standardised over the kept plans, double precision) + sum of the level residuals``: with zero residuals that is the planner's own pick exactly.
Tier of every score: NAVSIM v1.1 PDMS, open loop, other traffic does not react."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hact_train as TR  # noqa: E402
from tanitad.models import hact as H  # noqa: E402

SCORES = ("NC", "DAC", "TTC", "C", "EP", "PDMS")
BAR1, BAR2, K3_MIN, K5_SPREAD, K5_RESPONSE = 1.0, 0.5, 5.0, 0.5, 0.5
OUTCOMES = {"HACT-PASS": "arm C, then the full data and one navtest read (own go)",
            "HACT-SCORER-ONLY": "use the scorer; no claim that the world model improves planning; next lever: the perception behind it (distance-tuned encoder)",
            "HACT-NO-TRANSFER": "plans from a base that never saw the scorer's drives",
            "HACT-TRADE": "not used; the progress level gets the deciding weight in a new card",
            "HACT-FAIL": "one more lever only: train the top layers of the image encoder and the world model together with the planning loss",
            "HACT-OPEN": "no verdict: the held-out set is small; the PI decides on the full run with the R2 numbers",
            "HACT-SCORER-HELPS-IMAGINATION-UNREAD": "bars 1 and 3 pass, but K5 failed: use the scorer, repair the imagination, then read bar 2 again on a new card",
            "HACT-NO-GAIN-IMAGINATION-UNREAD": "bar 1 fails and K5 failed: repair the imagination first; the planning question stays open",
            "NO-VERDICT": "a control failed: find the fault first"}


# ------------------------------------------------------------------------------------------------ inference
class WMRead:
    """Sums over scenes, so a ratio is never averaged over batches: skill over "nothing changes", spread of the states, response of the imagined lead to the plan."""

    def __init__(self):
        self.err, self.cp, self.n = {}, {}, {}
        self.s = {n: [0, 0.0, 0.0] for n in H.LEVELS}
        self.r = {"own": [0.0, 0.0], "foreign": [0.0, 0.0]}
        self.jump, self.goal, self.lead = {}, {}, {}

    def add(self, d, k, v, w):
        a = d.setdefault(k, [0.0, 0.0])
        a[0] += float((v * w).sum())
        a[1] += float(w.sum())

    @torch.no_grad()
    def step(self, m, b, z0, out, foreign_lead):
        c, x, ok = m.cfg, b["x"], b["x_ok"].bool()
        bs, nf = ok.shape
        for lv, n in enumerate(H.LEVELS):
            v = z0[lv].float().reshape(-1, c.d).double()
            self.s[n][0] += len(v)
            self.s[n][1] = self.s[n][1] + v.sum(0)
            self.s[n][2] = self.s[n][2] + v.pow(2).sum(0)
        a = H.plan_actions(b["log_xy"], b["ego"][:, 0] * 10.0)
        e = m.actions(a)
        lok = b["log_ok"].bool()
        hz = {H.O: c.h_o, H.T: c.k_knots, H.S: c.k_knots + 4 * c.h_s_route}
        for lv, n in enumerate(H.LEVELS):                                   # the stated goal of each level against the driven path (metres; speed m/s; stop yes / no)
            j = min(hz[lv], b["log_xy"].shape[1]) - 1
            w = lok[:, :j + 1].all(1).double()
            g, t = out["goal"][lv].float(), b["log_xy"][:, j]
            sp = (b["log_xy"][:, j] - b["log_xy"][:, j - 1]).norm(dim=-1) / 0.5
            self.add(self.goal, f"{n}_position_m", (g[:, :2] - t).norm(dim=-1).double(), w)
            self.add(self.goal, f"{n}_along_m", (g[:, 0] - t[:, 0]).abs().double(), w)
            self.add(self.goal, f"{n}_speed_ms", (g[:, 2] - sp).abs().double(), w)
            self.add(self.goal, f"{n}_stop_correct", ((g[:, 3] > 0) == (sp < 0.5)).double(), w)
            self.add(self.goal, f"{n}_stop_share", (sp < 0.5).double(), w)
        if "lead" in out:
            k = b["cand"].shape[1]
            true = torch.cat([b["lead"][:, None, :1].expand(bs, k, 1, 2), m._seen(b["cand"], b["lead"])], 2)
            w = (b["lead_ok"][:, None, :] * b["cand_ok"][:, :, None]).double()
            for name, pr in (("own", out["lead"]), ("foreign", foreign_lead)):
                if pr is None:
                    continue
                mean = lambda t, q: (t * q).sum(-1, keepdim=True) / q.sum(-1, keepdim=True).clamp_min(1)
                p, t, q = pr[:, :, 2, 0].double(), true[:, :, 2, 0].double(), w[:, :, 2]
                da, db = (p - mean(p, q)) * q, (t - mean(t, q)) * q
                self.r[name][0] += float((da * db).sum())
                self.r[name][1] += float((db * db).sum())
            still = torch.cat([true[:, :, :1], m._seen(b["cand"], b["lead"][:, :1].expand(-1, 7, -1))], 2)
            for s in (0, 2, 4, 5):
                self.add(self.lead, f"ahead_error_m_at_{s}s", (out["lead"][:, :, s, 0] - true[:, :, s, 0]).abs().double(), w[:, :, s])
                self.add(self.lead, f"ahead_error_m_at_{s}s_if_lead_stood_still", (still[:, :, s, 0] - true[:, :, s, 0]).abs().double(), w[:, :, s])
        if c.future != "imagined":
            return
        flat = m.states(x[:, 1:].flatten(0, 1), x[:, :-1].flatten(0, 1), ok[:, :-1].flatten())
        z = [t.reshape(bs, nf - 1, *t.shape[1:]) for t in flat]
        plan, roll = m.plan_code(e[0][:, :c.k_knots]), {}
        for lv, n in enumerate(H.LEVELS):
            st = 2 ** lv
            h = min((nf - 2) // st, e[lv].shape[1], c.k_knots // st)
            tgt = z[lv][:, st::st][:, :h]
            tok = ok[:, 1:][:, st::st][:, :h] & torch.stack([lok[:, :(j + 1) * st].all(1) for j in range(h)], 1)
            pr = m.wm[lv].rollout(m.wm[lv].init_state(z0[lv], plan if c.plan_init else None), e[lv][:, :h], b["ego"])
            err, cp = (pr - tgt).float().pow(2).mean((-1, -2)), (z0[lv][:, None] - tgt).float().pow(2).mean((-1, -2))
            roll[lv] = pr
            for j in range(h):
                key = f"{n}@{(j + 1) * st * 0.5:g}s"
                self.add(self.err, key, err[:, j].double(), tok[:, j].double())
                self.add(self.cp, key, cp[:, j].double(), tok[:, j].double())
            if lv:
                cm = (m.lift(lv, roll[lv - 1][:, 1]) - tgt[:, 0]).float().pow(2).mean((-1, -2))
                self.add(self.jump, f"{n}_one_step", err[:, 0].double(), tok[:, 0].double())
                self.add(self.jump, f"{n}_two_fast_steps", cm.double(), tok[:, 0].double())

    def result(self) -> dict:
        q = lambda d: {k: (v[0] / v[1] if v[1] else None) for k, v in d.items()}
        out = {"spread": {}, "goal": q(self.goal), "lead": q(self.lead), "response": {k: (v[0] / v[1] if v[1] else None) for k, v in self.r.items()}}
        for n, (k, s, ss) in self.s.items():
            if k:
                out["spread"][n] = float((ss / k - (s / k) ** 2).clamp_min(0).sqrt().mean())
        if self.err:
            out["skill_by_horizon"] = {k: 1 - self.err[k][0] / self.cp[k][0] if self.cp[k][0] else None for k in self.err}
            out["frames_by_horizon"] = {k: int(v[1]) for k, v in self.err.items()}
            hz = {"O": ("0.5", "1", "1.5", "2"), "T": ("1", "2", "3", "4", "5", "6"), "S": ("2", "4", "6")}
            out["skill"] = {n: 1 - sum(self.err[f"{n}@{h}s"][0] for h in hz[n]) / max(sum(self.cp[f"{n}@{h}s"][0] for h in hz[n]), 1e-12) for n in H.LEVELS}
            j = q(self.jump)
            out["jump"] = {n: j[f"{n}_one_step"] / j[f"{n}_two_fast_steps"] for n in ("T", "S") if j.get(f"{n}_two_fast_steps")}
        return out


def foreign(ok: torch.Tensor, seed: int) -> torch.Tensor:
    """[B, K]: for every plan another kept plan of the same scene (a random cycle, so never itself)."""
    r = np.random.default_rng([20261224, seed])
    out = np.tile(np.arange(ok.shape[1]), (ok.shape[0], 1))
    for i, o in enumerate(ok.cpu().numpy().astype(bool)):
        j = r.permutation(np.flatnonzero(o))
        out[i, j] = np.roll(j, 1)
    return torch.from_numpy(out).to(ok.device)


def coarsen(x: torch.Tensor, grid: tuple) -> torch.Tensor:
    """[..., rows * cols, d]: every 2 x 2 block of cells replaced by its mean. The shape stays, the finer detail goes."""
    y = x.reshape(*x.shape[:-2], grid[0] // 2, 2, grid[1] // 2, 2, x.shape[-1]).mean((-4, -2), keepdim=True)
    return y.expand(*x.shape[:-2], grid[0] // 2, 2, grid[1] // 2, 2, x.shape[-1]).reshape(x.shape)


def elsewhere(log: np.ndarray, seed: int = 20261224) -> np.ndarray:
    """For every scene another scene of a different log (a fixed random exchange)."""
    r, log = np.random.default_rng(seed), log.astype(str)
    p = r.permutation(len(log))
    for _ in range(1000):
        bad = np.flatnonzero(log[p] == log)
        if not len(bad):
            return p
        o = r.choice(len(log), len(bad))
        for i, j in zip(bad, o):                                           # one exchange at a time, so the order stays a permutation
            p[i], p[j] = p[j], p[i]
    raise SystemExit("ZZREFUSE_infer: no exchange between logs exists")


def cmd_infer(a):
    data = TR.Scenes(a.pack, a.feats, a.device, limit=a.limit, pfeats=a.pfeats)
    if a.ckpt == "untrained":
        c = TR.FitConfig(future=a.untrained_future, w_fut=1.0, w_lead=0.3, base_drop=0.5, shuffle_scores=0, seed=0, passes=10, batch=32, k_top=16, k_rand=16, lr=2e-4, wd=0.01, warmup=200,
                         clip=1.0, ema=0.999, precision="bf16", grid=TR.feats_grid(a.feats), path=TR.path_grid(a.pfeats), w_reg=a.untrained_reg)
        m, step = TR.build(c, a.device)[0].eval(), 0
    else:
        m, k = TR.load_model(a.ckpt, a.device)
        step = k["step"]
    if tuple(m.cfg.grid) != TR.grid_of(TR.feats_grid(a.feats)):
        raise SystemExit(f"ZZREFUSE_infer: the model sees {tuple(m.cfg.grid)} cells, the features hold {TR.feats_grid(a.feats)}")
    if ("%dx%d" % tuple(m.cfg.path) if m.cfg.path[0] else "off") != TR.path_grid(a.pfeats):
        raise SystemExit(f"ZZREFUSE_infer: the model reads {tuple(m.cfg.path)} cells along the path, the patch file holds {TR.path_grid(a.pfeats)}")
    wm, res, sw, sub, co, pc = WMRead(), [], [], [], [], {}
    other = torch.from_numpy(elsewhere(data.log)).to(a.device) if a.path_controls else None
    with torch.inference_mode():
        for i in range(0, data.n, a.batch):
            b = data.batch(torch.arange(i, min(i + a.batch, data.n), device=a.device))
            see = {k: b.get(k) for k in ("cells", "rig")}
            with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=not a.fp32):
                z = m.states(b["x"][:, 1], b["x"][:, 0], b["x_ok"][:, 0].bool())
                o = m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=z, **see)
                f = m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=z, swap=foreign(b["cand_ok"], i), **see) if m.cfg.future == "imagined" else None
                wm.step(m, b, z, o, f["lead"] if f else None)
                q = coarsen(b["x"][:, :2], m.cfg.grid) if a.coarse else None
                g = m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=m.states(q[:, 1], q[:, 0], b["x_ok"][:, 0].bool()), **see) if a.coarse else None
                if a.path_controls:                                        # the same scene seen along the path (1) at 8 x 20 cells, (2) in the image of another drive
                    for name, cells in (("res_detail", torch.nn.functional.adaptive_avg_pool2d(b["cells"], (8, 20))), ("res_elsewhere", data.batch(other[i:i + a.batch])["cells"])):
                        pc.setdefault(name, []).append(m.score(None, None, None, b["nav"], b["ego"], b["cand"], b["base"], _z=z, cells=cells, rig=b["rig"]))
            st = lambda q: torch.stack([m.cfg.lam[j] * q["res"][n].float() for j, n in enumerate(H.LEVELS)], -1).cpu().numpy()
            res.append(st(o))
            sub.append(torch.stack([torch.sigmoid(o["sub"][n].float()) for n in TR.TERMS], -1).cpu().numpy().astype(np.float16))
            if f:
                sw.append(st(f))
            if g:
                co.append(st(g))
            for v in pc.values():
                v[-1] = st(v[-1])
    r = {"token": data.token, "res": np.concatenate(res), "sub": np.concatenate(sub), "wm": np.asarray(json.dumps(wm.result())), "step": np.asarray(step)}
    if sw:
        r["res_foreign"] = np.concatenate(sw)
    if co:
        r["res_coarse"] = np.concatenate(co)
    r.update({k: np.concatenate(v) for k, v in pc.items()})
    np.savez(a.out + ".tmp.npz", **r)
    os.replace(a.out + ".tmp.npz", a.out)
    print("ZZHACT_INFER", os.path.basename(a.out), json.dumps(wm.result())[:1500], flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ picks
def std64(key: np.ndarray) -> np.ndarray:
    ok = np.isfinite(key)
    x = np.where(ok, key, 0.0)
    n = ok.sum(1, keepdims=True)
    m = x.sum(1, keepdims=True) / n
    sd = np.sqrt((((x - m) * ok) ** 2).sum(1, keepdims=True) / np.maximum(n - 1, 1))
    return np.where(ok, (x - m) / np.maximum(sd, 1e-6), -np.inf)


def pick(key: np.ndarray, res: np.ndarray | None, levels=(0, 1, 2)) -> np.ndarray:
    s = std64(key)
    if res is not None:
        s = s + res[..., list(levels)].astype(np.float64).sum(-1)
    return s.argmax(1)


def scores(terms: np.ndarray, p: np.ndarray) -> np.ndarray:
    """[n, 6] in points: NC, DAC, TTC, C, EP, PDMS of the picked plans."""
    t = terms[np.arange(len(p)), p].astype(np.float64)
    pd = t[:, 0] * t[:, 1] * (5 * t[:, 4] + 5 * t[:, 2] + 2 * t[:, 3]) / 12
    return 100 * np.concatenate([t, pd[:, None]], 1)


# ------------------------------------------------------------------------------------------------ the read
def decide(b1: dict, b2: dict, worse: list, controls: dict) -> str:
    """The card's table, in this order: controls K1 to K4, trade, open, then bars 1 and 2. If K5 fails, bar 2 says nothing about imagination in either direction (card sec. 5)."""
    if not all(controls[k] for k in ("K1", "K2", "K3", "K4")):
        return "NO-VERDICT"
    p1, p2 = b1["delta"] >= BAR1 and b1["lo"] > 0, b2["delta"] >= BAR2 and b2["lo"] > 0 and controls["K5"]
    if worse and (p1 or p2):
        return "HACT-TRADE"
    if b1["delta"] >= BAR1 and not p1:
        return "HACT-OPEN"
    if not controls["K5"]:
        return "HACT-SCORER-HELPS-IMAGINATION-UNREAD" if p1 else "HACT-NO-GAIN-IMAGINATION-UNREAD"
    return {(True, True): "HACT-PASS", (True, False): "HACT-SCORER-ONLY", (False, True): "HACT-NO-TRANSFER", (False, False): "HACT-FAIL"}[(p1, p2)]


def cmd_read(a):
    import r10rl_read as RR
    pair = lambda x, y, cl: {k: v for k, v in RR.paired(x, y, cl, taniteval_dir=a.taniteval).items() if k in ("status", "reason", "delta", "lo", "hi", "n_clusters", "n_units", "separated_better", "separated_worse")}
    W = a.work
    P = {s: dict(np.load(os.path.join(W, f"pack_{s}.npz"))) for s in ("r1s0", "r1s1", "r2")}
    if not np.array_equal(P["r1s0"]["token"], P["r1s1"]["token"]):
        raise SystemExit("ZZREFUSE_read: the two inference seeds hold different scenes")
    I = {}
    for r in a.runs.split(","):
        for s in P:
            z = np.load(os.path.join(W, "infer", f"{r}_{s}.npz"))
            if not np.array_equal(z["token"], P[s]["token"]):
                raise SystemExit(f"ZZREFUSE_read: {r}_{s} token order")
            I[r, s] = {k: z[k] for k in z.files}
    r1, seeds = ("r1s0", "r1s1"), (0, 1)
    sc = lambda r, s, **k: scores(P[s]["terms"], pick(P[s]["key"], I[r, s]["res"] if r else None, **k))
    both = lambda f: np.mean([f(s) for s in r1], 0)                        # one value per scene: the mean of the base's two inference seeds
    log1, log2 = P["r1s0"]["log"].astype(str), P["r2"]["log"].astype(str)
    import re
    rec = lambda l: np.array([re.match(r"(.*?_veh-\d+)", x).group(1) for x in l])
    base1, base2 = both(lambda s: sc(None, s)), sc(None, "r2")
    arm1 = {r: both(lambda s, r=r: sc(r, s)) for r in a.runs.split(",")}
    arm2 = {r: sc(r, "r2") for r in a.runs.split(",")}
    mean = lambda d, n: np.mean([d[f"{n}{s}"] for s in seeds], 0)
    A1, B1, A2, B2 = mean(arm1, "A"), mean(arm1, "B"), mean(arm2, "A"), mean(arm2, "B")
    allsub = lambda x, y, cl: {n: pair(x[:, i], y[:, i], cl) for i, n in enumerate(SCORES)}
    R = {"tier": "NAVSIM v1.1 PDMS, open loop, other traffic does not react", "estimator": "paired bootstrap over logs, B 2000, seed 0, 95 %; the two training seeds share one draw of logs; it answers: another draw of logs",
         "n": {"R1": len(log1), "R1_logs": len(set(log1)), "R1_recordings": len(set(rec(log1))), "R2": len(log2), "R2_logs": len(set(log2))}}
    R["level"] = {"R1": {"base": base1.mean(0).round(3).tolist(), **{r: arm1[r].mean(0).round(3).tolist() for r in arm1}}, "R2": {"base": base2.mean(0).round(3).tolist(), **{r: arm2[r].mean(0).round(3).tolist() for r in arm2}}, "columns": SCORES}
    R["bar1_A_minus_base_R1"] = allsub(A1, base1, log1)
    R["bar2_A_minus_B_R2"] = allsub(A2, B2, log2)
    R["beside"] = {"A_minus_B_R1": allsub(A1, B1, log1), "B_minus_base_R1": allsub(B1, base1, log1), "A_minus_base_R2": allsub(A2, base2, log2), "B_minus_base_R2": allsub(B2, base2, log2),
                   "by_recording_A_minus_base_R1": pair(A1[:, 5], base1[:, 5], rec(log1)), "by_recording_A_minus_B_R2": pair(A2[:, 5], B2[:, 5], rec(log2)),
                   "per_seed_A_minus_base_R1": {f"A{s}": pair(arm1[f"A{s}"][:, 5], base1[:, 5], log1) for s in seeds},
                   "per_seed_B_minus_base_R1": {f"B{s}": pair(arm1[f"B{s}"][:, 5], base1[:, 5], log1) for s in seeds},
                   "per_seed_A_minus_B_R2": {f"{s}": pair(arm2[f"A{s}"][:, 5], arm2[f"B{s}"][:, 5], log2) for s in seeds},
                   "picks_changed": {f"{r}_{s}": float((pick(P[s]["key"], I[r, s]["res"]) != P[s]["pick"]).mean()) for r, s in I},
                   "base_pick_is_best_share": {s: json.load(open(os.path.join(W, f"pack_{s}.json"), encoding="utf-8"))["pick_is_best_share"] for s in ("train", "r2", "r1s0", "r1s1")}}
    # hierarchy: one level removed at a time, R2
    R["hierarchy_R2"] = {}
    for i, n in enumerate(H.LEVELS):
        off = np.mean([sc(f"A{s}", "r2", levels=tuple(j for j in range(3) if j != i)) for s in seeds], 0)
        only = np.mean([sc(f"A{s}", "r2", levels=(i,)) for s in seeds], 0)
        d = pair(off[:, 5], A2[:, 5], log2)
        R["hierarchy_R2"][n] = {"without_it_minus_full": d, "used": d["hi"] < 0, "alone_minus_base": pair(only[:, 5], base2[:, 5], log2)}
    # controls
    wm = {k: json.loads(str(v["wm"])) for k, v in I.items()}
    un = {s: np.load(os.path.join(W, "infer", f"untrained_{s}.npz")) for s in r1}
    k1 = {s: float(np.abs(scores(P[s]["terms"], pick(P[s]["key"], un[s]["res"])) - scores(P[s]["terms"], P[s]["pick"])).max()) for s in r1}
    k2 = {s: json.load(open(os.path.join(W, f"check_{s}.json"), encoding="utf-8")) for s in r1}
    best = both(lambda s: scores(P[s]["terms"], np.where(np.isfinite(P[s]["key"]), TR_pdms(P[s]["terms"]), -1).argmax(1)))
    k4 = pair(arm1["X0"][:, 5], base1[:, 5], log1)
    k5 = {f"A{s}": wm[f"A{s}", "r2"] for s in seeds}
    alive = all(min(v["skill"].values()) > 0 and min(v["spread"].values()) >= K5_SPREAD and v["response"]["own"] >= K5_RESPONSE for v in k5.values())
    fo = np.mean([scores(P["r2"]["terms"], pick(P["r2"]["key"], I[f"A{s}", "r2"]["res_foreign"])) for s in seeds], 0)
    C = {"K1": max(k1.values()) == 0.0, "K2": all(v["pass"] and v["terms_max_abs"] <= 1e-6 for v in k2.values()), "K3": float((best - base1)[:, 5].mean()) >= K3_MIN, "K4": not k4["lo"] > 0, "K5": alive}
    R["controls"] = {"pass": C, "K1_max_difference": k1, "K2": k2, "K3_best_minus_base": float((best - base1)[:, 5].mean()), "K4_X_minus_base_R1": k4, "K5": k5,
                     "K6_foreign_future_minus_own_R2": pair(fo[:, 5], A2[:, 5], log2)}
    R["world_model"] = {f"{r}_{s}": v for (r, s), v in wm.items()}
    worse = [n for n in ("NC", "DAC", "TTC", "EP") if R["bar1_A_minus_base_R1"][n]["separated_worse"]]
    R["bar3_separated_worse"] = worse
    R["outcome"] = decide(R["bar1_A_minus_base_R1"]["PDMS"], R["bar2_A_minus_B_R2"]["PDMS"], worse, C)
    R["next"] = OUTCOMES[R["outcome"]]
    R["imagination_read_valid"] = alive
    # four families on R1, every training seed x inference seed
    def dump(s, p):
        q, n = P[s], len(p)
        return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"],
                "lead_grid": q["lead_grid"], "lead_len": q["lead_len"], "lead_n": q["lead_n"], "lead_truncated": q["lead_truncated"], "log_name": q["log"], "token": q["token"]}
    R["families_R1"] = {f"{n}{t}_vs_base_{s}": RR.families(dump(s, P[s]["pick"]), dump(s, pick(P[s]["key"], I[f"{n}{t}", s]["res"])), P[s]["log"].astype(str), RR.N_BOOT, a.taniteval)
                        for n in "AB" for t in seeds for s in r1}
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "READ.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("ZZHACT_READ", R["outcome"], json.dumps({"bar1": R["bar1_A_minus_base_R1"]["PDMS"], "bar2": R["bar2_A_minus_B_R2"]["PDMS"], "worse": worse, "controls": C}))
    return 0


# ------------------------------------------------------------------------------------------------ the finer view (PREREG_HACT_VIEW.md)
VIEW_BAR_B, VIEW_BAR_BASE, VIEW_SHARE = 0.5, 1.0, 0.336     # V - B on R2; V - planner on R1; share of the room gained on its own training scenes that counts as a rise (B seed 0: 0.269, times 1.25)
VIEW_NEXT = {
    "VIEW-NO-VERDICT": "a control failed; find out why",
    "VIEW-UNEXPLAINED": "better than B, but not because of the finer detail; no claim, find the cause",
    "VIEW-PASS": "one read on drives never read before, then the arm with imagination at the finer view",
    "VIEW-HELPS": "the encoder step starts from the finer view",
    "VIEW-DATA": "it learns more but does not carry over: the larger data step comes first",
    "VIEW-FAIL": "the frozen features or the way a plan reads them are the limit: train the encoder's top layers with the planning loss and let each plan read the cells along its own path",
}


def decide_view(b1: dict, b2: dict, worse: list, controls: dict, share: float) -> str:
    if not all(controls[k] for k in ("K1", "K2", "K3")):
        return "VIEW-NO-VERDICT"
    if b1["delta"] >= VIEW_BAR_B and b1["lo"] > 0:
        if not controls["K7"]:
            return "VIEW-UNEXPLAINED"
        return "VIEW-PASS" if b2["delta"] >= VIEW_BAR_BASE and b2["lo"] > 0 and not worse else "VIEW-HELPS"
    return "VIEW-DATA" if share >= VIEW_SHARE else "VIEW-FAIL"


def cmd_view(a):
    import r10rl_read as RR
    W, seeds, r1 = a.work, (0, 1), ("r1s0", "r1s1")
    pair = lambda x, y, cl: {k: v for k, v in RR.paired(x, y, cl, taniteval_dir=a.taniteval).items() if k in ("status", "reason", "delta", "lo", "hi", "n_clusters", "n_units", "separated_better", "separated_worse")}
    P = {s: dict(np.load(os.path.join(W, f"pack_{s}.npz"))) for s in (*r1, "r2", "train")}

    def load(r, s):
        z = dict(np.load(os.path.join(W, "infer", f"{r}_{s}.npz")))
        if not np.array_equal(z["token"], P["train" if s.startswith("train") else s]["token"][: len(z["token"])]) or (s in ("r2", *r1) and len(z["token"]) != len(P[s]["token"])):
            raise SystemExit(f"ZZREFUSE_read: {r}_{s} token order")
        return z
    I = {(f"{n}{t}", s): load(f"{n}{t}", s) for n in "VB" for t in seeds for s in (*r1, "r2")}
    both = lambda f: np.mean([f(s) for s in r1], 0)
    sc = lambda r, s, w="res", **k: scores(P[s]["terms"], pick(P[s]["key"], I[r, s][w] if r else None, **k))
    log1, log2 = P["r1s0"]["log"].astype(str), P["r2"]["log"].astype(str)
    base1, base2 = both(lambda s: sc(None, s)), sc(None, "r2")
    one1 = {r: both(lambda s, r=r: sc(r, s)) for r in ("V0", "V1", "B0", "B1")}
    one2 = {r: sc(r, "r2") for r in ("V0", "V1", "B0", "B1")}
    m1, m2 = ({n: (d[n + "0"] + d[n + "1"]) / 2 for n in "VB"} for d in (one1, one2))
    allsub = lambda x, y, cl: {n: pair(x[:, i], y[:, i], cl) for i, n in enumerate(SCORES)}
    R = {"card": "PREREG_HACT_VIEW.md", "tier": "NAVSIM v1.1 PDMS, open loop, other traffic does not react",
         "estimator": "paired bootstrap over logs, B 2000, seed 0, 95 %; the two training seeds share one draw of logs; it answers: another draw of logs",
         "n": {"R1": len(log1), "R1_logs": len(set(log1)), "R2": len(log2), "R2_logs": len(set(log2))},
         "level": {"columns": SCORES, "R1": {"base": base1.mean(0).round(3).tolist(), **{r: v.mean(0).round(3).tolist() for r, v in one1.items()}},
                   "R2": {"base": base2.mean(0).round(3).tolist(), **{r: v.mean(0).round(3).tolist() for r, v in one2.items()}}},
         "bar1_V_minus_B_R2": allsub(m2["V"], m2["B"], log2), "bar2_V_minus_base_R1": allsub(m1["V"], base1, log1),
         "beside": {"V_minus_B_R1": allsub(m1["V"], m1["B"], log1), "V_minus_base_R2": allsub(m2["V"], base2, log2),
                    "per_seed_V_minus_B_R2": {str(t): pair(one2[f"V{t}"][:, 5], one2[f"B{t}"][:, 5], log2) for t in seeds},
                    "per_seed_V_minus_base_R1": {str(t): pair(one1[f"V{t}"][:, 5], base1[:, 5], log1) for t in seeds},
                    "B1_minus_B0_R2 (same arm, other seed)": pair(one2["B1"][:, 5], one2["B0"][:, 5], log2)}}
    # gain on its own training scenes
    tr = {}
    for r in ("V0", "V1", "B0"):
        z = load(r, "train6000")
        n = len(z["token"])
        t, k = P["train"]["terms"][:n], P["train"]["key"][:n]
        b, best = scores(t, P["train"]["pick"][:n])[:, 5], scores(t, np.where(np.isfinite(k), TR_pdms(t), -1).argmax(1))[:, 5]
        g = scores(t, pick(k, z["res"]))[:, 5] - b
        tr[r] = {"scenes": n, "gain": float(g.mean()), "room": float((best - b).mean()), "share": float(g.mean() / (best - b).mean())}
    share = (tr["V0"]["share"] + tr["V1"]["share"]) / 2
    R["training_scenes"] = {**tr, "V_share": share, "counts_as_a_rise_from": VIEW_SHARE}
    # controls
    un = {s: load("untrainedV", s) for s in r1}
    k1 = {s: float(np.abs(scores(P[s]["terms"], pick(P[s]["key"], un[s]["res"])) - scores(P[s]["terms"], P[s]["pick"])).max()) for s in r1}
    k2 = {s: json.load(open(os.path.join(W, f"check_{s}.json"), encoding="utf-8")) for s in r1}
    best = both(lambda s: scores(P[s]["terms"], np.where(np.isfinite(P[s]["key"]), TR_pdms(P[s]["terms"]), -1).argmax(1)))
    co = np.mean([sc(f"V{t}", "r2", "res_coarse") for t in seeds], 0)
    k7 = pair(co[:, 5], m2["V"][:, 5], log2)
    C = {"K1": max(k1.values()) == 0.0, "K2": all(v["pass"] and v["terms_max_abs"] <= 1e-6 for v in k2.values()), "K3": float((best - base1)[:, 5].mean()) >= K3_MIN, "K7": k7["hi"] < 0}
    R["controls"] = {"pass": C, "K1_max_difference": k1, "K3_best_minus_base": float((best - base1)[:, 5].mean()), "K7_detail_removed_minus_V_R2": k7}
    R["hierarchy_R2"] = {}
    for i, n in enumerate(H.LEVELS):
        off = np.mean([sc(f"V{t}", "r2", levels=tuple(j for j in range(3) if j != i)) for t in seeds], 0)
        R["hierarchy_R2"][n] = pair(off[:, 5], m2["V"][:, 5], log2)
    worse = [n for n in ("NC", "DAC", "TTC", "EP") if R["bar2_V_minus_base_R1"][n]["separated_worse"]]
    R["bar3_separated_worse"] = worse
    R["outcome"] = decide_view(R["bar1_V_minus_B_R2"]["PDMS"], R["bar2_V_minus_base_R1"]["PDMS"], worse, C, share)
    R["next"] = VIEW_NEXT[R["outcome"]]

    def dump(s, p):
        q, n = P[s], len(p)
        return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"],
                "lead_grid": q["lead_grid"], "lead_len": q["lead_len"], "lead_n": q["lead_n"], "lead_truncated": q["lead_truncated"], "log_name": q["log"], "token": q["token"]}
    R["families_R1"] = {f"V{t}_vs_base_{s}": RR.families(dump(s, P[s]["pick"]), dump(s, pick(P[s]["key"], I[f"V{t}", s]["res"])), P[s]["log"].astype(str), RR.N_BOOT, a.taniteval) for t in seeds for s in r1}
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "READ_VIEW.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("ZZHACT_VIEW_READ", R["outcome"], json.dumps({"bar1": R["bar1_V_minus_B_R2"]["PDMS"], "bar2": R["bar2_V_minus_base_R1"]["PDMS"], "worse": worse, "train_share": share, "controls": C}))
    return 0


# ------------------------------------------------------------------------------------------------ reading along the path (PREREG_HACT_PATH.md)
PATH_NEXT = {
    "PATH-NO-VERDICT": "a control failed; find out why",
    "PATH-UNEXPLAINED": "better than B, but not because of what is seen along the path; no claim, find the cause",
    "PATH-PASS": "one read on drives never read before, then the arm with imagination on top",
    "PATH-HELPS": "the size is short: train on all navtrain scenes",
    "PATH-WEAK": "the detail is used but not enough: train the encoder's top layers with the planning loss",
    "PATH-UNUSED": "the training does not reach the detail: find the fault before any further run",
}


def decide_path(use: dict, gain: dict, worse: list, controls: dict) -> str:
    """``use`` P - planner on R1, ``gain`` P - B on R2; detail and place: the two controls that say whether the reading along the path carries the gain."""
    if not all(controls[k] for k in ("K1", "K2", "K3")):
        return "PATH-NO-VERDICT"
    seen = controls["detail"] and controls["place"]
    if gain["delta"] >= 0.5 and gain["lo"] > 0:
        if not seen:
            return "PATH-UNEXPLAINED"
        return "PATH-PASS" if use["delta"] >= 1.0 and use["lo"] > 0 and not worse else "PATH-HELPS"
    return "PATH-WEAK" if seen else "PATH-UNUSED"


def cmd_path(a):
    import r10rl_read as RR
    W, seeds, r1, arms = a.work, (0, 1), ("r1s0", "r1s1"), ("P", "PL", "B")
    pair = lambda x, y, cl: {k: v for k, v in RR.paired(x, y, cl, taniteval_dir=a.taniteval).items() if k in ("status", "reason", "delta", "lo", "hi", "n_clusters", "n_units", "separated_better", "separated_worse")}
    P = {s: dict(np.load(os.path.join(W, f"pack_{s}.npz"))) for s in (*r1, "r2", "train")}

    def load(r, s):
        z = dict(np.load(os.path.join(W, "infer", f"{r}_{s}.npz")))
        if not np.array_equal(z["token"], P["train" if s.startswith("train") else s]["token"][: len(z["token"])]) or (s in ("r2", *r1) and len(z["token"]) != len(P[s]["token"])):
            raise SystemExit(f"ZZREFUSE_read: {r}_{s} token order")
        return z
    runs = [f"{n}{t}" for n in arms for t in seeds]
    I = {(r, s): load(r, s) for r in runs for s in (*r1, "r2")}
    both = lambda f: np.mean([f(s) for s in r1], 0)
    sc = lambda r, s, w="res", **k: scores(P[s]["terms"], pick(P[s]["key"], I[r, s][w] if r else None, **k))
    log1, log2 = P["r1s0"]["log"].astype(str), P["r2"]["log"].astype(str)
    base1, base2 = both(lambda s: sc(None, s)), sc(None, "r2")
    one1, one2 = {r: both(lambda s, r=r: sc(r, s)) for r in runs}, {r: sc(r, "r2") for r in runs}
    m1, m2 = ({n: (d[n + "0"] + d[n + "1"]) / 2 for n in arms} for d in (one1, one2))
    allsub = lambda x, y, cl: {n: pair(x[:, i], y[:, i], cl) for i, n in enumerate(SCORES)}
    use, gain = allsub(m1["P"], base1, log1), allsub(m2["P"], m2["B"], log2)
    R = {"card": "PREREG_HACT_PATH.md", "tier": "NAVSIM v1.1 PDMS, open loop, other traffic does not react",
         "estimator": "paired bootstrap over logs, B 2000, seed 0, 95 %; the two training seeds share one draw of logs; it answers: another draw of logs",
         "n": {"R1": len(log1), "R1_logs": len(set(log1)), "R2": len(log2), "R2_logs": len(set(log2))},
         "level": {"columns": SCORES, "R1": {"base": base1.mean(0).round(3).tolist(), **{r: v.mean(0).round(3).tolist() for r, v in one1.items()}},
                   "R2": {"base": base2.mean(0).round(3).tolist(), **{r: v.mean(0).round(3).tolist() for r, v in one2.items()}}},
         "bar1_P_minus_base_R1": use, "bar2_P_minus_B_R2": gain,
         "bar4_PL_minus_P_R2": allsub(m2["PL"], m2["P"], log2),
         "beside": {"P_minus_B_R1": allsub(m1["P"], m1["B"], log1), "P_minus_base_R2": allsub(m2["P"], base2, log2), "PL_minus_base_R1": allsub(m1["PL"], base1, log1),
                    "PL_minus_B_R2": allsub(m2["PL"], m2["B"], log2), "PL_minus_P_R1": allsub(m1["PL"], m1["P"], log1), "PL_minus_B_R1": allsub(m1["PL"], m1["B"], log1),
                    "per_seed_minus_base_R1": {r: pair(one1[r][:, 5], base1[:, 5], log1) for r in runs}, "per_seed_minus_B_R2": {f"{n}{t}": pair(one2[f"{n}{t}"][:, 5], one2[f"B{t}"][:, 5], log2) for n in ("P", "PL") for t in seeds}}}
    tr = {}
    for r in ("P0", "P1", "PL0", "PL1", "B0"):
        z = load(r, "train6000")
        n = len(z["token"])
        t, k = P["train"]["terms"][:n], P["train"]["key"][:n]
        b, best = scores(t, P["train"]["pick"][:n])[:, 5], scores(t, np.where(np.isfinite(k), TR_pdms(t), -1).argmax(1))[:, 5]
        g = scores(t, pick(k, z["res"]))[:, 5] - b
        tr[r] = {"scenes": n, "gain": float(g.mean()), "room": float((best - b).mean()), "share": float(g.mean() / (best - b).mean())}
    R["training_scenes"] = tr
    un = {s: load("untrainedP", s) for s in r1}
    k1 = {s: float(np.abs(scores(P[s]["terms"], pick(P[s]["key"], un[s]["res"])) - scores(P[s]["terms"], P[s]["pick"])).max()) for s in r1}
    k2 = {s: json.load(open(os.path.join(W, f"check_{s}.json"), encoding="utf-8")) for s in r1}
    best = both(lambda s: scores(P[s]["terms"], np.where(np.isfinite(P[s]["key"]), TR_pdms(P[s]["terms"]), -1).argmax(1)))
    ctl = {f"{n}_{w}": pair(np.mean([sc(f"{n}{t}", "r2", "res_" + w) for t in seeds], 0)[:, 5], m2[n][:, 5], log2) for n in ("P", "PL") for w in ("detail", "elsewhere")}
    spread = {r: json.loads(str(I[r, "r2"]["wm"]))["spread"] for r in runs}
    C = {"K1": max(k1.values()) == 0.0, "K2": all(v["pass"] and v["terms_max_abs"] <= 1e-6 for v in k2.values()), "K3": float((best - base1)[:, 5].mean()) >= K3_MIN,
         "detail": ctl["P_detail"]["hi"] < 0, "place": ctl["P_elsewhere"]["hi"] < 0, "PL_spread": all(min(spread[r].values()) >= K5_SPREAD for r in ("PL0", "PL1"))}
    R["controls"] = {"pass": C, "K1_max_difference": k1, "K3_best_minus_base": float((best - base1)[:, 5].mean()), "cells_changed_minus_own_R2": ctl, "spread": spread}
    R["hierarchy_R2"] = {n: {q: pair(np.mean([sc(f"{n}{t}", "r2", levels=tuple(j for j in range(3) if j != i)) for t in seeds], 0)[:, 5], m2[n][:, 5], log2) for i, q in enumerate(H.LEVELS)} for n in ("P", "PL")}
    worse = [n for n in ("NC", "DAC", "TTC", "EP") if use[n]["separated_worse"]]
    R["bar3_separated_worse"] = worse
    R["PL_separated_worse_R1"] = [n for n in ("NC", "DAC", "TTC", "EP") if R["beside"]["PL_minus_base_R1"][n]["separated_worse"]]
    R["outcome"] = decide_path(use["PDMS"], gain["PDMS"], worse, C)
    R["next"] = PATH_NEXT[R["outcome"]]
    R["arm_carried_on"] = "PL" if R["bar4_PL_minus_P_R2"]["PDMS"]["lo"] > 0 and C["PL_spread"] else "P"

    def dump(s, p):
        q, n = P[s], len(p)
        return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"],
                "lead_grid": q["lead_grid"], "lead_len": q["lead_len"], "lead_n": q["lead_n"], "lead_truncated": q["lead_truncated"], "log_name": q["log"], "token": q["token"]}
    R["families_R1"] = {f"{r}_vs_base_{s}": RR.families(dump(s, P[s]["pick"]), dump(s, pick(P[s]["key"], I[r, s]["res"])), P[s]["log"].astype(str), RR.N_BOOT, a.taniteval)
                        for r in ("P0", "P1", "PL0", "PL1") for s in r1}
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "READ_PATH.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("ZZHACT_PATH_READ", R["outcome"], json.dumps({"bar1": use["PDMS"], "bar2": gain["PDMS"], "PL_minus_P": R["bar4_PL_minus_P_R2"]["PDMS"], "worse": worse, "carried": R["arm_carried_on"], "controls": C}))
    return 0


# ------------------------------------------------------------------------------------------------ navtest (PREREG_HACT_NAVTEST.md)
NAV_BAR, NAV_TOL = 1.0, 0.01                               # points: PL - planner; largest difference of one scene against the official scorer
NAV_NEXT = {
    "NAVTEST-NO-VERDICT": "a control failed; find out why",
    "NAVTEST-PASS": "PL becomes the programme's plan scorer; then the arm with imagination on top of PL",
    "NAVTEST-TRADE": "not adopted; the term that fell gets its own arm",
    "NAVTEST-SHORT": "the gain is real but short: train on all navtrain scenes",
    "NAVTEST-NO-CARRY": "the gain does not carry to new streets; the table by distance says whether familiarity made it",
}
OFFICIAL = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "TTC": "time_to_collision_within_bound", "C": "comfort", "EP": "ego_progress", "PDMS": "score"}
DISTANCES = (("under 2 m", 0.0, 2.0), ("2 to 10 m", 2.0, 10.0), ("10 to 60 m", 10.0, 60.0), ("over 60 m", 60.0, np.inf))


def decide_navtest(gain: dict, worse: list, controls: dict) -> str:
    if not all(controls[k] for k in ("K1", "K2", "K3", "K4", "K5", "K6")):
        return "NAVTEST-NO-VERDICT"
    if not gain["lo"] > 0:
        return "NAVTEST-NO-CARRY"
    if gain["delta"] < NAV_BAR:
        return "NAVTEST-SHORT"
    return "NAVTEST-TRADE" if worse else "NAVTEST-PASS"


def official(path: str, token: np.ndarray) -> np.ndarray:
    """[n, 6] in points, in the order of ``token``: the devkit's own per-scene rows (NC, DAC, TTC, C, EP, PDMS). Every scene must be there once and be valid."""
    import csv
    rows = {}
    for q in csv.DictReader(open(path, encoding="utf-8")):
        if q["token"] == "average":                                        # the devkit's own closing row
            continue
        if q["token"] in rows or q["valid"] != "True":
            raise SystemExit(f"ZZREFUSE_official {path}: a scene twice or not valid")
        rows[q["token"]] = [100 * float(q[OFFICIAL[k]]) for k in SCORES]
    if set(rows) != set(token.tolist()):
        raise SystemExit(f"ZZREFUSE_official {path}: {len(rows)} scenes, {len(token)} wanted")
    return np.array([rows[t] for t in token.tolist()])


def largest_gap(ours: np.ndarray, theirs: np.ndarray) -> dict:
    d = np.abs(ours - theirs)
    return {"largest": float(d.max()), "scenes_off": int((d.max(1) > NAV_TOL).sum()), "pdms_ours": float(ours[:, 5].mean()), "pdms_official": float(theirs[:, 5].mean())}


def cmd_seam(a):
    """The picked plans in the file format of the official run: same scenes, same order, same conversion of knots to poses as the planner's own (checked by ``--run planner``)."""
    sys.path.insert(0, a.taniteval)
    from taniteval.bench.navsim.bridge import knots_to_navsim
    P, L = np.load(os.path.join(a.work, f"pack_{a.set}.npz")), np.load(a.like)
    res = None if a.run == "planner" else np.load(os.path.join(a.work, "infer", f"{a.run}_{a.set}.npz"))
    if res is not None and not np.array_equal(res["token"], P["token"]):
        raise SystemExit("ZZREFUSE_seam: token order")
    pk, at = pick(P["key"], None if res is None else res["res"]), {t: i for i, t in enumerate(P["token"].tolist())}
    if set(at) != set(L["token"].tolist()) or len(L["token"]) != len(at) or set(L["source"].tolist()) != {"precomputed"}:
        raise SystemExit("ZZREFUSE_seam: other scenes than the official run")
    i = np.array([at[t] for t in L["token"].tolist()])
    knots = P["fan"][i, pk[i]].astype(np.float32)
    poses = np.stack([knots_to_navsim(np.asarray(k, np.float64)) for k in knots]).astype(np.float32)
    np.savez(a.out, token=L["token"], fingerprint=L["fingerprint"], source=L["source"], poses=poses, knots=knots, sampling=L["sampling"], arm=np.asarray(f"HACT_{a.run}_{a.set}"))
    print("ZZHACT_SEAM", a.run, a.set, json.dumps({"scenes": len(i), "changed_against_planner": float((pk != P["pick"]).mean()), "poses_max_abs_against_like": float(np.abs(poses - L["poses"]).max())}))
    return 0


def cmd_navtest(a):
    import r10rl_read as RR
    W, seeds, sets, arms = a.work, (0, 1), ("nts0", "nts1"), ("PL", "P", "B")
    pair = lambda x, y, cl: {k: v for k, v in RR.paired(x, y, cl, taniteval_dir=a.taniteval).items() if k in ("status", "reason", "delta", "lo", "hi", "n_clusters", "n_units", "separated_better", "separated_worse")}
    P = {s: dict(np.load(os.path.join(W, f"pack_{s}.npz"))) for s in sets}
    tok, log = P["nts0"]["token"], P["nts0"]["log"].astype(str)
    if not np.array_equal(tok, P["nts1"]["token"]) or a.expect and len(tok) != a.expect:
        raise SystemExit(f"ZZREFUSE_read: {len(tok)} scenes, or two different sets")

    def load(r, s):
        z = dict(np.load(os.path.join(W, "infer", f"{r}_{s}.npz")))
        if not np.array_equal(z["token"], tok):
            raise SystemExit(f"ZZREFUSE_read: {r}_{s} token order")
        return z
    I = {(f"{n}{t}", s): load(f"{n}{t}", s) for n in arms for t in seeds for s in sets}
    pk = lambda r, s, w="res", **k: pick(P[s]["key"], I[r, s][w] if r else None, **k)
    sc = lambda r, s, w="res", **k: scores(P[s]["terms"], pk(r, s, w, **k))
    base1 = {s: sc(None, s) for s in sets}
    base, one = (base1["nts0"] + base1["nts1"]) / 2, {(r, s): sc(r, s) for r, s in I}
    M = {n: np.mean([one[f"{n}{t}", s] for t in seeds for s in sets], 0) for n in arms}
    allsub = lambda x, y, w=slice(None): {n: pair(x[w][:, i], y[w][:, i], log[w]) for i, n in enumerate(SCORES)}
    gain = allsub(M["PL"], base)
    lv = lambda v: dict(zip(SCORES, v.mean(0).round(3).tolist()))
    R = {"card": "PREREG_HACT_NAVTEST.md", "tier": "NAVSIM v1.1 PDMS, navtest, open loop, other traffic does not react",
         "estimator": "paired bootstrap over logs, B 2000, seed 0, 95 %; two training and two inference seeds on one draw of logs; it answers: another draw of logs",
         "n": {"scenes": len(tok), "logs": len(set(log))}, "level": {"planner": {s: lv(v) for s, v in base1.items()}, **{f"{r}_{s}": lv(v) for (r, s), v in one.items()}, **{n: lv(v) for n, v in M.items()}},
         "bar1_PL_minus_planner": gain,
         "beside": {"P_minus_planner": allsub(M["P"], base), "B_minus_planner": allsub(M["B"], base), "PL_minus_P": allsub(M["PL"], M["P"]), "PL_minus_B": allsub(M["PL"], M["B"]),
                    "every_seed_minus_planner": {f"{r}_{s}": pair(v[:, 5], base1[s][:, 5], log) for (r, s), v in one.items()},
                    "picks_changed": {f"{r}_{s}": float((pk(r, s) != P[s]["pick"]).mean()) for r, s in I},
                    "scenes_with_score_0": {"planner": float(np.mean([(base1[s][:, 5] < 1e-6).mean() for s in sets])), **{n: float(np.mean([(one[f"{n}{t}", s][:, 5] < 1e-6).mean() for t in seeds for s in sets])) for n in arms}},
                    "best_plan_minus_planner": float(np.mean([scores(P[s]["terms"], np.where(np.isfinite(P[s]["key"]), TR_pdms(P[s]["terms"]), -1).argmax(1))[:, 5].mean() - base1[s][:, 5].mean() for s in sets]))}}
    R["beside"]["levels_removed_PL"] = {q: pair(np.mean([sc(f"PL{t}", s, levels=tuple(j for j in range(3) if j != i)) for t in seeds for s in sets], 0)[:, 5], M["PL"][:, 5], log) for i, q in enumerate(H.LEVELS)}
    near = np.load(os.path.join(W, "near.npz"))
    if not np.array_equal(near["token"], tok):
        raise SystemExit("ZZREFUSE_read: near.npz holds other scenes")

    def part(w):
        few = len(set(log[w])) < 5
        g = {"status": "UNAVAILABLE", "reason": "under 5 logs"} if few else pair(M["PL"][w, 5], base[w, 5], log[w])
        return {"scenes": int(w.sum()), "logs": len(set(log[w])), "planner": float(base[w, 5].mean()) if w.any() else None, "PL_minus_planner": g}
    R["by_city"] = {c: part(near["city"] == c) for c in np.unique(near["city"]).tolist()}
    R["by_distance_to_training"] = {n: part((near["metres"] >= lo) & (near["metres"] < hi)) for n, lo, hi in DISTANCES}
    # controls
    sp = json.load(open(os.path.join(a.train_work, "SPLIT.json"), encoding="utf-8"))["logs"]
    drive = lambda l: "_".join(l.split("_")[:2])
    share = {}
    for s in ("train", "r2", "r1"):
        t = json.load(open(os.path.join(a.train_work, f"tokens_{s}.json"), encoding="utf-8"))["tokens"]
        share[s] = [len(set(t) & set(tok.tolist())), len(set(sp[s]) & set(log)), len({drive(l) for l in sp[s]} & {drive(l) for l in log})]
    k1 = {s: largest_gap(scores(P[s]["terms"], P[s]["pick"]), official(f, tok)) for s, f in zip(sets, a.banked)}
    k3 = {s: float((pick(P[s]["key"], load("untrainedPL", s)["res"]) != P[s]["pick"]).mean()) for s in sets}
    dat = json.load(open(os.path.join(W, "dating.json"), encoding="utf-8"))
    ctl = {w: pair(np.mean([sc(f"PL{t}", s, "res_" + w) for t in seeds for s in sets], 0)[:, 5], M["PL"][:, 5], log) for w in ("elsewhere", "detail")}
    dev = {f"PL{t}_{s}": official(os.path.join(a.official, f"PL{t}_{s}.csv"), tok) for t in seeds for s in sets}
    k6 = {k: largest_gap(one[k[:3], k[4:]], v) for k, v in dev.items()}
    ok = lambda k: all(v["scenes_off"] == 0 for v in k.values())
    C = {"K1": ok(k1), "K2": not any(sum(v) for v in share.values()), "K3": max(k3.values()) == 0.0, "K4": bool(dat["pass"]),
         "K5": ctl["elsewhere"]["hi"] < 0, "K6": ok(k6)}
    R["controls"] = {"pass": C, "K1_planner_against_banked": k1, "K2_shared_scenes_logs_recordings": share, "K3_picks_changed_by_untrained": k3, "K4_dating": dat, "K5_cells_of_another_drive_minus_own": ctl["elsewhere"],
                     "cells_at_8x20_minus_own": ctl["detail"], "K6_looked_up_against_devkit": k6}
    D = np.mean(list(dev.values()), 0)
    R["devkit"] = {"PL": lv(D), "planner": lv(np.mean([official(f, tok) for f in a.banked], 0)), "each": {k: float(v[:, 5].mean()) for k, v in dev.items()}}
    R["bar2_separated_worse"] = worse = [n for n in ("NC", "DAC", "TTC", "EP") if gain[n]["separated_worse"]]
    R["outcome"] = decide_navtest(gain["PDMS"], worse, C)
    R["next"] = NAV_NEXT[R["outcome"]]

    def dump(s, p):
        q, n = P[s], len(p)
        return {"feat_plan": q["fan"][np.arange(n), p].reshape(n, -1), "gt_future": q["human"], "gt_future_present": np.isfinite(q["human"]).all((1, 2)), "drive_cmd": q["cmd"], "ego_speed0": q["v0"],
                "lead_grid": q["lead_grid"], "lead_len": q["lead_len"], "lead_n": q["lead_n"], "lead_truncated": q["lead_truncated"], "log_name": q["log"], "token": q["token"]}
    R["families"] = {f"PL{t}_vs_planner_{s}": RR.families(dump(s, P[s]["pick"]), dump(s, pk(f"PL{t}", s)), log, RR.N_BOOT, a.taniteval) for t in seeds for s in sets}
    os.makedirs(a.out, exist_ok=True)
    json.dump(R, open(os.path.join(a.out, "READ_NAVTEST.json"), "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("ZZHACT_NAVTEST_READ", R["outcome"], json.dumps({"gain": gain["PDMS"], "worse": worse, "devkit": R["devkit"]["each"], "controls": C}))
    return 0


def TR_pdms(t):
    t = np.asarray(t, np.float64)
    return t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("infer")
    for f in ("ckpt", "pack", "feats", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--coarse", action="store_true", help="also score with every 2 x 2 block of cells averaged")
    p.add_argument("--untrained-future", default="imagined", choices=H.FUTURE_MODES)
    p.add_argument("--pfeats", default="none", help="the patch file, for a model that reads along the path")
    p.add_argument("--untrained-reg", type=float, default=1.0)
    p.add_argument("--path-controls", action="store_true", help="also score with the path's cells averaged to 8 x 20, and with the cells of another drive")
    p = sp.add_parser("path", help="the read of PREREG_HACT_PATH.md: arms P and PL against arm B")
    for f in ("work", "taniteval", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("seam", help="picked plans in the official scorer's file format")
    for f in ("work", "set", "run", "like", "taniteval", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("navtest", help="the read of PREREG_HACT_NAVTEST.md: arm PL against the planner")
    for f in ("work", "train-work", "taniteval", "official", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--banked", nargs=2, required=True, help="the devkit's rows of the planner's own picks, inference seeds 0 and 1")
    p.add_argument("--expect", type=int, required=True, help="number of scenes; 0 = any")
    p = sp.add_parser("view", help="the read of PREREG_HACT_VIEW.md: arm V against arm B")
    for f in ("work", "taniteval", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("read")
    for f in ("work", "taniteval", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--runs", default="A0,A1,B0,B1,X0")
    a = ap.parse_args(argv)
    return {"infer": cmd_infer, "read": cmd_read, "view": cmd_view, "path": cmd_path, "seam": cmd_seam, "navtest": cmd_navtest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
