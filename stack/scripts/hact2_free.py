#!/usr/bin/env python3
"""Plans of HAct 2's own making, for training (card H-HACT2-25): no planner has a part in them.

    hact2_free.py plans --run CKPT.pt --packs A.npz,B.npz --cells A/cells.npy,B/cells.npy --shapes fixed2.npz --push 1.23,1.42,1.38,1.25,1.27,1.28 --out DIR --device cuda      298 plans per scene, 149 of them kept -> DIR/plans_<i>.npz per pack
    hact2_free.py score --plans DIR/plans_<i>.npz --pack A.npz --metric-cache D --tap D --tree D --out DIR/s<i> --workers N               NAVSIM's own scorer on them, resumable (the navsim interpreter, no torch)
    hact2_free.py join  --plans DIR/plans_<i>.npz --pack A.npz --scores DIR/s<i> --out DIR/free_<i>.npz                                   what ``hact2_train.py --free-plans`` reads
    hact2_free.py look  --run DIR --pack D.npz --cells D/cells.npy --weights ENC --shapes fixed2.npz --out F.npz --device cuda            a finished run on its own 298 plans and on the planner's 149, no planner's ranking

The 298 plans of a scene: 149 through the goals the model reads off the picture (its places at 2, 4 and 6 s: three bends, ten paces, five places across) and 149 fixed shapes somebody drove at this speed. Kept are the :data:`LEAD`
the model itself likes best -- those it could pick wrongly -- and others drawn at random by the scene's name, so that a scene has the same plans in every pack.

On scenes it has learned from its goals are better than on scenes it has never seen (``goal_gap.py``: 1.15 m against 1.58 m from the human at 4 s). ``--push`` moves them away from the human's place by the missing factor, so
that the plans learned from miss as those of a car on the road do. The human's places are used for nothing else, and only while training data is made."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KNOTS = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])                  # seconds of a plan's eight points
BEND, PACE, ACROSS = (1.0, 0.85, 1.15), (0.0, 0.3, 0.6, 1.0, 1.5, 2.0, -0.3, -0.7, -1.3, -2.5), (0.0, 0.6, -0.6, 1.2, -1.2)
EACH, KEEP, LEAD = 149, 149, 32
PRICE = 1.2                                                                # of its own doubt, as in card H-HACT2-20
COLS = ("terms", "t_fail", "ddc", "prog", "ref")


# ------------------------------------------------------------------------------------------------ the plans
def way(goal: np.ndarray, v0: float, bend: float) -> np.ndarray:
    """Places every 0.1 s from 0 to 6 s through the goals [3, 2] at 2, 4, 6 s: cubic in time, with the speeds at both ends of every piece."""
    p = np.concatenate([[[0.0, 0.0]], goal[:, :2] * [1, bend]])
    m = np.empty((4, 2))
    m[0] = [v0, 0]
    for i in (1, 2):
        m[i] = (p[i + 1] - p[i - 1]) / 4
    m[3] = (p[3] - p[2]) / 2
    u = np.arange(0, 6.001, 0.1)
    k = np.minimum((u // 2).astype(int), 2)
    s = (u - 2 * k)[:, None] / 2
    return (2 * s**3 - 3 * s**2 + 1) * p[k] + (s**3 - 2 * s**2 + s) * 2 * m[k] + (-2 * s**3 + 3 * s**2) * p[k + 1] + (s**3 - s**2) * 2 * m[k + 1]


def through_goals(goal: np.ndarray, v0: float) -> np.ndarray:
    """[149, 8, 2] metres: the way through the goals, faster and slower along itself and beside itself."""
    out, t = [], np.arange(0, 6.001, 0.1)
    for bend in BEND:
        q = way(goal, v0, bend)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]) + np.arange(len(q)) * 1e-6
        e = q[-1] - q[-6]
        e = e / np.linalg.norm(e) if np.linalg.norm(e) > 0.3 else np.array([1.0, 0.0])
        st = np.gradient(q, axis=0)
        st = np.where(np.linalg.norm(st, axis=1, keepdims=True) > 0.02, st, e)
        nrm = np.stack([-st[:, 1], st[:, 0]], 1) / np.linalg.norm(st, axis=1, keepdims=True)
        at = np.interp(KNOTS, t, s)
        for a in PACE:
            w = np.maximum.accumulate(np.maximum(at + 0.5 * a * KNOTS**2, 0))
            c = np.stack([np.interp(w, s, q[:, i]) + np.maximum(w - s[-1], 0) * e[i] for i in (0, 1)], -1)
            n = np.stack([np.interp(w, s, nrm[:, i]) for i in (0, 1)], -1)
            r = np.clip(w / 25.0, 0, 1)
            out += [c + n * (o * r * r * (3 - 2 * r))[:, None] for o in ACROSS]
    return np.asarray(out[:EACH], np.float32)


def shapes_of(path: str) -> list:
    """The fixed shapes, one set of 149 per 2 m/s of speed."""
    with np.load(path) as z:
        k = sorted(int(q[1:]) for q in z.files if q[0] == "E" and q[1:].isdigit())
        if k != list(range(len(k))):
            raise SystemExit(f"ZZREFUSE_shapes: speeds {k}")
        return [z[f"E{q}"].astype(np.float32) for q in k]


def all_plans(goal: np.ndarray, v0: float, shapes: list) -> np.ndarray:
    return np.concatenate([through_goals(goal.astype(float), float(v0)), shapes[min(int(v0 // 2), len(shapes) - 1)]])


def kept(token: str, score: np.ndarray, keep: int = KEEP, lead: int = LEAD) -> np.ndarray:
    """Which plans of a scene stay: the ``lead`` with the highest score, then others in an order drawn by the scene's name."""
    first = np.argsort(-score, kind="stable")[:lead]
    rest = np.setdiff1d(np.arange(len(score)), first)
    g = np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little"))
    return np.concatenate([first, g.permutation(rest)[: keep - lead]])


def pushed(goals: np.ndarray, human: np.ndarray, ok: np.ndarray, push: tuple) -> np.ndarray:
    """Goals [N, 3, 2] at 2, 4, 6 s with their distance from the human's places, ahead and across, times ``push`` (ahead at the three times, then across); where no place is recorded they stay."""
    f = np.array(push, np.float64).reshape(2, 3).T
    return np.where(ok[..., None], human + (goals - human) * f, goals).astype(np.float32)


_S = {}


def _make(job):
    return np.stack([all_plans(g, v, _S["shapes"]) for g, v in zip(*job)])


def cmd_plans(a) -> int:
    import multiprocessing as mp
    _S["shapes"], push = shapes_of(a.shapes), tuple(float(q) for q in a.push.split(","))
    if len(push) != 6:
        raise SystemExit("ZZREFUSE_push: six numbers, ahead at 2, 4, 6 s, then across")
    pool = mp.get_context("fork").Pool(a.workers)                           # before the graphics card is touched
    import torch
    import hact2_train as TR
    from tanitad.models import hact as H1
    from tanitad.models import hact2 as H
    os.makedirs(a.out, exist_ok=True)
    m, k = TR.load_model(a.run, a.device)
    sha, cells = TR.sha16(a.run), a.cells.split(",")
    for i, pack in enumerate(a.packs.split(",")):
        out, t0 = os.path.join(a.out, f"plans_{i}.npz"), time.time()
        if os.path.exists(out):
            continue
        d = TR.Scenes(pack, cells[min(i, len(cells) - 1)], a.device)
        TR.same_eyes(m, d.rec, a.run)
        if d.rec["directions"] != k["cells"]["directions"]:
            raise SystemExit("ZZREFUSE_cells: the stored numbers were told in other directions than the model learned with")
        v0, sets = d.ego[:, 0].cpu().numpy() * 10, [torch.arange(j, min(j + a.batch, d.n), device=d.device) for j in range(0, d.n, a.batch)]
        goals, keys, last = [], [], None

        def look(rows, plans=None):
            x = TR.score_inputs(d.batch(rows, None, 2))
            if plans is None:                                              # the goals do not depend on the plans
                x.update({q: x[q][:, :2] for q in ("cand", "base", "off_cmd")})
            else:
                c = H1.resample_knots(plans).to(x["cand"])
                x.update(cand=c, base=torch.zeros(c.shape[:2], device=c.device, dtype=x["base"].dtype), off_cmd=torch.zeros(c.shape[:2], device=c.device, dtype=x["off_cmd"].dtype))
            with torch.autocast(d.device.split(":")[0], torch.bfloat16, enabled=d.device.startswith("cuda")):
                return m.score(**x)
        with torch.inference_mode():
            for r in sets:
                goals.append(torch.stack([g.float() for g in look(r)["goal"]], 1)[..., :2].cpu().numpy())
            said = np.concatenate(goals)
            goals = pushed(said, d.log_xy[:, [3, 7, 11]].cpu().numpy(), d.log_ok[:, [3, 7, 11]].cpu().numpy(), push)
            t1 = time.time()
            for r, F in zip(sets, pool.imap(_make, ((goals[r[0]:r[-1] + 1], v0[r[0]:r[-1] + 1]) for r in ([int(q[0]), int(q[-1])] for q in sets)), chunksize=4)):
                o = look(r, torch.from_numpy(F).to(d.device))
                ok = o["ok"].float()
                key = o["score"].float() - H.SAY_SCALE * PRICE * (1 - ok[..., 0] * ok[..., 1] * ok[..., 2])
                which = np.stack([kept(str(t), s) for t, s in zip(d.token[int(r[0]):int(r[-1]) + 1], key.cpu().numpy())])
                n = np.arange(len(r))[:, None]
                keys.append((which.astype(np.int16), key.cpu().numpy()[n, which].astype(np.float32), F[n, which]))
        w, s, F = (np.concatenate(q) for q in zip(*keys))
        np.savez(out + ".part.npz", token=d.token, fan=F, key=s, which=w, goals=goals.astype(np.float32), said=said.astype(np.float32), push=np.array(push), made_by=np.array(sha))
        os.replace(out + ".part.npz", out)
        print(f"ZZFREE_PLANS {out} {d.n} scenes, goals {t1 - t0:.0f} s, all {time.time() - t0:.0f} s, from goals {(w < EACH).mean():.3f}, among the first {LEAD} {(w[:, :LEAD] < EACH).mean():.3f}", flush=True)
        del d
    pool.close()
    return 0


def _begin_said(shapes: str, paths: list) -> None:
    sys.path[:0] = [q for q in paths if q not in sys.path]
    import hact2_data as D2
    from tanitad.eval import r10rl_families as RF
    _S.update(shapes=shapes_of(shapes), off=D2.off_command, RF=RF)


def _make_said(job):
    goals, v0, cmd = job
    F = np.stack([all_plans(g, v, _S["shapes"]) for g, v in zip(goals, v0)])
    return F, np.stack([_S["off"](_S["RF"], f, int(c)) for f, c in zip(F, cmd)])


def cmd_look(a) -> int:
    """What a pick without the planner needs (card H-HACT2-20): scores, how sure the model is of each plan, the plans and its goals."""
    import multiprocessing as mp
    import hact2_data as D2
    import torch
    import hact2_read as R2
    import hact2_train as TR
    from tanitad.models import hact as H1
    pool = mp.get_context("spawn").Pool(a.workers, _begin_said, (a.shapes, [HERE, os.path.dirname(HERE)]))
    m, k = TR.load_model(os.path.join(a.run, "final.pt"), a.device)
    if not m.cfg.eye_rank:
        raise SystemExit("ZZREFUSE_look: a model whose encoder learned nothing reads the stored numbers (hact2_read.py infer)")
    c = a.cameras
    if c not in R2.SETS and c not in R2.AROUND_SETS or c != "one" and not m.cfg.cams or c in R2.AROUND_SETS and not m.cfg.around:
        raise SystemExit(f"ZZREFUSE_look: this model does not read the set of cameras {c}")
    lay, sides = TR.ring(R2.AROUND_SETS[c]) if c in R2.AROUND_SETS else (R2.SETS[c], ())      # pieces of the 120 degree picture, side pictures
    if (a.around_files != "none") != bool(sides):
        raise SystemExit("ZZREFUSE_look: --around-files names the side pictures, which this set of cameras " + ("needs" if sides else "does not have"))
    d = TR.Scenes(a.pack, a.cells, a.device, pictures=a.weights, stored=False, cams=m.cfg.cams > 0, limit=a.limit, around=a.around_files, back=m.cfg.back)
    vit, fr = TR.encoder(a.weights, k["fit"]["tap"], a.device), D2.frames(d.items)
    rows, v0, cmd = np.random.default_rng(0).permutation(d.n), d.ego[:, 0].cpu().numpy() * 10, d.nav.argmax(-1).cpu().numpy()
    B, out, t0 = [rows[i:i + a.batch] for i in range(0, d.n, a.batch)], {}, time.time()
    if len(B) > 1 and len(B[-1]) == 1:
        B[-2:] = [np.concatenate(B[-2:])]
    put = lambda n, v: out.setdefault(n, []).append(np.asarray(v))
    with torch.inference_mode():
        for i, im, at, *more in R2.decoded(lambda j: fr[j][1], d.where, B, around=d.around, sides=tuple(sides), workers=a.decoders):
            r = torch.as_tensor(B[i], device=a.device)
            x = TR.score_inputs(TR.see(m, vit, d.batch(r, None, 2), im, at, lay, more[0] if more else (), d.around))

            def score(**y):
                with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
                    return m.score(**{**x, **y})
            o = score(base=torch.zeros_like(x["base"]))
            goals = torch.stack([g.float() for g in o["goal"]], 1)[..., :2].cpu().numpy()
            put("PL_score", o["score"].float().masked_fill(~d.ok[r], float("-inf")).cpu())
            put("PL_ok", o["ok"].float().cpu())
            cut = np.array_split(np.arange(len(r)), a.workers)
            F, off = (np.concatenate(q) for q in zip(*pool.map(_make_said, [(goals[c], v0[B[i]][c], cmd[B[i]][c]) for c in cut if len(c)])))
            o = score(cand=H1.resample_knots(torch.from_numpy(F)).to(x["cand"]), base=torch.zeros(F.shape[:2], device=r.device, dtype=x["base"].dtype), off_cmd=torch.from_numpy(off).to(x["off_cmd"]))
            put("F_score", o["score"].float().cpu())
            put("F_ok", o["ok"].float().cpu())
            for n, v in (("goals", goals), ("plans", F), ("F_off", off)):
                put(n, v)
    pool.close()
    back = np.argsort(np.concatenate(B))
    np.savez(a.out + ".part.npz", token=d.token, log=d.log, run=np.array(TR.sha16(os.path.join(a.run, "final.pt"))), cameras=np.array(c), **{n: np.concatenate(v)[back] for n, v in out.items()})
    os.replace(a.out + ".part.npz", a.out)
    print(f"ZZFREE_LOOK {a.out} {d.n} scenes {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ their scores
def _begin(tap: str, tree: str) -> None:
    os.environ.pop("HACT_EXTRAS_DIR", None)                                 # the tap writes nothing down by itself: its record is asked for below
    sys.path[:0] = [tap, tree]
    from tanitad.refs import refcv10_labeller as RL
    RL._pdm_init(tap)
    _S["RL"] = RL


def _score(job):
    i, path, fan = job
    RL = _S["RL"]
    r = RL._job("pdm", {"path": path}, fan.astype(np.float64))
    if r["labels"] is None:
        raise RuntimeError(f"no labels for {path}: {r['reason']}")
    x = RL._W["PT"].extras(RL._W["lru"][path], np.stack([RL._W["conv"](np.asarray(k, np.float64)) for k in fan.astype(np.float64)]).astype(np.float32))
    return (i, r["labels"].astype(np.float32), np.stack([x["t_dac"], x["t_nc"], x["t_ttc"], np.where(x["ddc2"] < 2, x["t_onc"], 255)], -1).astype(np.uint8), (x["ddc2"] / 2).astype(np.float32), x["prog"].astype(np.float32),
            np.float32(x["prog_ref"] * x["mult_ref"]))


def cmd_score(a) -> int:
    import multiprocessing as mp
    os.makedirs(a.out, exist_ok=True)
    with np.load(a.pack) as z:
        log, tok = z["log"].astype(str), z["token"].astype(str)
    with np.load(a.plans) as z:
        if not np.array_equal(z["token"].astype(str), tok):
            raise SystemExit("ZZREFUSE_plans: they are about other scenes")
        fan = z["fan"]
    n = min(len(tok), a.limit) if a.limit else len(tok)
    order = np.argsort(log[:n], kind="stable")                              # one drive after the other: its map is read once
    parts = [p for p in range(0, n, a.part) if not os.path.exists(os.path.join(a.out, f"part_{p:06d}.npz"))]
    where, t0, done = {}, time.time(), 0

    def path(i):
        g = log[i]
        if g not in where:
            where[g] = {q.split(os.sep)[-2]: q for q in glob.glob(os.path.join(a.metric_cache, g, "*", "*", "metric_cache.pkl"))}
        return where[g][tok[i]]
    with mp.get_context("spawn").Pool(a.workers, _begin, (a.tap, a.tree)) as pool:
        for p in parts:
            rows = order[p:p + a.part]
            got = sorted(pool.imap_unordered(_score, [(int(i), path(i), fan[i]) for i in rows], chunksize=8), key=lambda r: r[0])
            f = os.path.join(a.out, f"part_{p:06d}.npz")
            np.savez(f + ".part.npz", row=np.array([r[0] for r in got]), **{c: np.stack([r[j + 1] for r in got]) for j, c in enumerate(COLS)})
            os.replace(f + ".part.npz", f)
            done += len(rows)
            print(f"ZZFREE_AT {p + len(rows)}/{n} {(time.time() - t0) / done:.3f} s per scene, {(time.time() - t0) / done * (n - p - len(rows)) / 3600:.2f} h left", flush=True)
    print(f"ZZFREE_SCORED {a.out} {n} scenes {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ what the trainer reads
def refusals(P: dict, F: dict) -> list:
    """Do the plans' labels belong to these scenes and to each other? ``P`` the pack, ``F`` the joined file."""
    if not np.array_equal(F["token"], P["token"]):
        return ["the plans are about other scenes"]
    why, t, f = [], F["terms"], F["t_fail"]
    if not np.isfinite(F["fan"]).all() or not np.isfinite(F["key"]).all() or not all(np.isfinite(F[c]).all() for c in COLS):
        why.append("a number is missing")
    far = np.abs(F["ref"] - P["ref"])
    if not float(far.max()) < 1e-3:                                        # the reference driver's distance is a property of the scene alone: the pack holds it from another run of the scorer
        why.append(f"the reference drove another distance than in the pack ({int((far >= 1e-3).sum())} scenes, up to {far.max():.2f} m)")
    if ((f[..., 0] < 255) != (t[..., 1] < 1)).any() or ((f[..., 1] < 255) != (t[..., 0] < 1)).any() or ((f[..., 2] < 255) != (t[..., 2] < 1)).any():
        why.append("failure times and scores disagree")
    m = (t[..., 0] * t[..., 1]).astype(np.float64)
    q, r = F["prog"] * m, P["ref"][:, None].astype(np.float64)
    ep = np.where(np.maximum(q, r) > 5, q / np.maximum(np.maximum(q, r), 1e-9), (m != 0) * 1.0)
    if np.abs(ep - t[..., 4]).max() > 2e-3:
        why.append(f"progress and reference distance do not give the progress score (off by {np.abs(ep - t[..., 4]).max():.3f})")
    if (np.diff(np.sort(F["which"], 1), axis=1) == 0).any():
        why.append("a plan twice in a scene")
    k = F["key"]
    if (np.diff(k[:, :LEAD], axis=1) > 1e-6).any() or (k[:, LEAD:].max(1) > k[:, LEAD - 1] + 1e-6).any():
        why.append("the first plans are not those the model likes best")
    return why


def _off(job):
    fan, cmd = job
    return np.stack([_S["off"](_S["RF"], f, int(c)) for f, c in zip(fan, cmd)])


def cmd_join(a) -> int:
    import multiprocessing as mp
    import hact2_data as D2
    from tanitad.eval import r10rl_families as RF
    _S.update(off=D2.off_command, RF=RF)
    with np.load(a.pack) as z:
        P = {k: z[k] for k in ("token", "ref", "cmd")}
    with np.load(a.plans) as z:
        F = {k: z[k] for k in z.files}
    n, got = len(P["token"]), [np.load(f) for f in sorted(glob.glob(os.path.join(a.scores, "part_*[0-9].npz")))]
    rows = np.concatenate([g["row"] for g in got])
    if not np.array_equal(np.sort(rows), np.arange(n)):
        raise SystemExit(f"ZZREFUSE_scores: {len(np.unique(rows))} of {n} scenes are scored")
    o = np.argsort(rows)
    F.update({c: np.concatenate([g[c] for g in got])[o] for c in COLS})
    cut = [slice(i, i + 500) for i in range(0, n, 500)]
    with mp.get_context("fork" if os.name != "nt" else "spawn").Pool(a.workers) as pool:
        F["off_cmd"] = np.concatenate(list(pool.imap(_off, ((F["fan"][s], P["cmd"][s]) for s in cut)))).astype(np.uint8)
    why = refusals(P, F)
    if why:
        raise SystemExit("ZZREFUSE_free: " + "; ".join(why))
    np.savez(a.out + ".part.npz", **F)
    os.replace(a.out + ".part.npz", a.out)
    t = F["terms"]
    y = 100 * t[..., 0] * t[..., 1] * (5 * t[..., 4] + 5 * t[..., 2] + 2 * t[..., 3]) / 12
    print("ZZFREE_JOINED", json.dumps({"out": a.out, "scenes": n, "plans": int(F["fan"].shape[1]), "mean_score": round(float(y.mean()), 2), "of_the_first": round(float(y[:, :LEAD].mean()), 2), "of_the_very_first": round(float(y[:, 0].mean()), 2),
                                      "best": round(float(y.max(1).mean()), 2), "against_the_command": round(float(F["off_cmd"].mean()), 4), "made_by": str(F["made_by"])}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plans")
    for q in ("run", "packs", "cells", "shapes", "push", "out", "device"):
        p.add_argument("--" + q, required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=6)
    p = sp.add_parser("score")
    for q in ("plans", "pack", "metric-cache", "tap", "tree", "out"):
        p.add_argument("--" + q, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--part", type=int, default=1000)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("join")
    for q in ("plans", "pack", "scores", "out"):
        p.add_argument("--" + q, required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sp.add_parser("look")
    for q in ("run", "pack", "cells", "weights", "shapes", "out", "device"):
        p.add_argument("--" + q, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--decoders", type=int, default=6)
    p.add_argument("--cameras", default="one", help="one set of cameras by its name in hact2_read.py: today's picture, pieces of it, or the cameras around the car")
    p.add_argument("--around-files", default="none", help="the list of side and rear pictures of this pack (hact2_around.py list)")
    p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd != "score":
        for q in (HERE, os.path.dirname(HERE)):
            if q not in sys.path:
                sys.path.insert(0, q)
    return {"plans": cmd_plans, "score": cmd_score, "join": cmd_join, "look": cmd_look}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
