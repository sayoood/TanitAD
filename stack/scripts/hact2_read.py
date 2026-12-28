#!/usr/bin/env python3
"""Reads HAct 2.

    hact2_read.py infer  --run DIR --pack F --cells F --out F [--off L] [--future copy|swap] [--views o,m,...]      scores of all 149 plans -> res [n, 149, 3] in the form of ``hact_read.py`` (its picks, families and official check then apply)
    hact2_read.py wm     --run DIR --pack F --cells F --out F.json                                 where road users will be: imagined maps against the model's own present map left as it is
    hact2_read.py soft   --runs DIR,DIR --packs F[,F] --cells F[,F] --out F                        what two teachers (``--truth 1``), each trained on one half of the drives, believe about the scenes of the OTHER half
    hact2_read.py look   --run DIR --pack F --cells F --weights W --out F [--every N] [--cameras one,two,...] [--exchange]      the same with the pictures themselves, seen by other sets of cameras (:data:`SETS`,
                         [--around-files F] [--hide ayr|v|all] [--maps]            :data:`AROUND_SETS`); what the levels say; with another recording's tactical goal in place of the scene's own; with the car's own
                                                                                   motion hidden; the road-user maps themselves
    hact2_read.py own    --run DIR --pack F --weights W --out F                                    what the levels say about scenes of our own set, and how well road users and later pictures are foreseen there
    hact2_read.py table  --pack F --arms NAME=F[+F2] ... [--against NAME ...] --out F.json         points, sub-scores, command, direction and distance to the human per arm; paired differences over logs

``res`` holds score minus the standardised key in its first column, so that key plus residual is this model's score and ``hact_read.pick`` gives its pick."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hact_read as R1  # noqa: E402

COLS = ("NC", "DAC", "TTC", "C", "EP")


def cmd_infer(a) -> int:
    import hact2_train as TR
    import torch
    m, k = TR.load_model(os.path.join(a.run, "final.pt"), "cpu")
    if m.cfg.truth and not a.knows:
        raise SystemExit("ZZREFUSE_infer: this model is given the true road users. It is a measuring stick (--knows), never a car")
    m = m.to("cuda")
    d = TR.Scenes(a.pack, a.cells, "cuda", older=m.cfg.older, truth=m.cfg.truth, cams=m.cfg.cams > 0)
    if d.rec["tap"] != k["cells"]["tap"]:
        raise SystemExit("ZZREFUSE_infer: cells of another encoder block")
    TR.same_eyes(m, d.rec, os.path.join(a.run, "final.pt"))
    if a.future == "copy":
        m.cfg.future = "copy"
    o = TR.infer(m, d, off=tuple(a.off), swap=a.future == "swap", views=tuple(a.views.split(",")))
    z = R1.std64(np.load(a.pack)["key"])
    res = np.zeros((*z.shape, 3), np.float64)
    ok = np.isfinite(o["score"])
    res[..., 0][ok] = (o["score"] - np.where(np.isfinite(z), z, 0))[ok]
    np.savez(a.out, token=d.token, res=res, sub=np.concatenate([o["ok"], o["ep"][..., None]], -1), prog=o["prog"], p_ref=o["p_ref"], views=np.array(a.views), **{k: v for k, v in o.items() if k in ("leave", "goals") or k.startswith("say_")}, **({"gap": o["gap"].astype(np.float16)} if "gap" in o else {}))
    print("ZZH2_INFER", a.out, len(res), "scenes, largest change of a score", float(np.abs(res).max()))
    return 0


#: sets of cameras cut out of the 120 degree picture, in patches of 1.9 degrees: (first column, columns, first row, rows)
SETS = {"one": ((0, 64, 0, 26),), "two": ((0, 34, 0, 26), (30, 34, 0, 26)), "three": ((0, 24, 0, 26), (20, 24, 0, 26), (40, 24, 0, 26)), "five": tuple((12 * i, 16, 0, 26) for i in range(5)),
        "narrow": ((16, 32, 0, 26),), "two_of_three": ((20, 24, 0, 26), (40, 24, 0, 26))}


#: sets of the cameras around the car, by name; only a model that learned to look around reads them (``hact2_train.ring``)
AROUND_SETS = {"six": ("F0", "L0", "R0", "L1", "R1", "B0"), "front3": ("F0", "L0", "R0"), "four": ("F0", "L0", "R0", "B0"),
               **{"no_" + n: tuple(q for q in ("F0", "L0", "R0", "L1", "R1", "B0") if q != n) for n in ("F0", "L0", "R0", "L1", "R1", "B0")}}
#: ``--hide``: (speed hidden, acceleration and yaw rate hidden)
HIDE = {"ayr": (False, True), "v": (True, False), "all": (True, True)}


class Pairs:
    """The two pictures of inference for batches of scenes, decoded in other processes; with ``around`` also the side pictures of the cameras ``sides``."""

    def __init__(self, fr, where, batches, of=None, around=None, sides=()):
        self.fr, self.where, self.batches, self.of, self.around, self.sides = fr, where, batches, of, around, sides

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        import torch
        r = self.batches[i]
        at = np.array([(s, f) for f in ((1, 0) if self.of is None else (1, 0, *range(2, self.where.shape[1]))) for s in range(len(r)) if self.where[r[s], f] >= 0])
        im = torch.stack([self.fr(int(self.where[r[s], f])) for s, f in at])
        if self.around is None:
            return i, im, torch.from_numpy(at)
        import hact2_train as TR
        return i, im, torch.from_numpy(at), TR.side_pictures(self.around, r, self.sides)


def decoded(fr, where, batches, later=False, around=None, sides=(), workers: int = 6):
    import torch
    return torch.utils.data.DataLoader(Pairs(fr, where, batches, True if later else None, around, sides), batch_size=None, num_workers=workers, **({"prefetch_factor": 2, "multiprocessing_context": "fork"} if workers else {}))


def cmd_look(a) -> int:
    import hact2_data as D2
    import hact2_train as TR
    import torch
    from tanitad.models import hact2 as H
    m, k = TR.load_model(os.path.join(a.run, "final.pt"), a.device)
    names = a.cameras.split(",")
    if any(n not in SETS and n not in AROUND_SETS for n in names):
        raise SystemExit(f"ZZREFUSE_look: sets of cameras are {sorted(SETS)} and {sorted(AROUND_SETS)}")
    if not m.cfg.cams and names != ["one"]:
        raise SystemExit("ZZREFUSE_look: this model reads one camera")
    ringed = [n for n in names if n in AROUND_SETS]
    if ringed and not m.cfg.around:
        raise SystemExit(f"ZZREFUSE_look: this model never looked around, it cannot read {ringed}")
    #: name -> (pieces of the 120 degree picture, side tiles)
    sets = {n: TR.ring(AROUND_SETS[n]) if n in AROUND_SETS else (SETS[n], ()) for n in names}
    sides = tuple(sorted({q for _, s in sets.values() for q in s}))
    if (a.around_files != "none") != bool(sides or a.maps and m.cfg.back):
        raise SystemExit("ZZREFUSE_look: --around-files names the side pictures and the road users far behind: sets of cameras with side tiles need them, and --maps of a model with rows behind")
    if a.hide and not m.cfg.hide:
        raise SystemExit("ZZREFUSE_look: this model never learned to do without the car's own motion (--hide)")
    d = TR.Scenes(a.pack, a.cells, a.device, pictures=a.weights, stored=False, cams=m.cfg.cams > 0, limit=a.limit, around=a.around_files, back=m.cfg.back)
    vit, fr = TR.encoder(a.weights, k["fit"]["tap"], a.device), D2.frames(d.items)
    hidden = (lambda n: torch.tensor(HIDE[a.hide], device=a.device).expand(n, 2)) if a.hide else (lambda n: None)
    rows = np.random.default_rng(0).permutation(np.arange(0, d.n, a.every))  # neighbours in a batch are other drives, as a rule
    B = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    if len(B) > 1 and len(B[-1]) == 1:
        B[-2:] = [np.concatenate(B[-2:])]
    out, z = {}, R1.std64(np.load(a.pack)["key"][: d.n])
    put = lambda n, v: out.setdefault(n, []).append(v.float().cpu().numpy())
    with torch.inference_mode():
        for i, im, at, *more in decoded(lambda j: fr[j][1], d.where, B, around=d.around, sides=sides, workers=a.workers):
            r = torch.as_tensor(B[i], device=a.device)
            b0 = d.batch(r, None, 2)
            if a.maps:                                                     # the labels of the maps, from the pack's road users and those far behind together, now and 2 s later
                true = H.occupancy(b0["box"].float(), b0["box_ok"], b0["kind"], m.cell_xy)
                if "rear" in b0:
                    q = b0["rear"]
                    true = torch.maximum(true, H.occupancy(q["box"].float(), q["box_ok"], q["kind"], m.cell_xy))
                for tag, j in (("now", 0), ("2s", 4)):                     # places 0 and 4 of ``hact2.T_BOX``
                    out.setdefault("true_occ_" + tag, []).append(true[:, j].cpu().numpy().astype(bool))
                    out.setdefault("true_there_" + tag, []).append(b0["box_t"][:, j].cpu().numpy())
            for n in names:
                lay, mine = sets[n]
                b = TR.see(m, vit, b0, im, at, lay, tuple(q for q in (more[0] if more else ()) if int(q[0]) in mine), d.around)
                no_ego = hidden(len(r))
                for x in ([False, True] if a.exchange and n == "one" else [False]):
                    h = m.goal[1].register_forward_hook(lambda mod, q, o: tuple(v.roll(1, 0) for v in o)) if x else None
                    with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
                        o = m.score(**TR.score_inputs(b), no_ego_of=no_ego)
                    if h:
                        h.remove()
                    p = n + ("_x" if x else "")
                    put(p + "_score", o["score"].float().masked_fill(~d.ok[r], float("-inf")))
                    put(p + "_leave", o["leave"])
                    put(p + "_goals", torch.stack(o["goal"], 1))
                    put(p + "_ok", o["ok"])
                    put(p + "_ep", o["ep"])
                    for q, v in o["levels"].items():
                        put(p + "_say_" + q, v)
                    if a.maps:                                             # road users on the ground, now (O) and imagined for 2 s, and which cells a camera of this set looks towards
                        with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
                            now, then = m.occ(o["z"][0]), m.occ(o["fut"][0][:, 3])
                        out.setdefault(p + "_occ_now", []).append(now.float().cpu().numpy().astype(np.float16))
                        out.setdefault(p + "_occ_2s", []).append(then.float().cpu().numpy().astype(np.float16))
                        t = b.get("cams")
                        if t is None:                                      # one front picture: the cells inside its 120 degrees
                            ahead = torch.arange(m.cell_xy.shape[0], device=a.device) >= m.cfg.back
                            seen = ((m.cell_xy[..., 1].abs() < 1.8 * m.cell_xy[..., 0]) & ahead[:, None]).expand(len(r), -1, -1)
                        else:                                              # every present tile, front pieces and side tiles alike, by the direction its columns look
                            seen = m.side_cells({**t, "side": torch.ones_like(t["frame"], dtype=torch.bool)}, len(r), None, a.device) > 0
                        out.setdefault(p + "_seen", []).append(seen.cpu().numpy())
                    for lv in "OTS" if a.silent and p == "one" else "":      # the same scenes with one level's say taken away
                        with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
                            put("one_off" + lv, m.score(**TR.score_inputs(b), off=(lv,), no_ego_of=no_ego)["score"].float().masked_fill(~d.ok[r], float("-inf")))
    back = np.argsort(rows)
    out = {n: np.concatenate(v)[back] for n, v in out.items()}
    log = d.log[rows]
    other = np.concatenate([np.roll(log[s:s + len(q)], 1) != log[s:s + len(q)] for s, q in zip(np.cumsum([0] + [len(q) for q in B]), B)])[back]
    res = np.zeros((*out["one_score"].shape, 3)) if "one_score" in out else None      # the form of ``infer``, so that every reader of picks takes it
    if res is not None:
        ok = np.isfinite(out["one_score"])
        res[..., 0][ok] = (out["one_score"] - np.where(np.isfinite(z[rows[back]]), z[rows[back]], 0))[ok]
        out.update(res=res, sub=np.concatenate([out["one_ok"], out["one_ep"][..., None]], -1))
    if a.maps:
        out["cell_xy"], out["rows_behind"] = m.cell_xy.cpu().numpy(), np.array(m.cfg.back)
    np.savez(a.out, token=d.token[rows[back]], log=log[back], exchanged_with_other_drive=other, cameras=np.array(names), hide=np.array(a.hide or "none"), **out)
    print("ZZH2_LOOK", a.out, len(rows), "scenes", ",".join(names), "exchange" if a.exchange else "")
    return 0


def cmd_own(a) -> int:
    import hact2_train as TR
    import torch
    m, k = TR.load_model(os.path.join(a.run, "final.pt"), a.device)
    d, vit = TR.Own(a.pack, a.device, a.limit), TR.encoder(a.weights, k["fit"]["tap"], a.device)
    B, out, lo = [np.arange(i, min(i + a.batch, d.n)) for i in range(0, d.n, a.batch)], {}, []
    if len(B) > 1 and len(B[-1]) == 1:
        B[-2:] = [np.concatenate(B[-2:])]
    put = lambda n, v: out.setdefault(n, []).append(v.float().cpu().numpy())
    with torch.inference_mode(), torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
        for i, im, at in decoded(lambda j: TR.clip_picture(*d.items[j][1][1:]), d.where, B, later=True):
            b = TR.see(m, vit, d.batch(B[i]), im, at)
            torch.manual_seed(0)
            q = m.world_loss(b)
            lo.append({n: float(v) * len(B[i]) for n, v in q.items()})
            e, _, has, _, _ = m._seen(b, None)
            cond = torch.cat([b["ego"], b["nav"]], -1)
            _, g, typed = m.imagine(m.states(e[:, :2], has[:, 0], cond), m.at_present(b["cams"]) if m.cfg.cams else b["cells"][:, 1], cond)
            put("one_goals", torch.stack(typed, 1))
            for n, v in m.tell(g, b["ego"]).items():
                put("one_say_" + n, v)
    np.savez(a.out, token=d.token, log=d.log, **{n: np.concatenate(v) for n, v in out.items()}, **{"loss_" + n: np.float64(sum(q[n] for q in lo) / d.n) for n in lo[0]})
    print("ZZH2_OWN", a.out, d.n, "scenes")
    return 0


def drives_of(run: str) -> set:
    """The drives a finished run trained on, read from the packs its own record names."""
    v = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))["argv"]
    return {str(x) for p in v[v.index("--packs") + 1].split(",") for x in np.unique(np.load(p)["log"])}


def cmd_soft(a) -> int:
    """Every scene is judged by the teacher that never trained on its drive; a scene that both or neither know is refused."""
    import hact2_train as TR
    import torch
    runs = a.runs.split(",")
    d, seen = TR.Scenes(a.packs, a.cells, a.device, truth=1), [drives_of(r) for r in runs]
    log = d.log.astype(str)
    free = np.stack([~np.isin(log, sorted(s)) for s in seen])
    if len(runs) != 2 or not (free.sum(0) == 1).all():
        raise SystemExit(f"ZZREFUSE_soft: {int((free.sum(0) != 1).sum())} scenes are not strange to exactly one of the teachers")
    by = free.argmax(0)
    haz, ref = np.zeros((d.n, d.cand.shape[1], 8, 4), np.float16), np.zeros((d.n, 40), np.float32)
    for j, run in enumerate(runs):
        m, k = TR.load_model(os.path.join(run, "final.pt"), a.device)
        if not m.cfg.truth or m.cfg.eye_rank or d.rec["tap"] != k["cells"]["tap"]:
            raise SystemExit(f"ZZREFUSE_soft: {run} is no teacher on these numbers per patch")
        w = np.nonzero(by == j)[0]
        with torch.inference_mode(), torch.autocast(a.device, torch.bfloat16):
            for i in range(0, len(w), 16):
                o = m.score(**TR.score_inputs(d.batch(torch.as_tensor(w[i:i + 16], device=a.device), None, 2)))
                haz[w[i:i + 16]] = torch.cat([o["haz"][0], o["haz"][1][:, :, :4]], 2).float().clamp(-30, 30).cpu().numpy()
                ref[w[i:i + 16]] = o["p_ref"].float().cpu().numpy()
    if not np.isfinite(haz).all() or not np.allclose(ref.sum(1), 1, atol=1e-3):
        raise SystemExit("ZZREFUSE_soft: a belief is not a number")
    np.savez(a.out + ".tmp.npz", token=d.token, haz=haz, p_ref=ref, by=by, teachers=np.array([TR.sha16(os.path.join(r, "final.pt")) for r in runs]), **{f"drives{j}": np.array(sorted(s)) for j, s in enumerate(seen)})
    os.replace(a.out + ".tmp.npz", a.out)
    print("ZZH2_SOFT", a.out, d.n, "scenes, by teacher", np.bincount(by, minlength=2).tolist())
    return 0


WM_T = {0: (0.5, 1.0, 1.5, 2.0), 1: (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)}


def users_later(m, b: dict) -> dict:
    """Per scene, level and time: how badly the map of road users is off (the training's own measure, inside the camera's 120 degrees), imagined and with the present map left as it is -> {level: [B, 2, times]}."""
    import torch
    import torch.nn.functional as F
    from tanitad.models import hact2 as H
    import hact2_train as TR
    o = m.score(**TR.score_inputs(b))
    occ = H.occupancy(b["box"].float(), b["box_ok"], b["kind"], m.cell_xy).float()
    fan = (m.cell_xy[..., 1].abs() < 1.8 * m.cell_xy[..., 0]).float() * (torch.arange(m.cell_xy.shape[0], device=m.cell_xy.device) >= m.cfg.back)[:, None]
    tb, out = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0), {}
    for lv, ts in WM_T.items():
        t, v = occ[:, [tb.index(q) for q in ts]], b["box_t"][:, [tb.index(q) for q in ts]]
        r = []
        for z in (o["fut"][lv], o["z"][lv][:, None].expand(-1, len(ts), -1, -1, -1)):
            x = m.occ(z.flatten(0, 1)).float().reshape(t.shape)
            l = F.binary_cross_entropy_with_logits(x, t, pos_weight=x.new_full((3, 1, 1), 3.0), reduction="none") * fan
            r.append((l.sum((-1, -2)).mean(2) / fan.sum()).masked_fill(~v, float("nan")))           # nothing is known after the end of a recording
        out[H.LEVELS[lv]] = torch.stack(r, 1)
    return out


def cmd_wm(a) -> int:
    import hact2_train as TR
    import torch
    m, _ = TR.load_model(os.path.join(a.run, "final.pt"), "cuda")
    d = TR.Scenes(a.pack, a.cells, "cuda", older=m.cfg.older, truth=m.cfg.truth, cams=m.cfg.cams > 0)
    TR.same_eyes(m, d.rec, os.path.join(a.run, "final.pt"))
    E = {}
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, d.n, 32):
            r = torch.arange(i, min(i + 32, d.n), device="cuda")
            for k, v in users_later(m, d.batch(r, d.key[r].topk(2, -1).indices, 2)).items():
                E.setdefault(k, []).append(v.float().cpu())
    out = {}
    for k, v in E.items():
        v = torch.cat(v).double().numpy()
        lv = {"O": 0, "T": 1}[k]
        out[k] = {"times_s": WM_T[lv], "imagined": np.nanmean(v[:, 0], 0).round(5).tolist(), "left_as_it_is": np.nanmean(v[:, 1], 0).round(5).tolist(), "gain_over_still_pct": (100 * (1 - np.nanmean(v[:, 0], 0) / np.nanmean(v[:, 1], 0))).round(2).tolist(),
                  "still_minus_imagined": boot(np.nanmean(v[:, 1] - v[:, 0], 1), d.log.astype(str))}
        print("ZZH2_WM", k, json.dumps(out[k]))
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    return 0


def picks(P: dict, f: str) -> np.ndarray:
    q = np.load(f)
    if not np.array_equal(q["token"], P["token"]):
        raise SystemExit(f"ZZREFUSE_table {f}: other scenes")
    return R1.pick(P["key"], q["res"])


def values(P: dict, p: np.ndarray) -> dict:
    """Per scene, in points: what NAVSIM scores, and beside it the two rules it does not score and the distance to the human's place after 4 s."""
    i, t = np.arange(len(p)), P["terms"].astype(np.float64)
    v = {n: 100 * t[i, p, k] for k, n in enumerate(COLS)}
    v["PDMS"] = 100 * R1.TR_pdms(t)[i, p]
    v["zero"] = 100.0 * (v["PDMS"] <= 0)
    v["direction"] = 100 * P["ddc"][i, p].astype(np.float64)
    turn = P["cmd"] != 1
    v["command"] = np.where(turn, 100.0 * (P["off_cmd"][i, p] == 0), np.nan)
    v["human_m"] = np.where(P["log_ok"][:, 7], np.linalg.norm(P["fan"][i, p, 5] - P["log_xy"][:, 7], axis=-1), np.nan)
    return v


def boot(d: np.ndarray, log: np.ndarray, b: int = 2000, seed: int = 0) -> list:
    """Mean of the paired differences and its 95 % interval over a draw of logs."""
    w = np.isfinite(d)
    u, g = np.unique(log, return_inverse=True)
    s, c = np.bincount(g[w], d[w], len(u)), np.bincount(g[w], None, len(u)).astype(float)
    r = np.random.default_rng(seed).integers(0, len(u), (b, len(u)))
    x = s[r].sum(1) / np.maximum(c[r].sum(1), 1)
    return [float(s.sum() / c.sum()), *(float(q) for q in np.percentile(x, [2.5, 97.5]))]


def table(P: dict, arms: dict, against: list) -> dict:
    """``arms`` {name: [pick files, one per training seed]}. Every difference is the mean over seeds on one draw of logs."""
    log = P["log"].astype(str)
    val = {"planner": [values(P, R1.pick(P["key"], None))], **{n: [values(P, picks(P, f)) for f in fs] for n, fs in arms.items()}}
    out = {"scenes": len(log), "logs": len(set(log.tolist())), "level": {}, "difference": {}}
    for n, vs in val.items():
        out["level"][n] = {k: [round(float(np.nanmean(v[k])), 3) for v in vs] for k in vs[0]}
        for q in against:
            if n != q and q in val:
                out["difference"][f"{n} - {q}"] = {k: [round(x, 3) for x in boot(np.mean([v[k] for v in vs], 0) - np.mean([v[k] for v in val[q]], 0), log)] for k in vs[0]}
    best = 100 * np.where(np.isfinite(P["key"]), R1.TR_pdms(P["terms"].astype(np.float64)), 0).max(1)
    out["level"]["best plan"] = {"PDMS": [round(float(best.mean()), 3)]}
    return out


def cmd_table(a) -> int:
    z = np.load(a.pack)
    P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "city")}
    arms = {q.split("=")[0]: q.split("=")[1].split("+") for q in a.arms}
    out = table(P, arms, a.against)
    if a.by_city:
        out["city"] = {}
        for c in np.unique(P["city"]):
            w = P["city"] == c
            Q = {k: v[w] for k, v in P.items()}
            val = {n: np.mean([values(P, picks(P, f))["PDMS"][w] for f in fs], 0) for n, fs in arms.items()}
            b = values(Q, R1.pick(Q["key"], None))["PDMS"]
            out["city"][str(c)] = {"scenes": int(w.sum()), "planner": round(float(b.mean()), 2), **{n: [round(x, 2) for x in boot(v - b, Q["log"].astype(str))] for n, v in val.items()}}
            print("city", c, out["city"][str(c)])
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    for n, v in out["level"].items():
        print(f"{n:16s}", " ".join(f"{k} {'/'.join('%.2f' % x for x in q)}" for k, q in v.items()))
    for n, v in out["difference"].items():
        print(f"{n:24s}", " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *q, "" if q[1] <= 0 <= q[2] else " *") for k, q in v.items()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("infer")
    for f in ("run", "pack", "cells", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--off", nargs="*", default=[], choices=("O", "T", "S"))
    p.add_argument("--future", default="own", choices=("own", "copy", "swap"))
    p.add_argument("--knows", action="store_true", help="read a model that is given the true road users; its picks are a measuring stick")
    p.add_argument("--views", default="o", help="layouts of the scene whose judgements are averaged, comma separated (hact2_train.VIEWS)")
    p = sp.add_parser("look")
    for f in ("run", "pack", "cells", "weights", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--every", type=int, default=1, help="only every n-th scene")
    p.add_argument("--cameras", default="one", help="sets of cameras, comma separated (SETS)")
    p.add_argument("--exchange", action="store_true", help="also with the tactical goal of another scene of the batch")
    p.add_argument("--around-files", default="none", help="the lists of side and rear pictures, one per pack (hact2_around.py list)")
    p.add_argument("--hide", default=None, choices=sorted(HIDE), help="the car's own motion hidden: acceleration and yaw rate, the speed, or all three")
    p.add_argument("--maps", action="store_true", help="also the maps of road users, now and imagined for 2 s, for every cell")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--silent", action="store_true", help="also the picks when one level says nothing, level by level")
    p = sp.add_parser("own")
    for f in ("run", "pack", "weights", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p = sp.add_parser("wm")
    for f in ("run", "pack", "cells", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("soft")
    for f in ("runs", "packs", "cells", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--device", default="cuda")
    p = sp.add_parser("table")
    p.add_argument("--pack", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--against", nargs="+", default=["planner"])
    p.add_argument("--by-city", action="store_true")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"infer": cmd_infer, "look": cmd_look, "own": cmd_own, "wm": cmd_wm, "soft": cmd_soft, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
