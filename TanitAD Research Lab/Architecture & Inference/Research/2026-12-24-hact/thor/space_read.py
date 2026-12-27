"""space_read.py make RUN OUT.npz [EVERY [LIMIT [DEVICE]]] | judge ARM.npz TWIN.npz OUT.json: does every level hold a state of its own that it can foresee, and does a level that looks farther hold what lasts longer? (card H-HACT2-17, B and C)

Scenes of D with all their later pictures, seen by the run's own encoder as one camera. Per scene, level and later picture, in the space the run predicts in (its levels' own spaces, or the twin's one space of picture features):
imagined = squared error of what was imagined; still = of the present picture taken for the later one; other = of another recording's picture at the same time, taken for it. Numbers per place, where the later picture sees the ground.
still / other is the share of what tells two scenes apart that changes within one: 0 = only what never changes in a scene, 1 = nothing lasts. T0, no driving result; reading only."""
import json
import os
import sys

import numpy as np

H = "/home/nvidia/hact"
CODE = os.environ.get("CODE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
import hact2_read as R2  # noqa: E402
from tanitad.models import hact2 as M  # noqa: E402

AT = {f: M.FRAME_T[f] for f in range(2, 6)}


def errors(m, b, other):
    """[n, 3 levels, 4 later pictures, 3 kinds] squared errors (nan where there is nothing to hold it against); ``other`` [n]: the scene of the batch another picture is taken from; and the present state's numbers [n, .] thinned, per level."""
    import torch
    import torch.nn.functional as F
    c = m.cfg
    e, vis, has, _, nf = m._seen(b, None)
    n, cond = len(e), torch.cat([b["ego"], b["nav"]], -1)
    z = m.states(e[:, :2], has[:, 0], cond)
    fut, _, _ = m.imagine(z, m.at_present(b["cams"]) if c.cams else b["cells"][:, 1], cond)
    down = lambda x, lv: F.avg_pool2d(x, 2) if lv == 2 else x
    out = torch.full((n, 3, 4, 3), float("nan"), device=e.device)
    own = hasattr(m, "space")
    alone = lambda f: m.states(torch.stack([e[:, f]] * 2, 1), has.new_zeros(n), cond * 0) if own else None
    late, now = {f: alone(f) for f in AT}, alone(1)
    for lv, pairs in enumerate(M.SEEN_AT):
        say = (lambda q, lv=lv: m.space[lv](q[lv]).float()) if own else None
        still = say(now) if own else down(e[:, 1].float(), lv)
        for f, s in pairs:
            tgt = say(late[f]) if own else down(e[:, f].float(), lv)
            pr = (m.space[lv] if own else m.see[lv])(fut[lv][:, s]).float()
            for k, (x, w) in enumerate(((pr, vis[:, f]), (still, vis[:, f]), (tgt[other], vis[:, f] * vis[other, f]))):
                w = down(w.float(), lv)
                q = ((x - tgt).pow(2) * w).sum((1, 2, 3)) / (w.sum((1, 2, 3)) * tgt.shape[1]).clamp_min(1)
                ok = has[:, f] & (w.sum((1, 2, 3)) > 0) & (has[other, f] if k == 2 else True)
                out[:, lv, f - 2, k] = torch.where(ok, q, torch.full_like(q, float("nan")))
    tok = [(m.space[lv](late[3][lv]) if own else down(e[:, 3], lv)).float()[has[:, 3]].permute(0, 2, 3, 1)[:, ::5, ::5].flatten(0, 2) for lv in range(3)]
    return out, tok


def make(run, dst, every=8, limit=0, device="cuda"):
    import hact2_data as D2
    import hact2_train as TR
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "3")))
    W, enc = H + "/work2", "/home/nvidia/tanit-astra-research/models/dinov3_l"
    m, k = TR.load_model(os.path.join(run, "final.pt"), device)
    d = TR.Scenes(W + "/pack2_d.npz", W + "/p1/cells.npy", device, pictures=enc, stored=False, cams=m.cfg.cams > 0)
    vit, fr = TR.encoder(enc, k["fit"]["tap"], device), D2.frames(d.items)
    rows = np.random.default_rng(0).permutation(np.arange(0, d.n, every))[: limit or None]
    B, log = [rows[i:i + 16] for i in range(0, len(rows) - 15, 16)], d.log.astype(str)
    E, S, tok = [], [], [[], [], []]
    with torch.inference_mode():
        for i, im, at in R2.decoded(lambda j: fr[j][1], d.where, B, later=True):
            r = B[i]
            other = np.array([next((q for q in np.roll(np.arange(len(r)), -s - 1) if log[r[q]] != log[r[s]]), s) for s in range(len(r))])
            with torch.autocast(device.split(":")[0], torch.bfloat16, enabled=device.startswith("cuda")):
                b = TR.see(m, vit, d.batch(torch.as_tensor(r, device=device), None, len(M.FRAME_T)), im, at)
                x, t = errors(m, b, torch.as_tensor(other, device=device))
            x[torch.as_tensor(other == np.arange(len(r)), device=device), :, :, 2] = float("nan")
            E.append(x.cpu().numpy())
            S.append(r)
            for lv in range(3):
                tok[lv].append(t[lv].cpu())
    S, sv = np.concatenate(S), []
    for t in tok:
        t = torch.cat(t).double()
        p = torch.linalg.eigvalsh(torch.cov((t - t.mean(0)).T)).clamp_min(0)
        sv.append(float(torch.exp(-(p / p.sum() * (p / p.sum()).clamp_min(1e-12).log()).sum())))
    np.savez(dst, token=d.token[S], log=log[S], err=np.concatenate(E), rank=np.array(sv), width=np.array([t[0].shape[1] for t in tok]), own_space=hasattr(m, "space"))
    print("ZZSPACE_MADE", dst, len(S), "scenes, own spaces" if hasattr(m, "space") else "scenes, one space")


def ratio(a, b, log, nb=2000, seed=0):
    """1 - sum a / sum b over scenes that have both, and its interval over recordings."""
    ok = np.isfinite(a) & np.isfinite(b)
    u, g = np.unique(log[ok], return_inverse=True)
    A, B = np.bincount(g, a[ok], len(u)), np.bincount(g, b[ok], len(u))
    i = np.random.default_rng(seed).integers(0, len(u), (nb, len(u)))
    return [1 - A.sum() / B.sum(), *np.quantile(1 - A[i].sum(1) / B[i].sum(1), (0.025, 0.975)).tolist()]


def share(e, log, lv, f, nb=2000, seed=0):
    """What changes within a scene of what tells scenes apart, level ``lv`` at picture ``f`` -> point and draws (the same recordings in every call, so that two of them can be taken from one another)."""
    a, b = e[:, lv, f, 1], e[:, lv, f, 2]
    ok = np.isfinite(a) & np.isfinite(b)
    u, g = np.unique(log, return_inverse=True)
    A, B = np.bincount(g[ok], a[ok], len(u)), np.bincount(g[ok], b[ok], len(u))
    i = np.random.default_rng(seed).integers(0, len(u), (nb, len(u)))
    return A.sum() / B.sum(), A[i].sum(1) / B[i].sum(1)


LEAST = {"O": 15, "T": 13, "S": 9}                                        # half of what an untrained reading of the parent's states uses (29, 26, 17; card, "checked before sealing")


def judge(arm, twin, dst):
    out = {}
    for name, p in (("arm", arm), ("twin", twin)):
        z = np.load(p)
        e, log, r = z["err"].astype(np.float64), z["log"].astype(str), {"scenes": len(z["log"]), "own_space": bool(z["own_space"]), "effective_numbers": dict(zip("OTS", z["rank"].round(1).tolist())), "of": dict(zip("OTS", z["width"].tolist()))}
        for lv, q in enumerate("OTS"):
            fs = [f - 2 for f, _ in M.SEEN_AT[lv]]
            pool = lambda k: np.nanmean(np.where(np.isfinite(e[:, lv][:, fs].min(-1, keepdims=True)), e[:, lv][:, fs], np.nan)[..., k], 1)
            with np.errstate(all="ignore"):
                r[f"foresees_{q}"] = [round(v, 4) for v in ratio(pool(0), pool(1), log)]
                r[f"tells_scenes_apart_{q}"] = [round(v, 4) for v in ratio(pool(0), pool(2), log)]
                r[f"changes_{q}"] = {f"{AT[f + 2]:g} s": round(float(share(e, log, lv, f)[0]), 4) for f in fs}
        s = [share(e, log, lv, 1) for lv in range(3)]                        # the picture of 2 s, the one all three levels are held against
        r["changes_at_2s_minus_level_below"] = {n: [round(float(v), 4) for v in (a[0] - b[0], *np.quantile(a[1] - b[1], (0.025, 0.975)))] for n, a, b in (("T-O", s[1], s[0]), ("S-T", s[2], s[1]))}
        out[name] = r
    a = out["arm"]
    out["B_no_collapse"] = all(a[f"foresees_{q}"][1] > 0 and a["effective_numbers"][q] >= LEAST[q] and min(a[f"changes_{q}"].values()) >= 0.05 for q in "OTS")
    out["C_upper_levels_keep_what_lasts"] = all(v[2] < 0 for v in a["changes_at_2s_minus_level_below"].values())
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print("ZZSPACE_READ B", "PASS" if out["B_no_collapse"] else "FAIL", "C", "PASS" if out["C_upper_levels_keep_what_lasts"] else "FAIL")


if __name__ == "__main__":
    v = sys.argv[2:]
    make(v[0], v[1], *(int(x) for x in v[2:4]), *v[4:5]) if sys.argv[1] == "make" else judge(*v)
