"""six_ego.py run | far : the runs of card H-HACT2-23 that hact2_read.py look cannot do by itself. Nothing is trained.

run : mark 5 on the 1,168 scenes and twins of card H-HACT2-22, six cameras, five exchanges, the numbers and definitions of ego_copy.py:
      as it is | the twin scene's six pictures with the scene's own motion | acceleration and yaw rate not given (the learned "not given" numbers, never 0) | speed told 20 % too high | 20 % too low
      -> one npz: I, J (rows of the pack), token, twin_token, pick0..4, goal0..4 [n, 3 levels, x y speed stop]
far : (beside; the judge makes the card's own list of 40 itself) the scenes of D in which Tf0's pick hit, or came too close to, a road user that stood outside today's picture at the decision (the count of cam_recount.py; reads the recordings) -> npz token, sector"""
import argparse, glob, os, pickle, sys, time
import numpy as np

H = os.environ.get("HACT_ROOT", "/home/nvidia/hact")
CODE = os.environ.get("CODE", f"{H}/x/tree_mm")
sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
CONDS = ("as it is", "picture of a twin", "no acceleration, no yaw rate", "speed +20 %", "speed -20 %")
ENC = "/home/nvidia/tanit-astra-research/models/dinov3_l"


def twins(folder):
    """The scenes and twins card H-HACT2-22 used, as its runs stored them."""
    files = sorted(glob.glob(os.path.join(folder, "run?.npz")))
    if not files:
        raise SystemExit(f"ZZREFUSE_file: no stored twins in {folder}")
    z = [np.load(f) for f in files]
    I, J = (np.concatenate([q[c] for q in z]) for c in "IJ")
    o = np.argsort(I)
    return I[o], J[o]


def run(a):
    import torch
    import hact2_data as D2
    import hact2_train as TR
    import hact2_read as R2
    t0 = time.time()
    P = np.load(a.pack)
    P = {n: P[n] for n in P.files}
    I, J = twins(a.twins)
    if len(I) != a.scenes or len(np.unique(I)) != len(I) or max(I.max(), J.max()) >= len(P["log"]):
        raise SystemExit(f"ZZREFUSE_twins: {len(I)} scenes in {a.twins}, {a.scenes} expected, or a row outside the pack")
    if (P["log"][I] == P["log"][J]).any():
        raise SystemExit("ZZREFUSE_twins: a twin of its own recording")
    u = np.unique(np.concatenate([I, J]))
    at = {int(r): i for i, r in enumerate(u)}
    sub = a.out + ".sub.npz"                                   # the pack's own rows of these scenes, without the later pictures
    q = {n: (v[u] if v.ndim and len(v) == len(P["log"]) else v) for n, v in P.items()}
    q["frames"] = q["frames"].copy()
    q["frames"][:, 2:] = -1
    np.savez(sub, **q)
    m, k = TR.load_model(a.run, a.device)
    if not (m.cfg.around and m.cfg.hide and m.cfg.cams):
        raise SystemExit("ZZREFUSE_model: not a model that looks around and has learned to do without the motion")
    d = TR.Scenes(sub, a.cells, a.device, pictures=a.weights, stored=False, cams=True, around=a.around, back=m.cfg.back)
    os.remove(sub)
    vit, fr = TR.encoder(a.weights, k["fit"]["tap"], a.device), D2.frames(d.items)
    lay, sides = TR.ring(R2.AROUND_SETS["six"])
    order = np.random.default_rng(0).permutation(len(I))       # neighbours in a batch are other drives, as a rule
    B = [order[i:i + a.batch] for i in range(0, len(order), a.batch)]
    if len(B) > 1 and len(B[-1]) == 1:
        B[-2:] = [np.concatenate(B[-2:])]
    loc = lambda rows: np.array([at[int(x)] for x in rows])
    both = [loc(who[o]) for o in B for who in (I, J)]          # each batch twice: the scenes, then their twins
    out, got = {}, {}
    with torch.inference_mode():
        for i, im, seen, *more in R2.decoded(lambda j: fr[j][1], d.where, both, around=d.around, sides=sides, workers=a.workers):
            r = torch.as_tensor(both[i], device=a.device)
            b = TR.see(m, vit, d.batch(r, None, 2), im, seen, lay, more[0] if more else (), d.around)
            got[i % 2] = (r, TR.score_inputs(b))
            if i % 2 == 0:
                continue
            (r, x), (_, y) = got[0], got[1]
            e = x["ego"]
            ayr = torch.tensor([False, True], device=a.device).expand(len(r), 2)
            change = {"picture of a twin": {"cams": y["cams"], "has_prev": y["has_prev"]}, "no acceleration, no yaw rate": {"no_ego_of": ayr},
                      "speed +20 %": {"ego": e * e.new_tensor([1.2, 1, 1])}, "speed -20 %": {"ego": e * e.new_tensor([0.8, 1, 1])}}
            for c, name in enumerate(CONDS):
                with torch.autocast(a.device.split(":")[0], torch.bfloat16, enabled=a.device.startswith("cuda")):
                    s = m.score(**{**x, **change.get(name, {})})
                out.setdefault(f"pick{c}", []).append(s["score"].float().masked_fill(~d.ok[r], float("-inf")).argmax(1).cpu().numpy())
                out.setdefault(f"goal{c}", []).append(torch.stack([t.float()[:, :4] for t in s["goal"]], 1).cpu().numpy())
            out.setdefault("o", []).append(B[i // 2])
            if (i // 2) % 20 == 0:
                print(i // 2, "of", len(B), "batches", round(time.time() - t0), "s", flush=True)
    out = {n: np.concatenate(v) for n, v in out.items()}
    back = np.argsort(out.pop("o"))
    tok = P["token"].astype(str)
    np.savez(a.out + ".part.npz", I=I, J=J, token=tok[I], twin_token=tok[J], cameras=np.array("six"), **{n: v[back] for n, v in out.items()})
    os.replace(a.out + ".part.npz", a.out)
    print("ZZSIX_EGO", a.out, len(I), "scenes", round(time.time() - t0), "s")
    return 0


def far(a):
    """cam_recount.py's count, kept as a list: the road user nearest to the car at the failure, looked up in the recording at the decision."""
    import hact_read as R1, hact_data as D
    P = np.load(a.pack)
    P = {k: P[k] for k in ("key", "terms", "t_fail", "fan", "log", "token")}
    z = np.load(a.twin)
    if not np.array_equal(z["token"], P["token"]):
        raise SystemExit("ZZREFUSE_token: the twin's picks are about other scenes")
    k = np.asarray(R1.pick(P["key"], z["res"]))
    n = np.arange(len(k))
    Y = P["terms"][n, k].astype(float)
    lost = 100 - 100 * Y[:, 0] * Y[:, 1] * (5 * Y[:, 4] + 5 * Y[:, 2] + 2 * Y[:, 3]) / 12
    TT, tf = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6]), P["t_fail"][n, k].astype(int)
    fan = np.concatenate([np.zeros((len(k), 1, 2)), P["fan"][n, k]], 1).astype(float)
    log, tok = P["log"].astype(str), P["token"].astype(str)
    g = np.zeros(len(k), int)
    F = np.flatnonzero((Y[:, 0] < 1) | (Y[:, 2] < 1))
    last = None
    for i in F[np.argsort(log[F])]:
        if log[i] != last:
            last = log[i]
            with open(os.path.join(a.logs, last + ".pkl"), "rb") as h:
                fr = pickle.load(h)
            tab = D.log_table(last, a.logs)
            row = {f["token"]: q for q, f in enumerate(fr)}
        s0 = row[tok[i]]
        kind = 1 if Y[i, 0] < 1 else 2
        t = min(max(tf[i, kind], 1), 40) / 10
        c = np.array([np.interp(t, TT, fan[i, :, q]) for q in (0, 1)])

        def users(j):
            if s0 + j >= len(fr):
                return {}
            an = fr[s0 + j]["anns"]
            b = np.asarray(an["gt_boxes"], float).reshape(-1, 7)
            dy = tab["yaw"][s0 + j] - tab["yaw"][s0]
            p = D.se2_rel(tab["xy"][s0], tab["yaw"][s0], tab["xy"][s0 + j])
            return {w: (p[0] + np.cos(dy) * x[0] - np.sin(dy) * x[1], p[1] + np.sin(dy) * x[0] + np.cos(dy) * x[1]) for w, x in zip(an["track_tokens"], b)}
        e, now = users(round(t * 2)), users(0)
        if not e:
            continue
        w = min(e, key=lambda q: np.hypot(e[q][0] - c[0] - 1.4, e[q][1] - c[1]))
        if w not in now:
            continue
        b = np.array(now[w]) - [1.4, 0]
        deg = abs(np.degrees(np.arctan2(b[1], b[0])))
        g[i] = 1 if deg <= 60 else 2 if deg <= 87 else 3 if deg <= 144 else 4
    m = (g >= 2) & (g <= 4)
    np.savez(a.out + ".part.npz", token=tok[m], sector=g[m])
    os.replace(a.out + ".part.npz", a.out)
    print(f"ZZSIX_FAR {a.out} {int(m.sum())} scenes with a road user outside today's picture, {(lost * m).sum() / len(k):.3f} points of D's mean lost there (cam_recount.py: 47 scenes, 0.36)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--run", default=f"{H}/runs2/Vf0/final.pt")
    p.add_argument("--pack", default=f"{H}/work2/pack2_d.npz")
    p.add_argument("--cells", default=f"{H}/work2/p1/cells.npy")
    p.add_argument("--around", default=f"{H}/work2/around_d.npz")
    p.add_argument("--weights", default=ENC)
    p.add_argument("--twins", default=f"{H}/p/ego/run_Tf0")
    p.add_argument("--scenes", type=int, default=1168)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=f"{H}/work2/Vf0_ego.npz")
    p = sp.add_parser("far")
    p.add_argument("--pack", default=f"{H}/work2/pack2_d.npz")
    p.add_argument("--twin", default=f"{H}/work2/infer/Tf0_d.npz")
    p.add_argument("--logs", default="/home/nvidia/r8ns/navtrain/navsim_logs/trainval")
    p.add_argument("--out", default=f"{H}/work2/far47.npz")
    a = ap.parse_args(argv)
    return {"run": run, "far": far}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
