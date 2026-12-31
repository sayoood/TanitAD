"""ego_copy.py fit | eyes PART PARTS | join | run PART PARTS | score PART PARTS | read : card H-HACT2-22 (PREREG_HACT2W.md). Does HAct 2 (Tf0) drive by what it sees, or carry its own motion on? Processor only, nothing of HAct 2 is trained."""
import glob, json, os, sys, time
import numpy as np, torch
R = "/home/nvidia/hact/"; W, O = R + "work2/", R + "p/ego/"; T = R + "tree_8d02b48e6efa/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]; os.makedirs(O, exist_ok=True)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); KN = [0, 1, 2, 3, 5, 7, 9, 11]      # the eight points of a plan, and where they stand in log_xy (every 0.5 s)
PER_LOG, CONDS = 16, ("as it is", "picture of a twin", "no acceleration, no yaw rate", "speed +20 %", "speed -20 %", "picture of any scene", "motion of any scene")
ARM = os.environ.get("EGO_ARM", "Tf0"); D2_ = O + f"run_{ARM}/"; os.makedirs(D2_, exist_ok=True)      # Tf0 sees through an encoder it corrected itself: its numbers per patch are made here (eyes, join); Bf0 reads those of the published encoder
CELLS = {"Bf0": W + "p1/cells.npy"}.get(ARM, D2_ + "cells/cells.npy"); NC = 7 if ARM == "Bf0" else 5      # the last two exchanges (any scene) are read with Bf0 only
sc = lambda y: 100 * y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12


def ego_in(z):
    v, a, r = (z[k].astype(np.float32) for k in ("v0", "a0", "yr")); return np.column_stack([v / 10, a / 3, r / 0.3, np.eye(4, dtype=np.float32)[z["cmd"].astype(int)]])


def carry_on(z):
    """the same speed and direction"""
    return np.stack([z["v0"].astype(float)[:, None] * TT, np.zeros((len(z["v0"]), 8))], -1)


def fit():
    """The echo: speed, acceleration, yaw rate, command -> the driven path, on HAct 2's own training scenes."""
    t0 = time.time(); X, Y, M, B = [], [], [], []
    for s in ("train", "x"):
        z = np.load(W + f"pack2_{s}.npz"); z = {k: z[k] for k in ("v0", "a0", "yr", "cmd", "log_xy", "log_ok")}; X.append(ego_in(z)); B.append(carry_on(z)); Y.append(z["log_xy"][:, KN]); M.append(z["log_ok"][:, KN])
    X, B, Y, M = torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(B), dtype=torch.float32), torch.tensor(np.nan_to_num(np.concatenate(Y)), dtype=torch.float32), torch.tensor(np.concatenate(M), dtype=torch.float32)
    torch.manual_seed(0); f = torch.nn.Sequential(torch.nn.Linear(7, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 16)); E, n = 30, len(X); st = E * (n // 1024)
    op = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=1e-4); sh = torch.optim.lr_scheduler.OneCycleLR(op, 2e-3, total_steps=st)
    for e in range(E):
        p = torch.randperm(n)
        for i in range(n // 1024):
            j = p[i * 1024:(i + 1) * 1024]; d = (f(X[j]).view(-1, 8, 2) * 10 + B[j] - Y[j]).norm(dim=-1); lo = (d * M[j]).sum() / M[j].sum(); op.zero_grad(); lo.backward(); op.step(); sh.step()
    P = np.load(W + "pack2_d.npz"); q = {k: P[k] for k in ("v0", "a0", "yr", "cmd", "log_xy", "log_ok", "token")}
    with torch.no_grad(): y = (f(torch.tensor(ego_in(q))).view(-1, 8, 2) * 10).numpy() + carry_on(q)
    d = lambda a: np.linalg.norm(a[:, 5] - q["log_xy"][:, 7], axis=1)[q["log_ok"][:, 7]].mean()
    np.savez(O + "echo.npz", token=q["token"], echo=y.astype(np.float32), keep=carry_on(q).astype(np.float32)); print("ZZEGO_FIT scenes", n, "last loss %.3f" % float(lo), "| on D after 4 s, metres from the driver: echo %.2f, keeping on %.2f" % (d(y), d(carry_on(q))), round(time.time() - t0), "s")


def twins(P):
    """1,200 scenes, 16 per log; for each the scene of another log with the same command and the nearest motion, and any scene of another log with the same command."""
    log, cmd = P["log"].astype(str), P["cmd"].astype(int); m = np.column_stack([P["v0"] / 0.5, P["a0"] / 0.3, P["yr"] / 0.02]).astype(float); g = np.random.default_rng(22)
    I = np.concatenate([g.permutation(np.flatnonzero(log == u))[:PER_LOG] for u in np.unique(log)]); J, A = [], []
    for i in I:
        c = np.flatnonzero((cmd == cmd[i]) & (log != log[i])); J.append(c[np.abs(m[c] - m[i]).max(1).argmin()]); A.append(g.choice(c))
    return I, np.array(J), np.array(A)


def need(P):
    I, J, _ = twins(P); f = np.unique(P["frames"][np.unique(np.concatenate([I, J])), :2]); return f[f >= 0]


def eyes(part, parts):
    """The numbers per patch of the pictures the exchanges need, as the arm's own encoder gives them."""
    import hact2_train as TR, hact2_data as D2
    items = [(tuple(a), tuple(b)) for a, b in json.load(open(W + "p1/frames.json"))["items"]]; u = need(np.load(W + "pack2_d.npz"))[part::parts]; fr = D2.frames(items); vit = D2.encoder("/home/nvidia/tanit-astra-research/models/dinov3_l", "14").eval().to(torch.bfloat16); e, sha = TR.eyes_of(R + f"runs2/{ARM}/final.pt", "cpu"); out, t0 = np.zeros((len(u), 1664, 96), np.float16), time.time()
    with torch.inference_mode():
        for a in range(0, len(u), 2):
            out[a:a + 2] = TR.look(e, vit, torch.stack([torch.as_tensor(np.asarray(fr[int(i)][1])) for i in u[a:a + 2]])).float().numpy()
            if a % 100 == 0: print(a, "of", len(u), round((time.time() - t0) / (a + 2), 2), "s a picture", flush=True)
    assert np.isfinite(out).all(); np.savez(D2_ + f"eyes{part}.npz", rows=u, x=out, eyes=sha); print("ZZEGO_EYES done", part, round(time.time() - t0), "s")


def join():
    """One cell file in the numbering of p1 (a file with holes: only the rows made here are filled)."""
    F = [np.load(f) for f in sorted(glob.glob(D2_ + "eyes?.npz"))]; r = np.concatenate([f["rows"] for f in F]); st = json.load(open(W + "p1/state.json")); assert np.array_equal(np.sort(r), need(np.load(W + "pack2_d.npz"))); os.makedirs(D2_ + "cells", exist_ok=True)
    a = np.lib.format.open_memmap(CELLS, mode="w+", dtype=np.float16, shape=(st["n"], 1664, 96)); [a.__setitem__(f["rows"], f["x"]) for f in F]; a.flush(); np.save(D2_ + "cells/rig.npy", np.load(W + "p1/rig.npy"))
    import hact2_train as TR
    e = TR.eyes_of(R + f"runs2/{ARM}/final.pt", "cpu")[0]; np.savez(D2_ + "cells/basis.npz", mu=e.mu.cpu().numpy(), v=e.out.detach().cpu().numpy(), sd=e.sd.cpu().numpy()); json.dump({**st, "eyes": str(F[0]["eyes"])}, open(D2_ + "cells/state.json", "w")); np.save(D2_ + "cells/filled.npy", np.sort(r)); print("ZZEGO_JOIN", len(r), "pictures")


def run(part, parts):
    import hact2_train as TR
    P = np.load(W + "pack2_d.npz"); I, J, A = twins(P); k = np.arange(part, len(I), parts); I, J, A = I[k], J[k], A[k]; A = A if NC == 7 else J; u = np.unique(np.concatenate([I, J, A])); f = D2_ + f"sub{part}.npz"
    q = {n: (P[n][u] if P[n].ndim and len(P[n]) == len(P["log"]) else P[n]) for n in P.files}; q["frames"] = q["frames"].copy(); q["frames"][:, 2:] = -1; np.savez(f, **q); at = {int(r): i for i, r in enumerate(u)}
    CK = R + f"runs2/{ARM}/final.pt"; m, _ = TR.load_model(CK, "cpu"); d = TR.Scenes(f, CELLS, "cpu"); os.remove(f); TR.same_eyes(m, d.rec, CK); out, t0 = {}, time.time(); order = np.random.default_rng(part).permutation(len(I)); loc = lambda r: torch.tensor([at[int(x)] for x in r])
    with torch.inference_mode():
        for b in range(0, len(order), 12):
            o = order[b:b + 12]; i, j, a = loc(I[o]), loc(J[o]), loc(A[o]); x, y, z = (TR.score_inputs(d.batch(r, None, 2)) for r in (i, j, a)); see = ("cells", "rig", "has_prev"); e = x["ego"]
            lie = {"no acceleration, no yaw rate": e * torch.tensor([1.0, 0, 0]), "speed +20 %": e * torch.tensor([1.2, 1, 1]), "speed -20 %": e * torch.tensor([0.8, 1, 1]), "motion of any scene": z["ego"]}
            for c, name in enumerate(CONDS[:NC]):
                w = {**x, **({n: y[n] for n in see} if name == "picture of a twin" else {n: z[n] for n in see} if name == "picture of any scene" else {"ego": lie[name]} if name in lie else {})}
                with torch.autocast("cpu", torch.bfloat16): r = m.score(**w)
                out.setdefault(f"pick{c}", []).append(r["score"].float().masked_fill(~d.ok[i], float("-inf")).argmax(1).numpy()); out.setdefault(f"goal{c}", []).append(torch.stack([t.float()[:, :4] for t in r["goal"]], 1).numpy())
            out.setdefault("o", []).append(o)
            if b % 60 == 0: print(b, "of", len(order), round(time.time() - t0), "s", flush=True)
    out = {n: np.concatenate(v) for n, v in out.items()}; b = np.argsort(out.pop("o")); np.savez(D2_ + f"run{part}.npz", I=I, J=J, A=A, **{n: v[b] for n, v in out.items()}); print("ZZEGO_RUN done", part, round(time.time() - t0), "s")


def label(plans, rows, P, workers):
    from tanitad.refs import refcv10_labeller as RL
    mc = os.environ["HACT_METRIC_CACHE"]; log = P["log"].astype(str)
    lab = RL.OnlineLabeller(backend="pdm", workers=workers, code_dir=os.environ["HACT_LABEL_CODE"], python=os.environ["HACT_LABEL_PYTHON"], n_cand=plans.shape[1], max_fail_frac=0.0, min_sets_for_fail_check=1)
    Y = np.concatenate([lab.label([{"log_name": str(log[q]), "token": str(P["token"][q]), "path": glob.glob(f"{mc}/{log[q]}/*/{P['token'][q]}/metric_cache.pkl")[0]} for q in rows[i:i + 200]], plans[i:i + 200].astype(np.float64))[0] for i in range(0, len(rows), 200)]); lab.close(); return Y


def score(part, parts):
    """Official points of the echo's drive, of keeping on, and (control) of the adopted pick, on all of D."""
    t0 = time.time(); P = np.load(W + "pack2_d.npz"); z = np.load(O + "echo.npz"); r = np.arange(part, len(P["log"]), parts); assert np.array_equal(z["token"], P["token"]); k = picks(P)
    Y = label(np.stack([P["fan"][r, k[r]], z["echo"][r], z["keep"][r]], 1), r, P, 3); np.savez(O + f"score{part}.npz", rows=r, Y=Y); print("ZZEGO_SCORE done", part, round(time.time() - t0), "s")


def picks(P):
    import hact_read as R1
    z = np.load(W + f"infer/{ARM}_d.npz"); assert np.array_equal(z["token"], P["token"]); return np.asarray(R1.pick(P["key"], z["res"]))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "fit": fit()
    elif a == "eyes": eyes(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "join": join()
    elif a == "run": run(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "score": score(int(sys.argv[2]), int(sys.argv[3]))
    else:
        import ego_read2; ego_read2.main()
