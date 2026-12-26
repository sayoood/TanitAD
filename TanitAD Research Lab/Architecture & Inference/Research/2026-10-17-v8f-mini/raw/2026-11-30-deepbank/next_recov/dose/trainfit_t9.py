"""trainfit_t9.py -- a COPY of next_recov/trainfit/trainfit.py (PREREG_DOSE, secondary read: "trainfit.py with T9 vs T6").  trainfit.py takes --arms for the model checkpoints but hard-codes the ARM for the argv
(runs/T8_s<k>/argv.json) and the C5 record (runs/T8_s<k>/selfcheck/c5_t8.json), so it cannot take T9 without an edit.  The ONLY changes vs trainfit.py are those two arm paths (T8 -> T9; dose_trainfit_read.py
checks this by diff).  Everything else, the pure functions, the bars and the controls, is trainfit.py unchanged.  Did T9 learn its speed_v1 label on the DAgger rows it trained on?  CPU only, zero training.
usage: python -I trainfit_t9.py [--out DIR] [--arms T6,T9] [--max-clips N] [--max-batches N] [--cap N] [--smoke]
Pure functions (along_err, boot_paired, verdict, label_bits, beta_fit, make_mutant, replaced_by_tick) are unit-tested in test_trainfit.py.
The trainer's own code path (build_data / V8FMiniWindows / ChunkedSampler / make_dagger / DaggerSwap.apply / forward_infer) is imported from the READ-ONLY tree RH_TREE and never reimplemented."""
import json
import os
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
TREE = os.environ.get("RH_TREE", "C:/Users/Admin/deepbank/tree_recov")
RUNS = "C:/Users/Admin/lever3/runs"
BAND = slice(10, 30)
DT = 0.2
TICKS = (1, 2, 3)
PRIMARY = 3
B_BOOT, BOOT_SEED = 2000, 0
PROBE_STEPS, PROBE_STEP0 = 200, 1_000_000
INSTALL_LINE = re.compile(r"^\s*gt\[rows\[hm\]\] = torch\.from_numpy\(lab\)")


# ------------------------------------------------------------------------------------------------ pure functions
def tangents(tr):
    """unit tangent of tr [n,30,2] per knot (statepart2.tangents, verbatim arithmetic); valid = a tangent exists by that knot"""
    d = np.gradient(tr, axis=1)
    nrm = np.hypot(d[..., 0], d[..., 1])
    n, K, _ = tr.shape
    t = np.zeros_like(d)
    ok = np.zeros((n, K), bool)
    last = np.zeros((n, 2))
    have = np.zeros(n, bool)
    for k in range(K):
        v = nrm[:, k] >= 1e-3
        last = np.where(v[:, None], d[:, k] / np.maximum(nrm[:, k], 1e-300)[:, None], last)
        have |= v
        t[:, k], ok[:, k] = last, have
    return t, ok


def along_err(plan, target):
    """(per-row mean |along| over knots 10..29 [n], valid [n], signed along [n,30]) -- statepart2.decompose with the TARGET as the track"""
    plan, target = np.asarray(plan, np.float64), np.asarray(target, np.float64)
    e = plan - target
    t, ok = tangents(target)
    a = e[..., 0] * t[..., 0] + e[..., 1] * t[..., 1]
    return np.abs(a[:, BAND]).mean(1), ok[:, BAND].all(1), a


def boot_paired(d, groups, b=B_BOOT, seed=BOOT_SEED):
    """episode-cluster bootstrap of the mean of d (ratio-of-sums over resampled clips), 95 % percentile"""
    d = np.asarray(d, np.float64)
    u, inv = np.unique(groups, return_inverse=True)
    k = len(u)
    n_c, sx = np.bincount(inv, minlength=k).astype(np.float64), np.bincount(inv, weights=d, minlength=k)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(b)]).astype(np.float64)
    m = (cnt @ sx) / (cnt @ n_c)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def verdict(d_fit, ci, e6, per_seed, n_per_seed, controls_ok, min_n=500):
    """the PREREG names, on tick 3 values"""
    if (not controls_ok) or min(n_per_seed) < min_n:
        return "BLOCKED"
    if ci[1] < 0 and d_fit <= -0.25 * e6 and all(x < 0 for x in per_seed):
        return "LABEL-LEARNED"
    if ci[0] > -0.10 * e6 and ci[1] < 0.10 * e6:
        return "LABEL-NOT-LEARNED"
    return "UNRESOLVED"


def label_bits(targets, expected, human):
    """C-B(i): targets equal the labeller's output bit for bit (after the dtype cast) AND differ from the human label on >= 1 row"""
    targets = np.asarray(targets)
    expected = np.asarray(expected).astype(targets.dtype)
    eq = bool(np.array_equal(targets, expected))
    differs = bool((targets != np.asarray(human)).reshape(len(targets), -1).any(1).any()) if len(targets) else False
    return {"bit_equal": eq, "differs_from_human_rows": int((targets != np.asarray(human)).reshape(len(targets), -1).any(1).sum()), "n": int(len(targets)), "pass": bool(eq and differs and len(targets) > 0)}


def replaced_by_tick(record_idx, ticks, slot):
    d, r = {}, {}
    for i in np.asarray(record_idx).tolist():
        if i < 0:
            continue
        t = int(ticks[i])
        d[t] = d.get(t, 0) + 1
        if int(slot[i]) >= 0:
            r[t] = r.get(t, 0) + 1
    return d, r


def beta_fit(dv, a_sig, valid):
    """slope of signed along error (knots 10..29) on dv x t_k  (statepart4.beta / statepart2.r2 definition)"""
    kk = (np.arange(BAND.start, BAND.stop) + 1) * DT
    x = (dv[:, None] * kk[None])[valid].ravel()
    y = a_sig[:, BAND][valid].ravel()
    X = np.stack([x, np.ones_like(x)], 1)
    sl, ic = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - ((y - X @ np.array([sl, ic])) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"beta": float(sl), "intercept_m": float(ic), "R2": float(r2), "n_points": int(len(x))}


def make_mutant(src, dst):
    """copy of v8f_dagger.py with the plan-target install line deleted (exactly one such line must exist)"""
    lines = open(src, encoding="utf-8").read().split("\n")
    hit = [i for i, l in enumerate(lines) if INSTALL_LINE.match(l)]
    if len(hit) != 1:
        raise RuntimeError(f"expected exactly one install line, found {len(hit)}")
    out = lines[:hit[0]] + lines[hit[0] + 1:]
    open(dst, "w", encoding="utf-8", newline="\n").write("\n".join(out))
    return {"deleted_line_no": hit[0] + 1, "deleted_line": lines[hit[0]].strip()[:120]}


def pair_stats(e_a, e_b, valid, groups, seed_id):
    """D = E_a - E_b per row on valid rows: pooled mean + CI, per-seed means"""
    d = (e_a - e_b)[valid]
    g = groups[valid]
    s = seed_id[valid]
    return {"D": float(d.mean()) if len(d) else None, "ci95": boot_paired(d, g) if len(d) > 1 else None,
            "per_seed": [float(d[s == k].mean()) if (s == k).any() else None for k in (0, 1)], "n": int(len(d)), "n_clips": int(len(np.unique(g)))}


# ------------------------------------------------------------------------------------------------ the trainer-path rows
def _setf(t, f, vals):
    t = list(t)
    if f not in t:
        return t + [f] + list(vals)
    i = t.index(f)
    j = i + 1
    while j < len(t) and not (t[j].startswith("--") and len(t[j]) > 2):
        j += 1
    return t[:i + 1] + list(vals) + t[j:]


def load_trainer():
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    import v8f_mini_train as T
    return torch, T


def build(torch, T, k, work, max_clips=0):
    """the T9_sk argv through the trainer's own build: (a, cfg, store, J, wins, clips, info, ds, sampler, dag, model_builder)"""
    argv = [str(t) for t in json.load(open(f"{RUNS}/T9_s{k}/argv.json"))["argv"] if t != "--fit-join"]
    argv = _setf(argv, "--out", [work])
    argv = _setf(argv, "--device", ["cpu"])
    if max_clips:
        argv = _setf(argv, "--max-clips", [str(max_clips)])
    if os.environ.get("TRAINFIT_LABEL_CACHE"):                                      # the trainer's own KINCACHE (header-checked, same labeller): amortises the ~9 min labeller over re-runs
        argv = _setf(argv, "--dagger-label-cache", [f"{os.environ['TRAINFIT_LABEL_CACHE']}/labcache_s{k}.npz"])
    a = T.build_parser().parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    os.makedirs(a.out, exist_ok=True)
    cfg = T.make_config(a)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    store, J, wins, clips, info = T.build_data(a, cfg)
    info["p10_units"] = T.M.p10_meta(a.p10).get("units", "steer")
    ds = T.D.V8FMiniWindows(store, J, wins, hist=cfg.hist, hmax=cfg.hmax, max_age_t=cfg.max_age_t, max_age_s=cfg.max_age_s, window_start=cfg.window_start, stok=getattr(store, "stok_store", None))
    prior = T.M.load_p10(a.p10)
    mu, sd = T.M.cons_stats(J)
    m0 = T.M.V8FMini(cfg, prior, mu, sd)
    info["init_ckpt"] = T.load_init_ckpt(a.init_ckpt, m0, cfg, apply=False)       # K-B2 needs the init checkpoint's sha256 only
    dag = T.make_dagger(a, J, wins, clips, info, store)
    sampler = T.D.ChunkedSampler(wins, a.batch, seed=a.seed, chunk=max(4, min(48, info["lru"] - 2)), max_age_t=cfg.max_age_t, max_age_s=cfg.max_age_s)

    def model_of(arm):
        m = T.M.V8FMini(cfg, prior, mu, sd)
        ck = torch.load(f"{RUNS}/{arm}_s{k}/train/ckpt_last.pt", map_location="cpu", weights_only=False)
        r = m.load_state_dict(ck["model"], strict=False)
        if r.missing_keys or r.unexpected_keys:
            raise RuntimeError(f"{arm}_s{k}: ckpt keys mismatch missing={r.missing_keys[:4]} unexpected={r.unexpected_keys[:4]}")
        return m.eval(), {"ckpt": f"{RUNS}/{arm}_s{k}/train/ckpt_last.pt", "step": ck.get("step"), "arm": ck.get("arm"), "seed": ck.get("seed")}
    return a, ds, sampler, dag, model_of


def plan_of(torch, model, batch):
    with torch.no_grad():
        return model.forward_infer(batch)["traj30"].double().numpy()


def draw_rows(torch, T, k, a, ds, sampler, dag, models, cap, max_batches, log):
    """collect kept rows (labelled bank records) in draw order, <= cap per tick; returns dict of arrays, a list of the first-32 diagnostics"""
    bank = dag.bank
    rows = {n: [] for n in ("ci", "tick", "rec", "tgt_s", "tgt_h", "dv", "step", "pos")}
    plans = {arm: [] for arm in models}
    cnt = {t: 0 for t in TICKS}
    first32 = None
    t0 = time.time()
    nb = 0
    for step, idx in enumerate(sampler.epoch(0)):
        if step >= max_batches or cnt[PRIMARY] >= cap:
            break
        nb += 1
        b = T.D.collate([ds.item(*w) for w in idx])
        sw = dag.apply(b, step, p=1.0)
        last = dag.last
        sel = last["sel"].cpu()
        r = sel.nonzero(as_tuple=True)[0]
        if not r.numel():
            continue
        ridx = np.asarray(last["record_idx"])
        slot = bank.rl["slot"][ridx]
        tk = bank.a["tick"][ridx].astype(int)
        keep = (slot >= 0) & np.array([cnt[t] < cap if t in cnt else False for t in tk])
        if not keep.any():
            continue
        pos = r.numpy()[keep]
        kr = ridx[keep]
        if first32 is None or len(first32["rec"]) < 32:
            first32 = first32 or {"rec": [], "tgt_s": [], "tgt_h": [], "lab": [], "rows_pos": [], "batch": [], "swapped": [], "rowsrec": []}
            for j in range(len(pos)):
                if len(first32["rec"]) >= 32:
                    break
                first32["rec"].append(int(kr[j]))
                first32["tgt_s"].append(sw["gt"][int(pos[j])].numpy().copy())
                first32["tgt_h"].append(b["gt"][int(pos[j])].numpy().copy())
                first32["lab"].append(bank.rl["label"][bank.rl["slot"][int(kr[j])]].copy())
                first32["rows_pos"].append(int(pos[j]))
                first32["batch"].append(b)
        for arm, m in models.items():
            plans[arm].append(plan_of(torch, m, sw)[pos])
        rows["ci"].append(bank.ci[kr])
        rows["tick"].append(tk[keep])
        rows["rec"].append(kr)
        rows["tgt_s"].append(sw["gt"][pos].numpy().astype(np.float64))
        rows["tgt_h"].append(b["gt"][pos].numpy().astype(np.float64))
        rows["dv"].append((sw["kin3"][pos, 0] - b["kin3"][pos, 0]).numpy().astype(np.float64))
        rows["step"].append(np.full(len(pos), step))
        rows["pos"].append(pos)
        for t in TICKS:
            cnt[t] += int((tk[keep] == t).sum())
        if nb % 25 == 0:
            log(f"[seed {k}] batch {nb} counts {cnt} {time.time() - t0:.0f}s")
    out = {n: (np.concatenate(v) if v else np.zeros((0,))) for n, v in rows.items()}
    out["plans"] = {arm: (np.concatenate(v) if v else np.zeros((0, 30, 2))) for arm, v in plans.items()}
    out["counts_uncapped"] = cnt
    out["n_batches"] = nb
    # per-tick cap (draw order): keep the first `cap` rows of each tick
    keepm = np.zeros(len(out["tick"]), bool)
    for t in TICKS:
        ix = np.nonzero(out["tick"] == t)[0][:cap]
        keepm[ix] = True
    out["keep"] = keepm
    return out, first32


def c_b_i(torch, T, DGmod, bank, first32, mutant_swap=None):
    """re-install the first 32 kept rows through swap_rows (the trainer's original, or the mutant's) and compare with the labeller's output"""
    # group by source batch is unnecessary: each stored row keeps its own batch; swap one row at a time
    tg, ex, hm = [], [], []
    for j in range(len(first32["rec"])):
        b = first32["batch"][j]
        pos = first32["rows_pos"][j]
        rows = torch.tensor([pos])
        rec = bank.gather(np.array([first32["rec"][j]]))
        sr = (mutant_swap or DGmod.swap_rows)(b, rows, rec)
        tg.append(sr["gt"][pos].numpy())
        ex.append(first32["lab"][j])
        hm.append(b["gt"][pos].numpy())
    return label_bits(np.stack(tg), np.stack(ex), np.stack(hm))


def c_b_ii(torch, T, k, ds, sampler, dag, c5_path):
    b = T.D.collate([ds.item(*w) for w in next(sampler.epoch(0))])
    bank = dag.bank
    dr, rp = {}, {}
    nsel = []
    for i in range(PROBE_STEPS):
        dag.apply(b, PROBE_STEP0 + i, p=1.0)
        ridx = dag.last.get("record_idx")
        nsel.append(int(dag.last["n_selected"]))
        d, r = replaced_by_tick(ridx, bank.a["tick"], bank.rl["slot"])
        for t, v in d.items():
            dr[t] = dr.get(t, 0) + v
        for t, v in r.items():
            rp[t] = rp.get(t, 0) + v
    got = {str(t): rp.get(t, 0) for t in sorted(rp)}
    exp = json.load(open(c5_path))["probe"]["replaced_by_tick"]
    return {"replaced_by_tick": got, "draws_by_tick": {str(t): v for t, v in sorted(dr.items())}, "expected_c5": exp, "expected_path": c5_path, "n_selected_per_apply_first": nsel[:3], "pass": got == exp}


# ------------------------------------------------------------------------------------------------ the read
def main():
    A = sys.argv
    arg = lambda n, d: A[A.index(n) + 1] if n in A else d  # noqa: E731
    out_dir = arg("--out", HERE).replace("\\", "/")
    arms = arg("--arms", "T6,T9").split(",")
    max_clips = int(arg("--max-clips", "0"))
    max_batches = int(arg("--max-batches", "1500"))
    cap = int(arg("--cap", "3000"))
    seeds = [int(s) for s in arg("--seeds", "0,1").split(",")]
    tmp = f"{HERE}/tmp"
    os.makedirs(tmp, exist_ok=True)
    logf = open(f"{out_dir}/trainfit_run.log", "a", encoding="utf-8")

    def log(s):
        line = f"{time.strftime('%FT%TZ', time.gmtime())} {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    torch, T = load_trainer()
    DG = T.DG
    mut_info = make_mutant(DG.__file__, f"{tmp}/v8f_dagger_mutant.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("v8f_dagger_mutant", f"{tmp}/v8f_dagger_mutant.py")
    MUT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(MUT)
    res = {"schema": "trainfit-v1", "prereg": f"{HERE}/PREREG_TRAINFIT.md", "start_utc": time.strftime("%FT%TZ", time.gmtime()), "arms": arms, "cap": cap, "max_batches": max_batches,
           "max_clips": max_clips, "mutant": mut_info, "seeds": {}, "controls": {}}
    P = {n: [] for n in ("ci", "tick", "tgt_s", "tgt_h", "dv", "seed")}
    PL = {arm: [] for arm in arms}
    ctl_ok = True
    for k in seeds:
        log(f"seed {k}: build")
        a, ds, sampler, dag, model_of = build(torch, T, k, f"{tmp}/out{k}", max_clips)
        mods, minfo = {}, {}
        for arm in arms:
            mods[arm], minfo[arm] = model_of(arm)
        rows, f32 = draw_rows(torch, T, k, a, ds, sampler, dag, mods, cap, max_batches, log)
        keep = rows["keep"]
        cb1 = c_b_i(torch, T, DG, dag.bank, f32)
        cbm = c_b_i(torch, T, DG, dag.bank, f32, mutant_swap=MUT.swap_rows)
        c5 = f"{RUNS}/T9_s{k}/selfcheck/c5_t9.json"
        cb2 = c_b_ii(torch, T, k, ds, sampler, dag, c5) if (os.path.isfile(c5) and not max_clips) else {"skipped": "smoke (max-clips) or no c5 file", "pass": None}
        # C-A: the first model twice, separate forward passes, on up to 256 kept rows' source batch
        ca = None
        a0 = arms[0]
        if len(rows["ci"]) >= 8:
            n = min(256, int(len(rows["ci"])))
            p1, p2 = rows["plans"][a0][:n], None
            # second pass: recompute the first batch(es) again through the same model
            b = T.D.collate([ds.item(*w) for w in next(sampler.epoch(0))])
            sw = dag.apply(b, 0, p=1.0)
            q1, q2 = plan_of(torch, mods[a0], sw), plan_of(torch, mods[a0], sw)
            tgt = sw["gt"].numpy().astype(np.float64)
            e1, v1, _ = along_err(q1, tgt)
            e2, v2, _ = along_err(q2, tgt)
            ca = {"n_rows": int(len(e1)), "D_exact": float((e1 - e2).max() - (e1 - e2).min()) if len(e1) else None, "max_abs_D": float(np.abs(e1 - e2).max()), "pass": bool(np.all(e1 == e2))}
        res["seeds"][str(k)] = {"n_batches": rows["n_batches"], "counts_uncapped_by_tick": {str(t): v for t, v in rows["counts_uncapped"].items()}, "models": minfo,
                                "kept_by_tick": {str(t): int((rows["tick"][keep] == t).sum()) for t in TICKS}, "bank_sha256": dag.bank.sha256,
                                "C_B_i": cb1, "C_C_mutant_on_C_B_i": {**cbm, "RED": not cbm["pass"]}, "C_B_ii": cb2, "C_A_run": ca}
        ctl_ok &= bool(cb1["pass"]) and (not cbm["pass"]) and (cb2["pass"] in (True, None)) and (ca is not None and ca["pass"])
        P["ci"].append(rows["ci"][keep]); P["tick"].append(rows["tick"][keep]); P["tgt_s"].append(rows["tgt_s"][keep]); P["tgt_h"].append(rows["tgt_h"][keep]); P["dv"].append(rows["dv"][keep])
        P["seed"].append(np.full(int(keep.sum()), k))
        for arm in arms:
            PL[arm].append(rows["plans"][arm][keep])
        np.savez_compressed(f"{tmp}/rows_s{k}.npz", **{n: v[-1] for n, v in P.items()}, **{f"plan_{arm}": PL[arm][-1] for arm in arms})
        del ds, sampler, dag, mods
    cat = {n: np.concatenate(v) for n, v in P.items()}
    plan = {arm: np.concatenate(v) for arm, v in PL.items()}
    res["controls"]["all_pass"] = bool(ctl_ok)
    # C-A (full path): the first arm in both slots through pair_stats must be exactly 0.0
    a0 = arms[0]
    e_s, v_s, _ = along_err(plan[a0], cat["tgt_s"])
    ca_full = pair_stats(e_s, e_s.copy(), v_s, cat["ci"], cat["seed"])
    res["controls"]["C_A_identity_pair_stats"] = {"D": ca_full["D"], "per_seed": ca_full["per_seed"], "pass": ca_full["D"] == 0.0 and all(x == 0.0 for x in ca_full["per_seed"] if x is not None)}
    ctl_ok &= res["controls"]["C_A_identity_pair_stats"]["pass"]
    res["controls"]["all_pass"] = bool(ctl_ok)
    by_tick = {}
    for t in TICKS:
        m = cat["tick"] == t
        blk = {"n_rows": int(m.sum())}
        for lab, tg in (("speed_v1", cat["tgt_s"]), ("human", cat["tgt_h"])):
            ev, vv = {}, None
            for arm in arms:
                ev[arm], vv_, _ = along_err(plan[arm][m], tg[m])
                vv = vv_ if vv is None else vv & vv_
            blk[f"E_{lab}"] = {arm: float(ev[arm][vv].mean()) for arm in arms} if vv.any() else None
            if len(arms) == 2 and vv.sum() > 1:
                blk[f"D_fit_{lab}" if lab == "speed_v1" else "D_human"] = pair_stats(ev[arms[1]], ev[arms[0]], vv, cat["ci"][m], cat["seed"][m])
            blk[f"valid_{lab}"] = int(vv.sum())
        bt = {}
        for arm in arms:
            _, vh, ah = along_err(plan[arm][m], cat["tgt_h"][m])
            bt[arm] = beta_fit(cat["dv"][m], ah, vh)
        blk["beta_on_bank_rows"] = bt
        by_tick[str(t)] = blk
    res["by_tick"] = by_tick
    if len(arms) == 2 and by_tick[str(PRIMARY)].get("D_fit_speed_v1"):
        pr = by_tick[str(PRIMARY)]
        d = pr["D_fit_speed_v1"]
        e6 = pr["E_speed_v1"][arms[0]]
        nps = [res["seeds"][str(k)]["kept_by_tick"][str(PRIMARY)] for k in seeds]
        res["verdict"] = {"name": verdict(d["D"], d["ci95"], e6, d["per_seed"], nps, ctl_ok), "tick": PRIMARY, "D_fit": d["D"], "ci95": d["ci95"], "E_T6_speed_v1": e6,
                          "thresholds_m": {"learned_D_le": -0.25 * e6, "notlearned_ci_inside": [-0.10 * e6, 0.10 * e6]}, "per_seed": d["per_seed"], "n_per_seed": nps}
    res["end_utc"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(res, open(f"{out_dir}/RESULT_TRAINFIT.json", "w", encoding="utf-8"), indent=1)
    log("done " + json.dumps(res.get("verdict")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
