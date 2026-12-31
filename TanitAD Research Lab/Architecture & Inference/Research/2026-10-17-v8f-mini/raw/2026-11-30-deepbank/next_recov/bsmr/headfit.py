"""headfit.py ARM [--min-rows N] [--max-applies N] [--out DIR] [--dry] -- the head fit on TRAINING rows (PREREG_L2_BSM, beside read "Head fit on training rows"); names nothing.  CPU only, no optimiser step, nothing trained, nothing written outside --out and the own scratch.
ARM = BS_s0 | BS_s1 | BSM_s0 | BSM_s1 (any arm of lever3/runs that carries the along head).  One script for BS and BSM alike.
What it does: builds the trainer's own `--selfcheck-only` state IN PROCESS on the arm's argv.json (device cpu; kit13/bs_sc.py does the same on the GPU), stops at the trainer's own along_head_probe call, and takes from there the BUILT model, the probe batch (the first batch of the
arm's own loader, 64 windows) and the DAgger swap `dag` (the arm's own bank).  Then, as kit13/bs_asup.py does: `dag.apply(batch, step, p=1.0)` (every row that has a bank record is swapped), `T.along_sup_labels(v_logged, b_post, "swap", sel)` = dv_tgt (the trainer's own label call),
the arm's CHECKPOINT loaded strictly into a copy of the model in EVAL mode, `model.loss(b_post)` under no_grad with the forward hook of `T.AlongSup` capturing dv_hat = along_head(h).  Applies are repeated with fresh step seeds (step0 2,000,000 + i, the same for every arm) until >= --min-rows (1,000) swapped rows with a finite label.
Statistics over the pooled rows (float64): n; g_fit = slope THROUGH THE ORIGIN of dv_hat on dv_tgt = sum(dv_hat x dv_tgt) / sum(dv_tgt^2) (1.0 = the head says the whole gap; the ceiling read's g); Pearson r; skill = 1 - mean smooth_l1(dv_hat, dv_tgt) / mean smooth_l1(0, dv_tgt)
(the trainer's own term, beta 1); mean and median |dv_tgt|; median |dv_hat|.  CONTROLS, same code path: dv_hat := 0 must read skill EXACTLY 0.0 (and g_fit 0.0); dv_hat := dv_tgt must read skill EXACTLY 1.0 and g_fit 1.0.  rows_sha256 = sha256 over the swapped rows' bank record indices and dv_tgt bytes: BS and BSM of one seed must read the SAME value
(bsm_read.headfit_beside records it; `python -I headfit.py --compare` asserts it and writes HEADFIT_PAIRS.json).
Caveat (stated, not hidden): all rows come from the ONE probe batch of 64 base windows with a different swapped own-state record per apply; the number of distinct base windows is n_base_windows.
Output: HEADFIT_<arm>.json (--out, default this folder).  rc 0 = written and `pass` (controls exact, strict load ok, n >= min rows)."""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
RUNS = "C:/Users/Admin/lever3/runs"
KIT13 = DB + "/kit13"
SCRATCH = "C:/Users/Admin/deepbank/bsmr_bt/headfit"
STEP0 = 2_000_000                                         # far from every training step and from the probes' 1,000,000
MIN_ROWS, MAX_APPLIES = 1000, 120
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def smooth_l1(x):
    """elementwise smooth L1, beta 1 (torch.nn.functional.smooth_l1_loss's default): 0.5 x^2 for |x| < 1, |x| - 0.5 otherwise"""
    import numpy as np
    a = np.abs(np.asarray(x, np.float64))
    return np.where(a < 1.0, 0.5 * a * a, a - 0.5)


def skill_of(dv_hat, dv_tgt):
    """1 - mean smooth_l1(dv_hat - dv_tgt) / mean smooth_l1(0 - dv_tgt); NaN when the denominator is 0"""
    import numpy as np
    h, y = np.asarray(dv_hat, np.float64), np.asarray(dv_tgt, np.float64)
    den = float(np.mean(smooth_l1(0.0 * h - y)))
    return float(1.0 - float(np.mean(smooth_l1(h - y))) / den) if den > 0 else float("nan")


def fit_stats(dv_hat, dv_tgt):
    """the pooled head-fit numbers of one arm (dv_hat, dv_tgt: equal-length 1-D arrays of the swapped, labelled rows)"""
    import numpy as np
    h, y = np.asarray(dv_hat, np.float64).reshape(-1), np.asarray(dv_tgt, np.float64).reshape(-1)
    assert h.shape == y.shape and h.size > 1, (h.shape, y.shape)
    yy = float(np.sum(y * y))
    r = float(np.corrcoef(h, y)[0, 1]) if float(np.std(h)) > 0 and float(np.std(y)) > 0 else float("nan")
    return {"n": int(h.size), "g_fit": float(np.sum(h * y) / yy) if yy > 0 else float("nan"), "pearson": r, "skill": skill_of(h, y),
            "mean_abs_dv_tgt": float(np.mean(np.abs(y))), "median_abs_dv_tgt": float(np.median(np.abs(y))), "median_abs_dv_hat": float(np.median(np.abs(h))),
            "mean_dv_tgt": float(np.mean(y)), "mean_dv_hat": float(np.mean(h))}


def own_row_mask(read, own):
    """[B] bool: True where the code O read equals T's own code in EVERY entry of the row (an own-code row), False where O read something else (a teacher-forced row).  read, own: arrays / tensors of shape [B, ...] (equal shapes)"""
    import numpy as np
    r, o = np.asarray(read), np.asarray(own)
    if r.shape != o.shape or r.ndim < 1:
        raise ValueError(f"O's read {r.shape} and T's own code {o.shape} differ in shape")
    return (r == o).reshape(r.shape[0], -1).all(axis=1)


def split_stats(dv_hat, dv_tgt, own):
    """the head fit apart on the own-code rows and on the teacher-forced rows (own: [n] bool, aligned with dv_hat / dv_tgt).  A part with fewer than 2 rows reads {"n": n, "not_fitted": reason}, never a number made of nothing."""
    import numpy as np
    h, y, o = np.asarray(dv_hat, np.float64).reshape(-1), np.asarray(dv_tgt, np.float64).reshape(-1), np.asarray(own, bool).reshape(-1)
    assert h.shape == y.shape == o.shape, (h.shape, y.shape, o.shape)
    out = {}
    for name, m in (("own_code_rows", o), ("teacher_forced_rows", ~o)):
        out[name] = fit_stats(h[m], y[m]) if int(m.sum()) > 1 else {"n": int(m.sum()), "not_fitted": "fewer than 2 rows of this kind"}
    out["split"] = {"n_own_code": int(o.sum()), "n_teacher_forced": int((~o).sum()), "rule": "a row is OWN-CODE when the code O read equals T's own code (model._code_pred of run_t's output) in every entry, else TEACHER-FORCED (the label code)"}
    return out


def controls_of(dv_tgt):
    """dv_hat := 0 must give skill exactly 0.0 (g_fit 0.0), dv_hat := dv_tgt exactly 1.0 (g_fit 1.0); same code path as the arm's own numbers"""
    import numpy as np
    y = np.asarray(dv_tgt, np.float64).reshape(-1)
    z, t = fit_stats(np.zeros_like(y), y), fit_stats(y.copy(), y)
    return {"zero": {"skill": z["skill"], "g_fit": z["g_fit"]}, "tgt": {"skill": t["skill"], "g_fit": t["g_fit"]},
            "pass": bool(z["skill"] == 0.0 and z["g_fit"] == 0.0 and t["skill"] == 1.0 and t["g_fit"] == 1.0)}


def rows_hash(idx_list, y_list):
    """sha256 over the swapped rows' bank record indices (int64) and dv_tgt (float32), apply by apply: the rows are the same for two arms exactly when this is"""
    import numpy as np
    h = hashlib.sha256()
    for i, y in zip(idx_list, y_list):
        h.update(np.ascontiguousarray(np.asarray(i, np.int64)).tobytes())
        h.update(np.ascontiguousarray(np.asarray(y, np.float32)).tobytes())
    return h.hexdigest()


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compare(out_dir, arms=(("BS_s0", "BSM_s0"), ("BS_s1", "BSM_s1"))):
    """assert that BS and BSM of one seed were fitted on the SAME rows; HEADFIT_PAIRS.json; rc 0 only when every pair read and equal"""
    res, ok = {}, True
    for a, b in arms:
        try:
            ra = json.load(open(f"{out_dir}/HEADFIT_{a}.json", encoding="utf-8"))
            rb = json.load(open(f"{out_dir}/HEADFIT_{b}.json", encoding="utf-8"))
            same = bool(ra["rows_sha256"] == rb["rows_sha256"] and ra["n"] == rb["n"])
            res[f"{a}|{b}"] = {"same_rows": same, "n": [ra["n"], rb["n"]], "rows_sha256": [ra["rows_sha256"], rb["rows_sha256"]]}
        except (OSError, ValueError, KeyError) as e:
            res[f"{a}|{b}"] = {"same_rows": None, "problem": repr(e)[:200]}
        ok &= res[f"{a}|{b}"]["same_rows"] is True
    json.dump({"all_same_rows": ok, "pairs": res}, open(f"{out_dir}/HEADFIT_PAIRS.json", "w", encoding="utf-8"), indent=1)
    return 0 if ok else 1


class _Captured(BaseException):
    """raised from the patched along_head_probe once the built model, the probe batch and the swap are in hand: the rest of the selfcheck is not needed"""


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    out_dir = a[a.index("--out") + 1] if "--out" in a else HERE
    if "--compare" in a:
        return compare(out_dir)
    arm = a[0]
    min_rows = int(a[a.index("--min-rows") + 1]) if "--min-rows" in a else MIN_ROWS
    max_applies = int(a[a.index("--max-applies") + 1]) if "--max-applies" in a else MAX_APPLIES
    t0 = time.time()
    argv_p, ckpt_p = f"{RUNS}/{arm}/argv.json", f"{RUNS}/{arm}/train/ckpt_last.pt"
    if "--dry" in a:
        print(json.dumps({"arm": arm, "argv": argv_p, "ckpt": ckpt_p, "argv_exists": os.path.isfile(argv_p), "ckpt_exists": os.path.isfile(ckpt_p), "out": out_dir}))
        return 0
    TREE = os.environ.get("RH_TREE", DB + ("/tree_bsm" if arm.startswith("BSM") else "/tree_bs"))          # BSM arms carry `--along-sup-code`, a flag only tree_bsm parses
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE, KIT13):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import torch
    import copy
    import bs_sc as SC                                                 # kit13: the argv helper (and, through it, bs_asup)
    import v8f_mini_train as T
    from tanitad.data import v8f_dagger as DG  # noqa: F401
    argv = [str(t) for t in json.load(open(argv_p))["argv"] if t != "--fit-join"]
    scratch = f"{SCRATCH}/{arm}"
    os.makedirs(scratch, exist_ok=True)
    argv = SC._setf(argv, "--out", [scratch])
    argv = SC._setf(argv, "--device", ["cpu"])
    argv += ["--selfcheck-only"]
    cap = {}
    orig_dp, orig_ahp = T.dagger_probe, T.along_head_probe

    def cap_dp(model, batch, cfg, dag, *a_, **k_):
        cap["dag"] = dag
        return orig_dp(model, batch, cfg, dag, *a_, **k_)

    def cap_ahp(model, batch, cfg, *a_, **k_):
        cap["model"], cap["batch"], cap["cfg"] = model, batch, cfg
        raise _Captured()
    T.dagger_probe, T.along_head_probe = cap_dp, cap_ahp
    try:
        T.main(argv)
    except _Captured:
        pass
    finally:
        T.dagger_probe, T.along_head_probe = orig_dp, orig_ahp
    if not all(k in cap for k in ("model", "batch", "dag")):
        print("HEADFIT FAILED: the trainer's selfcheck did not reach the along_head_probe (captured: %s)" % sorted(cap))
        return 3
    m = copy.deepcopy(cap["model"]).cpu()
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    strict_ok = True
    try:
        m.load_state_dict(ck["model"], strict=True)
    except Exception as e:  # noqa: BLE001
        strict_ok = False
        print("HEADFIT: strict load failed", repr(e)[:300])
    m.eval()
    bt = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in cap["batch"].items()}
    dag = cap["dag"]
    import inspect
    asup = (T.AlongSup(1.0, "swap", "any") if "code" in inspect.signature(T.AlongSup).parameters else T.AlongSup(1.0, "swap")).attach(m)          # the fit reads dv_hat only; the trainer's own mask is not used here
    cc = {"own": [], "read": []}
    o_cp, o_ro = m._code_pred, m.run_o

    def cp(out, *a_, **k_):
        c = o_cp(out, *a_, **k_)
        cc["own"].append(c.detach().cpu().clone())
        return c

    def ro(*a_, **k_):
        code = k_["code"] if "code" in k_ else a_[5]
        cc["read"].append(code.detach().cpu().clone())
        return o_ro(*a_, **k_)
    m._code_pred, m.run_o = cp, ro
    hs, ys, idxs, base_rows, applies = [], [], [], set(), 0
    own_flags = []
    try:
        with torch.no_grad():
            for i in range(max_applies):
                v_log = bt["kin3"][:, 0].float().clone()
                b2 = dag.apply(bt, STEP0 + i, p=1.0)
                sel = dag.last["sel"].cpu().bool()
                rows = sel.nonzero(as_tuple=True)[0]
                applies += 1
                if rows.numel() == 0:
                    continue
                y, ok = T.along_sup_labels(v_log, b2, "swap", sel)
                asup.clear()
                cc["own"].clear()
                cc["read"].clear()
                m.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))
                if len(cc["own"]) != 1 or len(cc["read"]) != 1:
                    raise RuntimeError(f"T's own code was captured {len(cc['own'])} times and O's read {len(cc['read'])} times in the loss (expected exactly 1 of each)")
                own_row = torch.as_tensor(own_row_mask(cc["read"][0].numpy(), cc["own"][0].numpy()))
                if len(asup.cap) != 1:
                    raise RuntimeError(f"the along head ran {len(asup.cap)} times in the loss (expected 1)")
                dv = asup.cap[0].detach().reshape(-1).double().cpu()
                asup.clear()
                keep = ok.cpu().bool()
                ridx = np.asarray(dag.last["record_idx"]).astype(np.int64)
                if len(ridx) == int(rows.numel()):                      # one bank record per swapped row (what kit13/bs_asup.py reads)
                    ridx = ridx[keep[rows].numpy()]
                elif len(ridx) == int(sel.numel()):                     # one entry per base row
                    ridx = ridx[keep.numpy()]
                else:
                    raise RuntimeError(f"record_idx has {len(ridx)} entries for {int(rows.numel())} swapped rows of {int(sel.numel())}")
                hs.append(dv[keep].numpy())
                ys.append(y.double().cpu()[keep].numpy())
                own_flags.append(own_row[keep].numpy())
                idxs.append(ridx)
                base_rows.update(int(r) for r in keep.nonzero(as_tuple=True)[0].tolist())
                if sum(len(x) for x in ys) >= min_rows:
                    break
    finally:
        asup.detach()
    h, y = np.concatenate(hs), np.concatenate(ys)
    st = fit_stats(h, y)
    sp = split_stats(h, y, np.concatenate(own_flags))
    ctl = controls_of(y)
    rec = {"schema": "headfit-v1", "arm": arm, "argv": argv_p, "ckpt": ckpt_p, "ckpt_sha256": _sha(ckpt_p), "tree": TREE, "device": "cpu", "mode": "eval, no_grad, no optimiser step", "step0": STEP0, "n_applies": applies, "min_rows": min_rows,
           "n_base_windows": len(base_rows), "base_batch_rows": int(bt["kin3"].shape[0]), "strict_load_ok": strict_ok, **st, **sp, "controls": ctl, "rows_sha256": rows_hash(idxs, ys),
           "ckpt_step": ck.get("step"), "g_fit_definition": "slope through the origin of dv_hat on dv_tgt = sum(dv_hat*dv_tgt)/sum(dv_tgt^2)",
           "skill_definition": "1 - mean smooth_l1(dv_hat, dv_tgt) / mean smooth_l1(0, dv_tgt), beta 1, over the swapped rows with a finite label",
           "evidence_class": "MEASURED, headfit.py (CPU, the arm's own loader batch, every row swapped at p 1.0); training rows, not the aged evaluation windows", "wall_s": round(time.time() - t0, 1)}
    rec["pass"] = bool(ctl["pass"] and strict_ok and st["n"] >= min_rows)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(rec, open(f"{out_dir}/HEADFIT_{arm}.json", "w", encoding="utf-8"), indent=1)
    print("HEADFIT", json.dumps({k: rec[k] for k in ("arm", "n", "n_base_windows", "g_fit", "pearson", "skill", "median_abs_dv_tgt", "median_abs_dv_hat", "pass")}))
    return 0 if rec["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
