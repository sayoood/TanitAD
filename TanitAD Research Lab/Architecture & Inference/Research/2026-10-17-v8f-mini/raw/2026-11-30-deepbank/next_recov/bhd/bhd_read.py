"""bhd_read.py -- PREREG_L2_BHD.md (H-ST-BHD-1: B-hd = T9's argv + `--along-head on`, vs the control T9r = T9 re-rolled), implemented as written.  CPU only.  Port of next_recov/l2b/l2b_read.py.
usage: python -I bhd_read.py [--c1-only] [--runs DIR]      (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_HD = mean_w (along_excess_w(BHD) - along_excess_w(T9r)), aged P30, readout K, own-pose cells (statepart2.decompose over knots 10-29: REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled;
episode-cluster bootstrap over the episodes (clip_index; 141), B 2000, rng seed 0, 95 % percentile (statepart.boot_mean).  Floor F = 0.248 m, bar 1.0 m.  Names: HD-LOWERS / HD-NO-EFFECT / HD-RAISES / UNRESOLVED / BLOCKED.
SECONDARY r_K = median |dv_hat| / median |dv| per BHD arm (diag/DVHAT_BHD_sK.json from dvhat_replay.py; dv from REC_BHD_sK.npz); head names HEAD-SPEAKS (r >= 0.25 on both seeds) / HEAD-SILENT (r < 0.05 on both) / HEAD-PARTIAL.
CONTROLS: P0 the prereg's sha256 equals PREREG_L2_BHD.sha256 (and the frozen value); C1 D_T9r against T6's banked dumps reproduces the dose read's per-seed D_T9 within 0.05 m on each seed; C2 each BHD arm's selfcheck along_head_probe
(recomputed); C3 along_head.2.weight non-zero, every along_head.* parameter with optimiser state, strict load into read_tree_l2b; C4 the BHD window keys equal T9r's and T6's; C5 the BHD rollout argv equals T9r's except checkpoint,
tag and paths (read from the argv.txt files on disk).  Any failed control = BLOCKED (rc 2).
BLIND READS (conditional): only when the primary reads HD-LOWERS (camera-frozen `--scene frozen`, band-off `--limit off`; both arms BHD and T9r; S_X = 1 - D^X / D_HD with its interval from the same resamples); otherwise "not run".
BESIDE (never decisive): four families BHD - T9r (bhd_engine.py), STRATEGIC in full, the fresh guard, beta on dv * t_k (BHD, T9r, L2B), BHD - T6 along excess, T9r seed spread, mean dv_hat sign vs -mean dv.
Evidence class of every number written here: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import hashlib
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BHD_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
for _p in (NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
DIAG = HERE + "/diag"
RUNS = "C:/Users/Admin/lever3/runs"
READ_TREE = DB + "/read_tree_l2b"
BANKED_T1 = DB + "/read/out/t1"
PREREG_FILE = NR + "/l2/PREREG_L2_BHD.md"
PREREG_SHA_FILE = NR + "/l2/PREREG_L2_BHD.sha256"
PREREG = {PREREG_FILE: "7705a553ccf226bb1b273130c879056fc5a4ebb19ee38c48f82e16093364114d"}
DOSE_RESULT = NR + "/dose/RESULT_DOSE.json"
DOSE_D_T9_PRE = [-0.5472, -0.5363]                  # the prereg's per-seed D_T9 (C1 targets)
C1_TOL = 0.05                                       # m, per seed
BAR = 1.0
F_CARD = 0.248
B_BOOT = 2000
DT = 0.2
KB = list(range(10, 30))
N_AGED = 2542
N_WIN_SEED = 1271
SPEAKS, SILENT = 0.25, 0.05
BLIND_KINDS = ("BHDcam", "BHDoff", "T9rcam", "T9roff")
L2B_ROOT, L2B_REPLAY = NR + "/l2b/out/t1", NR + "/l2b/replay"
for _kd in ("T9r", "BHD") + BLIND_KINDS:
    SP.DUMP_ROOT[_kd] = OUT_T1
    SP.REC[_kd] = [f"{REPLAY}/REC_{_kd}_s{k}.npz" for k in (0, 1)]
SP.DUMP_ROOT["L2B"] = L2B_ROOT                       # the banked L2B read (port check, beta beside)
SP.REC["L2B"] = [f"{L2B_REPLAY}/REC_L2B_s{k}.npz" for k in (0, 1)]
ARM_KIND, CTL_KIND = "BHD", "T9r"                 # the primary's two sides: BHD - T9r (the re-rolled control), never T6
FRESH_PAIR = "fresh:BHD_minus_T9r"
NOT_RUN_BLIND = "not run (primary is not HD-LOWERS)"
STATED_GUESS = "HEAD-PARTIAL (r between 0.05 and 0.25 on at least one seed); D_HD between -0.1 and -0.6 m, so HD-NO-EFFECT is the most likely name (HYPOTHESIS, PREREG_L2_BHD)"
MEANING_TABLE = [
    {"primary": "HD-LOWERS", "head": "any", "next": "the lever is found at dose 0.5: wording per the blind reads, the fresh guard; then a third seed and a camera-only head (B-v) as the admissibility check (each needs a PI go)"},
    {"primary": "HD-NO-EFFECT", "head": "HEAD-SILENT", "next": "the plan loss does not train the head even at dose 0.5: next B-s, the head's own supervised loss toward the recovery speed (needs a PI go)"},
    {"primary": "HD-NO-EFFECT", "head": "SPEAKS or PARTIAL", "next": "the head speaks but a linear speed offset does not lower the excess: next B-s or a per-knot head (PI card)"},
    {"primary": "HD-RAISES", "head": "any", "next": "report it; next B-s (PI card)"},
    {"primary": "UNRESOLVED", "head": "any", "next": "a third seed for both arms (needs a PI go)"},
    {"primary": "BLOCKED", "head": "-", "next": "fix the failed control and re-read; no new training"}]


def meaning_of(name, head):
    """the committed next step for (primary name, head name); an unread head under HD-NO-EFFECT lists both rows"""
    rows = [r for r in MEANING_TABLE if r["primary"] == name]
    if name == "HD-NO-EFFECT" and head in ("HEAD-SILENT", "HEAD-SPEAKS", "HEAD-PARTIAL"):
        rows = [r for r in rows if (r["head"] == "HEAD-SILENT") == (head == "HEAD-SILENT")]
    return [r["next"] for r in rows]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ blocks, primary
def seed_block_x(aged_kind, fresh_kind, k):
    """statepart2.seed_block2 with the aged run and the fresh run of different kinds (a blind read pairs the blind aged run with the arm's primary fresh run, and takes the own-pose reference from the blind run's record).
    For aged_kind == fresh_kind it is statepart2.seed_block2 exactly (a test compares them on T6's real data)."""
    A, F = SP.load_run(aged_kind, "aged", k), SP.load_run(fresh_kind, "fresh", k)
    z = np.load(SP.REC[aged_kind][k], allow_pickle=True)
    ka, kf = SP.keyed(A), SP.keyed(F)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg, gt = z["own"][ri], z["logged"][ri], z["gt"][ri]
    ref = SP.ref_track(SP.targets(own, lg), A["g"])
    fi = np.array([kf.get(key, -1) for key in ka], dtype=np.int64)
    pair = fi >= 0
    fic = np.clip(fi, 0, None)
    ra, rc, va, c1a, _, _ = S2.decompose(A["cl"], ref)
    fa_all, fc_all, vf, c1f, _, _ = S2.decompose(F["cl"], F["g"])
    ade_fresh = np.where(pair, SP.ade(F["cl"], F["g"])[fic], np.nan)
    rel = SP.ade(A["cl"], ref)
    return {"ra": ra, "rc": rc, "fa": np.where(pair, fa_all[fic], np.nan), "fc": np.where(pair, fc_all[fic], np.nan),
            "valid": va & np.where(pair, vf[fic], False), "pair": pair, "S_eucl": np.where(pair, rel - ade_fresh, np.nan),
            "dv": own[:, SP.P, 3] - lg[:, SP.P, 3], "dv_rec": z["dv"][ri], "group": np.asarray(A["clip_index"]), "c1": max(c1a, c1f), "n_aged": len(ka)}


def blk(aged_kind, k, fresh_kind=None):
    b = seed_block_x(aged_kind, fresh_kind or aged_kind, k)
    A = SP.load_run(aged_kind, "aged", k)
    b["keys"] = list(SP.keyed(A))
    b["ex_a"], b["ex_c"] = b["ra"] - b["fa"], b["rc"] - b["fc"]
    return b


def paired(bx, by, fam):
    """per-seed paired window differences X - Y of the excess (fam 'ex_a' or 'ex_c'), over windows valid in both.  -> (d pooled, groups pooled, per-seed means, n per seed)"""
    ds, gs, per, ns = [], [], [], []
    for x, y in zip(bx, by):
        iy = {key: i for i, key in enumerate(y["keys"])}
        sel = [(i, iy[key]) for i, key in enumerate(x["keys"]) if key in iy and x["valid"][i] and y["valid"][iy[key]]]
        ix, jy = np.array([s[0] for s in sel], dtype=np.int64), np.array([s[1] for s in sel], dtype=np.int64)
        d = x[fam][ix] - y[fam][jy]
        assert (x["group"][ix] == y["group"][jy]).all()
        ds.append(d), gs.append(x["group"][ix]), per.append(float(d.mean())), ns.append(int(len(d)))
    return np.concatenate(ds), np.concatenate(gs), per, ns


def delta(bx, by, fam):
    d, g, per, ns = paired(bx, by, fam)
    return {"D": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed_D": per, "n_windows_per_seed": ns, "n_episodes": int(len(np.unique(g)))}




REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def controls_ok(ctl):
    """every required control present and passing (a missing control is not a pass)"""
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def name_of(D, ok, F=F_CARD):
    """the prereg's table, in its order: BLOCKED (a control fails) / HD-LOWERS / HD-RAISES / HD-NO-EFFECT / UNRESOLVED"""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        return "HD-LOWERS"
    if lo > BAR:
        return "HD-RAISES"
    if lo > -BAR and hi < BAR:
        return "HD-NO-EFFECT"
    return "UNRESOLVED"


def head_name(r):
    """the secondary's table: r = [r_s0, r_s1] (median |dv_hat| / median |dv|); HEAD-SPEAKS r >= 0.25 on both seeds, HEAD-SILENT r < 0.05 on both, else HEAD-PARTIAL"""
    if len(r) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in r):
        return "NOT-READ"
    if all(x >= SPEAKS for x in r):
        return "HEAD-SPEAKS"
    if all(x < SILENT for x in r):
        return "HEAD-SILENT"
    return "HEAD-PARTIAL"


def c1_eval(D, dose_per_seed, tol=C1_TOL, prereg=DOSE_D_T9_PRE):
    """C1: D_T9r's per-seed D within |diff| <= tol of the dose read's per-seed D_T9 on EACH seed; the dose read's own numbers must equal the prereg's quoted ones to 4 decimals.  Pure."""
    diffs = [float(a - b) for a, b in zip(D["per_seed_D"], dose_per_seed)]
    pre_ok = len(dose_per_seed) == len(prereg) and all(abs(round(a, 4) - b) < 1e-9 for a, b in zip(dose_per_seed, prereg))
    return {"pass": bool(len(diffs) == 2 and all(abs(x) <= tol for x in diffs) and pre_ok), "tol_m": tol, "per_seed_diff_m": diffs, "dose_per_seed_D_T9": list(dose_per_seed), "prereg_per_seed_D_T9": list(prereg),
            "dose_numbers_equal_prereg_to_4dp": bool(pre_ok), "D_T9r": D}


def primary(arm_kind=None, ctl_kind=None, blk_fn=None):
    """the primary: D_HD = mean_w (excess(arm) - excess(control)), blocks of both seeds.  -> (D, arm blocks, control blocks)"""
    arm_kind, ctl_kind, blk_fn = arm_kind or ARM_KIND, ctl_kind or CTL_KIND, blk_fn or blk
    bA, bC = [blk_fn(arm_kind, k) for k in (0, 1)], [blk_fn(ctl_kind, k) for k in (0, 1)]
    return delta(bA, bC, "ex_a"), bA, bC


def c1_t9r(tol=C1_TOL, dose_result=DOSE_RESULT, kind="T9r", ctl_kind="T6", blk_fn=None):
    """C1 on the real data: the dose read's code path (blk, delta over the along excess, aged P30, seeds pooled, episode-cluster bootstrap) with T9r in the T9 slot and T6's banked dumps as the control"""
    dose = json.load(open(dose_result, encoding="utf-8"))["D_T9"]
    D = primary(kind, ctl_kind, blk_fn)[0]
    r = c1_eval(D, dose["per_seed_D"], tol)
    r["dose_D_T9"] = {"D": dose["D"], "ci95": dose["ci95"]}
    r["D_difference_pooled_m"] = float(D["D"] - dose["D"])
    return r


# ------------------------------------------------------------------ blind reads: S_X on the same resamples
def draws(k, B=B_BOOT, seed=0):
    """the episode-resample count matrix [B, k] of statepart.boot_mean (rng seed 0, k episodes drawn with replacement B times)"""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)


def boot_stats(d, g, eps, cnt):
    """the resampled window mean of d under the count matrix cnt over the episode universe eps (ratio of cluster sums, as statepart.boot_mean)"""
    idx = np.searchsorted(eps, g)
    assert (eps[idx] == g).all()
    n_c = np.bincount(idx, minlength=len(eps)).astype(np.float64)
    sx = np.bincount(idx, weights=d, minlength=len(eps))
    return (cnt @ sx) / (cnt @ n_c)


def s_stat(dB, gB, dX, gX, B=B_BOOT, seed=0, tiny=1e-9):
    """S_X = 1 - D_B^X / D_B (point estimate) with its interval from the SAME episode resamples: one draw matrix over the union of the episodes, resample b of D_B^X over resample b of D_B (paired by resample index).
    A resample whose D_B is within `tiny` of 0 gives no ratio: counted in n_unstable, left out of the percentile."""
    eps = np.unique(np.concatenate([gB, gX]))
    cnt = draws(len(eps), B, seed)
    mB, mX = boot_stats(dB, gB, eps, cnt), boot_stats(dX, gX, eps, cnt)
    ok = np.abs(mB) > tiny
    s = 1.0 - mX[ok] / mB[ok]
    pt = float("nan") if abs(dB.mean()) <= tiny else float(1.0 - dX.mean() / dB.mean())
    lo, hi = (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else (float("nan"), float("nan"))
    return {"S": pt, "ci95": [lo, hi], "n_resamples": int(B), "n_unstable": int((~ok).sum()), "n_episodes_union": int(len(eps)),
            "D_B_ci_same_draws": [float(np.percentile(mB, 2.5)), float(np.percentile(mB, 97.5))], "D_X_ci_same_draws": [float(np.percentile(mX, 2.5)), float(np.percentile(mX, 97.5))]}




def blind_read(mode, B=B_BOOT, runs_ok=True):
    """D_HD^X for mode in ('cam', 'off'): BHD<mode> minus T9r<mode>, the primary's statistic under the mode.  An error (a missing dump or record, window keys that differ) is the read's status BLOCKED with the reason: never replaced, never a pass."""
    try:
        kl, kt = "BHD" + mode, "T9r" + mode
        bL = [blk(kl, k, fresh_kind="BHD") for k in (0, 1)]
        bT = [blk(kt, k, fresh_kind="T9r") for k in (0, 1)]
        D = delta(bL, bT, "ex_a")
        dX, gX, _, _ = paired(bL, bT, "ex_a")
        return {"status": "READ", "mode_flag": {"cam": "--scene frozen", "off": "--limit off"}[mode], "D": D, "_pooled": (dX, gX)}
    except Exception as e:  # noqa: BLE001
        return {"status": "BLOCKED", "why": repr(e)[:400], "note": "the blind read could not be made; it is reported as BLOCKED and not replaced (PREREG)"}


def wording(name, s_cam, s_off, d_off, F=F_CARD):
    """PREREG_L2_B AM1 wording rule for an HD-LOWERS.  s_cam / s_off: {'S', 'ci95'} or None (blind read BLOCKED); d_off: the band-off read's D dict or None.  Any other name: no wording rule applies."""
    if name != "HD-LOWERS":
        return ["no wording rule applies: the name is not HD-LOWERS"]
    out = ["the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27); at evaluation the primary reads a causal band (--limit causal) and a dead-reckoned route (--nav deadreckon), so the gain is not carried at evaluation by the future-derived band or the future route (AM1)"]
    if s_cam is None:
        out.append("camera-frozen read BLOCKED: the gain is NOT reported as camera-carried")
    elif s_cam["ci95"][0] > 0.5:
        out.append(f"camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"NOT reported as camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} is not above 0.5")
    if s_off is None:
        out.append("band-off read BLOCKED: nothing is said about the band channel")
    elif s_off["ci95"][0] > 0.5:
        out.append(f"the gain needs the band channel (causal at evaluation): S_band lower CI {s_off['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"the gain is not stated to need the band channel: S_band lower CI {s_off['ci95'][0]:.3f} is not above 0.5")
    if d_off is not None:
        out.append(f"D_HD^off (band zeroed) upper CI {d_off['ci95'][1]:.3f} m vs -F = {-F:.3f} m: " + ("a separated gain remains with the band zeroed" if d_off["ci95"][1] < -F else "no separated gain remains with the band zeroed") + " (information; the primary's own band is causal)")
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def c2_probe(sc):
    """C2 on one selfcheck dict: along_head_probe numbers recomputed against PREREG_L2_BHD bars (identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0);
    the record's own `pass` is reported beside and never used."""
    p = (sc or {}).get("along_head_probe") if isinstance(sc, dict) else None
    if not isinstance(p, dict):
        return {"pass": False, "problems": ["no along_head_probe in the selfcheck"]}
    bad = []
    for key in ("identity_max_abs", "bias_x_err", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad"):
        if not _num(p.get(key)):
            bad.append(f"{key} reads {p.get(key)!r}: not a finite number")
    if not bad:
        if not p["identity_max_abs"] == 0.0:
            bad.append(f"identity_max_abs {p['identity_max_abs']!r} != 0.0")
        if not p["bias_x_err"] <= 1e-4:
            bad.append(f"bias_x_err {p['bias_x_err']!r} > 1e-4")
        if not p["loss_grad_last_layer"] > 0:
            bad.append(f"loss_grad_last_layer {p['loss_grad_last_layer']!r} is not > 0")
        if not p["control_y_head_grad"] == 0.0:
            bad.append(f"control_y_head_grad {p['control_y_head_grad']!r} != 0.0")
        if not p["control_prior_grad"] == 0.0:
            bad.append(f"control_prior_grad {p['control_prior_grad']!r} != 0.0")
    return {"pass": not bad, "problems": bad, "numbers": {k: p.get(k) for k in ("identity_max_abs", "bias_x_err", "bias_x_at_6s", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad")},
            "record_own_pass_field_NOT_USED": p.get("pass"), "levers_along_head": ((sc.get("levers") or {}).get("along_head") if isinstance(sc.get("levers"), dict) else None)}


def selfcheck_path(arm, runs=RUNS):
    for c in [f"{runs}/{arm}/selfcheck/selfcheck.json"] + sorted(glob.glob(f"{runs}/{arm}/gpu_smoke/**/selfcheck.json", recursive=True)) + [f"{runs}/{arm}/train/selfcheck.json"]:
        if os.path.isfile(c):
            return c
    return None


def c2_check(runs=RUNS, arms=("BHD_s0", "BHD_s1")):
    rows = {}
    for a in arms:
        p = selfcheck_path(a, runs)
        if p is None:
            rows[a] = {"pass": False, "problems": [f"no selfcheck.json under {runs}/{a} (selfcheck/, gpu_smoke/**, train/)"]}
            continue
        try:
            r = c2_probe(json.load(open(p, encoding="utf-8")))
        except (OSError, ValueError) as e:
            r = {"pass": False, "problems": [f"selfcheck unreadable: {e!r}"]}
        r["path"] = p
        rows[a] = r
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}


def c3_ckpt(path, tree=READ_TREE, prefix="along_head.", weight_key="along_head.2.weight", require_prefix=True):
    """C3 on one checkpoint: (a) <weight_key> in the model state is non-zero, (b) every parameter named <prefix>* has optimiser state (Adam allocates state lazily: a registered parameter with no entry never got a gradient), the
    index -> name map rebuilt from the BUILT model the way the trainer's optimiser was (decay = named_parameters with requires_grad and ndim >= 2, then no-decay), its group sizes and the shapes of the stored state checked against it
    (a map that cannot be verified is a FAIL, never a guess), (c) the checkpoint loads STRICT into read_tree_l2b's model (cfg.along_head 'on' builds the head; no missing or unexpected key)."""
    import torch
    for p_ in (tree + "/stack", tree + "/taniteval"):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    from tanitad.models import v8f_mini as M
    bad = []
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    try:
        model.load_state_dict(ck["model"], strict=True)
        strict_ok = True
    except Exception as e:  # noqa: BLE001
        strict_ok = False
        bad.append("strict load into read_tree_l2b failed: " + repr(e)[:200])
    w = ck["model"].get(weight_key)
    wsum = float(w.abs().sum()) if w is not None else None
    if w is None or not wsum > 0.0:
        bad.append(f"{weight_key} is {'absent' if w is None else 'all zero'} in the checkpoint")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    order = [(n, p) for n, p in named if p.ndim >= 2] + [(n, p) for n, p in named if p.ndim < 2]
    opt = ck.get("opt") or {}
    groups = opt.get("param_groups") or []
    n_reg = sum(len(g["params"]) for g in groups)
    state = opt.get("state") or {}
    mapped_ok = n_reg == len(order) and [len(g["params"]) for g in groups][:2] == [sum(p.ndim >= 2 for _, p in named), sum(p.ndim < 2 for _, p in named)]
    if not mapped_ok:
        bad.append(f"optimiser registers {n_reg} parameters in groups {[len(g['params']) for g in groups]}, the built model has {len(order)} trainable ({sum(p.ndim >= 2 for _, p in named)} decay): the index map cannot be verified")
    idx_of = {}
    if mapped_ok:
        flat = [i for g in groups[:2] for i in g["params"]]
        idx_of = {n: i for (n, _), i in zip(order, flat)}
        shape_bad = [n for n, p in order if idx_of[n] in state and "exp_avg" in state[idx_of[n]] and tuple(state[idx_of[n]]["exp_avg"].shape) != tuple(p.shape)]
        if shape_bad:
            mapped_ok = False
            bad.append(f"stored optimiser state shapes disagree with the rebuilt map for {shape_bad[:3]}: the map is wrong")
    heads = [n for n, _ in order if n.startswith(prefix)]
    if require_prefix and not heads:
        bad.append(f"the built model has no trainable {prefix}* parameter (head off?)")
    no_state = [n for n in heads if mapped_ok and not (idx_of.get(n) in state and "exp_avg" in state[idx_of[n]])]
    if no_state:
        bad.append(f"{prefix}* parameters with NO optimiser state (never received a gradient): {no_state}")
    return {"path": path, "pass": not bad and mapped_ok and strict_ok, "problems": bad, "weight_key": weight_key, "weight_abs_sum": wsum, "head_params": heads, "head_params_without_state": no_state,
            "n_registered": n_reg, "n_trainable_built": len(order), "map_verified": bool(mapped_ok), "strict_load_ok": strict_ok, "cfg_along_head": getattr(cfg, "along_head", None),
            "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def c3_check(runs=RUNS, arms=("BHD_s0", "BHD_s1"), tree=READ_TREE):
    rows = {}
    for a in arms:
        p = f"{runs}/{a}/train/ckpt_last.pt"
        try:
            rows[a] = c3_ckpt(p, tree)
        except Exception as e:  # noqa: BLE001
            rows[a] = {"path": p, "pass": False, "problems": ["checkpoint check raised: " + repr(e)[:300]]}
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}




def window_keys(kind, age, k):
    A = SP.load_run(kind, age, k)
    return set(SP.keyed(A))


def c4_keys(arm_kind="BHD", ctl_kind="T9r", ref_kind="T6", blind=True):
    """C4: the BHD rollouts' window keys equal T9r's AND T6's (the same banked grids): primary aged and fresh runs per seed (gating); the blind aged runs per seed (reported; a mismatch makes that blind read BLOCKED)"""
    rows, ok = {}, True
    for age in ("aged", "fresh"):
        for k in (0, 1):
            try:
                a, c, r0 = window_keys(arm_kind, age, k), window_keys(ctl_kind, age, k), window_keys(ref_kind, age, k)
                r = {"n_arm": len(a), "n_ctl": len(c), "n_T6": len(r0), "equal_to_ctl": a == c, "equal_to_T6": a == r0, "equal": a == c and a == r0, "n_only_arm": len(a - c), "n_only_ctl": len(c - a)}
            except Exception as e:  # noqa: BLE001
                r = {"equal": False, "problem": repr(e)[:200]}
            rows[f"{age}_s{k}"] = r
            ok &= bool(r["equal"])
    bl = {}
    if blind:
        for kd in BLIND_KINDS:
            for k in (0, 1):
                try:
                    a, c = window_keys(kd, "aged", k), window_keys(ctl_kind, "aged", k)
                    bl[f"{kd}_s{k}"] = {"n": len(a), "equal_to_ctl_aged": a == c}
                except Exception as e:  # noqa: BLE001
                    bl[f"{kd}_s{k}"] = {"equal_to_ctl_aged": None, "problem": repr(e)[:160]}
    return {"pass": bool(ok), "primary": rows, "blind_reported": bl}


def c4_share(blocks):
    n = sum(len(b["valid"]) for b in blocks)
    ex = sum(int((~b["valid"]).sum()) for b in blocks)
    return {"n_aged": int(n), "n_excluded": int(ex), "share": ex / n, "per_seed_share": [float((~b["valid"]).mean()) for b in blocks]}




def prereg_pins(pins=PREREG, sha_file=PREREG_SHA_FILE):
    """P0: the prereg file's sha256 equals its frozen value AND the first token of PREREG_L2_BHD.sha256"""
    rows = {p: {"expected": s, "found": (sha256_file(p) if os.path.isfile(p) else None)} for p, s in pins.items()}
    try:
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        filed = None
    for r in rows.values():
        r["sha_file_value"] = filed
        r["pass"] = bool(r["found"] == r["expected"] and filed == r["expected"])
    return {"pass": all(r["pass"] for r in rows.values()), "files": rows}


def replay_fidelity(out_dir, rec_path):
    """beside (not a PREREG control): the replay record's own-vs-logged offsets against the run's own preroll_offsets file (kind 'model'): pearson >= 0.99, median |d| <= 0.01 m, same window count"""
    fs = sorted(glob.glob(f"{out_dir}/ticks/preroll_offsets_*.npz"))
    if not fs or not os.path.isfile(rec_path):
        return {"pass": False, "problem": "offsets file or record missing"}
    z = np.load(rec_path, allow_pickle=True)
    o = np.load(fs[0])
    m = o["kind"] == "model"
    b = {(int(c), int(t)): float(d) for c, t, d in zip(o["ci"][m], o["t0"][m], o["dpos"][m])}
    try:
        bd = np.array([b[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
    except KeyError as e:
        return {"pass": False, "problem": f"record window {e} not in the offsets file"}
    ad = np.abs(bd - z["dpos"])
    pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": pr, "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()), "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


# ------------------------------------------------------------------ fresh guard
def fresh_guard(beside):
    """every FRESH four-family cell where BHD is separated worse than T9r (verdict WORSE: interval above 0, both seeds above 0, |D| > the T6 seed-spread floor), with value, interval, per-seed, floor; cells whose interval excludes 0
    with |D| <= F in the worse direction, and cells not computable, are listed apart (never dropped); STRATEGIC fresh cells with value and interval when the engine kept them, else the family string.  A missing or errored
    engine reads NOT-COMPUTABLE, never a pass.  Pure."""
    if not isinstance(beside, dict) or not isinstance(beside.get("frozen_decide"), dict) or FRESH_PAIR not in beside["frozen_decide"]:
        return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no frozen_decide for " + FRESH_PAIR + " (engine failed or not run)", "worse_cells": []}
    pr = beside["frozen_decide"][FRESH_PAIR]
    worse, straddle_worse, n = [], [], 0
    for name, c in (pr.get("cells") or {}).items():
        n += 1
        row = {"cell": name, "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": c.get("verdict")}
        if c.get("verdict") == "WORSE":
            worse.append(row)
        elif c.get("straddle_sign_verdict") == "WORSE":
            straddle_worse.append(row)
        elif c.get("verdict") == "NOT-COMPUTABLE":
            row["note"] = "NOT-COMPUTABLE: " + str(c.get("why"))
            straddle_worse.append(dict(row, listed_because="not computable"))
    ae = beside.get("aged_engine") or {}
    sc = (ae.get("fresh_strategic_cells") or {}).get(FRESH_PAIR)
    fam = (ae.get("fresh_strategic_families") or {}).get(FRESH_PAIR)
    strat = {"family": fam, "cells": sc}
    if isinstance(sc, list):
        for c in sc:
            n += 1
            if c.get("verdict") == "WORSE":
                worse.append({"cell": f"STRATEGIC:pos_{c.get('arc_m')}m", "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": "WORSE"})
    elif fam in ("WORSE", "MIXED"):
        worse.append({"cell": "STRATEGIC (family only: the engine kept no cell values)", "D": None, "interval": None, "verdict": fam})
    elif fam is None:
        strat["note"] = "fresh STRATEGIC not read (engine failed): NOT-COMPUTABLE"
    status = "WORSE-CELLS-LISTED" if worse else ("NOT-COMPUTABLE-PART" if strat.get("note") else "NONE-SEPARATED-WORSE")
    return {"status": status, "pair": FRESH_PAIR, "n_cells_read": n, "worse_cells": worse, "straddle_or_uncomputable_listed_apart": straddle_worse, "strategic_fresh": strat,
            "families_fresh": pr.get("families"), "note": "reported with every name; estimator: episode-cluster bootstrap, seeds pooled; a separated cell answers the episode question only (H-ESTIM-SEED-1)"}




# ------------------------------------------------------------------ secondary: does the head speak
def ratio_of(dvhat_abs_p50, dv):
    """r = median |dv_hat| / median |dv| (dv: the speed offset at the final pre-roll re-base, own minus logged, m/s, over all windows of the arm's replay record).  NaN when the median gap is 0."""
    med = float(np.median(np.abs(np.asarray(dv, np.float64).reshape(-1))))
    return float(dvhat_abs_p50) / med if med > 0 else float("nan")


def secondary_read(diag=DIAG, replay=REPLAY, max_windows=20):
    """r_K per BHD arm from diag/DVHAT_BHD_s<k>.json (dvhat_replay.py, rc 0, > 0 model calls, 20 clips) and replay/REC_BHD_s<k>.npz; the head name.  A missing or wrong input = NOT-READ with the reason."""
    rows, rs = {}, []
    for k in (0, 1):
        try:
            d = json.load(open(f"{diag}/DVHAT_BHD_s{k}.json", encoding="utf-8"))
            dv = np.asarray(np.load(f"{replay}/REC_BHD_s{k}.npz")["dv"], np.float64).reshape(-1)
            bad = [] if (d.get("rc") == 0 and d.get("n_calls", 0) > 0 and d.get("max_windows_clips") == max_windows) else [f"dvhat run rc {d.get('rc')}, n_calls {d.get('n_calls')}, max_windows_clips {d.get('max_windows_clips')} (need rc 0, > 0 calls, {max_windows})"]
            r = ratio_of(d["abs_p50"], dv)
            rows[f"BHD_s{k}"] = {"r": r, "median_abs_dv_hat": d["abs_p50"], "median_abs_dv": float(np.median(np.abs(dv))), "n_windows_dv": int(dv.size), "n_dvhat_values": d.get("n_values"), "problems": bad,
                                 "mean_dv_hat": d.get("mean"), "mean_dv": float(dv.mean()), "abs_p90_dv_hat": d.get("abs_p90"), "source": f"{diag}/DVHAT_BHD_s{k}.json"}
            rs.append(float("nan") if bad else r)
        except Exception as e:  # noqa: BLE001
            rows[f"BHD_s{k}"] = {"problems": [repr(e)[:300]]}
            rs.append(float("nan"))
    return {"head_name": head_name(rs), "r": rs, "arms": rows, "bars": {"HEAD-SPEAKS": f"r >= {SPEAKS} on both seeds", "HEAD-SILENT": f"r < {SILENT} on both seeds", "HEAD-PARTIAL": "otherwise"},
            "L2B_reference_r": [0.0143, 0.0101], "note": "L2B reads r 0.0143 / 0.0101 under this rule (HEAD-SILENT; diagnostic, not pre-registered)"}


def dvhat_sign_beside(sec):
    """beside: the sign of mean dv_hat against the sign of -mean dv per seed (mean dv over the arm's whole replay record; dv_hat over the 20-clip replay): a head that corrects has dv_hat of the sign of -dv"""
    rows = {}
    for a, r in (sec.get("arms") or {}).items():
        if r.get("mean_dv_hat") is None or r.get("mean_dv") is None:
            rows[a] = {"read": False}
            continue
        sg = lambda x: (x > 0) - (x < 0)  # noqa: E731
        rows[a] = {"mean_dv_hat": r["mean_dv_hat"], "minus_mean_dv": -r["mean_dv"], "sign_dv_hat": sg(r["mean_dv_hat"]), "sign_minus_dv": sg(-r["mean_dv"]), "same_sign": sg(r["mean_dv_hat"]) == sg(-r["mean_dv"])}
    return rows


# ------------------------------------------------------------------ beside blocks
def t9r_seed_spread(bT, D_t9r=None):
    """T9r's own seed spread: per-seed mean along excess of T9r over its valid windows, their difference, and the per-seed D_T9r against T6 (from C1) with its difference; compared with F"""
    per = [float(b["ex_a"][b["valid"]].mean()) for b in bT]
    out = {"per_seed_mean_along_excess_m": per, "abs_diff_between_seeds_m": abs(per[0] - per[1]), "F_card_m": F_CARD}
    if D_t9r:
        out["per_seed_D_T9r_minus_T6_m"] = list(D_t9r["per_seed_D"])
        out["abs_diff_per_seed_D_m"] = abs(D_t9r["per_seed_D"][0] - D_t9r["per_seed_D"][1])
    return out


def blind_section(name, bB, bC, kb, blind_fn=None):
    """the blind reads, ONLY when the primary reads HD-LOWERS (otherwise the string 'not run (primary is not HD-LOWERS)' and the no-rule wording); the wording rule needs both S_X.  -> (blind_reads, wording)"""
    blind_fn = blind_fn or blind_read
    if name == "HD-LOWERS":
        dB, gB, _, _ = paired(bB, bC, "ex_a")
        blind = {}
        for mode in ("cam", "off"):
            r = blind_fn(mode)
            if r["status"] == "READ":
                dX, gX = r.pop("_pooled")
                r["S"] = s_stat(dB, gB, dX, gX)
                if not all(kb.get(f"{kd}_s{k}", {}).get("equal_to_ctl_aged") for kd in (("BHD" + mode), ("T9r" + mode)) for k in (0, 1)):
                    r = {"status": "BLOCKED", "why": "a blind run's window keys differ from T9r's (C4 blind)", "detail": {kd: kb.get(kd) for kd in kb if kd.endswith(("_s0", "_s1")) and mode in kd}}
            blind[mode] = r
        s_cam = blind["cam"].get("S") if blind["cam"].get("status") == "READ" else None
        s_off = blind["off"].get("S") if blind["off"].get("status") == "READ" else None
        d_off = blind["off"].get("D") if blind["off"].get("status") == "READ" else None
        return blind, wording(name, s_cam, s_off, d_off, F_CARD)
    return NOT_RUN_BLIND, wording(name, None, None, None, F_CARD)


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    try:
        c1 = c1_t9r()
    except Exception as e:  # noqa: BLE001
        c1 = {"pass": False, "problem": repr(e)[:400]}
    json.dump(c1, open(HERE + "/C1_T9R.json", "w", encoding="utf-8"), indent=1)
    print("C1", c1["pass"], flush=True)
    if "--c1-only" in a:
        return 0 if c1["pass"] else 2
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": list(PREREG), "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds; episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, bhd_read.py"}
    ctl = {"P0": prereg_pins(), "C1": c1}
    import bhd_roll as RL
    ctl["C2"] = c2_check(runs)
    ctl["C3"] = c3_check(runs)
    ctl["C4"] = c4_keys()
    ctl["C5"] = _try(RL.c5_from_disk)
    ctl["C5"].setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    res["F_card_m"] = F_CARD
    res["stated_guess_before_data"] = STATED_GUESS
    try:
        D, bB, bC = primary()
        ctl["C4"]["share_beside"] = {"BHD": c4_share(bB), "T9r": c4_share(bC), "n_aged_expected": N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE})
        json.dump(res, open(HERE + "/RESULT_BHD.json", "w", encoding="utf-8"), indent=1)
        print("BLOCKED: the primary could not be computed", repr(e)[:300])
        return 2
    res["D_HD"] = D
    res["name"] = name_of(D, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    json.dump(res, open(HERE + "/RESULT_BHD.json", "w", encoding="utf-8"), indent=1)         # primary banked before the secondary, the blind reads and the beside block
    sec = secondary_read()
    res["secondary"] = sec
    res["head_name"] = sec["head_name"]
    res["meaning_of_this_name"] = meaning_of(res["name"], res["head_name"])
    json.dump(res, open(HERE + "/RESULT_BHD.json", "w", encoding="utf-8"), indent=1)
    res["blind_reads"], res["wording"] = blind_section(res["name"], bB, bC, ctl["C4"].get("blind_reported", {}))
    json.dump(res, open(HERE + "/RESULT_BHD.json", "w", encoding="utf-8"), indent=1)
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["cross_track_delta_BHD_minus_T9r"] = _try(lambda: delta(bB, bC, "ex_c"))
    bs["BHD_minus_T6_along_excess"] = _try(lambda: delta(bB, [blk("T6", k) for k in (0, 1)], "ex_a"))
    bs["T9r_seed_spread"] = _try(lambda: t9r_seed_spread(bC, c1.get("D_T9r")))

    def _beta():
        import statepart4 as SP4
        return {kd: SP4.beta([SP4.block(kd, k) for k in (0, 1)]) for kd in ("BHD", "T9r", "L2B")}
    bs["beta_on_dv_times_t_k"] = _try(_beta)
    bs["dv_hat_sign_vs_minus_dv"] = _try(lambda: dvhat_sign_beside(sec))
    bs["replay_fidelity_beside_not_a_control"] = {f"{kd}_s{k}": _try(lambda kd=kd, k=k: replay_fidelity(f"{OUT_T1}/I10{kd}_{SP.FORM['aged']}_s{k}", f"{REPLAY}/REC_{kd}_s{k}.npz")) for kd in ("T9r", "BHD") for k in (0, 1)}
    try:
        bs["four_families_BHD_minus_T9r"] = json.load(open(HERE + "/BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_BHD_minus_T9r"] = {"error": repr(e)}
    res["beside_names_nothing"] = bs
    res["fresh_guard"] = _try(lambda: fresh_guard(bs["four_families_BHD_minus_T9r"] if isinstance(bs.get("four_families_BHD_minus_T9r"), dict) else None))
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE + "/RESULT_BHD.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "head_name": res["head_name"], "controls": {c: ctl[c]["pass"] for c in ctl}, "D_HD": D, "wording": res["wording"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
