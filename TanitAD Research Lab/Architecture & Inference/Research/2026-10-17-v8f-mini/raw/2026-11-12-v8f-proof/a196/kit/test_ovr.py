"""test_ovr.py -- a196: Equality / Reach / Mutation tests of v8f_t1_eval_ovr.py against the pinned v8f_t1_eval.py (CPU only).

    python test_ovr.py --ckpt FULL_CKPT [--cache DIR --tracks native_tracks.pt]   (real eval inputs; absent => SYNTHETIC inputs through the same code path)

Every check prints PASS / FAIL with its numbers; the run exits 1 if any check that must PASS fails (the mutation checks must FAIL their reach assertion = RED)."""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
TREE = HERE + "/tree"
os.environ["TREE"] = TREE
for _p in (TREE + "/stack", TREE + "/taniteval"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
ORIG = TREE + "/stack/scripts/v8f_t1_eval.py"
COPY = HERE + "/v8f_t1_eval_ovr.py"
ORIG_SHA = "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"
EVR = TREE + "/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw"
RESULTS = []
SEL = {"wins": None}


def select_windows(mod, inp, n_fast=4, n_slow=4, vcut=19.4):
    """<= 8 grid windows: the n_fast FASTEST by logged speed at t0 (all above vcut if the grid has them) and n_slow evenly spaced among those below 15 m/s.
    Speed = kin3[t0, 0] from ClipStore.get_kin (pose track only; no image read)."""
    D = mod.D
    tracks = D.load_native_tracks(inp["tracks"])
    J = D.load_join(inp["join"])
    store = D.ClipStore(inp["cache"], "eval", lru=4, grid="pool4x10", kin_mode="yaw", tracks=tracks)
    wins = D.eval_grid_windows(inp["grid"], J)
    v = np.array([store.get_kin(str(J["clip"][ci]))["kin3"][t0, 0] for ci, t0, _, _ in wins])
    order = np.argsort(-v)
    fast = order[:n_fast]
    slow_pool = np.nonzero(v < 15.0)[0]
    slow = slow_pool[np.linspace(0, len(slow_pool) - 1, n_slow).round().astype(int)]
    pick = sorted(set(fast.tolist()) | set(slow.tolist()))
    print(f"window selection: {len(wins)} grid windows, {int((v > vcut).sum())} with logged v0 > {vcut} m/s; picked grid idx {pick} with v0 {np.round(v[pick], 2).tolist()}", flush=True)
    return [wins[i] for i in pick], {"grid_idx": pick, "v0_t0": v[pick].tolist(), "n_grid": len(wins), "n_above": int((v > vcut).sum())}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check(name, ok, detail, must=True):
    RESULTS.append((name, bool(ok), must, detail))
    print(f"[{'PASS' if ok else 'FAIL'}{'' if must else ' (expected RED)'}] {name}: {detail}", flush=True)


# ------------------------------------------------------------------------------------------------ synthetic inputs (only if the real ones are absent)
def build_synth(root, cfg, n_clips=4, T=50, seed=0):
    """K clips of a smooth 10 Hz track (x, y, yaw, v), a cache file per clip (pose_grid, pool4x10 feats, a, v), native_tracks.pt, a label join
    (save_join format) and a grid JSON of 2 windows per clip. Speeds 8 / 15 / 25 / 32 m/s: two clips below 19.4 m/s, two above."""
    from tanitad.data import v8f_mini_data as D
    rng = np.random.default_rng(seed)
    os.makedirs(root + "/eval/clips", exist_ok=True)
    speeds = [8.0, 15.0, 25.0, 32.0][:n_clips]
    clips, tracks, grid = [], {}, {"order": [], "windows": {}}
    n_raw = 2 * T - 1
    for c, v_base in enumerate(speeds):
        clip = f"synth{c:02d}"
        t = np.arange(n_raw) * 0.1
        v = v_base + 0.3 * np.sin(0.2 * t + c)
        yawrate = 0.02 * np.sin(0.15 * t + 0.5 * c)
        yaw = np.cumsum(yawrate) * 0.1
        x = np.cumsum(v * np.cos(yaw)) * 0.1
        y = np.cumsum(v * np.sin(yaw)) * 0.1
        tr = np.stack([x, y, yaw, v], 1).astype(np.float32).astype(np.float64)
        pg = tr[0::2]
        assert len(pg) == T
        feats = torch.as_tensor(rng.standard_normal((T, cfg.n_tok, cfg.d_feat)).astype(np.float16))
        a = np.concatenate([[0.0], np.diff(pg[:, 3]) / 0.2]).astype(np.float32)
        torch.save({"pose_grid": torch.as_tensor(pg.astype(np.float32)), "pool4x10": feats, "a": torch.as_tensor(a),
                    "v": torch.as_tensor(pg[:, 3].astype(np.float32))}, f"{root}/eval/clips/{clip}.pt")
        tracks[clip] = torch.as_tensor(tr.astype(np.float32))
        clips.append(clip)
        grid["order"].append(clip)
        grid["windows"][clip] = [10, 15]
    torch.save({"tracks": tracks}, root + "/native_tracks.pt")
    C, n = len(clips), np.full(len(clips), T, np.int64)
    off = np.concatenate([[0], np.cumsum(n)[:-1]])
    N = int(n.sum())
    cons = np.full((N, len(D.CONS_FIELDS)), np.nan, np.float32)
    CI = {f: i for i, f in enumerate(D.CONS_FIELDS)}
    for ci in range(C):
        vv = tracks[clips[ci]].double().numpy()[0::2, 3]
        for j in range(T):
            r = off[ci] + j
            band = vv[j + 10:j + 41]
            if band.size:
                cons[r, CI["v_a_ms"]] = vv[j + 10] if j + 10 < T else np.nan
                cons[r, CI["v_lo_ms"]], cons[r, CI["v_hi_ms"]] = band.min(), band.max()
                cons[r, CI["lon_v_target_ms"]] = band.mean()
            if j + 40 < T:
                cons[r, CI["v_end_ms"]] = vv[j + 40]
    lim = np.zeros((C, 4), np.float32)
    lim[np.arange(C), [0, 1, 2, 3][:C]] = 1.0
    nav = np.zeros((N, 5), np.float32)
    nav[:, 0] = 1.0
    J = {"clip": np.array(clips), "off": off, "n": n, "has": np.ones(N, bool), "now_s": np.zeros(N), "nav": nav,
         "nav_d": np.full(N, np.nan, np.float32), "rc": np.zeros((N, 3, 3), np.float32), "rc_ok": np.zeros((N, 3), bool),
         "goal_y": np.zeros(N, np.uint32), "goal_w": np.zeros(N, np.uint32), "lat_cls": np.zeros(N, np.int16), "lat_allowed": np.ones(N, np.uint8),
         "lon_cls": np.zeros(N, np.int16), "lon_allowed": np.ones(N, np.uint8), "cons": cons, "lead_valid": np.zeros(N, np.int8),
         "lead_gap": np.full(N, np.nan, np.float32), "limit": lim, "limit_kmh": np.array([30, 50, 100, 120][:C], np.int16),
         "limit_ok": np.ones(C, bool), "n_clips_missing_labels": 0}
    D.save_join(J, root + "/join.npz")
    json.dump(grid, open(root + "/grid.json", "w"))
    return {"cache": root, "tracks": root + "/native_tracks.pt", "grid": root + "/grid.json", "join": root + "/join.npz", "synthetic": True}


# ------------------------------------------------------------------------------------------------ in-process rollout (cmd_run's own lines)
def build_model(mod, ck, o_interface=None):
    cfgd = dict(ck["cfg"])
    if o_interface is not None:
        cfgd["o_interface"] = o_interface
    M = mod.M
    model = M.V8FMini(M.V8FMiniConfig(**cfgd), M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    model.load_state_dict(ck["model"])
    return model.eval()


def run_rollout(mod, model, inp, ck, limit, max_windows=8, record=False, t_speed="none", clamp=None, hooks_mod=None, per_call=None):
    """cmd_run's rollout for the MODEL arm (chunk = all windows), with the TickRecorder. Returns (plan0, executed, ticks dict, hooks)."""
    D = mod.D
    tracks = D.load_native_tracks(inp["tracks"])
    J = D.load_join(inp["join"])
    store = D.ClipStore(inp["cache"], "eval", lru=32, grid=ck.get("grid", "pool4x10"), kin_mode="yaw", tracks=tracks)
    wins = D.eval_grid_windows(inp["grid"], J)
    if SEL.get("wins") is not None:
        wins = SEL["wins"]
    elif max_windows and max_windows < len(wins):
        wins = [wins[i] for i in np.linspace(0, len(wins) - 1, max_windows).round().astype(int)]
    cfg = model.cfg
    proxy = mod._OneClipStore()
    ds = D.V8FMiniWindows(proxy, J, [], hist=cfg.hist, hmax=cfg.hmax, max_age_t=cfg.max_age_t, max_age_s=cfg.max_age_s, window_start=cfg.window_start)
    hooks = None
    if hooks_mod is not None and (t_speed != "none" or clamp is not None):
        hooks = hooks_mod.install_ovr(model, t_speed, clamp, record=record)
        hooks_mod.OVR = hooks
    elif hooks_mod is not None:
        hooks_mod.OVR = None
    try:
        mp = mod.model_planner(model, torch.device("cpu"), keep_aux=True, keep_heads=True)
        if per_call is not None:
            inner = mp

            def mp2(batch):
                out = inner(batch)
                per_call(hooks, batch)
                return out
            mp2.keys_read, mp2.aux, mp2.heads = set(), None, None
            planner = _Proxy(inner, mp2)
        else:
            planner = mp
        st = mod.make_states(store, tracks, J, wins, "deadreckon")
        rec = mod.TickRecorder(mp, store, J, heads=True)
        plan0, exe = mod.rollout(planner, st, ds, proxy, m=10, schedule="periodic", scene="logged", limit=limit, device=torch.device("cpu"), hook=rec)
        ticks = {k: np.asarray(v) for k, v in rec.rows.items()}
    finally:
        if hooks_mod is not None:
            hooks_mod.OVR = None
    return plan0, np.asarray(exe), ticks, hooks, wins


class _Proxy:
    """A planner that forwards aux / heads / keys_read of the inner model_planner (rollout reads hasattr(planner, 'keys_read'))."""

    def __init__(self, inner, fn):
        self.inner, self.fn = inner, fn

    def __call__(self, batch):
        return self.fn(batch)

    @property
    def keys_read(self):
        return self.inner.keys_read

    @property
    def aux(self):
        return self.inner.aux

    @property
    def heads(self):
        return self.inner.heads


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------------------------------------ the tests
def test_equality_cli(orig, copy, inp, ckpt, work):
    """Both CLIs, options off, same argv: every array of every output file equal BIT FOR BIT; the header JSON equal up to the out-dir string."""
    outs = {}
    for nm, mod in (("orig", orig), ("copy", copy)):
        od = f"{work}/eq_{nm}"
        if os.path.isdir(od):
            shutil.rmtree(od)
        argv = ["run", "--ckpt", ckpt, "--tag", "EQ", "--tracks", inp["tracks"], "--eval-cache", inp["cache"], "--eval-grid", inp["grid"],
                "--eval-join", inp["join"], "--out-dir", od, "--replan-steps", "10", "--nav", "deadreckon", "--scene", "logged", "--schedule", "periodic",
                "--limit", "causal", "--dump-ticks", od + "/ticks", "--dump-heads", "--device", "cpu", "--max-windows", "8", "--n-boot", "50"]
        rc = mod.main(argv)
        assert rc == 0, rc
        outs[nm] = od
    fo = sorted(os.path.relpath(p, outs["orig"]) for p in glob.glob(outs["orig"] + "/**/*", recursive=True) if os.path.isfile(p))
    fc = sorted(os.path.relpath(p, outs["copy"]) for p in glob.glob(outs["copy"] + "/**/*", recursive=True) if os.path.isfile(p))
    check("EQ-files", fo == fc, f"{len(fo)} files in each out dir, same names = {fo == fc}")
    n_arr, bad = 0, []
    for rel in fo:
        a, b = f"{outs['orig']}/{rel}", f"{outs['copy']}/{rel}"
        if rel.endswith(".npz"):
            za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
            if sorted(za.files) != sorted(zb.files):
                bad.append(rel + ":keys")
                continue
            for k in za.files:
                n_arr += 1
                if k in ("ckpt",):
                    continue
                if not same(za[k], zb[k]):
                    bad.append(f"{rel}:{k}")
        elif rel.endswith(".json"):
            ja = open(a, encoding="utf-8").read().replace(outs["orig"], "<OUT>").replace(outs["orig"].replace("/", "\\\\"), "<OUT>")
            jb = open(b, encoding="utf-8").read().replace(outs["copy"], "<OUT>").replace(outs["copy"].replace("/", "\\\\"), "<OUT>")
            if ja != jb:
                bad.append(rel)
    check("EQ-bitwise", not bad, f"{n_arr} arrays compared across {len(fo)} files, {len(bad)} differ {bad[:5]}")
    z = np.load(glob.glob(outs["copy"] + "/ticks/ticks_EQ.npz")[0])
    return {"n_rows": int(len(z["win"])), "v0_max": float(np.max(z["v0"]))}


def reach_code(copy, ck, inp, limit, o_interface, label, must=True, hooks_mod=None):
    """--t-speed-override v0: the code O receives vs T's own code, per forward call: differing cells, their columns."""
    hooks_mod = hooks_mod or copy
    model = build_model(copy, ck, o_interface)
    idx = sorted(copy.M.CODE_KINDS["speed"])
    tally = {"calls": 0, "cells": 0, "rows": 0, "cols": set(), "nonspeed_cells": 0, "v0_match": True, "o_zero": True}

    def per_call(h, batch):
        own, oc = h.last["own_code"], h.last["o_code"]
        diff = (own != oc)
        tally["calls"] += 1
        tally["rows"] += own.shape[0]
        tally["cells"] += int(diff.sum())
        tally["cols"] |= set(np.nonzero(diff.any(0).numpy())[0].tolist())
        tally["nonspeed_cells"] += int(diff[:, [i for i in range(own.shape[1]) if i not in idx]].sum())
        if o_interface == "full":
            v0 = batch["p10f"][:, -1, 0]
            want = (v0[:, None] - h.mu) / h.sd
            tally["v0_match"] &= bool(torch.equal(oc[:, idx], want.to(oc.dtype)))
        else:
            tally["o_zero"] &= bool((oc == 0).all())
    plan0, exe, ticks, hooks, wins = run_rollout(copy, model, inp, ck, limit, record=True, t_speed="v0", hooks_mod=hooks_mod, per_call=per_call)
    return plan0, exe, ticks, hooks, tally


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="a v8f-mini checkpoint with o_interface full")
    ap.add_argument("--cut-ckpt", default="", help="a cut checkpoint; absent => the full checkpoint's weights in an o_interface=cut config")
    ap.add_argument("--cache", default="")
    ap.add_argument("--tracks", default="")
    ap.add_argument("--limit", default="causal")
    ap.add_argument("--clamp", type=float, default=19.4)
    ap.add_argument("--work", default=HERE + "/work")
    a = ap.parse_args()
    print("orig sha256", sha(ORIG), "== pinned", sha(ORIG) == ORIG_SHA)
    print("copy sha256", sha(COPY))
    assert sha(ORIG) == ORIG_SHA
    os.makedirs(a.work, exist_ok=True)
    orig = load(ORIG, "t1_orig")
    copy = load(COPY, "t1_ovr")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    print("ckpt", a.ckpt, "o_interface", ck["cfg"].get("o_interface"), "kin_mode", ck["cfg"].get("kin_mode"), "step", ck.get("step"))
    cfg = copy.M.V8FMiniConfig(**ck["cfg"])
    if a.cache and a.tracks and os.path.isdir(a.cache + "/eval/clips") and os.path.isfile(a.tracks):
        inp = {"cache": a.cache, "tracks": a.tracks, "grid": EVR + "/eval_grid_windows.json", "join": EVR + "/join_eval141.npz", "synthetic": False}
    else:
        print("REAL eval inputs absent (cache / tracks) -> SYNTHETIC inputs through the same code path")
        inp = build_synth(a.work + "/synth", cfg)
    print("inputs", inp)
    info = {"inputs": inp}

    # ---- 1. Equality, both options off, through both CLIs
    try:
        info["eq"] = test_equality_cli(orig, copy, inp, a.ckpt, a.work)
    except Exception:
        traceback.print_exc()
        check("EQ-run", False, "exception")

    # ---- 1b. Equality in process on the SELECTED windows (fast ones included), options off: orig vs copy, every tick field
    SEL["wins"], info["selection"] = select_windows(copy, inp, vcut=a.clamp)
    try:
        r_o = run_rollout(orig, build_model(orig, ck, None), inp, ck, a.limit)
        r_c = run_rollout(copy, build_model(copy, ck, None), inp, ck, a.limit, hooks_mod=copy)
        diff = [k for k in r_o[2] if not same(r_o[2][k], r_c[2][k])]
        check("EQ-selected-windows", same(r_o[0], r_c[0]) and same(r_o[1], r_c[1]) and not diff,
              f"{len(SEL['wins'])} windows x {len(r_o[2]['win']) // len(SEL['wins'])} ticks: plan0 equal {same(r_o[0], r_c[0])}, executed equal {same(r_o[1], r_c[1])}, "
              f"{len(r_o[2])} tick fields, differing {diff}")
    except Exception:
        traceback.print_exc()
        check("EQ-selected-windows", False, "exception")

    # ---- 2. Reach, --t-speed-override v0 on the FULL model
    idx = sorted(copy.M.CODE_KINDS["speed"])
    print("speed code idx", idx, "cells", [copy.M.CONS_NAMES[i - copy.M.N_GOAL - copy.M.N_LAT - copy.M.N_LON] for i in idx])
    m_off = build_model(copy, ck, "full")
    p0_off, ex_off, tk_off, _, wins = run_rollout(copy, m_off, inp, ck, a.limit, hooks_mod=copy)
    p0_v0, ex_v0, tk_v0, h, tal = reach_code(copy, ck, inp, a.limit, "full", "full")
    nB = tal["rows"]
    check("REACH-full-speedcells", tal["cols"] == set(idx) and tal["nonspeed_cells"] == 0 and tal["cells"] == 5 * nB and tal["v0_match"],
          f"{tal['calls']} forward calls, {nB} rows: {tal['cells']} differing cells (5 x rows = {5 * nB}), columns {sorted(tal['cols'])}, non-speed cells {tal['nonspeed_cells']}, O's cells == standardised v0: {tal['v0_match']}")
    ch_plan = int((np.abs(tk_v0["plan"] - tk_off["plan"]).reshape(len(tk_off["plan"]), -1).max(1) > 0).sum())
    check("REACH-full-plan-moves", ch_plan > 0, f"{ch_plan}/{len(tk_off['plan'])} tick plans differ from options-off; max |d plan| {float(np.abs(tk_v0['plan'] - tk_off['plan']).max()):.4f} m")
    check("REACH-full-T-own-heads-untouched", same(tk_v0["t_cons_pred"][:len(wins)], tk_off["t_cons_pred"][:len(wins)]),
          "tick-0 rows: T's own cons_pred (dumped) bit-identical to options-off (the override acts on the code O reads, not on T's head)")
    info["reach_full"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in tal.items()}

    # gt (ORACLE) on the full model: O's cells == nan_to_num((label - mu) / sd) where a label exists
    m_gt = build_model(copy, ck, "full")
    gt_tally = {"ok": True, "calls": 0}

    def per_gt(hh, batch):
        lab = hh.side["lab_t"]
        want = torch.nan_to_num((lab["cons"][:, hh.ci] - hh.mu) / hh.sd, nan=0.0)
        oc = hh.last["o_code"][:, idx]
        own = hh.last["own_code"][:, idx]
        exp = torch.where(lab["has"].bool()[:, None], want, own)
        gt_tally["ok"] &= bool(torch.equal(oc, exp.to(oc.dtype)))
        gt_tally["calls"] += 1
    _, _, _, hg, _ = run_rollout(copy, m_gt, inp, ck, a.limit, record=True, t_speed="gt", hooks_mod=copy, per_call=per_gt)
    check("REACH-full-gt-oracle", gt_tally["ok"], f"{gt_tally['calls']} calls; stats {hg.stats}")

    # ---- 3. Reach under CUT: the option provably changes nothing
    if a.cut_ckpt:
        ckc = torch.load(a.cut_ckpt, map_location="cpu", weights_only=False)
        cut_src = a.cut_ckpt
    else:
        ckc, cut_src = ck, "full checkpoint's weights in an o_interface=cut config"
    m_coff = build_model(copy, ckc, "cut")
    p0_c, ex_c, tk_c, _, _ = run_rollout(copy, m_coff, inp, ckc, a.limit, hooks_mod=copy)
    p0_cv, ex_cv, tk_cv, hc, talc = reach_code(copy, ckc, inp, a.limit, "cut", "cut")
    keys_eq = [k for k in tk_c if not same(tk_c[k], tk_cv[k])]
    check("REACH-cut-identical", same(p0_c, p0_cv) and same(ex_c, ex_cv) and not keys_eq and talc["o_zero"],
          f"[{cut_src}] plan0 equal {same(p0_c, p0_cv)}, executed equal {same(ex_c, ex_cv)}, tick fields differing {keys_eq}; O's code all zeros {talc['o_zero']}; "
          f"override reached T's code in {hc.stats['code_overrides']} calls ({talc['cells']} cells of the offered code differ) and was zeroed by the cut")

    # ---- 4. Reach of --o-speed-feat-clamp
    m_cl = build_model(copy, ck, "full")
    p0_cl, ex_cl, tk_cl, hcl, _ = run_rollout(copy, m_cl, inp, ck, a.limit, record=False, clamp=a.clamp, hooks_mod=copy)
    nW = len(wins)
    vmax = np.full(nW, -np.inf)
    for w, v in zip(tk_off["win"], tk_off["v0"]):
        vmax[w] = max(vmax[w], v)
    slow, fast = np.nonzero(vmax <= a.clamp)[0], np.nonzero(vmax > a.clamp)[0]
    def win_equal(w):
        r = tk_off["win"] == w
        return same(ex_off[w], ex_cl[w]) and same(tk_off["plan"][r], tk_cl["plan"][r]) and same(tk_off["tau"][r], tk_cl["tau"][r])
    slow_eq = [int(w) for w in slow if win_equal(w)]
    fast_ch = [int(w) for w in fast if not win_equal(w)]
    check("REACH-clamp-slow-identical", len(slow) > 0 and len(slow_eq) == len(slow),
          f"{len(slow_eq)}/{len(slow)} windows with max NOW speed over all ticks <= {a.clamp} m/s bit-identical (plan, tau, executed); their max speeds {np.round(vmax[slow], 2).tolist()}")
    check("REACH-clamp-fast-changes", len(fast_ch) >= 1,
          f"{len(fast_ch)}/{len(fast)} faster windows changed; their max speeds {np.round(vmax[fast], 2).tolist()}; clamp stats {hcl.stats}")
    r0 = tk_off["tick"] == 0
    check("REACH-clamp-prior-untouched", same(tk_off["P"][r0], tk_cl["P"][r0]), "tick 0: P10 prior bit-identical for every window (the prior reads the unclamped speed)")
    if len(fast):
        r = (tk_off["win"] == fast[-1]) & r0
        info["clamp_fast_tick0_dplan_m"] = float(np.abs(tk_off["plan"][r] - tk_cl["plan"][r]).max())

    # ---- 5. Mutation: delete the line that writes the override -> REACH must go RED
    src = open(COPY, encoding="utf-8").read()
    for tag, line_pat in (("t-speed", "# a196 OVR-WRITE"), ("clamp", "self.model._ego = self._ego_clamped")):
        lines = src.split("\n")
        hit = [i for i, l in enumerate(lines) if line_pat in l]
        assert len(hit) == 1, (tag, hit)
        mut = "\n".join(l for i, l in enumerate(lines) if i != hit[0])
        if tag == "clamp":
            assert mut.count("        try:\n            return self._ro(self.model, b, adapt, last_o, ck_o, ck_ok, code)\n        finally:\n            del self.model._ego\n") == 1
            mut = mut.replace("        try:\n            return self._ro(self.model, b, adapt, last_o, ck_o, ck_ok, code)\n        finally:\n            del self.model._ego\n",
                              "        return self._ro(self.model, b, adapt, last_o, ck_o, ck_ok, code)\n", 1)
        os.makedirs(a.work + "/mut", exist_ok=True)
        mp = f"{a.work}/mut/v8f_t1_eval_ovr_mut_{tag}.py"
        open(mp, "w", encoding="utf-8").write(mut)
        mm = load(mp, f"t1_mut_{tag}")
        if tag == "t-speed":
            _, _, _, _, talm = reach_code(mm, ck, inp, a.limit, "full", "full-mut", hooks_mod=mm)
            ok = talm["cols"] == set(idx) and talm["nonspeed_cells"] == 0 and talm["cells"] == 5 * talm["rows"] and talm["v0_match"]
            check("MUT-t-speed-REACH", ok, f"line '{lines[hit[0]].strip()[:70]}' deleted: {talm['cells']} differing cells, v0 match {talm['v0_match']}", must=False)
        else:
            mcl = build_model(mm, ck, "full")
            _, ex_m, tk_m, _, _ = run_rollout(mm, mcl, inp, ck, a.limit, clamp=a.clamp, hooks_mod=mm)
            fch = [int(w) for w in fast if not (same(ex_off[w], ex_m[w]) and same(tk_off["plan"][tk_off["win"] == w], tk_m["plan"][tk_m["win"] == w]))]
            check("MUT-clamp-REACH", len(fch) >= 1, f"line '{lines[hit[0]].strip()}' deleted: {len(fch)}/{len(fast)} faster windows changed", must=False)

    json.dump(info, open(a.work + "/test_info.json", "w"), indent=1, default=str)
    bad = [r for r in RESULTS if r[2] and not r[1]]
    red_ok = [r for r in RESULTS if not r[2] and not r[1]]
    nred = sum(1 for r in RESULTS if not r[2])
    print(f"SUMMARY: {sum(1 for r in RESULTS if r[2] and r[1])}/{sum(1 for r in RESULTS if r[2])} must-pass checks PASS; mutations RED {len(red_ok)}/{nred}")
    return 1 if (bad or len(red_ok) != nred) else 0


if __name__ == "__main__":
    sys.exit(main())
