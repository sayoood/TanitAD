#!/usr/bin/env python3
"""dump_a191.py -- card ADD191 (WMHEAD), ON BOX 2, CPU only, no training, no label in any feature. One feature npz per checkpoint (FEAT_<arm>.npz) on the 2,399 eval-141 windows.

  python -I dump_a191.py --arm RH_s0 --out DIR [--every N] [--f0-only] [--threads 4]
  python -I dump_a191.py --selftest --arm RH_s0 --out DIR            # no-future-frame test, logged-trajectory-in -> logged-act-out test, SELFTEST_A191.json

Per window (the tick = the window's step t0, logged state, held ages 0 / 0, `--limit causal` = the settings of the banked family runs; the tool of the T1-kin read is imported, not copied):
  plan  = forward_infer(...)["traj30"]                            (the very call of the evaluator)
  trunk = O's trunk state = the input of head_o in that call, taken with a forward hook (the tree is not edited)
  ego   = speed, acceleration, yaw rate over frames t0-10 .. t0     nav = the nav row of the tick
  L1, L2, L3 = the encoded states at the tick (z1 of the tick frame, the two level encoders)
  I1, I2, I3 = the imagined states: the world model rolled under the PLAN as action sequence (L1 after 2 s, L2 after 6 s, L3 after 12 s, the plan held at its last action after 6 s)
The plan's action sequence = the executor of the T1-kin tool (`WindowState.commit_plan`, perfect tracking) writes the plan as a pose track and `ego_channels_from_poses` (the ONE spelling the training batch's
`act` uses) gives acceleration and yaw rate per transition; transition t0 uses the logged channels of the tick. The rollout feeds the WM only the tick's state (a placeholder repeats it for the future frames:
`HJEPAStack.encode` reads the actions only to build the macro-action embeddings). Never imports a frame after t0."""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
B2 = os.environ.get("A191_B2", "D:/tanitad")
TREE = os.environ.get("A191_TREE", B2 + "/rhacc10k/tree")
CACHE = os.environ.get("A191_CACHE", B2 + "/cache")
PINS = os.environ.get("A191_PINS", B2 + "/rhacc10k/pins")
TRACKS = os.environ.get("A191_TRACKS", B2 + "/cache/native_tracks.pt")
for p in (TREE + "/stack/scripts", TREE + "/stack", TREE + "/taniteval"):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import torch
import feat_a191 as FT

ARMS = {"RH_s0": (B2 + "/rhacc10k/inputs/RH_s0/ckpt_last.pt", "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"),
        "RH_s1": (B2 + "/rhacc10k/inputs/RH_s1/ckpt_last.pt", "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9"),
        "C0R1Bb_s0": (B2 + "/a188/run_a188/runs/C0R1Bb_s0/train/ckpt_last.pt", "3ffeb7ceb99bc4e776aba6913e969727b724ff46fee0e113f04803976a3e5d6b"),
        "C0R0Bb_s0": (B2 + "/a185b2/run_a185b2/runs/C0R0Bb_s0/train/ckpt_last.pt", "191d85e2656234b9d6566d4e7460b079955ebd567ec9a2f5dff15ec106c55e01")}
LIMIT = "causal"
M_STEPS = 30                 # the plan is executed in full to write its action sequence


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_model(arm):
    from tanitad.models import v8f_mini as M
    path, want = ARMS[arm]
    got = sha256_file(path)
    if got != want:
        raise RuntimeError(f"{arm}: checkpoint sha256 {got} != pin {want}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    if cfg.kin_mode != "yaw":
        raise RuntimeError("kin_mode is not yaw")
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    if m.wm is None or int(cfg.wm_k) != 1:
        raise RuntimeError(f"{arm}: needs a world model with wm_k = 1 (wm {cfg.wm}, wm_k {cfg.wm_k})")
    return m, cfg, got, ck.get("grid", "pool4x10")


class Ctx:
    """Everything one pass needs: tool modules, store, join, dataset proxy."""

    def __init__(self, cfg, grid, tracks=None, J=None, store=None):
        import v8f_t1_eval as T1
        from tanitad.data import v8f_mini_data as D
        self.T1, self.D = T1, D
        self.tracks = tracks if tracks is not None else D.load_native_tracks(TRACKS)
        self.J = J if J is not None else D.load_join(PINS + "/join_eval141.npz")
        self.store = store if store is not None else D.ClipStore(CACHE, "eval", lru=32, grid=grid, kin_mode="yaw", tracks=self.tracks)
        self.proxy = T1._OneClipStore()
        self.ds = D.V8FMiniWindows(self.proxy, self.J, [], hist=cfg.hist, hmax=cfg.hmax, max_age_t=cfg.max_age_t, max_age_s=cfg.max_age_s, window_start=cfg.window_start)
        self.wins = D.eval_grid_windows(PINS + "/eval_grid_windows.json", self.J)


def action_sequence(st, t0, n=M_STEPS):
    """[n, 2] raw actions of the transitions t0 .. t0+n-1 after `st.commit_plan(plan, n)`, by the TRAINING BATCH's spelling (MEASURED on the eval cache, 6 clips: max |diff| 0): the acceleration of transition j is the
    FORWARD difference of the cache speed, a[j] = (v[j+1] - v[j]) / 0.2 (here on the executed track, frames 2j and 2j+2), and the yaw rate of transition j is the measured yaw rate at frame j (`ego_channels_from_poses`,
    one-frame backward difference, the executor's `ch1`). Transition t0 is therefore a PLAN transition for the acceleration (the speed at t0+1 is the plan's) and logged for the yaw rate (frame t0)."""
    j = np.arange(t0, t0 + n)
    a = (st.track[2 * j + 2, 3] - st.track[2 * j, 3]) / 0.2
    om = np.nan_to_num(np.asarray(st.d["ch1"][t0:t0 + n], np.float64))
    return np.stack([a, om], 1)


@torch.no_grad()
def imagine(model, z1, acts_raw, ks):
    """z1 [B, D] (the tick state), acts_raw [B, 60, 2]. Returns ({'L2', 'L3'}, {'I1', 'I2', 'I3'}): the encoded states of levels 2 and 3 at the tick, and the states after the rollout under the plan's actions."""
    wm = model.wm; st = wm.stack
    a_sc = wm.scale_actions(acts_raw)
    zseq = z1[:, None, :].expand(-1, acts_raw.shape[1] + 1, -1).contiguous()          # placeholder: only the tick state is read below
    enc = st.encode(zseq, a_sc)
    out = {}
    out["I1"] = st.rollout(1, z1, a_sc[:, :ks[1]], context=1)[:, ks[1] - 1]
    for lv in (2, 3):
        acts = enc.act[lv - 1][:, :ks[lv]]
        if acts.shape[1] < ks[lv]:
            raise RuntimeError(f"level {lv} holds {acts.shape[1]} macro-actions, needs {ks[lv]}")
        out[f"I{lv}"] = st.rollout(lv, enc.z[lv - 1][:, 0], acts, context=1)[:, ks[lv] - 1]
    return {"L2": enc.z[1][:, 0], "L3": enc.z[2][:, 0]}, out


def cum_strides(model):
    st = model.wm.stack
    s2, s3 = int(st.cfg[1].stride), int(st.cfg[2].stride)
    return (1, s2, s2 * s3)


@torch.no_grad()
def batch_features(model, cfg, ctx, chunk, limit=LIMIT, f0_only=False, states=None, keep_states=False):
    """Features of a list of windows [(ci, t0, _, _)] (one tick, held ages 0 / 0, logged state). Returns a dict of numpy arrays."""
    T1, D = ctx.T1, ctx.D
    cap = {}
    hk = model.head_o.register_forward_pre_hook(lambda mod, args: cap.__setitem__("h", args[0].detach().float().cpu().numpy()))
    try:
        states = states or T1.make_states(ctx.store, ctx.tracks, ctx.J, chunk, "deadreckon")
        items = [T1.build_item(ctx.ds, ctx.proxy, st, 0, 0, 0, "logged", limit, None) for st in states]
        full = D.collate(items)
        batch = {k: full[k] for k in T1.MODEL_KEYS}
        out = model.forward_infer(batch)
    finally:
        hk.remove()
    plan = out["traj30"].double().numpy()
    res = {"plan": plan, "trunk": cap["h"], "gt": np.stack([T1.gt_in_frame(ctx.store.get(str(ctx.J["clip"][st.ci]))["pose"], np.array(st.d["pose"][st.t0], np.float64), st.t0)[0] for st in states]),
           "ego": np.stack([FT.ego_history(st.d["v"], st.d["a"], st.d["ch1"], st.t0) for st in states]),
           "nav": np.stack([np.nan_to_num(np.asarray(st.nav[st.t0], np.float64)) for st in states]),
           "ci": np.array([st.ci for st in states]), "t0": np.array([st.t0 for st in states])}
    z1 = model.wm.z1(out["adapt"])[:, -1]
    res["L1"] = z1.numpy()
    acts = None
    if not f0_only:
        for st, pl in zip(states, plan):
            st.commit_plan(pl, M_STEPS)
        acts = np.stack([FT.hold_actions(action_sequence(st, st.t0)) for st in states])
        if not np.isfinite(acts).all():
            raise RuntimeError("a non-finite action in the plan-derived sequence")
        enc, im = imagine(model, z1, torch.as_tensor(acts, dtype=torch.float32), FT.horizon_steps(cum_strides(model)))
        res["L2"], res["L3"] = enc["L2"].numpy(), enc["L3"].numpy()
        res.update({k: v.numpy() for k, v in im.items()})
        res["acts"] = acts.astype(np.float32)
    if keep_states:
        res["_states"] = states
    return res


def check_act_spelling(ctx, n_clips=4):
    """Does the forward speed difference reproduce the cache's `a` on LOGGED rows, and `ego_channels_from_poses` its yaw rate? Returns the worst absolute errors over the first n_clips clips of the grid."""
    errs = {"a_forward_diff": 0.0, "ch1": 0.0}
    seen = []
    for ci, t0, _, _ in ctx.wins:
        if ci in seen:
            continue
        seen.append(ci)
        clip = str(ctx.J["clip"][ci]); base = ctx.store.get(clip); tr = ctx.tracks[clip]
        _, om = ctx.D.yaw_kin_from_track(tr)
        j = np.arange(12, len(base["a"]) - 2)
        a_cache = np.nan_to_num(np.asarray(base["a"], np.float64))[j]
        errs["a_forward_diff"] = max(errs["a_forward_diff"], float(np.nanmax(np.abs((tr[2 * j + 2, 3] - tr[2 * j, 3]) / 0.2 - a_cache))))
        errs["ch1"] = max(errs["ch1"], float(np.nanmax(np.abs(np.asarray(base["ch1"], np.float64)[j] - om[j]))))
        if len(seen) >= n_clips:
            break
    return errs


# ------------------------------------------------------------------------------------------------ the run
def subset(wins, J, every):
    if every <= 1:
        return list(wins)
    cis = sorted({w[0] for w in wins})[::every]
    keep = set(cis)
    return [w for w in wins if w[0] in keep]


def run(arm, out, every=1, f0_only=False, threads=4, batch=16, log=print):
    torch.set_num_threads(threads)
    model, cfg, sha, grid = load_model(arm)
    ctx = Ctx(cfg, grid)
    errs = check_act_spelling(ctx) if not f0_only else {}
    log(f"[{arm}] action spelling check (cache vs the executor's channels): {errs}")
    allw = ctx.wins
    wins = subset(allw, ctx.J, every)
    win_index = {(w[0], w[1]): i for i, w in enumerate(allw)}
    acc, t0 = {}, time.time()
    for b0 in range(0, len(wins), batch):
        r = batch_features(model, cfg, ctx, wins[b0:b0 + batch], f0_only=f0_only)
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
        if (b0 // batch) % 10 == 0:
            log(f"[{arm}] {b0 + len(wins[b0:b0 + batch])}/{len(wins)} {time.time() - t0:.0f}s")
    d = {k: np.concatenate(v) for k, v in acc.items()}
    join_ci = d["ci"].copy()
    uniq = sorted(set(join_ci.tolist()))
    pos = {c: i for i, c in enumerate(uniq)}
    d["join_ci"] = join_ci.astype(np.int32)
    d["ci"] = np.array([pos[c] for c in join_ci], np.int32)
    d["clips"] = np.array([str(ctx.J["clip"][c]) for c in uniq])
    d["win"] = np.array([win_index[(int(c), int(t))] for c, t in zip(join_ci, d["t0"])], np.int32)
    d["ckpt_sha256"] = np.array(sha)
    d["act_spelling_errors"] = np.array(json.dumps(errs))
    d["cum_stride"] = np.array(cum_strides(model))
    d["tool_sha256"] = np.array(sha256_file(os.path.abspath(__file__)))
    d["limit_mode"] = np.array(LIMIT)
    os.makedirs(out, exist_ok=True)
    path = f"{out}/FEAT_{arm}.npz"
    np.savez(path + ".part.npz", **d)
    os.replace(path + ".part.npz", path)
    log(f"[{arm}] wrote {path} windows {len(wins)} clips {len(uniq)} {time.time() - t0:.0f}s")
    return path


# ------------------------------------------------------------------------------------------------ the self-tests (controls 4b)
def _future_scramble(ctx, picks, rng):
    """Copies of the store, the tracks and the join in which EVERYTHING after each picked window's step t0 is replaced (features, poses, speeds, accelerations, yaw rates, gt, nav, lead gap) and the clip's speed-limit
    bucket is rolled. Returns (store, tracks, J)."""
    D = ctx.D

    class PStore:
        def __init__(self):
            self.dir, self._c = ctx.store.dir, {}

        def get(self, clip):
            if clip in self._c:
                return self._c[clip]
            base = ctx.store.get(clip)
            t0 = picks[clip]
            d = dict(base)
            for k, v in base.items():
                if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(base["pose"]) and k not in ("feats",):
                    w = np.array(v, copy=True)
                    if w.dtype.kind == "f":
                        w[t0 + 1:] = rng.normal(size=w[t0 + 1:].shape) * 50.0
                    d[k] = w
            f = np.array(base["feats"], copy=True)
            f[t0 + 1:] = rng.normal(size=f[t0 + 1:].shape).astype(f.dtype) * 5
            d["feats"] = f
            self._c[clip] = d
            return d
    tr = {c: np.array(t, copy=True) for c, t in ctx.tracks.items()}
    for c, t0 in picks.items():
        tr[c][2 * t0 + 1:] = rng.normal(size=tr[c][2 * t0 + 1:].shape) * 50.0
    J = dict(ctx.J)
    for k in ("nav", "lead_gap"):
        J[k] = np.array(ctx.J[k], copy=True)
    J["limit"] = np.roll(np.array(ctx.J["limit"], copy=True), 1, axis=-1)
    for c, t0 in picks.items():
        ci = int(np.where(ctx.J["clip"] == c)[0][0]); o, n = int(ctx.J["off"][ci]), int(ctx.J["n"][ci])
        J["nav"][o + t0 + 1:o + n] = rng.normal(size=J["nav"][o + t0 + 1:o + n].shape) * 10.0
        J["lead_gap"][o + t0 + 1:o + n] = rng.normal(size=J["lead_gap"][o + t0 + 1:o + n].shape) * 10.0
    return PStore(), tr, J


def selftest(arm, out, threads=4, log=print):
    """(1) NO FUTURE FRAME: for three windows, the features equal bit for bit when everything after t0 of their clip is replaced; the targets change (the test is live); with the speed-limit bucket LOGGED
    (not causal) the same replacement moves the trunk (the negative control: the test can fail). (2) LOGGED TRAJECTORY IN -> LOGGED ACT OUT: the executor given the logged track reproduces the cache's
    acceleration and yaw rate on the steps after t0. Writes SELFTEST_A191.json."""
    torch.set_num_threads(threads)
    model, cfg, sha, grid = load_model(arm)
    ctx = Ctx(cfg, grid)
    errs = check_act_spelling(ctx)
    rng = np.random.default_rng(0)
    chosen, seen = [], set()
    for w in ctx.wins[len(ctx.wins) // 3:]:
        if w[0] not in seen:
            seen.add(w[0]); chosen.append(w)
        if len(chosen) == 3:
            break
    picks = {str(ctx.J["clip"][w[0]]): w[1] for w in chosen}
    ref = [batch_features(model, cfg, ctx, [w]) for w in chosen]
    store2, tr2, J2 = _future_scramble(ctx, picks, rng)
    ctx2 = Ctx(cfg, grid, tracks=tr2, J=J2, store=store2)
    new = [batch_features(model, cfg, ctx2, [w]) for w in chosen]
    feat_keys = ("plan", "trunk", "ego", "nav", "L1", "L2", "L3", "I1", "I2", "I3", "acts")
    equal = {k: all(np.array_equal(a[k], b[k]) for a, b in zip(ref, new)) for k in feat_keys}
    targets_move = all(not np.allclose(a["gt"], b["gt"]) for a, b in zip(ref, new))
    neg = [batch_features(model, cfg, ctx, [w], limit="logged") for w in chosen]
    neg2 = [batch_features(model, cfg, ctx2, [w], limit="logged") for w in chosen]
    neg_moves = any(not np.array_equal(a["trunk"], b["trunk"]) for a, b in zip(neg, neg2))
    # (2) act test on the logged track
    act = {"spelling": "a[j] = (v[j+1] - v[j]) / 0.2 forward; yaw rate = measured at frame j", "cache_vs_track_errors_over_clips": errs, "windows": []}
    worst_a = worst_om = 0.0
    for w in chosen:
        ci, t0 = w[0], w[1]; clip = str(ctx.J["clip"][ci])
        st = ctx.T1.make_states(ctx.store, ctx.tracks, ctx.J, [w], "deadreckon")[0]
        base = ctx.store.get(clip)
        st.commit_logged(ctx.tracks[clip], M_STEPS)
        seq = action_sequence(st, t0)
        j = np.arange(t0, t0 + M_STEPS)
        a_log = np.nan_to_num(np.asarray(base["a"], np.float64))[j]; om_log = np.asarray(base["ch1"], np.float64)[j]
        ea = float(np.abs(seq[:, 0] - a_log).max()); eo = float(np.abs(seq[:, 1] - om_log).max())
        st2 = ctx.T1.make_states(ctx.store, ctx.tracks, ctx.J, [w], "deadreckon")[0]
        gt_plan = np.asarray(base["gt"][t0], np.float64)
        st2.commit_plan(gt_plan, M_STEPS)                                  # info only: the plan := the logged future positions at the 0.2 s knots (what the plan route adds: knot smoothing)
        seq2 = action_sequence(st2, t0)
        act["windows"].append({"clip": clip, "t0": int(t0), "logged_track_max_abs_a": ea, "logged_track_max_abs_yaw": eo,
                               "logged_future_as_plan_max_abs_a": float(np.abs(seq2[:, 0] - a_log).max()), "logged_future_as_plan_max_abs_yaw": float(np.abs(seq2[:, 1] - om_log).max()),
                               "logged_future_as_plan_rms_a": float(np.sqrt(np.mean((seq2[:, 0] - a_log) ** 2))), "logged_future_as_plan_rms_yaw": float(np.sqrt(np.mean((seq2[:, 1] - om_log) ** 2)))})
        worst_a, worst_om = max(worst_a, ea), max(worst_om, eo)
    res = {"arm": arm, "ckpt_sha256": sha, "windows": [[int(w[0]), int(w[1])] for w in chosen], "features_equal_when_future_replaced": equal, "targets_move": bool(targets_move),
           "negative_control_trunk_moves_with_logged_limit": bool(neg_moves), "no_future_PASS": bool(all(equal.values()) and targets_move and neg_moves), "act": act,
           "act_tol": 1e-4, "act_PASS": bool(worst_a <= 1e-4 and worst_om <= 1e-4), "tool_sha256": sha256_file(os.path.abspath(__file__))}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/SELFTEST_A191.json", "w"), indent=1)
    log("selftest", json.dumps({k: res[k] for k in ("no_future_PASS", "act_PASS", "features_equal_when_future_replaced", "targets_move", "negative_control_trunk_moves_with_logged_limit")}))
    return 0 if res["no_future_PASS"] and res["act_PASS"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS)); ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1); ap.add_argument("--f0-only", action="store_true"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest(a.arm, a.out, a.threads)
    run(a.arm, a.out, a.every, a.f0_only, a.threads, a.batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
