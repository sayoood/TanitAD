"""Unit tests for ENS-SCORE (PREREG_ENSSCORE.md section 6, "pre-run unit tests"). Run in the SEAM's venv (driverl-eval: torch + the DriveRL
nuplan fork), CPU only, under pytest or directly:

    ENS_PKG=<PK of the tip export> CUDA_VISIBLE_DEVICES=-1 python test_ens_score.py

aggregate-on-probabilities identity, self-ensemble identity, the member term reaches the pick (the MUTATION target), RED, completeness and
shapes, member-config refusal, the patched infer end to end (the seam's caller path: captured inputs incl. kwargs, the member's own forward,
submitted = the primary's planned proposal), the member's own ego-yaw shim, and the controls' independent numpy recompute."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.environ.get("ENS_PKG", "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan")
sys.path.insert(0, os.path.join(PKG, "refe"))
sys.path.insert(0, HERE)
import ens_lib as EL  # noqa: E402

TINY = dict(backbone="vits16", width=32, depth=1, heads=2, img_h=32, img_w=32, n_cameras=1, cameras=("CAM_F0",), dec_depth=1,
            n_proposals=64, horizon_steps=20, reg_heads=2, n_registers=2, lora_rank=2)
TOK = "00000000000000aa"


def _tiny(seed=3):
    import torch
    from model import REFe, REFeConfig
    torch.manual_seed(seed)
    m = REFe(REFeConfig(**TINY)).eval()
    with torch.no_grad():                       # move every tensor off its init so the heads are not degenerate
        g = torch.Generator().manual_seed(seed + 2)
        for p in m.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    cap = {}
    m.score_dec[0].register_forward_pre_hook(lambda mod, args: cap.__setitem__("sctx", args[1]))
    return m, cap


def _inputs(m, seed=9):
    import torch
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(1, 1, 3, 32, 32, generator=g)
    ego = torch.randn(1, m.cfg.ego_dim, generator=g)
    ego[:, 4] = 0.0                              # the yaw slot arrives empty (the shim fills it)
    if getattr(m.cfg, "nav_mode", "goal") == "command":
        goal = torch.zeros(1, m.cfg.n_commands)
        goal[0, seed % m.cfg.n_commands] = 1.0
    else:
        goal = torch.randn(1, 2 * m.cfg.n_goal_points, generator=g)
    return img, ego, goal


def _stub_planner(model):
    import planner as PL
    st = types.SimpleNamespace(model=model, cfg=model.cfg, rule="navsim_v1", V1_W=PL.REFePlanner.V1_W, PDM_W=PL.REFePlanner.PDM_W, select="best",
                               repair_last_heading=True, per_sample_calib=False, trained=True)
    st.aggregate = types.MethodType(PL.REFePlanner.aggregate, st)
    st.executed = types.MethodType(PL.REFePlanner.executed, st)
    st._pick = types.MethodType(PL.REFePlanner._pick, st)
    return st


def _seam():
    sys.path.insert(0, os.path.join(PKG, "eval"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("seam_t", os.path.join(PKG, "eval", "refe_navtest_seam.py"))
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    return s


def _ctrl():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ens_ctrl_t", os.path.join(HERE, "ens_ctrl.py"))
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    return c


def _np_ens_pick(s_a, s_b, margin=False):
    """The independent numpy recompute of the pre-registered rule; with margin=True also the top-2 gap (near-ties are not compared)."""
    c = _ctrl()
    sa, sb = s_a.float().numpy(), s_b.float().numpy()
    ag = c.agg_np((c.sig(sa) + c.sig(sb)) / np.float32(2.0))
    k = int(ag.argmax())
    if not margin:
        return k
    top = np.sort(ag.astype(np.float64))[-2:]
    return k, float(top[1] - top[0])


# ------------------------------------------------------------------ the combination
def test_aggregate_p_is_the_planners_aggregate_bitwise():
    import torch
    pl = _stub_planner(_tiny()[0])
    g = torch.Generator().manual_seed(1)
    for scale in (0.5, 3.0, 20.0, 120.0):                     # incl. saturating logits (sigmoid -> 0 / subnormal / 1)
        s = scale * torch.randn(64, 6, generator=g)
        a1 = pl.aggregate(s.unsqueeze(0))[0]
        a2 = EL.aggregate_p(pl, s.sigmoid())
        assert torch.equal(a1, a2), float((a1 - a2).abs().max())
        assert EL.pick_p(pl, s.sigmoid()) == EL.pick_logits(pl, s) == pl._pick(s.unsqueeze(0))


def test_self_ensemble_is_bitwise_the_member():
    import torch
    pl = _stub_planner(_tiny()[0])
    g = torch.Generator().manual_seed(2)
    for scale in (1.0, 40.0, 150.0):
        p = (scale * torch.randn(64, 6, generator=g)).sigmoid()
        assert torch.equal(EL.ens_probs(p, p), p)
        assert torch.equal(EL.aggregate_p(pl, EL.ens_probs(p, p)), EL.aggregate_p(pl, p))


def test_member_term_reaches_the_pick():
    """The MUTATION target: with the member term removed from ens_probs, k_ens == the primary-alone pick on every draw and != the numpy
    recompute of (pA + pB) / 2, so this test must go RED."""
    import torch
    ma, ca = _tiny(3)
    mb, cb = _tiny(11)
    pa, pb = _stub_planner(ma), _stub_planner(mb)
    differs, n, checked = 0, 16, 0
    for i in range(n):
        x = _inputs(ma, seed=100 + i)
        with torch.no_grad():
            ta, sca = ma(*x)
            tb, scb = mb(*x)
        rec = EL.ens_step(pa, pb, ta[0], sca[0], pa._pick(sca), ca["sctx"], tb[0], scb[0], pb._pick(scb), cb["sctx"], _seam().to_navsim)
        k_np, gap = _np_ens_pick(torch.from_numpy(rec["s_a"]), torch.from_numpy(rec["s_b"]), margin=True)
        if gap > 1e-5:
            checked += 1
            assert rec["k_ens"] == k_np, (i, rec["k_ens"], k_np, gap)
        assert rec["k_id"] == rec["k_ship"] and rec["k_b_own_id"] == rec["k_b_own"], i
        assert rec["id_maxdiff_a"] == 0.0 and rec["id_maxdiff_b"] == 0.0, (rec["id_maxdiff_a"], rec["id_maxdiff_b"])
        assert not np.array_equal(rec["s_a"], rec["s_b"])
        differs += int(rec["k_ens"] != rec["k_a_only"])
    assert checked >= n // 2, f"only {checked}/{n} draws had a top-2 gap > 1e-5"
    assert differs >= 1, f"the ensemble never moved the pick away from the primary alone in {n} draws"


def test_red_misalignment_changes_the_pick():
    import torch
    ma, ca = _tiny(3)
    mb, cb = _tiny(11)
    pa, pb = _stub_planner(ma), _stub_planner(mb)
    moved = 0
    for i in range(16):
        x = _inputs(ma, seed=200 + i)
        with torch.no_grad():
            ta, sca = ma(*x)
            tb, scb = mb(*x)
        rec = EL.ens_step(pa, pb, ta[0], sca[0], pa._pick(sca), ca["sctx"], tb[0], scb[0], pb._pick(scb), cb["sctx"], _seam().to_navsim)
        moved += int(rec["k_red"] != rec["k_ens"])
    assert moved >= 1


def test_completeness_shapes_and_member_config_refused():
    import torch
    for bad in (torch.zeros(63, 20, 3), torch.zeros(64, 19, 3), torch.zeros(1, 64, 20, 3)):
        try:
            EL.check_set(bad)
        except ValueError as e:
            assert "COMPLETE" in str(e)
        else:
            raise AssertionError(f"set {tuple(bad.shape)} was not refused")
    try:
        EL.check_scores(torch.zeros(64, 7), "x")
    except ValueError:
        pass
    else:
        raise AssertionError("a 7-output scorer was not refused")
    pa, pb = _stub_planner(_tiny(3)[0]), _stub_planner(_tiny(11)[0])
    EL.check_members(pa, pb)                                   # same recipe, different weights: admitted
    import dataclasses
    pb.cfg = dataclasses.replace(pb.cfg, dec_depth=2)
    for mut in ("cfg", "rule"):
        q = _stub_planner(_tiny(11)[0])
        if mut == "cfg":
            q.cfg = pb.cfg
        else:
            q.rule = "v2_shape"
        try:
            EL.check_members(pa, q)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a member differing in {mut} was not refused")


# ------------------------------------------------------------------ the seam's caller path
def _fake_planner_class(seeds: dict):
    import torch
    import planner as PL

    class FakePlanner:
        V1_W, PDM_W = PL.REFePlanner.V1_W, PL.REFePlanner.PDM_W
        aggregate = PL.REFePlanner.aggregate
        executed = PL.REFePlanner.executed
        _pick = PL.REFePlanner._pick

        def __init__(self, checkpoint=None, device="cpu", rule="navsim_v1", select="best"):
            self.model = _tiny(seeds[checkpoint])[0]
            self.cfg, self.device, self.rule, self.select = self.model.cfg, device, rule, select
            self.repair_last_heading, self.per_sample_calib, self.trained = True, False, True
            self._scenario = types.SimpleNamespace(_initial_lidar_token=TOK)
            self.seen = []

        def infer(self, ego, img):
            x = img
            with torch.no_grad():
                t, score = self.model(x[0], x[1], x[2], calib=None)      # the calib KWARG, as REFePlanner.infer passes it
            v, sc = t[0], score[0]
            self.seen.append((v, sc))
            return v, sc, self._pick(score)

    return FakePlanner


def _run_patched(yaw: bool):
    import torch
    import ens_select as ES
    import ego_yaw as EYR
    FP = _fake_planner_class({"A": 3, "B": 11})
    fake_pl = types.SimpleNamespace(REFePlanner=FP)
    tdir = tempfile.mkdtemp(prefix="ens_t_", dir=os.environ.get("TMP"))
    tpath = os.path.join(tdir, "yaw.bin")
    with open(tpath, "wb") as f:
        f.write(b"fake yaw table for the unit test")
    tsha = hashlib.sha256(open(tpath, "rb").read()).hexdigest()
    table = {TOK: 0.125}
    shim_b_box = {}

    def from_ck(ck, tp, allow_incoming=False, meta=None):
        if not yaw:
            return None
        s = EYR.EgoYawShim(table, tsha, 3.0, allow_incoming=allow_incoming)
        shim_b_box["s"] = s
        return s
    ey = types.SimpleNamespace(EgoYawShim=types.SimpleNamespace(from_checkpoint=from_ck), _scenario_token=EYR._scenario_token)
    a = types.SimpleNamespace(member_ckpt="B", yaw_table=tpath)
    st = ES.State(a)
    ES.install(a, st, fake_pl, EL, ey, _seam().to_navsim)
    p = FP(checkpoint="A", device="cpu", rule="navsim_v1", select="best")
    if yaw:
        sa = EYR.EgoYawShim(table, tsha, 2.0)
        sa.install(p.model, token_source=lambda: TOK)
        p.ego_yaw_shim = sa
    x = _inputs(p.model, seed=7)
    out_traj, out_score, k = p.infer(None, x)
    os.remove(tpath)
    os.rmdir(tdir)
    return p, x, out_traj, out_score, k, st.recs[TOK], shim_b_box


def test_patched_infer_end_to_end_no_yaw():
    import torch
    import planner as PL
    p, x, out_traj, out_score, k, rec, _ = _run_patched(yaw=False)
    assert out_traj is p.seen[0][0] and out_score is p.seen[0][1]          # the seam gets the primary's own set and own logits
    assert k == rec["k_ens"] and rec["k_id"] == rec["k_ship"] and rec["k_b_own_id"] == rec["k_b_own"]
    assert torch.equal(p.executed(out_traj, k), PL.repair_last_heading(p.seen[0][0][k]))   # the PLANNED proposal of the PRIMARY
    b = p._ens_b
    with torch.no_grad():
        tb, sb = b.model(x[0], x[1], x[2], calib=None)                      # the member's direct forward on the same inputs
    assert np.array_equal(rec["s_b_fwd"], sb[0].numpy()), "the member did not receive the primary's exact inputs"
    assert np.array_equal(rec["props8_b"][rec["k_b_own"]], rec["ship8_b"])
    assert rec["k_ens"] == _np_ens_pick(torch.from_numpy(rec["s_a"]), torch.from_numpy(rec["s_b"]))


def test_member_gets_its_own_yaw_shim():
    import torch
    p, x, out_traj, out_score, k, rec, box = _run_patched(yaw=True)
    b = p._ens_b
    assert getattr(b, "ego_yaw_shim", None) is box["s"]
    ego_b = x[1].clone()
    ego_b[:, 4] = 3.0 * 0.125                                               # the MEMBER's scale x the token's table value
    box["s"].remove()
    with torch.no_grad():
        tb, sb = b.model(x[0], ego_b, x[2], calib=None)
        tb0, sb0 = b.model(x[0], x[1], x[2], calib=None)                    # no yaw: must differ (the shim mattered)
    assert np.array_equal(rec["s_b_fwd"], sb[0].numpy()), "the member's forward did not apply its own yaw"
    assert not np.array_equal(rec["s_b_fwd"], sb0[0].numpy())
    ego_a = x[1].clone()
    ego_a[:, 4] = 2.0 * 0.125
    p.ego_yaw_shim.remove()
    with torch.no_grad():
        ta, sa = p.model(x[0], ego_a, x[2], calib=None)
    assert torch.equal(out_score, sa[0]), "the primary's forward did not apply its own yaw"


def test_ctrl_numpy_recompute_matches_torch():
    import torch
    pl = _stub_planner(_tiny()[0])
    c = _ctrl()
    g = torch.Generator().manual_seed(4)
    for scale in (1.0, 8.0, 60.0):
        sa, sb = scale * torch.randn(64, 6, generator=g), scale * torch.randn(64, 6, generator=g)
        at = EL.aggregate_p(pl, EL.ens_probs(sa.sigmoid(), sb.sigmoid())).numpy()
        an = c.agg_np((c.sig(sa.numpy()) + c.sig(sb.numpy())) / np.float32(2.0))
        assert np.abs(at.astype(np.float64) - an).max() <= 1e-6, np.abs(at - an).max()


# ------------------------------------------------------------------ AMENDMENT_1: shards, merge, success by artifact (ens_shard.py; numpy only)
import json  # noqa: E402

import ens_shard as ES  # noqa: E402


def _tok_log(seed=5, n_logs=12):
    """A synthetic W3 export order: tokens of different logs INTERLEAVED (so the unsharded grouping is not the file order)."""
    rs = np.random.RandomState(seed)
    out, k = [], 0
    for li in range(n_logs):
        for _ in range(int(rs.randint(1, 6))):
            out.append((f"{k * 2654435761 % (1 << 62):016x}", f"2021.01.{(li * 7) % n_logs:02d}_log{li:02d}"))
            k += 1
    rs.shuffle(out)
    return out


def _arrays(toks, name="REFe_ens_t"):
    N = len(toks)
    xs = np.array([int(t, 16) % 1009 + 1 for t in toks], dtype=np.float64)          # a function of the token alone, vectorised (a 12,146-row set stays cheap)

    def st(f, shape, dt=np.float32):
        size = int(np.prod(shape))
        return np.sin(np.outer(xs, np.arange(1, size + 1)) * 0.37).reshape((N,) + shape).astype(dt) if N else np.zeros((0,) + shape, dt)
    tk = np.array(toks) if N else np.array([], dtype="<U16")
    seam = {"token": tk, "fingerprint": np.array(["fp" + t[-6:] for t in toks]) if N else np.array([], dtype="<U8"),
            "poses": st(None, (8, 3)), "sampling": np.array([8, 0.5]), "arm": np.array(name)}
    props = {"token": tk, "fingerprint": seam["fingerprint"], "proposals": st(None, (3, 8, 3)), "logits": st(None, (3, 6)),
             "pick": np.array([int(t, 16) % 3 for t in toks], dtype=np.int64), "pick20": st(None, (20, 3)), "select": np.array("best"),
             "rule": np.array("navsim_v1"), "repair_last_heading": np.array(True), "ckpt": np.array("c1.pt"), "sampling": np.array([8, 0.5])}
    dump = {"token": tk}
    for k in ES.DUMP_ROWS[1:]:
        if k.startswith("k_"):
            dump[k] = np.array([int(t, 16) % 3 for t in toks], dtype=np.int64)
        elif k in ("id_maxdiff_a", "id_maxdiff_b", "t_ens"):
            dump[k] = np.array([float(int(t, 16) % 97) / 97.0 for t in toks], dtype=np.float64)
        else:
            dump[k] = st(None, (3, 6))
    return seam, props, dump


def _report(toks, fc_max, fc_med, secs, ckpt="c1.pt"):
    n = len(toks)
    return {"tokens_asked": n, "rows": n, "misses": 0, "miss_examples": [], "ckpt": ckpt, "select": "best", "rule": "navsim_v1", "repair_last_heading": True,
            "sanitize_goal": False, "goal_fix": "pdm_route", "nav_mode": "command", "driving_command_set": n,
            "frame_control": {"n": n, "max_m": fc_max, "median_m": fc_med, "bar_m": 0.001, "what": "w"},
            "interpolation_residual": {"n": n, "max_m": 0.04 * n, "median_m": 0.01, "what": "w2"}, "seconds": secs,
            "proposals": {"n": n, "M": 3, "ade_selected_m": 2.0, "ade_random_m": 3.0, "ade_oracle_m": 1.0, "oracle_index_distinct": 2, "oracle_index_top5": [[1, n]],
                          "selected_index_distinct": 2, "endpoint_spread_m": 4.0, "what": "w3"}}


def _write_set(root, toks, seam_name="seam.npz", rep=None, wrapped_rc=1, summ_n=None):
    """One shard dir (the files ens_run_seam.py leaves) from the synthetic arrays."""
    os.makedirs(root, exist_ok=True)
    p = ES.shard_paths(root)
    seam, props, dump = _arrays(toks)
    np.savez(p["seam"], **seam)
    np.savez(p["props"], **props)
    summ = {"n": len(toks) if summ_n is None else summ_n, "member": {"ckpt": "c1r.pt", "cfg_equal": True, "per_sample_calib": True, "device": "cuda", "yaw": None,
                                                                    "cuda_mem_after_load_mb": 2459.3 + len(toks)},
            "code": {"ens_lib.py": "aa"}, "argv": ["x", root], "wrapped_rc": wrapped_rc, "cuda_max_mem_mb": 3000.0 + len(toks), "t_ens_mean_s": 0.03}
    np.savez(p["dump"], meta=np.array(json.dumps(summ)), **dump)
    json.dump(summ, open(p["summary"], "w"))
    json.dump(rep or _report(toks, 0.0005 * (1 + len(toks)), 1e-6, 10.0 + len(toks)), open(p["report"], "w"))
    open(p["log"], "w").write("planner: device=cuda\n")
    return p


def _unsharded(root, toks):
    """What the UNSHARDED run writes for toks (already in its order): the reference the merge must equal bit for bit."""
    os.makedirs(root, exist_ok=True)
    seam, props, dump = _arrays(toks)
    out = {"seam": os.path.join(root, "stage2_x.npz"), "props": os.path.join(root, "stage2_x.proposals.npz"), "dump": os.path.join(root, "x.npz")}
    np.savez(out["seam"], **seam)
    np.savez(out["props"], **props)
    np.savez(out["dump"], meta=np.array("{}"), **dump)
    return out


def test_shard_split_deterministic_disjoint_and_covering():
    tl = _tok_log()
    wanted = [t for t, _ in tl][::-1]                                  # the token file's own order must not matter
    order = ES.unsharded_order(tl, wanted)
    log_of = dict(tl)
    assert order == [t for lg, lt in sorted({log_of[t]: [x for x, _ in tl if log_of[x] == log_of[t]] for t in wanted}.items()) for t in lt]   # the seam's grouping
    for kw in (dict(logs_per_shard=3), dict(n_shards=4), dict(logs_per_shard=100)):
        m1, s1 = ES.split_tokens(tl, wanted, **kw)
        m2, s2 = ES.split_tokens(tl, list(reversed(wanted)), **kw)
        assert m1 == m2 and s1 == s2, "split is not deterministic"
        allt = [t for s in s1 for t in s["tokens"]]
        assert allt == order and len(set(allt)) == len(wanted), "shards do not cover the unsharded order exactly once"
        logs = [set(s["logs"]) for s in s1]
        assert all(not (logs[i] & logs[j]) for i in range(len(logs)) for j in range(i)), "shards share a log"
        assert all({log_of[t] for t in s["tokens"]} == set(s["logs"]) for s in s1)
        sizes = [len(s["logs"]) for s in s1]
        assert max(sizes) - min(sizes) <= 1
    assert ES.split_tokens(tl, wanted, logs_per_shard=3)[0]["n_shards"] == 4          # 12 logs / 3
    try:
        ES.split_tokens(tl, wanted + ["ffffffffffffffff"], n_shards=2)
        raise AssertionError("a token outside the export was accepted")
    except ES.ShardError:
        pass
    # the 136-log navtest case: 8 shards of exactly 17 logs
    big = [(f"{i:016x}", f"log{i % 136:03d}") for i in range(12146)]
    m, _ = ES.split_tokens(big, [t for t, _ in big], logs_per_shard=17)
    assert m["n_shards"] == 8 and {s["n_logs"] for s in m["shards"]} == {17} and m["n_tokens"] == 12146


def test_shard_merge_is_bitwise_the_unsharded_run_and_totals_are_recomputed():
    import ens_select as SEL
    assert ES.DUMP_ROWS == ("token",) + SEL.KEYS_I + SEL.KEYS_F + SEL.KEYS_A, "ens_shard.DUMP_ROWS drifted from ens_select's dump keys"
    tl = _tok_log()
    wanted = [t for t, _ in tl]
    order = ES.unsharded_order(tl, wanted)
    man, shards = ES.split_tokens(tl, wanted, n_shards=3)
    with tempfile.TemporaryDirectory() as td:
        roots = []
        for i, s in enumerate(shards):
            roots.append(os.path.join(td, "s", str(i)))
            _write_set(roots[-1], s["tokens"], rep=_report(s["tokens"], [0.001, 6.18, 0.5][i], [1e-6, 2e-6, 3e-6][i], [100.0, 200.0, 300.0][i]), wrapped_rc=[0, 1, 0][i])
        out = {"seam": os.path.join(td, "m", "stage2_x.npz"), "props": os.path.join(td, "m", "stage2_x.proposals.npz"), "dump": os.path.join(td, "m", "x.npz")}
        info = ES.merge_shards(roots, out["seam"], out["props"], out["dump"], expected_tokens=order, argv=["t"])
        ref = _unsharded(os.path.join(td, "u"), order)
        ok, res = ES.compare_outputs(out["seam"], out["props"], out["dump"], ref["seam"], ref["props"], ref["dump"])
        assert ok, res
        assert res["ensemble_dump"]["skipped"] == ["meta", "t_ens"] and res["seam"]["compared"] == 5 and res["proposals"]["compared"] == 11
        ok_c, pr, _ = ES.check_outputs(out["seam"], out["props"], out["dump"], order)
        assert ok_c, pr
        rep = json.load(open(ES.side_paths(out["seam"], out["dump"])["report"]))
        n = len(order)
        assert rep["rows"] == rep["tokens_asked"] == rep["driving_command_set"] == n and rep["misses"] == 0
        assert rep["frame_control"]["max_m"] == 6.18 and rep["frame_control"]["n"] == n and rep["frame_control"]["median_m"] is None     # max over shards, not shard 0's
        assert rep["frame_control"]["median_m_per_shard"] == [1e-6, 2e-6, 3e-6]
        assert rep["seconds"] == 600.0 and rep["seconds_per_shard"] == [100.0, 200.0, 300.0]
        assert rep["proposals"]["n"] == n and rep["proposals"]["oracle_index_distinct"] is None and len(rep["proposals"]["oracle_index_distinct_per_shard"]) == 3
        sm = json.load(open(ES.side_paths(out["seam"], out["dump"])["summary"]))
        d = ES.load_npz(out["dump"])
        assert sm["n"] == n == len(d["token"]) and sm["switch"] == int((d["k_ens"] != d["k_ship"]).sum()) and sm["wrapped_rc"] == 1
        assert sm["cuda_max_mem_mb"] == max(3000.0 + len(s["tokens"]) for s in shards) and json.loads(str(d["meta"]))["n"] == n
        assert "device=cuda" in open(info["log"]).read()
        try:
            ES.merge_shards(roots, out["seam"], out["props"], out["dump"], expected_tokens=order)
            raise AssertionError("a merge overwrote an existing output")
        except ES.ShardError:
            pass


def test_shard_swapped_merge_is_refused_and_a_forced_one_is_detected_bitwise():
    tl = _tok_log()
    order = ES.unsharded_order(tl, [t for t, _ in tl])
    man, shards = ES.split_tokens(tl, [t for t, _ in tl], n_shards=2)
    with tempfile.TemporaryDirectory() as td:
        roots = []
        for i, s in enumerate(shards):
            roots.append(os.path.join(td, "s", str(i)))
            _write_set(roots[-1], s["tokens"])
        ref = _unsharded(os.path.join(td, "u"), order)
        o = lambda d: [os.path.join(td, d, f) for f in ("stage2_x.npz", "stage2_x.proposals.npz", "x.npz")]   # noqa: E731
        ES.merge_shards(roots, *o("good"), expected_tokens=order)
        assert ES.compare_outputs(*o("good"), ref["seam"], ref["props"], ref["dump"])[0]
        try:                                                                  # (a) the order check refuses the swapped list
            ES.merge_shards(roots[::-1], *o("sw_strict"), expected_tokens=order)
            raise AssertionError("swapped shards passed the order check")
        except ES.ShardError as e:
            assert "ORDER" in str(e)
        ES.merge_shards(roots[::-1], *o("sw_free"), expected_tokens=None, check_order=False)      # (b) unchecked: the bit-for-bit comparison must FAIL
        ok, res = ES.compare_outputs(*o("sw_free"), ref["seam"], ref["props"], ref["dump"])
        assert not ok and all(not v["pass"] for v in res.values()), res
        assert "token" in res["seam"]["mismatch"] and "poses" in res["seam"]["mismatch"]


def test_shard_row_count_check_rejects_444_of_12146_and_crashes():
    asked = [f"{i:016x}" for i in range(12146)]
    with tempfile.TemporaryDirectory() as td:
        part = _write_set(os.path.join(td, "crash"), asked[:444])               # the ENS1 crash: 444 rows, a dump exists, rc was accepted
        ok, pr, info = ES.check_outputs(part["seam"], part["props"], part["dump"], asked, expect_n=12146)
        assert not ok and info["seam_rows"] == 444 and any("rows 444 != tokens asked 12146" in x for x in pr), pr
        assert any("ensemble dump summary n 444 != tokens asked 12146" in x for x in pr), pr
        good = _write_set(os.path.join(td, "whole"), asked)
        ok, pr, info = ES.check_outputs(good["seam"], good["props"], good["dump"], asked, expect_n=12146)
        assert ok and info["seam_rows"] == info["dump_summary_n"] == info["report_rows"] == 12146, pr
        os.remove(good["seam"])                                                 # a dump with NO seam (what the chain once accepted) is not a seam
        ok, pr, _ = ES.check_outputs(good["seam"], good["props"], good["dump"], asked)
        assert not ok and any("seam missing" in x for x in pr)
        bad = _write_set(os.path.join(td, "miss"), asked[:50], rep={**_report(asked[:50], 0.0, 0.0, 1.0), "misses": 2})
        ok, pr, _ = ES.check_outputs(bad["seam"], bad["props"], bad["dump"], asked[:50])
        assert not ok and any("misses 2" in x for x in pr)
        dn = _write_set(os.path.join(td, "dumpn"), asked[:50], summ_n=49)
        ok, pr, _ = ES.check_outputs(dn["seam"], dn["props"], dn["dump"], asked[:50])
        assert not ok and any("summary n 49" in x for x in pr)
        ok, pr, _ = ES.check_outputs(good["seam"], good["props"], good["dump"], asked[:50], expect_n=12146)
        assert not ok


def test_shard_merge_refuses_inconsistent_shards():
    tl = _tok_log()
    man, shards = ES.split_tokens(tl, [t for t, _ in tl], n_shards=2)
    with tempfile.TemporaryDirectory() as td:
        def build(tag, mutate=None):
            roots = []
            for i, s in enumerate(shards):
                roots.append(os.path.join(td, tag, str(i)))
                p = _write_set(roots[-1], s["tokens"])
                if mutate and i == 1:
                    mutate(p)
            return roots

        def merge(roots, tag):
            ES.merge_shards(roots, *(os.path.join(td, "m_" + tag, f) for f in ("a.npz", "b.npz", "c.npz")), expected_tokens=None, check_order=False)

        def rule(p):
            d = ES.load_npz(p["props"]); d["rule"] = np.array("v2_shape"); np.savez(p["props"], **d)

        def nokey(p):
            d = ES.load_npz(p["dump"]); d.pop("a_ens"); np.savez(p["dump"], **d)

        def dup(p):                                                             # shard 1 repeats shard 0's first token (not log-disjoint)
            for k, f in (("seam", ES.SEAM_ROWS), ("props", ES.PROPS_ROWS), ("dump", ES.DUMP_ROWS)):
                d = ES.load_npz(p[k])
                d["token"][0] = shards[0]["tokens"][0]
                np.savez(p[k], **d)

        def ckpt(p):
            r = json.load(open(p["report"])); r["ckpt"] = "other.pt"; json.dump(r, open(p["report"], "w"))
        merge(build("ok"), "ok")
        for tag, mut in (("rule", rule), ("nokey", nokey), ("dup", dup), ("ckpt", ckpt)):
            try:
                merge(build(tag, mut), tag)
                raise AssertionError(f"inconsistent shards ({tag}) were merged")
            except ES.ShardError:
                pass


if __name__ == "__main__":
    fails = 0
    npass = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            npass += 1
            print(f"PASS {name}", flush=True)
        except Exception as e:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    print(f"ZZENS_TESTS {'PASS' if fails == 0 else 'FAIL'} failed={fails} passed={npass}", flush=True)
    sys.exit(1 if fails else 0)
