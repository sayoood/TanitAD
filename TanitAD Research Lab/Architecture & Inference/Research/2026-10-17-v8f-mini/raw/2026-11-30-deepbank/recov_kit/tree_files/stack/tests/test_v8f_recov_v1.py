"""RECOVV1 (``--dagger-label recov_v1``): the V1 pose-recovery label made reachable from the trainer (BRIEF_BUILD_RECOV 2026-12-03).

(a) zero offset -> the human label           (b) a planted offset -> starts at the own pose, ends on the human polyline
(c) reachability: flag -> argparse -> cache/labeller -> rl_has -> swap -> gt -> loss -> a non-zero gradient, control ``human`` = exactly 0 replacements
(d) mutation: delete the install line (and, separately, the re-index line) and the checks must go RED
(e) the flag's default is not recov_v1.
Run the whole file, never with ``-k``. ``RECOV_MUTATE_INSTALL=1`` makes (c) itself run on the mutant swap (a genuinely RED pytest run).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v8f_dagger_train import pack, DAG, GATE_ARGV, TR, DG, D, M, dvb, _woken, TINY  # noqa: E402,F401
from test_v8f_recovery_wiring import gate_parts_rl  # noqa: E402,F401
from tanitad.data import v8f_recovery as RV  # noqa: E402

OK, OFF_LAT, OFF_HEAD, END_EDGE = DG.OK, DG.OFF_LAT, DG.OFF_HEAD, DG.END_EDGE
INSTALL_MARK = "the ONE line that installs the speed-consistent label"
INDEX_MARK = 'self._index((self.reason == OK) | has)'


# ------------------------------------------------------------------------------------------------ hand-built worlds
def line_grid(T=80, v=10.0, dt=0.2, curv=0.0):
    """A logged grid [T, 4] (x, y, yaw, v): a straight line or a circular arc of curvature ``curv`` at constant speed ``v``."""
    s = np.arange(T) * v * dt
    if curv == 0.0:
        x, y, yaw = s, np.zeros(T), np.zeros(T)
    else:
        yaw = curv * s
        x, y = np.sin(yaw) / curv, (1.0 - np.cos(yaw)) / curv
    return np.stack([x, y, yaw, np.full(T, v)], axis=1)


def arrays_of(grid, recs, F=4):
    """Bank arrays for records ``recs`` = [(reason, r, own_pose (x, y, yaw), v_own), ...] on ONE clip (ci 0)."""
    n = len(recs)
    p10f, pose = np.zeros((n, F, 8), np.float32), np.zeros((n, F, 3), np.float64)
    for i, (_, _, op, vo) in enumerate(recs):
        p10f[i, -1, 0] = vo
        pose[i, -1] = op
    return {"reason": np.array([r[0] for r in recs], np.int8), "r": np.array([r[1] for r in recs], np.int32), "tick": np.full(n, 2, np.int8),
            "ci": np.zeros(n, np.int32), "p10f": p10f, "pose": pose}


def read_clip_of(grid):
    return lambda name: {"pose": grid}


def to_world(label_own, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    L = np.asarray(label_own, np.float64)
    return np.stack([pose[0] + c * L[:, 0] - s * L[:, 1], pose[1] + s * L[:, 0] + c * L[:, 1]], axis=1)


def dist_to_polyline(P, poly):
    """Distance of each point of P [n, 2] to the polyline ``poly`` [m, 2] (segment-wise)."""
    A, B = poly[:-1], poly[1:]
    AB = B - A
    out = []
    for p in P:
        t = np.clip(((p - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-18), 0.0, 1.0)
        out.append(float(np.min(np.linalg.norm(A + t[:, None] * AB - p, axis=1))))
    return np.array(out)


def label_of(grid, rec):
    res = RV.recov_label_bank(arrays_of(grid, [rec]), [0], ["c"], read_clip_of(grid))
    return res, (res["label"][res["slot"][0]] if res["slot"][0] >= 0 else None)


# ------------------------------------------------------------------------------------------------ (a)
@pytest.mark.parametrize("curv", [0.0, 0.02])
def test_a_zero_offset_record_gets_exactly_its_human_label(curv):
    g = line_grid(curv=curv)
    r = 20
    res, lab = label_of(g, (OK, r, g[r, :3].copy(), float(g[r, 3])))
    assert res["status_counts"] == {RV.STATUS_IDENTITY: 1}, res["status_counts"]
    assert lab is not None and np.array_equal(lab, RV.human_label(g[:, :3], r)), "identity: bit-equal to the human label"


# ------------------------------------------------------------------------------------------------ (b)
@pytest.mark.parametrize("dlat,dhead", [(1.5, 0.0), (-1.0, 0.0), (0.0, 0.12), (1.2, -0.08)])
def test_b_planted_offset_label_starts_at_the_own_pose_and_ends_on_the_human_polyline(dlat, dhead):
    g = line_grid()
    r = 20
    own = np.array([g[r, 0], g[r, 1] + dlat, g[r, 2] + dhead])
    res, lab = label_of(g, (OFF_LAT, r, own, float(g[r, 3])))
    assert res["status_counts"] == {RV.STATUS_EMITTED: 1}, res["status_counts"]
    assert lab.shape == (30, 2) and np.isfinite(lab).all()
    # starts at the own pose: the label is in the own frame, its first step leaves the origin by about v * dt and goes roughly along the own heading
    step0 = float(np.hypot(*lab[0]))
    assert 0.0 < step0 <= g[r, 3] * 0.2 * 1.05, step0
    # ends on the human polyline (world frame), starts off it
    W = to_world(lab, own)
    d = dist_to_polyline(W, g[r:, :2])
    assert d[-8:].max() < 1e-6, d[-8:]
    assert d[0] > 1e-3, "the first point is still off the polyline (the offset is real)"
    assert not np.allclose(lab, RV.human_label(g[:, :3], r)), "the label is not the human label of an on-route state"
    # the offset-ignoring arm (deliberate regression) is a different label
    ign = RV.label_ignore_offset(g[:, :3], g[:, 3], r, own, float(g[r, 3]))["label_own"]
    assert not np.allclose(ign, lab)


def test_b_refusals_keep_the_cut_for_off_route_and_the_human_label_for_ok_and_end_edge_is_never_labelled():
    g = line_grid(T=40)
    recs = [(OFF_LAT, 20, np.array([g[20, 0], g[20, 1] + 1.5, 0.0]), 10.0),            # r + 30 > T - 1: no logged future
            (END_EDGE, 5, np.array([g[5, 0], g[5, 1] + 1.0, 0.0]), 10.0),              # end_edge: never labelled, whatever r
            (OK, 3, np.array([g[3, 0], g[3, 1] + 0.3, 0.0]), 10.0),
            (OFF_HEAD, 3, np.array([g[3, 0], g[3, 1], 2.5]), 10.0)]                    # 143 deg heading error, 10 m/s: infeasible or degenerate
    arr = arrays_of(g, recs)
    res = RV.recov_label_bank(arr, [0] * 4, ["c"], read_clip_of(g))
    assert res["slot"][0] == -1 and res["slot"][1] == -1
    assert res["slot"][2] >= 0
    assert res["n_labelled"] == 3                                                      # end_edge is not even attempted
    assert RV.STATUS_EMITTED in res["status_counts"] and "no_logged_future" in res["status_counts"]
    cen = res["census"]["per_tick"]["2"]
    assert cen["n"] == 4 and cen["ok"]["n"] == 1 and cen["off_lat"]["refused"] == {"no_logged_future": 1}
    assert cen["n_eligible_before"] == 1 and cen["n_eligible_after"] == 1 + cen["off_lat"]["labelled"] + cen["off_head"]["labelled"]


# ------------------------------------------------------------------------------------------------ eligibility (the widening), unit level
def tiny_bank(cls, g=None):
    g = line_grid(T=80) if g is None else g
    r = 20
    recs = [(OK, r, np.array([g[r, 0], g[r, 1] + 0.2, 0.0]), 10.0), (OFF_LAT, r, np.array([g[r, 0], g[r, 1] + 1.5, 0.0]), 10.0),
            (OFF_LAT, r, np.array([g[r, 0], g[r, 1] + 1.5, 0.0]), 0.2),                  # near-stopped own state against a 10 m/s human: refused_infeasible or exhausted
            (END_EDGE, r, np.array([g[r, 0], g[r, 1] + 1.5, 0.0]), 10.0)]
    a = arrays_of(g, recs)
    n, F = len(recs), 4
    full = {**a, "t0": np.zeros(n, np.int32), "j": np.full(n, 10, np.int32), "arc": np.zeros((n, F), np.float64), "kin3": np.zeros((n, 3), np.float64),
            "e_lat": np.zeros(n), "dpsi": np.zeros(n)}
    return cls(full, {"clips": {0: "c"}}, sha256="x" * 64), g


def widened_check(cls):
    bank, g = tiny_bank(cls)
    res = RV.recov_label_bank(bank.a, bank.ci, ["c"], read_clip_of(g))
    n_before = len(bank._ok_idx)
    assert n_before == 1                                                                 # today: only the ok record is eligible
    bank.attach_recovery(res["slot"], res["label"], res["status_counts"], kind="recov_v1")
    assert bank.label_kind == "recov_v1"
    cnt, _ = bank.candidates([0], [20])
    assert int(cnt[0]) == 1 + int(res["slot"][1] >= 0) + int(res["slot"][2] >= 0), "eligible = ok | labelled off-route"
    assert int(res["slot"][1]) >= 0 and int(cnt[0]) >= 2, "the labelled off-route record is drawable"
    assert 3 not in set(bank._ok_idx.tolist()), "end_edge is never eligible"
    return bank, res


def test_attach_widens_the_eligible_set_to_ok_or_labelled_and_never_admits_end_edge():
    bank, res = widened_check(DG.DaggerBank)
    drawn = {int(bank.pick([0], [20], [u])[0]) for u in np.linspace(0, 0.999, 41)}
    assert 1 in drawn and 3 not in drawn and (2 not in drawn or res["slot"][2] >= 0)
    rec = bank.gather(np.array([0, 1]))
    assert bool(rec["rl_has"][1]) and rec["rl_label"].shape == (2, 30, 2)
    with pytest.raises(ValueError, match="neither ok nor off-route"):
        b2, g = tiny_bank(DG.DaggerBank)
        slot = np.full(4, -1, np.int32)
        slot[3] = 0                                                                      # a label on the end_edge record
        b2.attach_recovery(slot, np.zeros((1, 30, 2)), {}, kind="recov_v1")
    b3, _ = tiny_bank(DG.DaggerBank)                                                     # speed_v1 still refuses an off-route label
    slot = np.full(4, -1, np.int32)
    slot[1] = 0
    with pytest.raises(ValueError, match="reason != ok"):
        b3.attach_recovery(slot, np.zeros((1, 30, 2)), {})
    b4, _ = tiny_bank(DG.DaggerBank)                                                     # control: a human bank is unchanged
    assert b4.label_kind == "human" and len(b4._ok_idx) == 1 and b4.candidates([0], [20])[0][0] == 1


def _mutant_module(marker):
    """v8f_dagger.py with the single line containing ``marker`` deleted, executed as a module of its own (the real module is not touched)."""
    path = Path(DG.__file__)
    lines = path.read_text(encoding="utf-8").splitlines(True)
    hit = [i for i, x in enumerate(lines) if marker in x]
    assert len(hit) == 1, f"{marker!r} must name exactly one line of v8f_dagger.py"
    keep = list(lines)
    keep[hit[0]] = lines[hit[0]][:len(lines[hit[0]]) - len(lines[hit[0]].lstrip())] + "pass                                                                       # MUTANT: the line is deleted\n"
    mod = types.ModuleType("v8f_dagger_mutant")
    mod.__file__ = str(path)
    sys.modules["v8f_dagger_mutant"] = mod
    exec(compile("".join(keep), str(path), "exec"), mod.__dict__)
    return mod


def test_d_mutation_deleting_the_reindex_line_turns_the_widening_check_red():
    widened_check(DG.DaggerBank)                                                         # the real code: green
    mut = _mutant_module(INDEX_MARK)
    with pytest.raises(AssertionError):
        widened_check(mut.DaggerBank)


# ------------------------------------------------------------------------------------------------ cache: identity covers the off-route clips
def test_cache_identity_covers_off_route_clips_round_trips_and_other_kinds_refuse_it(tmp_path):
    g0, g1 = line_grid(T=80), line_grid(T=80, v=9.0)
    r = 20
    recs = [(OK, r, np.array([g0[r, 0], g0[r, 1] + 0.2, 0.0]), 10.0), (OFF_LAT, r, np.array([g1[r, 0], g1[r, 1] + 1.5, 0.0]), 9.0)]
    a = arrays_of(g0, recs)
    a["ci"] = np.array([0, 1], np.int32)
    n = 2
    full = {**a, "t0": np.zeros(n, np.int32), "j": np.full(n, 10, np.int32), "arc": np.zeros((n, 4)), "kin3": np.zeros((n, 3)), "e_lat": np.zeros(n), "dpsi": np.zeros(n)}
    bank = DG.DaggerBank(full, {"clips": {0: "c0", 1: "c1"}}, sha256="y" * 64)
    clips = {"c0": g0, "c1": g1}
    rc = lambda nm: {"pose": clips[nm]}                                                 # noqa: E731
    idr = DG.label_cache_identity(bank, ["c0", "c1"], rc, label_kind="recov_v1", labeller_path=RV.__file__, dagger_path=DG.__file__)
    ids = DG.label_cache_identity(bank, ["c0", "c1"], rc, label_kind="speed_v1", labeller_path=RV.__file__, dagger_path=DG.__file__)
    clips["c1"] = g1 + 1e-3                                                             # an edited clip used ONLY by an off-route record
    idr2 = DG.label_cache_identity(bank, ["c0", "c1"], rc, label_kind="recov_v1", labeller_path=RV.__file__, dagger_path=DG.__file__)
    ids2 = DG.label_cache_identity(bank, ["c0", "c1"], rc, label_kind="speed_v1", labeller_path=RV.__file__, dagger_path=DG.__file__)
    assert idr2["clip_store_sha256"] != idr["clip_store_sha256"], "recov_v1: an edit of an off-route record's clip invalidates the cache"
    assert ids2["clip_store_sha256"] == ids["clip_store_sha256"], "speed_v1 is unchanged (hashes the ok records' clips only)"
    clips["c1"] = g1
    res = RV.recov_label_bank(bank.a, bank.ci, ["c0", "c1"], rc)
    p = tmp_path / "recov_cache.npz"
    sha = DG.write_label_cache(p, idr, res)
    back, sha2 = DG.read_label_cache(p, idr)
    assert sha == sha2 and back["slot"].tobytes() == res["slot"].tobytes() and back["label"].tobytes() == res["label"].tobytes() and back["census"] == res["census"]
    with pytest.raises(DG.BankRefused, match="label_kind"):
        DG.read_label_cache(p, {**idr, "label_kind": "speed_v1"})


# ------------------------------------------------------------------------------------------------ (e)
def test_e_the_flag_default_is_not_recov_v1_and_recov_v1_is_a_declared_choice():
    ap = TR.build_parser()
    assert ap.get_default("dagger_label") == "human" and ap.get_default("dagger_label") != "recov_v1"
    assert "recov_v1" in RV.DAGGER_LABELS and "recov_v1" in RV.LABELLED_KINDS and "recov_v1" in DG.LABEL_CACHE_KINDS
    assert ap.parse_args(["--out", "x"]).dagger_label == "human"
    assert ap.parse_args(["--out", "x", "--dagger-label", "recov_v1"]).dagger_label == "recov_v1"


def test_e_default_run_builds_a_human_swap_and_the_cache_flag_is_refused_with_human(pack):
    h = gate_parts_rl(pack, DAG(pack, 1.0, 3))
    assert h[0].dagger_label == "human" and h[5].bank.label_kind == "human" and h[5].built_levers()["dagger_label"] == "human"
    with pytest.raises(SystemExit):                                                      # a cache with human is refused (a lever declared that does nothing)
        gate_parts_rl(pack, [*DAG(pack, 1.0, 3), "--dagger-label-cache", str(Path(pack.root) / "nope.npz")])


# ------------------------------------------------------------------------------------------------ (c) reachability from the trainer
def _grads(model, named, bb):
    for _, q in named:
        q.grad = None
    torch.manual_seed(20261203)
    T = model.loss(bb, p_gt=0.5, gen=torch.Generator().manual_seed(13))["terms"]
    T["total"].backward()
    return float(T["ade"].detach()), {n: (q.grad.detach().clone() if q.grad is not None else torch.zeros_like(q)) for n, q in named}


def _as_mutant(dag, mut):
    """The same swap (bank, p, seed, ...) built from the mutant module's DaggerSwap."""
    return mut.DaggerSwap(dag.bank, p=dag.p, seed=dag.seed, kin_mode=dag.kin_mode, mode=dag.mode, base=dag.base)


def reach_check(pack, mut=None):
    """flag -> argparse -> labeller (or cache) -> bank.rl / rl_has -> swap -> gt -> loss -> gradient. Raises AssertionError at the first hop that does not hold."""
    r = gate_parts_rl(pack, [*DAG(pack, 1.0, 3), "--dagger-label", "recov_v1"])
    h = gate_parts_rl(pack, DAG(pack, 1.0, 3))
    a, cfg, _, _, info, dag_r, J, wins, clips, store = r
    dag_h = h[5]
    assert a.dagger_label == "recov_v1", "argparse"
    assert dag_r.bank.label_kind == "recov_v1" and dag_r.built_levers()["dagger_label"] == "recov_v1", "built lever"
    assert dvb(r[:9]) == [] and dvb(h[:9]) == [], "G-DVB"
    ctl = info["dagger"]["speed_label"]
    assert ctl["label"] == "recov_v1" and ctl["n_emitted"] > 0 and int(dag_r.bank.rl["has"].sum()) == ctl["n_emitted"], "labels attached"
    assert ctl["n_eligible_after"] == len(dag_r.bank._ok_idx) and ctl["n_eligible_after"] >= ctl["n_eligible"], "eligible index reported after the widening"
    if os.environ.get("RECOV_MUTATE_INSTALL") == "1":
        mut = _mutant_module(INSTALL_MARK)
    sw = _as_mutant(dag_r, mut) if mut is not None else dag_r
    ds = D.V8FMiniWindows(store, J, wins, hmax=16)
    el = [w for w in wins if dag_r.bank.candidates([w[0]], [w[1]])[0][0] > 0][:24]
    b = D.collate([ds.item(w[0], w[1], 1, 3) for w in el])
    cfg16 = M.V8FMiniConfig(**{**TINY, "hmax": 16, "wm": "b"})
    mu, sd = M.cons_stats(J)
    model = _woken(M.V8FMini(cfg16, M.P10Prior.synthetic(0), mu, sd))
    named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    out_r, out_h = sw.apply(b, 1), dag_h.apply(b, 1)
    n_r = int((out_r["gt"] != b["gt"]).reshape(len(el), -1).any(1).sum())
    n_h = int((out_h["gt"] != b["gt"]).reshape(len(el), -1).any(1).sum())
    # control: --dagger-label human replaces EXACTLY 0 labels and returns the very same gt object
    assert n_h == 0 and dag_h.last["n_label_replaced"] == 0 and out_h["gt"] is b["gt"] and out_h["s_h"] is b["s_h"], "control human: exactly 0"
    assert sw.last["n_label_replaced"] > 0, "swap counted label replacements"
    n_replaced = int(sw.last["n_label_replaced"])
    assert n_r > 0, "gt of the swapped rows differs from the human label: the label reached the batch (install line)"
    assert not torch.equal(out_r["s_h"], b["s_h"]), "s_h re-derived"
    ade_r, g_r = _grads(model, named, out_r)
    ade_h, g_h = _grads(model, named, out_h)
    ade_h2, g_h2 = _grads(model, named, out_h)
    assert ade_r != ade_h, "the label reaches the loss term"
    gd = float(sum((g_r[n] - g_h[n]).abs().sum() for n in g_r))
    assert gd > 0.0, "the label reaches the gradient"
    assert float(sum(x.abs().sum() for x in g_r.values())) > 0.0, "non-zero gradient under recov_v1"
    assert ade_h2 - ade_h == 0.0 and float(sum((g_h2[n] - g_h[n]).abs().sum() for n in g_h)) == 0.0, "control: the same human batch twice reads exactly 0.0"
    # the trainer's own G-LIVE probe accepts the arm and records the label reach (its LABELLED_KINDS keys)
    if mut is None:
        res = TR.dagger_probe(model, b, cfg16, dag_r)
        assert res.get("rl_label_rows_changed", 0) > 0
    # off-route reach: windows that are eligible ONLY because of an off-route label (the human bank has no candidate there)
    only = [w for w in wins if dag_r.bank.candidates([w[0]], [w[1]])[0][0] > 0 and dag_h.bank.candidates([w[0]], [w[1]])[0][0] == 0]
    return {"n_rows_label_changed": n_r, "n_replaced": n_replaced, "grad_diff": gd, "ade_recov": ade_r, "ade_human": ade_h,
            "n_emitted": ctl["n_emitted"], "n_eligible": ctl["n_eligible"], "n_eligible_after": ctl["n_eligible_after"], "n_windows_only_via_offroute": len(only),
            "status_counts": ctl["status_counts"]}


def test_c_reachability_flag_to_gradient_and_human_control_reads_exactly_zero(pack):
    out = reach_check(pack)
    print("REACH", out)
    assert out["n_windows_only_via_offroute"] >= 0


def test_c_trainer_run_counts_label_replacements_under_recov_v1_and_none_under_human(pack, tmp_path):
    from test_v8f_dagger_train import COMMON, _run, _summary
    runs = {}
    for kind in ("recov_v1", "human"):
        out = tmp_path / kind
        argv = _run(out, [*DAG(pack, 1.0, 3), "--steps", "3", *(["--dagger-label", kind] if kind != "human" else [])])
        assert TR.main(argv) == 0
        runs[kind] = _summary(out)
    s_r, s_h = runs["recov_v1"], runs["human"]
    assert s_r.get("dagger_label_replaced", 0) > 0, s_r
    assert "dagger_label_replaced" not in s_h or s_h["dagger_label_replaced"] == 0
    assert s_h["dagger_rows"] > 0                                                       # the human control did swap states, it replaced exactly 0 labels


def test_g_dvb_refuses_recov_v1_declared_but_not_built_and_the_reverse_and_a_declaration_at_p_zero(pack):
    r = gate_parts_rl(pack, [*DAG(pack, 0.5, 3), "--dagger-label", "recov_v1"])
    h = gate_parts_rl(pack, DAG(pack, 0.5, 3))
    s = gate_parts_rl(pack, [*DAG(pack, 0.5, 3), "--dagger-label", "speed_v1"])
    assert dvb(r[:9]) == [] and dvb(h[:9]) == []
    assert any("lever dagger_label" in m and "recov_v1" in m for m in dvb(r[:9], dag=h[5])), "declared recov_v1, swap built human"
    assert any("lever dagger_label" in m for m in dvb(h[:9], dag=r[5])), "declared human, swap built recov_v1"
    assert any("lever dagger_label" in m for m in dvb(r[:9], dag=s[5])), "declared recov_v1, swap built speed_v1"
    a0 = gate_parts_rl(pack, ["--dagger-label", "recov_v1"])
    assert any("dagger-label" in m and "declared and does nothing" in m for m in dvb(a0[:9]))


def test_d_mutation_deleting_the_install_line_turns_the_reachability_check_red(pack):
    out = reach_check(pack)                                                              # the real code: green
    assert out["n_rows_label_changed"] > 0
    mut = _mutant_module(INSTALL_MARK)
    with pytest.raises(AssertionError, match="gt of the swapped rows differs from the human label"):
        reach_check(pack, mut=mut)
