"""B3 tests: the MF-T mode of vagt_checker (card D1, CTRL-NOMAP, identity with ttcveto/mft/ttc_dump_mft.py d0m).  NAVSIM venv, read-only on F:/ and ttcveto/.

  set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit
  set CUDA_VISIBLE_DEVICES=-1
  C:/Users/Admin/navsim-crun/venv/Scripts/python.exe -m pytest -q test_vagt_checker_mft.py

Reference: the 4-token F2 smoke (+ 4 full-run power tokens, see POWER_TOKENS) (ttcveto/mft/smoke/ttc_0of1_part0000.npz): nc_/ft_/ttc_/tf_ of variants c (real map, == table), d0 (real map, t0-pickle agents), d0m (MF-T on d0).
The d0 observation is rebuilt here exactly as ttc_dump_mft.py does (mk_obs over the cache maps restricted to `t0real`), and is fed to vagt_checker's loops.
Fails loud (no skip) if the F: metric cache or the NAVSIM venv is absent.
"""
import copy
import lzma
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

import vagt_checker as K

PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
MC_ROOT = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
PKL_ROOT = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
SMOKE = "E:/Projects/TanitAD-artifacts/ttcveto/mft/smoke/ttc_0of1_part0000.npz"
FULL = "E:/Projects/TanitAD-artifacts/ttcveto/mft/full/ttc_0of3_part%04d.npz"
# F2 full-run tokens (same ttc_dump_mft.py code, MM-owned, read-only) on which d0m != d0: they give the identity test POWER (the 4 smoke tokens have d0m == d0 everywhere)
POWER_TOKENS = ("088cebb101bf5ed6", "0e08da5fbc735956", "01052f67ec24538c", "08a8fc71ab1b57c2")
POWER_PARTS = (1, 2, 0, 1)

_CACHE = {}


def _rig():
    if "rig" in _CACHE:
        return _CACHE["rig"]
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMOccupancyMap
    future = TrajectorySampling(num_poses=40, interval_length=0.1)
    msamp = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
    sim_, scorer = PDMSimulator(future), PDMScorer(future, PDMScorerConfig())
    sm0 = np.load(SMOKE, allow_pickle=True)
    ref = {}                                                              # token -> {field: [64] array}
    for i, t in enumerate(sm0["token"]):
        ref[str(t)] = {f: sm0[f][i] for f in sm0.files if f.split("_")[0] in ("nc", "ft", "ttc", "tf")}
    for t, pt in zip(POWER_TOKENS, POWER_PARTS):
        z = np.load(FULL % pt, allow_pickle=True)
        j = [str(x) for x in z["token"]].index(t)
        ref[t] = {f: z[f][j] for f in z.files if f.split("_")[0] in ("nc", "ft", "ttc", "tf")}
    toks = list(ref)
    prp = np.load(PROPOSALS, allow_pickle=True)
    ptok = {str(t): i for i, t in enumerate(prp["token"])}
    logs = {}
    for lg in os.listdir(MC_ROOT):
        for t in toks:
            if os.path.isfile(f"{MC_ROOT}/{lg}/unknown/{t}/metric_cache.pkl"):
                logs[t] = lg
    assert set(logs) == set(toks), (set(toks) - set(logs))

    def mk_obs(base, polys41, uniq):
        o = copy.copy(base)
        maps = []
        for d in polys41:
            ks = list(d.keys())
            g = np.empty(len(ks), dtype=object)
            for j, k in enumerate(ks):
                g[j] = d[k]
            maps.append(PDMOccupancyMap(ks, g))
        o._occupancy_maps = maps
        o._unique_objects = uniq
        return o

    pk = {}
    out = []
    for k, t in enumerate(toks):
        lg = logs[t]
        if lg not in pk:
            pk.clear()
            fr = pickle.load(open(PKL_ROOT + lg + ".pkl", "rb"))
            pk[lg] = {f["token"]: set(f["anns"]["track_tokens"]) for f in fr}
        mc = pickle.loads(lzma.decompress(open(f"{MC_ROOT}/{lg}/unknown/{t}/metric_cache.pkl", "rb").read()))
        ego = mc.ego_state
        props = prp["proposals"][ptok[t]].astype(np.float64)
        ts = _get_fixed_timesteps(ego, msamp.time_horizon, msamp.interval_length)
        arrs = []
        for p in props:
            ab = relative_to_absolute_poses(ego.rear_axle, [StateSE2.deserialize(q) for q in p])
            ag = [_se2_vel_acc_to_ego_state(s, [0.0, 0.0], [0.0, 0.0], tt, ego.car_footprint.vehicle_parameters) for s, tt in zip(ab, ts)]
            arrs.append(get_trajectory_as_array(InterpolatedTrajectory([ego] + ag), future, ego.time_point))
        sim = sim_.simulate_proposals(np.stack(arrs), ego)
        scorer._reset(sim, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map)
        scorer._calculate_ego_area()
        ob = mc.observation
        RL = ob.red_light_token
        t0set = {q for q in ob[0].tokens if RL not in q}
        t0real = t0set & pk[lg][t]
        d0 = mk_obs(ob, [{q: m[q] for q in m.tokens if q in t0real} for m in ob._occupancy_maps], ob.unique_objects)
        out.append({"token": t, "k": k, "ref": ref[t], "scorer": copy.copy(scorer), "geo": K.ttc_geometry(scorer), "c": ob, "d0": d0})
    _CACHE["rig"] = (ref, out)
    return _CACHE["rig"]


def _bits(sc, obs, geo, mapfree):
    nc, ft = K.nc_run(sc, obs, mapfree=mapfree)
    ttc, tf = K.ttc_run(sc, obs, geo, mapfree=mapfree)
    return nc, ft, ttc, tf


def _count(sm, r, obs_key, mapfree, var):
    got = _bits(r["scorer"], r[obs_key], r["geo"], mapfree)
    ref = tuple(r["ref"][f"{p}_{var}"] for p in ("nc", "ft", "ttc", "tf"))
    return [int((g == e).sum()) for g, e in zip(got, ref)]


# ---------------------------------------------------------------------------------------------------- identity with ttc_dump_mft.py
def test_identity_mft_d0m_all_proposals_and_all_fields():
    sm, rig = _rig()
    tot = np.zeros(4, int)
    for r in rig:
        c = _count(sm, r, "d0", True, "d0m")
        tot += c
        assert c == [64, 64, 64, 64], (r["token"], c)
    print("IDENTITY d0m (nc,ft,ttc,tf) matches:", tot.tolist(), "of", 64 * len(rig))


def test_identity_map_mode_reproduces_d0_and_cache_c_controls():
    sm, rig = _rig()
    for r in rig:
        assert _count(sm, r, "d0", False, "d0") == [64, 64, 64, 64], r["token"]
        assert _count(sm, r, "c", False, "c") == [64, 64, 64, 64], r["token"]


def test_identity_has_power_mft_differs_from_map_on_some_proposal():
    """vacuity guard: d0m must differ from d0 in the reference, else the identity above could pass with mapfree ignored."""
    sm, rig = _rig()
    diff = 0
    for r in rig:
        diff += int((r["ref"]["nc_d0m"] != r["ref"]["nc_d0"]).sum() + (r["ref"]["ttc_d0m"] != r["ref"]["ttc_d0"]).sum())
    assert diff >= 10, "reference d0m == d0 almost everywhere: the identity cannot distinguish MF-T from the map logic"
    print("reference d0m != d0 in", diff, "nc+ttc cells")


def test_mono_mft_veto_superset_of_map_veto():
    sm, rig = _rig()
    for r in rig:
        nm, _, tm, _ = _bits(r["scorer"], r["d0"], r["geo"], False)
        nf, _, tf_, _ = _bits(r["scorer"], r["d0"], r["geo"], True)
        v_map = ~K.veto_keep(nm, tm)
        v_mft = ~K.veto_keep(nf, tf_)
        assert (v_mft | ~v_map).all(), "MF-T missed a proposal that the map logic vetoes"


# ---------------------------------------------------------------------------------------------------- CTRL-NOMAP
def test_ctrl_nomap_stub_raises_on_any_access():
    stub = K._MapStub("x")
    for f in (lambda: stub.foo, lambda: stub[0, 1], lambda: stub(), lambda: len(stub), lambda: bool(stub), lambda: list(stub), lambda: np.asarray(stub)):
        with pytest.raises(AssertionError, match="CTRL-NOMAP"):
            f()


def test_ctrl_nomap_mft_runs_with_map_objects_stubbed_and_bits_equal_unstubbed():
    sm, rig = _rig()
    for r in rig:
        sc = K.forbid_map(r["scorer"])
        stubbed = _bits(sc, r["d0"], r["geo"], True)                     # must not touch _ego_areas / _drivable_area_map
        plain = _bits(r["scorer"], r["d0"], r["geo"], True)
        for a, b in zip(stubbed, plain):
            assert (a == b).all()
        # the same on the cache's own observation (agents present at all steps)
        for a, b in zip(_bits(sc, r["c"], r["geo"], True), _bits(r["scorer"], r["c"], r["geo"], True)):
            assert (a == b).all()


def test_ctrl_nomap_regression_arm_map_mode_under_stub_raises():
    """deliberate regression: with mapfree OFF the same stubbed run must touch the map and raise.  If this ever stops raising, the NOMAP test above is vacuous."""
    sm, rig = _rig()
    raised = 0
    for r in rig:
        sc = K.forbid_map(r["scorer"])
        try:
            _bits(sc, r["d0"], r["geo"], False)
        except AssertionError as e:
            assert "CTRL-NOMAP" in str(e)
            raised += 1
    assert raised >= 1, "map-logic mode never touched the stub on any smoke token: CTRL-NOMAP has no power here"
    print("regression arm raised on", raised, "of", len(rig), "tokens")


def test_mapfree_must_be_explicit_bool():
    sm, rig = _rig()
    r = rig[0]
    for bad in (None, 1, "true"):
        with pytest.raises(TypeError):
            K.nc_run(r["scorer"], r["d0"], mapfree=bad)
        with pytest.raises(TypeError):
            K.ttc_run(r["scorer"], r["d0"], r["geo"], mapfree=bad)
    with pytest.raises(TypeError):
        K.nc_run(r["scorer"], r["d0"])                                    # no default: a caller cannot silently pick the map logic
