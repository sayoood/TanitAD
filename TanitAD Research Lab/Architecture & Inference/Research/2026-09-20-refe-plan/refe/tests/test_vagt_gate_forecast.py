"""B-F3 gate tests for the STAGED vagt_gate.py (gate_stage/): the three forecast profiles on a SYNTHETIC fixture (tiny trunk, 3-log synthetic label store, synthetic frames,
synthetic history through FCST_TEST_HIST).  CPU, no real data.  Run (tanitad venv):

    CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -p no:cacheprovider test_vagt_gate_forecast.py        (from gate_stage/)

For every check: the unmutated fixture PASSES, and every deliberate-regression arm makes ITS check FAIL.  In the LANDED layout this file lands as refe/tests/test_vagt_gate_forecast.py
(its path insert resolves refe/ as the parent of tests/)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STAGE = HERE if (HERE / "vagt_gate.py").is_file() else HERE.parent             # gate_stage/ here, refe/ when landed (tests/ is a child)
FCST_BUILD = HERE.parent if HERE.name == "gate_stage" else HERE.parent
PARENT_BUILD = Path(__file__).resolve().parents[3] / "build"                    # vagt/build (vagt_paths, agent_head, vagt_train); landed: they are all next to vagt_gate.py
for p in (str(PARENT_BUILD), str(STAGE), str(FCST_BUILD), str(FCST_BUILD / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest

import vagt_paths  # noqa: E402  (vagt/build: imports REFe / gate_checks from the tip export)

vagt_paths.ensure_paths()
sys.path.insert(0, str(STAGE))                                                  # the STAGED vagt_gate must shadow vagt/build/vagt_gate.py
import gate_checks as C  # noqa: E402
import vagt_gate as VG  # noqa: E402  (THE STAGED ONE: gate_stage is first on sys.path)

assert Path(VG.__file__).resolve().parent == STAGE.resolve(), VG.__file__
import forecast_train as FT  # noqa: E402
import test_forecast_train as TFT  # noqa: E402  (its synthetic store writer)

LIVE_GATE = Path(__file__).resolve().parents[3] / "build" / "vagt_gate.py"
HF = ("refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep")
OLD = ("refe_vagt_f0", "refe_vagt_f8", "refe_vagt_f8_s1", "refe_vagt_f8_shuf")
TINY = dict(TFT.TINY, cameras=list(TFT.TINY["cameras"]))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture(scope="module")
def F(tmp_path_factory):
    import vagt_labels as VL
    root = tmp_path_factory.mktemp("gfc")
    store = root / "store"
    store.mkdir()
    TFT._write_store(store)
    old = {k: os.environ.get(k) for k in ("VAGT_LABEL_STORE", "VAGT_TEST_MODEL_CFG")}
    os.environ["VAGT_LABEL_STORE"] = str(store)
    os.environ["VAGT_TEST_MODEL_CFG"] = json.dumps(TINY)
    VL.read_log.cache_clear()
    VG.TEST_ENV["FCST_TEST_HIST"] = "synthetic"
    inc, exc, keys = root / "inc.txt", root / "hc.txt", root / "hf_keys.txt"
    inc.write_bytes(("\n".join(TFT.LOGS) + "\n").encode())
    exc.write_bytes(("\n".join(TFT.HC40) + "\n").encode())
    keys.write_bytes("".join(f"{lg} {TFT._tok(lg, i)}\n" for lg in TFT.LOGS for i in range(2, TFT.NTOK)).encode())
    r = subprocess.run([sys.executable, str(Path(vagt_paths.__file__).resolve().parent / "make_smoke_fixture.py"), str(root / "fx")], capture_output=True, text=True, encoding="utf-8", env=dict(os.environ))
    fx = json.loads(r.stdout.strip().splitlines()[-1])
    yield {"root": root, "store": store, "inc": inc, "exc": exc, "keys": keys, "fx": fx}
    VG.TEST_ENV.clear()
    for k, v in old.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    VL.read_log.cache_clear()


def profiles_for(F, suite=()):
    return VG.profiles(ckpt_sha256=F["fx"]["ckpt_sha256"], exclude_sha256=sha(F["exc"]), hc40_logs=len(TFT.HC40), include_sha256=sha(F["inc"]), include_logs=len(TFT.LOGS), pool_keys=20,
                       frame_index_sha256=F["fx"]["frame_index_sha256"], suite=list(suite), smoke_extra=["--vagt-smoke-synth-frames", "--vagt-smoke-pool", "hc40"],
                       hf_keys_sha256=sha(F["keys"]), hf_pool_keys=16)


def prof_for(F, name):
    P = profiles_for(F)[name]
    P["required_flags"] = {**P["required_flags"], "--vagt-batch": "2", "--vagt-max-updates": "3", "--vagt-workers": "0", "--vagt-warmup": "1"}
    return P


def argv_for(F, name, out):
    P = prof_for(F, name)
    paths = {"--vagt-ckpt": F["fx"]["ckpt"], "--vagt-labels": str(F["store"]), "--vagt-exclude-logs": str(F["exc"]), "--vagt-include-logs": str(F["inc"]), "--vagt-frames": str(F["root"] / "none"),
             "--vagt-frame-index": F["fx"]["frame_index"], "--vagt-calib": "", "--vagt-out": str(out), "--vagt-hist-keys": str(F["keys"])}
    a = []
    for k, v in {**paths, **{k: v for k, v in P["required_flags"].items() if v is not None}}.items():
        if k in P["required_flags"]:
            a += [k, v]
    return a


def run(F, name, checks, arm=None, tag="base"):
    out = F["root"] / f"out_{tag}_{name}"
    ev = {}
    P = prof_for(F, name)
    old = os.environ.pop("TANITAD_GATE_ARM", None)
    try:
        VG.run_checks(P, argv_for(F, name, out / "run"), None, out, want=list(checks), emit=lambda e: ev.__setitem__(e["check"], e), arm=arm, rehearsal=True, data={}, suite=None)
    finally:
        if old is not None:
            os.environ["TANITAD_GATE_ARM"] = old
    return ev


def st(ev, c):
    return ev.get(c, {}).get("status"), "; ".join(ev.get(c, {}).get("reasons", []))[:300]


def _raises(fn):
    try:
        fn()
    except (SystemExit, ValueError):
        return True
    return False


# ---------------------------------------------------------------- registration, pins, routing (no subprocess)
def test_old_arms_are_byte_identical_to_the_live_gate():
    """the four VAGT profile dicts (so their fingerprints) do not move: the live gate and the staged gate produce the same repr, with the suite path removed (it is HERE-relative)."""
    if not LIVE_GATE.is_file():     # LANDED layout: there is no separate vagt/build/vagt_gate.py; the staged gate IS the live one (the old-arm pin was checked at stage time, against the tip blob)
        pytest.skip("landed layout: no separate live vagt_gate.py to compare against")
    spec = importlib.util.spec_from_file_location("vagt_gate_live", str(LIVE_GATE))
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    pl, ps = live.profiles(suite=[]), VG.profiles(suite=[])
    assert sorted(pl) == sorted(OLD) and set(ps) == set(OLD) | set(HF) and len(ps) == 7
    for n in OLD:
        assert repr(sorted(pl[n].items())) == repr(sorted(ps[n].items())), f"{n} moved"
    assert live.ARMS == VG.ARMS and live.REGISTERED == VG.REGISTERED and live.HEAD_PARAMS == VG.HEAD_PARAMS


def test_three_forecast_profiles_registered_with_the_card_levers():
    P = VG.profiles(suite=[])
    for n, (fut, seed, dr, hf, mode, ego) in VG.ARMS_HF.items():
        p = P[n]
        rf = p["required_flags"]
        assert (rf["--vagt-hist-frames"], rf["--vagt-hist-mode"], rf["--vagt-hist-ego"], rf["--vagt-seed"], rf["--vagt-label-derange"]) == (str(hf), mode, str(ego), str(seed), "0")
        assert rf["--vagt-hist-keys-sha256"] == "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9" and rf["--vagt-hist-keys"] is None
        assert "--vagt-hist-keys" in p["data_flags"] and p["pool_keys"] == 15571 and p["head_params"] == 2398757 == 2396965 + 768 + 1024
        assert p["parser_module"] == "forecast_train" and p["config_cls"] == "ForecastTrainConfig" and p["mintable"] is False and "12f583f7" in p["card"]
    assert (VG.ARMS_HF["refe_vagt_hf8"][3:], VG.ARMS_HF["refe_vagt_hf8_s1"][1], VG.ARMS_HF["refe_vagt_hf8_rep"][4]) == ((3, "true", 1), 1, "repeat")
    rf = {n: P[n]["required_flags"] for n in HF}
    diff = lambda a, b: sorted(k for k in rf[a] if rf[a][k] != rf[b][k])      # noqa: E731
    assert diff("refe_vagt_hf8", "refe_vagt_hf8_s1") == ["--vagt-seed"] and diff("refe_vagt_hf8", "refe_vagt_hf8_rep") == ["--vagt-hist-mode"]      # one lever each (the attribution arm)


def test_every_parser_dest_of_the_forecast_trainer_has_a_dvb_entry_and_a_missing_one_is_refused(F, monkeypatch):
    dests = {x.dest for x in FT.build_parser()._actions if x.dest != "help"}
    assert dests <= set(VG.DVB) and {"vagt_hist_frames", "vagt_hist_mode", "vagt_hist_ego", "vagt_hist_keys", "vagt_hist_keys_sha256"} <= set(VG.DVB)
    P = prof_for(F, "refe_vagt_hf8")
    a = argv_for(F, "refe_vagt_hf8", F["root"] / "ro")
    assert VG.refusals(P, a) == []
    for d in ("vagt_hist_frames", "vagt_hist_mode", "vagt_hist_ego", "vagt_hist_keys", "vagt_hist_keys_sha256"):
        monkeypatch.setitem(VG.DVB, d, VG.DVB[d])
        saved = VG.DVB.pop(d)
        try:
            assert any(d in r and "NO G-DVB entry" in r for r in VG.refusals(P, a)), d
            ev = VG.check_dvb(P, a, F["root"] / "w_nodvb", {})
            assert ev["status"] == "FAIL" and "no G-DVB entry" in " ".join(ev["reasons"])
        finally:
            VG.DVB[d] = saved


def test_routing_and_pinning(F):
    Ps = {n: prof_for(F, n) for n in HF}
    A = {n: argv_for(F, n, F["root"] / f"ro_{n}") for n in HF}
    for n in HF:
        assert VG.refusals(Ps[n], A[n]) == [] and VG.profile_name_for_argv(A[n]) == n
    assert any("PINS --vagt-seed 0" in r for r in VG.refusals(Ps["refe_vagt_hf8"], A["refe_vagt_hf8_s1"]))
    assert any("PINS --vagt-hist-mode true" in r for r in VG.refusals(Ps["refe_vagt_hf8"], A["refe_vagt_hf8_rep"]))
    old = argv_for(F, "refe_vagt_hf8", F["root"] / "ro_o")
    k = old.index("--vagt-hist-frames")
    no_hist = old[:k] + old[k + 2:]
    assert any("does not NAME --vagt-hist-frames" in r for r in VG.refusals(Ps["refe_vagt_hf8"], no_hist))                # a history flag must be NAMED
    k2 = old.index("--vagt-hist-ego")
    assert any("does not NAME --vagt-hist-ego" in r for r in VG.refusals(Ps["refe_vagt_hf8"], old[:k2] + old[k2 + 2:]))
    bad_ego = list(old)
    bad_ego[bad_ego.index("--vagt-hist-ego") + 1] = "0"
    assert any("PINS --vagt-hist-ego 1" in r for r in VG.refusals(Ps["refe_vagt_hf8"], bad_ego))
    assert _raises(lambda: VG.profile_name_for_argv(bad_ego))                                                                 # (3, true, ego 0): no registered arm
    z = list(old)
    z[z.index("--vagt-hist-frames") + 1] = "0"
    assert _raises(lambda: VG.profile_name_for_argv(z))                                                                       # hist-frames 0 has no profile
    sha_bad = list(old)
    sha_bad[sha_bad.index("--vagt-hist-keys-sha256") + 1] = "0" * 64
    assert any("PINS --vagt-hist-keys-sha256" in r for r in VG.refusals(Ps["refe_vagt_hf8"], sha_bad))
    # an OLD-arm profile refuses a history argv (the flags are not registered), and routes old argvs unchanged
    Pold = profiles_for(F)["refe_vagt_f8"]
    assert any("--vagt-hist-frames, which the arm does not register" in r for r in VG.refusals(Pold, A["refe_vagt_hf8"]))
    assert VG.profile_name_for_argv([x for x in ["--vagt-fut-steps", "8", "--vagt-seed", "1", "--vagt-label-derange", "0"]]) == "refe_vagt_f8_s1"


def test_forecast_trainer_launch_gates_refuse_a_regression_env_and_a_missing_token(F):
    assert FT.FORBIDDEN_ENV_PREFIXES[-1] == "FCST_TEST_" and "FCST_MUTATE_" in FT.FORBIDDEN_ENV_PREFIXES and VG.TEST_ENV.get("FCST_TEST_HIST") == "synthetic"


# ---------------------------------------------------------------- the checks, on the synthetic fixture
@pytest.fixture(scope="module")
def base(F):
    return run(F, "refe_vagt_hf8", ["G-HYG", "G-DVB", "G-LIVE", "G-EVAL"])


def test_clean_hf8_passes_hyg_dvb_live_eval(base):
    for c in ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL"):
        assert st(base, c)[0] == "PASS", (c, st(base, c))
    d = base["G-DVB"]["details"]
    assert d["hist_built"]["hist_frames"] == 3 and d["hist_built"]["hist_keys_n"] == 16 and d["hist_built"]["n_hist_params"] == 3 * 256 + 3 * 256 + 256
    assert d["schedule"] == {"steps_per_epoch": 8, "epoch_cap_updates": 16, "total_updates": 3}
    pr = base["G-LIVE"]["details"]["probe"]
    assert pr["live"]["e_time_grad_abs"] > 0 and pr["live"]["w_ego_grad_abs"] > 0 and pr["zero_w"]["e_time_grad_abs"] == 0.0 and pr["zero_w"]["w_ego_grad_abs"] == 0.0


@pytest.mark.parametrize("arm", ["fcst_dvb_hist_frames_drift", "fcst_dvb_hist_mode_drift", "fcst_dvb_hist_ego_drift", "fcst_dvb_hist_keys_ignored", "fcst_dvb_hist_keys_sha_unbound"])
def test_each_new_flag_dvb_regression_arm_makes_g_dvb_fail(F, arm):
    ev = run(F, "refe_vagt_hf8", ["G-DVB"], arm=arm, tag=arm)
    s, why = st(ev, "G-DVB")
    assert s == "FAIL", f"{arm} did not fail G-DVB: {s} {why}"
    assert "hist" in why.lower(), why


def test_hist_mode_arm_names_the_mode_and_the_rep_profile_passes_clean(F):
    ev = run(F, "refe_vagt_hf8_rep", ["G-DVB", "G-LIVE"])
    assert st(ev, "G-DVB")[0] == "PASS" and st(ev, "G-LIVE")[0] == "PASS", (st(ev, "G-DVB"), st(ev, "G-LIVE"))
    assert ev["G-DVB"]["details"]["hist_built"]["hist_mode"] == "repeat"
    ev2 = run(F, "refe_vagt_hf8_rep", ["G-DVB"], arm="fcst_dvb_hist_mode_drift", tag="rep_drift")
    assert st(ev2, "G-DVB")[0] == "FAIL" and "hist_mode" in st(ev2, "G-DVB")[1]


def test_live_regression_w_ego_term_dropped_makes_g_live_fail(F):
    ev = run(F, "refe_vagt_hf8", ["G-LIVE"], arm="fcst_live_ego_term_dropped", tag="egodrop")
    s, why = st(ev, "G-LIVE")
    assert s == "FAIL" and "W_ego" in why, (s, why)


def test_inherited_regression_arms_still_fail_on_the_forecast_profile(F):
    s, why = st(run(F, "refe_vagt_hf8", ["G-HYG"], arm="vagt_hyg_cfg_guard_removed", tag="hyg"), "G-HYG")
    assert s == "FAIL", (s, why)
    s, why = st(run(F, "refe_vagt_hf8", ["G-DVB"], arm="vagt_dvb_new_flag", tag="nf"), "G-DVB")
    assert s == "FAIL", (s, why)
    s, why = st(run(F, "refe_vagt_hf8", ["G-DVB"], arm="vagt_dvb_epochs_drift", tag="ep"), "G-DVB")
    assert s == "FAIL", (s, why)


def test_ckpt_round_trip_determinism_and_seed_reach_for_the_history_head(F):
    ev = run(F, "refe_vagt_hf8", ["G-CKPT"], tag="ckpt")
    assert st(ev, "G-CKPT")[0] == "PASS", st(ev, "G-CKPT")
    ev2 = run(F, "refe_vagt_hf8", ["G-CKPT"], arm="vagt_ckpt_head_dropped", tag="ckptarm")
    assert st(ev2, "G-CKPT")[0] == "FAIL"
