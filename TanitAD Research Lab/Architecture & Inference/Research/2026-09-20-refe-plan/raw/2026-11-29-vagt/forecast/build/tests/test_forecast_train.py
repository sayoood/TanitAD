"""B-F2/B-F3 trainer tests (forecast_train.py), CPU, SYNTHETIC only: a tiny REFe (width 32, 2 cameras, 32x64), a 3-log synthetic label store, synthetic frames, a synthetic history index.
No real trunk, no real data, < 300 MB.   Run:  CUDA_VISIBLE_DEVICES=-1 python -m pytest -q -p no:cacheprovider test_forecast_train.py   (tanitad venv)
Mutation arms (each must be RED, recorded in TEST_RUN.txt): FCST_TEST_MUTANT=hist0_loss (hist-0 head loses parity), =repeat_noclone (repeat mode feeds the true history)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

import forecast_train as FT
import hist_frames as H

VTR, VT, VL, AH, FH = FT.VTR, FT.VT, FT.VL, FT.AH, FT.FH
TINY = {"width": 32, "depth": 2, "heads": 2, "img_h": 32, "img_w": 64, "n_cameras": 2, "cameras": ("CAM_F0", "CAM_L0"), "lora_rank": 4, "reg_heads": 2}
LOGS = ("ZZfc_logA", "ZZfc_logB")
HC40 = ("ZZfc_logC",)
NTOK = 10


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tok(log, i):
    return f"{log[-1].lower()}{i:03d}"


def _write_store(root: Path):
    rng = np.random.default_rng(0)
    for lg in LOGS + HC40:
        n_per, toks = 3, [_tok(lg, i) for i in range(NTOK)]
        N = NTOK * n_per
        box = np.zeros((N, 8), np.float32)
        box[:, 0] = rng.uniform(-20, 60, N)
        box[:, 1] = rng.uniform(-20, 20, N)
        box[:, 2] = rng.uniform(-3, 3, N)
        box[:, 3:5] = rng.uniform(1, 5, (N, 2))
        box[:, 6:8] = rng.normal(0, 3, (N, 2))
        fut = np.repeat(box[:, None, :3], 8, 1) + rng.normal(0, 1, (N, 8, 3)).astype(np.float32)
        fm = rng.random((N, 8)) > 0.3
        np.savez(root / f"{lg}.npz", tokens=np.array(toks), obj_off=np.arange(0, N + 1, n_per), box=box, cls=rng.integers(0, 3, N), fut=fut, fmask=fm, sc_fut=fut, sc_mask=fm)


FakeHist = FT.SyntheticHist


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    root = tmp_path_factory.mktemp("fcst")
    store = root / "store"
    store.mkdir()
    _write_store(store)
    old = os.environ.get("VAGT_LABEL_STORE")
    os.environ["VAGT_LABEL_STORE"] = str(store)
    VL.read_log.cache_clear()
    sys.path.insert(0, str(Path(VT.__file__).resolve().parent))
    from model import REFe, REFeConfig
    torch.manual_seed(7)
    model = REFe(REFeConfig(**TINY))
    idx = {"format": "vdt_frame_index/1", "cams": list(TINY["cameras"]),
           "logs": {lg: {t: [f"{lg}/{c}/{t}.jpg" for c in TINY["cameras"]] for t in VL.log_tokens(lg)} for lg in LOGS + HC40}}
    ip = root / "frame_index.json"
    ip.write_text(json.dumps(idx), encoding="utf-8")
    incl, excl, keys = root / "incl.txt", root / "excl.txt", root / "keys.txt"
    incl.write_bytes(("\n".join(LOGS) + "\n").encode())
    excl.write_bytes(("\n".join(HC40) + "\n").encode())
    keys.write_bytes("".join(f"{lg} {_tok(lg, i)}\n" for lg in LOGS for i in range(2, NTOK)).encode())
    yield {"root": root, "model": model, "idx": ip, "incl": incl, "excl": excl, "keys": keys, "ctx_dim": int(model.scene_proj.out_features)}
    if old is None:
        os.environ.pop("VAGT_LABEL_STORE", None)
    else:
        os.environ["VAGT_LABEL_STORE"] = old
    VL.read_log.cache_clear()


_N = [0]


def argv_for(fx, *, frames=3, mode="true", ego=1, seed=0, derange=0, steps=0, extra=(), keys=True, hist=True, fut=8):
    _N[0] += 1
    out = fx["root"] / f"out{_N[0]}"
    a = ["--vagt-ckpt", "x.pt", "--vagt-ckpt-sha256", "ab" * 32, "--vagt-labels", "unused", "--vagt-exclude-logs", str(fx["excl"]), "--vagt-exclude-sha256", _sha(fx["excl"].read_bytes()),
         "--vagt-include-logs", str(fx["incl"]), "--vagt-include-sha256", _sha(fx["incl"].read_bytes()), "--vagt-frames", "unused", "--vagt-frame-index", str(fx["idx"]),
         "--vagt-frame-index-sha256", _sha(fx["idx"].read_bytes()), "--vagt-out", str(out), "--vagt-seed", str(seed), "--vagt-max-updates", "6", "--vagt-batch", "2", "--vagt-accum", "1",
         "--vagt-epochs", "2", "--vagt-lr", "0.0002", "--vagt-warmup", "2", "--vagt-ctx-dim", str(fx["ctx_dim"]), "--vagt-width", "32", "--vagt-heads", "4", "--vagt-depth", "2",
         "--vagt-queries", "8", "--vagt-fut-steps", str(fut), "--vagt-fut-source", "obs", "--vagt-w-exist", "1.0", "--vagt-w-cls", "1.0", "--vagt-w-box", "0.2", "--vagt-w-yaw", "1.0",
         "--vagt-w-vel", "0.1", "--vagt-w-fut", "0.1" if fut else "0.0", "--vagt-label-derange", str(derange)]
    if hist:
        a += ["--vagt-hist-frames", str(frames), "--vagt-hist-mode", mode, "--vagt-hist-ego", str(ego),
              "--vagt-hist-keys", str(fx["keys"]) if (keys and frames) else "", "--vagt-hist-keys-sha256", _sha(fx["keys"].read_bytes()) if (keys and frames) else ""]
    if steps:
        a += ["--vagt-smoke-steps", str(steps), "--vagt-smoke-synth-frames"]
    return a + list(extra), out


def run_ft(fx, argv, env=None):
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        return FT.run(argv, _model=fx["model"], _hist=FakeHist())
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def rows(out: Path):
    return [json.loads(x) for x in (out / "smoke.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


# ---------------------------------------------------------------- flags and keys
@pytest.mark.parametrize("flag", ["--vagt-hist-frames", "--vagt-hist-mode", "--vagt-hist-ego", "--vagt-hist-keys", "--vagt-hist-keys-sha256"])
def test_every_new_flag_is_required_with_no_default(fx, flag):
    a, _ = argv_for(fx, steps=1)
    k = a.index(flag)
    with pytest.raises(SystemExit):
        FT.build_parser().parse_args(a[:k] + a[k + 2:])
    d = {x.dest: x for x in FT.build_parser()._actions}[flag[2:].replace("-", "_")]
    assert d.required and d.default is None


def test_new_flags_are_in_the_config_and_the_parser_one_to_one(fx):
    dests = {x.dest for x in FT.build_parser()._actions if x.dest != "help"}
    assert {"vagt_" + f.name for f in dataclasses.fields(FT.ForecastTrainConfig)} == dests
    with pytest.raises(AttributeError):
        a, _ = argv_for(fx, steps=1)
        cfg = FT.build_config(FT.build_parser().parse_args(a))
        cfg._undeclared = 1                                  # the frozen guard (G-HYG)


def test_hist_flag_coherence_is_refused(fx):
    for kw in (dict(frames=0, ego=1, keys=False), dict(frames=0, mode="repeat", keys=False), dict(frames=3, keys=False)):
        a, _ = argv_for(fx, steps=1, **kw)
        a2 = a if kw.get("frames") else a
        with pytest.raises(SystemExit) as e:
            run_ft(fx, a2)
        assert "REFUSED" in str(e.value)


def test_keys_sha_mismatch_is_refused(fx):
    a, _ = argv_for(fx, steps=1)
    k = a.index("--vagt-hist-keys-sha256")
    a[k + 1] = "0" * 64
    with pytest.raises(SystemExit) as e:
        run_ft(fx, a)
    assert "sha256" in str(e.value) and "REFUSED" in str(e.value)


def test_key_outside_the_pool_or_store_is_refused(fx, tmp_path):
    for line, why in ((f"{HC40[0]} {_tok(HC40[0], 3)}\n", "not a training-pool log"), (f"{LOGS[0]} nosuchtoken\n", "no such token")):
        p = tmp_path / "k.txt"
        p.write_bytes(line.encode())
        with pytest.raises(SystemExit) as e:
            FT.read_hf_keys(str(p), _sha(p.read_bytes()), set(LOGS))
        assert why in str(e.value)


def test_a_key_outside_the_list_is_refused_by_the_data_path(fx):
    keys = FT.read_hf_keys(str(fx["keys"]), _sha(fx["keys"].read_bytes()), set(LOGS))
    index = FT.HfKeyIndex(keys[:4])
    fr = VTR.SynthFrames(2, 32, 64)
    ds = FT.HistData(index, fr, None, FakeHist(), "true", 8, "obs")
    assert ds[0][0].shape == (3, 2, 3, 32, 64)
    outside = keys[5]
    assert not index.contains(*outside)
    with pytest.raises(FT.KeyOutsideList):
        ds.fetch(*outside)


def test_missing_history_is_refused_never_substituted(fx):
    k = (LOGS[0], _tok(LOGS[0], 1))                          # token 1 of a log: no t0 - 1.0 s frame
    ds = FT.HistData(FT.HfKeyIndex([k, (LOGS[0], _tok(LOGS[0], 5))]), VTR.SynthFrames(2, 32, 64), None, FakeHist(), "true", 8, "obs")
    with pytest.raises(H.MissingHistory):
        ds[0]
    assert ds[1][0].shape[0] == 3


# ---------------------------------------------------------------- history content: slots, repeat mode (CTRL-REP-ID), slot order
def test_true_slots_are_distinct_and_in_fixed_order(fx):
    ds = FT.HistData(FT.HfKeyIndex([(LOGS[0], _tok(LOGS[0], 5))]), VTR.SynthFrames(2, 32, 64), None, FakeHist(), "true", 8, "obs")
    imgs, ego, _, _ = ds[0]
    fr = VTR.SynthFrames(2, 32, 64)
    for s in range(3):
        assert torch.equal(imgs[s], torch.from_numpy(fr.load(LOGS[0], _tok(LOGS[0], 5 - s)))), f"slot {s} is not the frame of token 5 - {s}"
    assert not torch.equal(imgs[0], imgs[1]) and not torch.equal(imgs[1], imgs[2])
    assert torch.allclose(ego[0], torch.zeros(3)) and ego[1, 0] < 0 and ego[2, 0] < ego[1, 0]          # earlier frames are BEHIND the t0 pose (x forward)


def test_repeat_mode_feeds_t0_thrice_with_the_true_ego(fx):
    k = (LOGS[1], _tok(LOGS[1], 6))
    mk = lambda m: FT.HistData(FT.HfKeyIndex([k]), VTR.SynthFrames(2, 32, 64), None, FakeHist(), m, 8, "obs")      # noqa: E731
    it, ie, _, _ = mk("true")[0]
    rt, re_, _, _ = mk("repeat")[0]
    mutant = os.environ.get("FCST_TEST_MUTANT") == "repeat_noclone"
    if mutant:
        rt = it
    assert torch.equal(rt[1], rt[0]) and torch.equal(rt[2], rt[0]), "CTRL-REP-ID: repeat slots are not t0 bit for bit"
    assert torch.equal(rt[0], it[0]) and torch.equal(re_, ie), "repeat keeps t0 and the TRUE ego poses"
    assert not torch.equal(it[1], it[0])


def test_the_trunk_runs_on_every_slot(fx):
    m = fx["model"]
    imgs = torch.rand(2, 3, 2, 3, 32, 64, generator=torch.Generator().manual_seed(1))
    ctx = FT.ctx_from_images(m, imgs, torch.zeros(0), 3)
    assert ctx.shape[:2] == (2, 3) and ctx.shape[-1] == fx["ctx_dim"]
    with torch.no_grad():
        for s in range(3):
            assert torch.allclose(ctx[:, s], VT.visual_ctx(m, imgs[:, s], None), atol=1e-5), f"slot {s}"
    assert not torch.allclose(ctx[:, 0], ctx[:, 1])


# ---------------------------------------------------------------- hist-frames 0 == the parent trainer
def test_hist0_loss_equals_the_parent_on_a_fixed_batch(fx):
    m = fx["model"]
    torch.manual_seed(0)
    img = torch.rand(2, 2, 3, 32, 64, generator=torch.Generator().manual_seed(2))
    tg = VL.collate_targets([VL.token_targets(LOGS[0], _tok(LOGS[0], i), fut_steps=8) for i in (3, 4)], fut_steps=8)
    cfg0 = AH.VagtConfig(ctx_dim=fx["ctx_dim"], width=32, heads=4, depth=2, n_queries=8, fut_steps=8, seed=3)
    parent = AH.build_head(cfg0)
    child = FH.build_forecast_head(FH.ForecastConfig(**dataclasses.asdict(cfg0), hist_frames=0, hist_ego=0))
    with torch.no_grad():
        ctx_p, ctx_c = VT.visual_ctx(m, img, None), FT.ctx_from_images(m, img, torch.zeros(0), 0)
    assert torch.equal(ctx_p, ctx_c)
    if os.environ.get("FCST_TEST_MUTANT") == "hist0_loss":
        child.fut.bias.data.add_(1e-3)                      # deliberate regression: hist-0 head no longer equals the parent
    Lp, Lc = AH.vagt_loss(parent(ctx_p), tg), AH.vagt_loss(child(ctx_c), tg)
    assert all(torch.equal(Lp[k], Lc[k]) for k in ("total", "exist", "cls", "box", "yaw", "vel", "fut")), {k: (float(Lp[k]), float(Lc[k])) for k in ("total", "fut")}


def test_hist0_run_reproduces_the_parent_run_bit_for_bit(fx):
    """the whole trainer: same argv (minus the history flags) -> the parent's vagt_train.run and forecast_train.run give the same per-step losses and the same trained head."""
    ap, outp = argv_for(fx, hist=False, steps=3, seed=4)
    af, outf = argv_for(fx, frames=0, mode="true", ego=0, keys=False, steps=3, seed=4)
    assert VTR.run(ap, _model=fx["model"]) == 0
    assert run_ft(fx, af) == 0
    tp = [r for r in rows(outp) if r["event"] == "train"]
    tf = [r for r in rows(outf) if r["event"] == "train"]
    assert len(tp) == len(tf) == 3
    for a, b in zip(tp, tf):
        assert all(a[k] == b[k] for k in ("total", "exist", "cls", "box", "yaw", "vel", "fut", "head_grad_abs")), (a, b)
    hp = torch.load(outp / "vagt_head.pt", map_location="cpu", weights_only=False)
    hf = torch.load(outf / "vagt_head.pt", map_location="cpu", weights_only=False)
    assert hp["format"] == "vagt_head/1" and hf["format"] == FT.FORMAT == "vagt_forecast_head/1"
    assert list(hp["head"]) == list(hf["head"]) and all(torch.equal(hp["head"][k], hf["head"][k]) for k in hp["head"])
    bp, bf = json.loads((outp / "built.json").read_text()), json.loads((outf / "built.json").read_text())
    assert bp["head_params"] == bf["head_params"] and bf["hist_frames"] == 0 and bf["n_hist_params"] == 0 and bf["n_slots"] == 1


# ---------------------------------------------------------------- one step runs; gradients; the zero control
def test_smoke_step_runs_and_new_params_get_gradients_with_trunk_exactly_zero(fx):
    a, out = argv_for(fx, steps=2)
    assert run_ft(fx, a) == 0
    pr = json.loads((out / "done.json").read_text())["probe"]
    L, Z, P = pr["live"], pr["zero_w"], pr["positive_control"]
    d = fx["ctx_dim"]
    assert L["e_time_grad_abs"] > 0.0 and L["w_ego_grad_abs"] > 0.0 and torch.isfinite(torch.tensor(L["e_time_grad_abs"]))
    assert L["head_n_zero_grad"] == 0 and L["head_n_with_grad"] == L["head_n"]
    assert L["trunk_n_with_grad"] == 0 and L["trunk_grad_abs_max"] == 0.0                                  # CONTROL: exactly 0.0
    assert Z["head_grad_abs"] == 0.0 and Z["e_time_grad_abs"] == 0.0 and Z["w_ego_grad_abs"] == 0.0        # weight-0 control: tensors of exactly 0.0
    assert P["trunk_grad_abs_max"] > 0.0 and P["trunk_n_with_grad"] > 0                                    # the zero reading is a reading
    done = json.loads((out / "done.json").read_text())
    assert done["trunk_unchanged"] is True and pr["ctx_parity"]["max_abs_diff"] == 0.0
    b = json.loads((out / "built.json").read_text())
    assert (b["hist_frames"], b["hist_mode"], b["hist_ego"], b["n_hist_params"], b["e_time_built"], b["w_ego_built"], b["n_slots"]) == (3, "true", 1, 3 * d + 3 * d + d, True, True, 3)
    assert b["hist_keys_sha256"] == _sha(fx["keys"].read_bytes()) and b["hist_keys_n"] == 16 and b["audit"]["pool_keys"] == 16
    ck = torch.load(out / "vagt_head.pt", map_location="cpu", weights_only=False)
    assert ck["format"] == "vagt_forecast_head/1" and ck["meta"]["hist"]["frames"] == 3 and "e_time" in ck["head"] and "w_ego.weight" in ck["head"]
    pz = np.load(out / "probe.npz")
    assert pz["ctx_in"].shape[1] == 3 and pz["ego_in"].shape == (2, 3, 3)


def test_ego_term_mutation_turns_the_w_ego_gradient_probe_red(fx):
    a, out = argv_for(fx, steps=1)
    assert run_ft(fx, a, env={FT.ARM_ENV: "fcst_live_ego_term_dropped"}) == 0
    L = json.loads((out / "done.json").read_text())["probe"]["live"]
    assert L["w_ego_grad_abs"] == 0.0 and L["e_time_grad_abs"] > 0.0 and any(n.startswith("w_ego") for n in L["head_zero_grad_names"])


def test_hist_ego_0_builds_no_w_ego(fx):
    a, out = argv_for(fx, ego=0, steps=1)
    assert run_ft(fx, a) == 0
    L = json.loads((out / "done.json").read_text())["probe"]["live"]
    b = json.loads((out / "built.json").read_text())
    assert L["w_ego_grad_abs"] is None and not b["w_ego_built"] and b["n_hist_params"] == 3 * fx["ctx_dim"]


def test_repeat_mode_runs_end_to_end(fx):
    a, out = argv_for(fx, mode="repeat", steps=1)
    assert run_ft(fx, a) == 0
    assert json.loads((out / "built.json").read_text())["hist_mode"] == "repeat"


# ---------------------------------------------------------------- build facts and the G-DVB regression arms (what the gate compares)
def build_only(fx, arm=None, **kw):
    a, out = argv_for(fx, extra=["--vagt-build-only"], **kw)
    assert run_ft(fx, a, env={FT.ARM_ENV: arm} if arm else None) == 0
    return json.loads((out / "built.json").read_text()), a


def test_built_levers_equal_the_argv(fx):
    b, a = build_only(fx)
    ns = FT.build_parser().parse_args(a)
    assert (b["hist_frames"], b["hist_mode"], b["hist_ego"], b["hist_keys_sha256"]) == (ns.vagt_hist_frames, ns.vagt_hist_mode, ns.vagt_hist_ego, ns.vagt_hist_keys_sha256)
    assert b["hist_keys_n"] == 16 == b["audit"]["pool_keys"]
    # FCST: the schedule is the epoch cap (the card's sec 3): 16 keys / batch 2 = 8 steps x 2 epochs = 16 < max-updates 20 would bind; here max-updates 6 binds
    assert b["total_updates"] == min(6, 8 * 2) and b["sampler"]["steps_per_epoch"] == 8
    assert b["audit"]["hist_preflight"] == {"keys": 16, "not_ready": 0, "ctrl_failed": 0, "example": None}


def test_epoch_cap_binds_below_max_updates_and_is_floor_based(fx):
    a, out = argv_for(fx, extra=["--vagt-build-only"])
    a[a.index("--vagt-max-updates") + 1] = "100"
    assert run_ft(fx, a) == 0
    b = json.loads((out / "built.json").read_text())
    assert b["total_updates"] == 16 and b["sampler"]["epoch_cap_binds"] is True and b["sampler"]["epoch_cap_updates"] == 16 and b["sampler"]["updates_reachable"] is True


@pytest.mark.parametrize("arm,field,differs", [("fcst_dvb_hist_frames_drift", "hist_frames", lambda b, ns: b["hist_frames"] != ns.vagt_hist_frames),
                                                 ("fcst_dvb_hist_mode_drift", "hist_mode", lambda b, ns: b["hist_mode"] != ns.vagt_hist_mode),
                                                 ("fcst_dvb_hist_ego_drift", "hist_ego", lambda b, ns: b["hist_ego"] != ns.vagt_hist_ego),
                                                 ("fcst_dvb_hist_keys_ignored", "hist_keys_n", lambda b, ns: b["hist_keys_n"] != 16 or b["audit"]["pool_keys"] != 16),
                                                 ("fcst_dvb_hist_keys_sha_unbound", "hist_keys_sha256", lambda b, ns: b["hist_keys_sha256"] != ns.vagt_hist_keys_sha256)])
def test_each_dvb_regression_arm_makes_the_built_value_differ_from_the_argv(fx, arm, field, differs):
    clean, _ = build_only(fx)
    b, a = build_only(fx, arm=arm)
    ns = FT.build_parser().parse_args(a)
    assert not differs(clean, ns), f"clean build already differs on {field}"
    assert differs(b, ns), f"{arm} did not move the built {field}"


def test_a_launch_needs_a_token_and_never_runs_under_a_regression_switch(fx):
    a, _ = argv_for(fx)
    old = os.environ.pop(FT.TOKEN_ENV, None)
    try:
        with pytest.raises(SystemExit) as e:
            run_ft(fx, a)
        assert "no launch-gate token" in str(e.value)
        a2, _ = argv_for(fx)
        with pytest.raises(SystemExit) as e2:
            run_ft(fx, a2, env={"FCST_MUTATE_X": "1"})
        assert "deliberate-regression switch" in str(e2.value)
    finally:
        if old is not None:
            os.environ[FT.TOKEN_ENV] = old


def test_zg_forecast_on_a_real_trainer_checkpoint_and_its_w_ego_regression(fx):
    import zg_forecast as ZG
    a, out = argv_for(fx, steps=2)
    assert run_ft(fx, a) == 0
    ck = torch.load(out / "vagt_head.pt", map_location="cpu", weights_only=False)
    r = ZG.check(ck)
    assert r["PASS"], r["reasons"]
    assert set(r["history_params"]) == {"e_time", "w_ego.weight", "w_ego.bias"} and all(v["exp_avg_abs_sum"] > 0 for v in r["history_params"].values())
    names = [n for n, _ in ZG.rebuild(ck["meta"]["head_config"]).named_parameters()]
    assert not ZG.check(ZG._drop_state(ck, names, "w_ego"))["PASS"]
