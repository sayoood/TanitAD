"""R10S3-TGPSEAM (WP15): the S3 navtest seam exports the TGP goal point.  REACHABILITY from the caller, not "the function works" (CLAUDE.md, built-tested-unreachable).

The chain proven here, hop by hop, on a TINY REAL ``RefCV3Model`` built through the repo's own S3 rig (``stack/tests/test_r10_l8_wiring.py``: ``--r10-tgp`` attached by ``r10_attach``):
  real ``run_bridge8.main`` (loaded by path, UNEDITED) -> per token ``B.run_model8`` (patched by ``r10_s3_tgpseam.install``) -> the model's forward -> ``out["r10_tgp_mu"]`` -> the row's
  ``diag`` -> the real ``run_bridge8.write_seam`` (patched) -> ``seam_<arm>.npz`` -> ``s3_premises.check_seam`` and s3fam's goal-setting cell.
WHAT IS FAKE, and why: the launch tree ``refcv8_bridge`` imports (``boot8``: ``C:/lgs/Lfb47a58376`` + the refcv7 suite) is not in the export, so ``refcv8_bridge`` / ``run_bridge7`` / ``gpu_lock`` are
stand-ins with the banked call structure (the ``2026-12-11-xtac/tests/_tiny.py`` pattern); their ``run_model8`` runs the REAL tiny forward.  The hook point the export relies on -- the real
``run_model8`` calls ``model(fr, **kw)`` (``refcv8_bridge.py:343``) -- is therefore a SOURCE fact, asserted below by reading that line.
CONTROLS: the analytic case pins the head's output to known metres per token (a forward hook on ``model.r10_tgp``) and requires the seam to read exactly those values; the zero control is a build
WITHOUT the head (no key, arrays identical to the unwrapped writer); RED arms drop the export line and break the frame / the unit (source mutants of the module and monkeypatched conversions).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("scipy")

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
INC = KIT.parent
EXP = Path(os.environ.get("R10_EXPORT") or KIT.parents[3])
for _p in (EXP / "stack" / "tests", EXP / "stack" / "scripts", EXP / "stack", EXP / "taniteval"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("TANITEVAL_ROOT", str(EXP / "taniteval"))
S3FAM_CODE = INC / "2026-12-11-s3fam" / "code"
BRIDGE_CODE = INC / "2026-10-19-refcv8-navsim" / "code"
XPATH = KIT / "code" / "r10_s3_tgpseam.py"

import _refcv8_rig as R  # noqa: E402
import test_r10_l8_wiring as W  # noqa: E402  (the repo's S3 tiny-build helpers; its fixtures are not used)

N_TOK = 16                                           # 16 logs of one token: s3fam rules a cell only from MIN_CLUSTERS = 8 logs
TOKENS = tuple(f"tok{i:02d}" for i in range(N_TOK))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def known_mu(i):                                     # exact in float32 and in float64; (x fwd, y left) metres
    return (12.5 + i, -3.25 + 0.5 * i)


# ------------------------------------------------------------------------------------------------------------------------------ the stand-in bridge
class FakeB(types.ModuleType):
    """``refcv8_bridge`` stand-in with the surface ``run_bridge8.main`` reads; ``run_model8`` is the REAL tiny forward (eval, ``no_grad``, ``set_ego_window`` as the real one does)."""

    MUTATION = ""
    FIELDS = ("a",)
    NAVSIM_ONEHOT_KEY, NAVSIM_LEGAL_NAV_CMD, NAV_NAMES8 = "k", {}, ["a", "b", "c", "d"]
    FORWARD_KWARGS = ()
    DERIVED_ARMS = {}
    ARMS8 = {"R8_LEGAL": {"frames": "ST", "nav": "cmd", "speed": "legal", "seed": 0}, "R8_LEGAL_s1": {"frames": "ST", "nav": "cmd", "speed": "legal", "seed": 1}}

    def __init__(self, cfg, model, pin=False):
        super().__init__("refcv8_bridge")
        self.cfg, self.model, self.pin = cfg, model, pin
        self.tok = None
        self.outs = {}
        self.R6 = types.SimpleNamespace(B2=types.SimpleNamespace(md5_file=lambda p: "0" * 32))
        if pin and getattr(model, "r10_tgp", None) is not None:
            self.cur = {"mu": None}
            model.r10_tgp.register_forward_hook(lambda _m, _i, o: (self.cur["mu"].expand(o[0].shape[0], 2).clone().to(o[0].dtype), o[1]))

    def json_dump(self, obj, path):
        Path(path).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")

    def load_refcv8(self, ckpt, config, device="cpu", precision="auto"):
        self.model._lift_bank_hires = object()
        return self.model, self.cfg, None, {"decoder_steps": 2, "state_dict": {"step": 1}}, {"precision": "fp32"}

    def exact_dedup(self, enc):
        pass

    def r8_nav_row(self):
        return torch.zeros(1, 6), None

    def declare8(self, ego, arm):
        return {"ego": ego}

    def nav_input8(self, decl, arm):
        return {"nav_index": 0}

    def speed_input8(self, s, arm):
        return {"v_max_ms": 0.0, "v_max_valid": 0.0}

    def ego_history_poses(self, decl, times):
        return np.zeros((8, 4), np.float32)

    def slot_sources8(self, times, mode):
        return ["x"] * 8

    def pack_rows(self, fr, src, grey):
        return torch.zeros(1, 1)

    def scene_seed(self, arm_seed, tok):
        self.tok = tok
        return int(hashlib.sha256(f"{arm_seed}/{tok}".encode()).hexdigest()[:6], 16)

    def v0_of(self, decl):
        return 8.0

    def prior_model_free(self, hist, v0):
        return {"a0": 0.0, "kappa0": 0.0, "path": np.zeros((8, 2))}

    def ceiling_ms(self, vmax):
        return None

    def declared(self, arm):
        return ("a",)

    def hires_lift_for_rig(self, rig, road_z, bank):
        return torch.zeros(1), torch.zeros(1), {}

    def knots_to_navsim(self, knots):
        from scipy.interpolate import CubicSpline
        k = np.vstack([[0.0, 0.0], np.asarray(knots, np.float64)])
        t = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
        xy = CubicSpline(t, k, axis=0, bc_type="not-a-knot")(np.arange(1, 9) * 0.5)
        return np.column_stack([xy, np.zeros(8)])

    def run_model8(self, model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
        i = TOKENS.index(self.tok)
        bt = R.batch(self.cfg, 1, seed=100 + i)
        if self.pin and getattr(model, "r10_tgp", None) is not None:
            self.cur["mu"] = torch.tensor([known_mu(i)], dtype=torch.float32)
        out = R.forward(self.cfg, model, bt, seed=int(seed) % (2 ** 31))             # model(...) -- the call the export hooks
        self.outs[(self.tok, int(seed))] = out
        traj = out["traj"].float()[0].numpy().astype(np.float32)
        return {"traj": traj.astype(np.float64), "traj_f32": traj, "v0": 8.0, "diag": {"sel_idx": int(out["sel_idx"][0]), "dedup": []},
                "prior_emitted_path": None, "prior_emitted_path_f32": None, "prior_emitted_ctrl": None}


class FakeBank:
    prov = {t: 1 for t in TOKENS}
    rigs = {"rk": {"rig_key": "rk"}}
    mean_px = 128.0

    def __init__(self, path):
        pass

    def load(self, key):
        return np.zeros((1, 2, 2, 3), np.uint8), "rk", "sha"


def _stubs(fb):
    rb7 = types.ModuleType("run_bridge7")

    def read_rows(path):
        d = {}
        if os.path.exists(path):
            for ln in open(path, encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    d[r["token"]] = r
        return d

    rb7.read_rows, rb7.times_rel_t0, rb7.stage1_rigs = read_rows, (lambda r: [0.0] * 8), (lambda *a: {})
    fb.BankNavtest416 = fb.Bank416 = FakeBank
    gl = types.ModuleType("gpu_lock")
    return {"refcv8_bridge": fb, "run_bridge7": rb7, "gpu_lock": gl}


def _build(head: bool, seed=0):
    T = R.trainer()
    if head:
        cfg, m, _rec = W.l8_model(T, W.build(T, seed)[1].state_dict(), W.l8_args("live"), seed)
    else:
        cfg, m = W.build(T, seed)
    m.eval()
    return cfg, m


def _inputs(tmp: Path):
    doc = {"tokens": {t: {"stage": 1, "scene_token": f"sc{t}", "fingerprint": f"fp{t}", "ego_statuses": [{}]} for t in TOKENS}}
    (tmp / "inputs.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp / "road.json").write_text(json.dumps({"summary": {"median": 0.0}}), encoding="utf-8")
    (tmp / "ck.pt").write_bytes(b"x")
    return tmp / "inputs.json", tmp / "road.json", tmp / "ck.pt"


def roll(tmp: Path, monkeypatch, *, head: bool, pin=False, install=True, X=None, out_name="out"):
    """ONE navtest-style roll of the tiny model through the REAL ``run_bridge8.main`` (+ the export when ``install``). -> (out_dir, fake bridge)"""
    cfg, m = _build(head)
    fb = FakeB(cfg, m, pin=pin)
    for k, v in _stubs(fb).items():
        monkeypatch.setitem(sys.modules, k, v)
    RB8 = _load(f"run_bridge8_real_{out_name}", BRIDGE_CODE / "run_bridge8.py")
    assert RB8.B is fb
    X = X or _load(f"r10_s3_tgpseam_{out_name}", XPATH)
    if install:
        X.install(RB8)
    inp, road, ck = _inputs(tmp)
    out = tmp / out_name
    rc = RB8.main(["--split", "navtest", "--arms", "R8_LEGAL,R8_LEGAL_s1", "--inputs", str(inp), "--bank1", "bank", "--bank1-kind", "navtest", "--road-plane", str(road),
                   "--ckpt", str(ck), "--config", "cfg", "--device", "cpu", "--out", str(out)])
    assert rc == 0
    return out, fb


def _seam(out, arm="R8_LEGAL"):
    return np.load(out / f"seam_{arm}.npz", allow_pickle=False)


def value_reasons(out, arm="R8_LEGAL"):
    """the analytic case: the seam's tgp_xy must be EXACTLY the pinned metres, in the pinned (x fwd, y left) order, valid everywhere."""
    z = _seam(out, arm)
    if "tgp_xy" not in z.files:
        return ["no tgp_xy"]
    want = np.array([known_mu(TOKENS.index(str(t))) for t in z["token"]], np.float32)
    got = z["tgp_xy"]
    bad = []
    if got.shape != want.shape or not np.array_equal(got, want):
        bad.append(f"tgp_xy != pinned metres (max abs diff {float(np.abs(got - want).max()) if got.shape == want.shape else 'shape'})")
    if not z["tgp_valid"].all():
        bad.append("tgp_valid not all True")
    return bad


@pytest.fixture(scope="module")
def X():
    return _load("r10_s3_tgpseam_mod", XPATH)


# ------------------------------------------------------------------------------------------------------------------------------ source facts
def test_the_hook_point_is_the_real_run_model8_model_call():
    src = (BRIDGE_CODE / "refcv8_bridge.py").read_text(encoding="utf-8")
    body = src[src.index("def run_model8"):src.index("# 6. THE RE-TIMING STAGE")]
    assert "out = model(fr, **kw)" in body and "diag = {" in body                      # the forward hook sees this call; diag is a dict the row stores
    rb8 = (BRIDGE_CODE / "run_bridge8.py").read_text(encoding="utf-8")
    assert '"diag": res["diag"]' in rb8 and "B.run_model8(model," in rb8 and "m = write_seam(a.out, arm, order, recs, toks, man)" in rb8


def test_the_frame_and_unit_facts_the_identity_conversion_rests_on():
    tgp = (EXP / "stack" / "tanitad" / "refs" / "refcv10_tgp.py").read_text(encoding="utf-8")
    assert "mu = o[:, :2] * GOAL_OUT_SCALE_M" in tgp and "GOAL_OUT_SCALE_M = 10.0" in tgp                       # metres: the head's raw output x 10
    assert "nll = laplace_nll(mu, b, traj_tgt[:, head.slot, :2], slot_valid[:, head.slot])" in tgp           # its target is the plan's own 4 s knot space
    assert "cache.update(r10_tgp_mu=mu, r10_tgp_b=b_sc)" in (EXP / "stack" / "tanitad" / "refs" / "refc_v3.py").read_text(encoding="utf-8")
    from tanitad.refs import refcv10_tgp as G
    assert G.slot_for(4.0) == 5                                                                                # the seam's plan slot (s3_premises.TGP_SEAM)


# ------------------------------------------------------------------------------------------------------------------------------ reach (green)
def test_REACH_the_seam_written_through_the_real_writer_carries_the_pinned_tgp(tmp_path, monkeypatch, X):
    out, _fb = roll(tmp_path, monkeypatch, head=True, pin=True)
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        assert value_reasons(out, arm) == []                                                                   # analytic case: exactly the pinned metres, order and validity
        assert X.check_reach(str(out / f"seam_{arm}.npz"), N_TOK) == []
        man = json.loads((out / f"seam_{arm}.manifest.json").read_text(encoding="utf-8"))
        assert man["tgp_export"]["n_valid"] == N_TOK and man["tgp_export"]["n_model_rows_without_tgp"] == 0 and man["tgp_export"]["units"] == "metres"
        row = json.loads(open(out / f"rows_{arm}.jsonl", encoding="utf-8").readline())
        assert row["diag"]["r10_tgp_mu"] == list(known_mu(TOKENS.index(row["token"])))                           # the value rides the resumable row
    assert X.main(["--check", str(out), str(N_TOK)]) == 0


def test_REACH_unpinned_the_seam_carries_the_models_own_output_and_the_existing_arrays_are_untouched(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    a, fb = roll(tmp_path / "a", monkeypatch, head=True, install=True, out_name="o1")
    z = _seam(a)
    for i, t in enumerate(z["token"]):
        mu = fb.outs[(str(t), int(hashlib.sha256(f"0/{t}".encode()).hexdigest()[:6], 16))]["r10_tgp_mu"].float().numpy()[0]
        assert np.array_equal(z["tgp_xy"][i], mu)                                                              # == the model's raw r10_tgp_mu (float32), nothing else
    assert np.isfinite(z["tgp_xy"]).all() and z["tgp_valid"].dtype == bool and z["tgp_valid"].all()
    (tmp_path / "b").mkdir()
    b, _ = roll(tmp_path / "b", monkeypatch, head=True, install=False, out_name="o2")                            # the same roll through the UNWRAPPED writer
    zb = _seam(b)
    assert "tgp_xy" not in zb.files
    assert [k for k in z.files if k not in ("tgp_xy", "tgp_valid")] == list(zb.files)
    for k in zb.files:
        assert np.array_equal(z[k], zb[k]), k                                                                  # the original seam's arrays are byte-for-byte the same values


def test_REACH_s3_premises_accepts_the_seam_and_s3fams_goal_setting_cell_reads_OK(tmp_path, monkeypatch):
    out, _fb = roll(tmp_path, monkeypatch, head=True, pin=True)
    P = _load("s3_premises_wp15", S3FAM_CODE / "s3_premises.py")
    z = _seam(out)
    reasons, rec = P.check_seam(z, N_TOK)
    assert reasons == [] and rec["field"] == "tgp_xy" and rec["shape"] == [N_TOK, 2]
    S = _load("s3fam_wp15", S3FAM_CODE / "s3fam.py")
    seam = S.read_seam(out / "seam_R8_LEGAL.npz")
    assert seam["tgp_field"] == "tgp_xy" and seam["tokens"] == [str(t) for t in z["token"]]
    n = len(seam["tokens"])
    human = np.zeros((n, 8, 3))
    human[:, 7, :2] = seam["tgp"] + np.linspace(-1.0, 1.0, n)[:, None]            # a human 4 s pose at a KNOWN offset from the exported point
    vel = np.tile([6.0, 0.0], (n, 1))
    cols = S.tgp_columns(seam["tgp"], human, vel)
    assert np.allclose(cols["tgp_err_m"], np.hypot(*(np.linspace(-1.0, 1.0, n) * np.ones((2, 1)))), atol=1e-5)    # |offset| per token
    cell = S.tgp_cell(cols, np.array([f"log{i}" for i in range(n)]), n_boot=200)
    assert cell["status"] == "OK" and cell["n_valid"] == n and cell["tgp_err_m"]["status"] == "OK"
    assert S.tgp_cell(S.tgp_columns(np.full((n, 2), np.nan), human, vel), np.array([f"l{i}" for i in range(n)]))["status"] == "UNAVAILABLE"      # contrast: the no-field path


# ------------------------------------------------------------------------------------------------------------------------------ zero control (OFF)
def test_ZERO_a_build_without_the_head_gets_no_key_and_a_byte_identical_seam(tmp_path, monkeypatch):
    (tmp_path / "w").mkdir()
    (tmp_path / "u").mkdir()
    w, _ = roll(tmp_path / "w", monkeypatch, head=False, install=True, out_name="ow")
    u, _ = roll(tmp_path / "u", monkeypatch, head=False, install=False, out_name="ou")
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        zw, zu = _seam(w, arm), _seam(u, arm)
        assert list(zw.files) == list(zu.files) and "tgp_xy" not in zw.files and "tgp_valid" not in zw.files
        assert all(np.array_equal(zw[k], zu[k]) for k in zu.files)
        mw, mu = (json.loads((d / f"seam_{arm}.manifest.json").read_text(encoding="utf-8")) for d in (w, u))
        assert "tgp_export" not in mw
        drop = ("seconds_this_launch", "s_per_scene_forward_mean", "rows_jsonl", "inputs", "model")        # paths / timing differ per out dir
        assert {k: v for k, v in mw.items() if k not in drop} == {k: v for k, v in mu.items() if k not in drop}
        rw = open(w / f"rows_{arm}.jsonl", encoding="utf-8").read().splitlines()
        assert all("r10_tgp_mu" not in json.loads(r).get("diag", {}) for r in rw)
    assert _load("r10_s3_tgpseam_z", XPATH).main(["--check", str(w)]) == 1             # and the artifact check refuses such a seam (an S3 read must carry the key)


# ------------------------------------------------------------------------------------------------------------------------------ RED arms
def _mutant(tmp_path, name, edit):
    src = XPATH.read_text(encoding="utf-8")
    new = edit(src)
    assert new != src
    p = tmp_path / f"{name}.py"
    p.write_text(new, encoding="utf-8")
    return _load(f"r10_s3_tgpseam_{name}", p)


def test_RED_dropping_the_export_line_fails_the_reach_check(tmp_path, monkeypatch):
    M = _mutant(tmp_path, "mut_drop", lambda s: "\n".join(ln for ln in s.splitlines() if "# EXPORT-LINE" not in ln) + "\n")
    out, _ = roll(tmp_path, monkeypatch, head=True, pin=True, X=M, out_name="od")
    assert M.check_reach(str(out / "seam_R8_LEGAL.npz"), N_TOK) == ["seam has no `tgp_xy`"]
    assert value_reasons(out) == ["no tgp_xy"]
    assert M.main(["--check", str(out)]) == 1


@pytest.mark.parametrize("name,edit", [
    ("swap_xy", lambda s: s.replace("xy = a[0].astype(np.float64)  # EXPORT-CONVERT", "xy = a[0][::-1].astype(np.float64)  # EXPORT-CONVERT")),
    ("unit_head_raw", lambda s: s.replace("xy = a[0].astype(np.float64)  # EXPORT-CONVERT", "xy = a[0].astype(np.float64) / 10.0  # EXPORT-CONVERT")),
    ("frame_y_right", lambda s: s.replace("xy = a[0].astype(np.float64)  # EXPORT-CONVERT", "xy = a[0].astype(np.float64) * np.array([1.0, -1.0])  # EXPORT-CONVERT")),
    ("unit_km", lambda s: s.replace("xy = a[0].astype(np.float64)  # EXPORT-CONVERT", "xy = a[0].astype(np.float64) * 1e-3  # EXPORT-CONVERT")),
])
def test_RED_a_frame_or_unit_error_in_the_conversion_fails_the_value_test(tmp_path, monkeypatch, name, edit):
    M = _mutant(tmp_path, f"mut_{name}", edit)
    out, _ = roll(tmp_path, monkeypatch, head=True, pin=True, X=M, out_name=f"o_{name}")
    assert M.check_reach(str(out / "seam_R8_LEGAL.npz"), N_TOK) == []                                         # the REACH check alone cannot see a wrong value ...
    r = value_reasons(out)
    assert r and "tgp_xy != pinned metres" in r[0], r                                                         # ... the analytic value test does


def test_RED_a_head_without_the_forward_output_refuses_instead_of_silently_dropping(tmp_path, monkeypatch, X):
    cfg, m = _build(True)
    fb = FakeB(cfg, m)
    for k, v in _stubs(fb).items():
        monkeypatch.setitem(sys.modules, k, v)
    RB8 = _load("run_bridge8_real_refuse", BRIDGE_CODE / "run_bridge8.py")
    fb.run_model8 = lambda *a, **k: {"traj": np.zeros((8, 2)), "diag": {}}                          # a forward that never calls the model: no r10_tgp_mu captured
    X.install(RB8)
    with pytest.raises(X.TgpSeamRefused, match="no `r10_tgp_mu`"):
        RB8.B.run_model8(m, None, None, None, None, None, None, None, 2, 0, "cpu")


# ------------------------------------------------------------------------------------------------------------------------------ launcher wiring (static)
def _rd(p):
    return (KIT / p).read_text(encoding="utf-8")


def test_the_S3_launcher_is_a_counted_derivation_and_S2_files_are_untouched():
    bs = _load("build_r10_s3_launcher_t", KIT / "code" / "build_r10_s3_launcher.py")
    assert (KIT / "pod" / "r10_s3_navtest_read.sh").read_bytes() == bs.build(str(KIT)).encode("utf-8")
    t = _rd("pod/r10_s3_navtest_read.sh")
    assert "r10_s3_tgpseam.py $T/r8ns_bridge_wrap.py $P/code --" in t and "ZZREFUSE_tgp_export" in t and "ZZREFUSE_no_go_ack" in t
    s2 = _rd("pod/r10_navtest_read.sh")
    assert "r10_s3_tgpseam" not in s2 and "tgp_xy" not in s2 and "r10_s3_tgpseam" not in _rd("pod/pod_common_r10.sh")
    with pytest.raises(SystemExit, match="expected 1"):
        bs.EDITS.append(("not in the source", "x", 1, "w"))
        try:
            bs.build(str(KIT))
        finally:
            bs.EDITS.pop()


def test_pod_r10_nt_uses_the_S3_launcher_only_for_S3_arms_and_its_roll_body_equals_the_common_one():
    nt, common = _rd("pod/pod_r10_nt.sh"), _rd("pod/pod_common_r10.sh")
    m = re.search(r'if \[ -n "\$\{R10_S3:-\}" \]; then\npc_roll_nt\(\) \{\n(.*?)\n\}\nfi\n', nt, re.S)
    assert m and "r10_s3_navtest_read.sh" in m.group(1)
    c = re.search(r"pc_roll_nt\(\) \{\n(.*?)\n\}\n", common, re.S).group(1)
    assert m.group(1).replace("r10_s3_navtest_read.sh", "r10_navtest_read.sh") == c                          # one name changed, nothing else
    assert nt.index("pc_roll_nt() {") < nt.index("pc_roll_nt $R10_TAG $CK $MD5 none SMOKE20")                # defined before the first roll
