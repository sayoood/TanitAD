"""test_r9e3_h2cn9.py -- H2cn9 (`stack/ops/r9e3_read/r9e3_h2cn9.py`): refcv8's frozen progress stage refit / freeze / apply.  CPU only, no model, no Thor.  hold_r9_h2cn9, 2026-11-30.

What is REAL and what is SYNTHETIC (stated, because the fresh-clip rows of refcv8's fit are NOT banked: F:/l1c/bank and F:/l1c/tree no longer exist):
  * REAL    test_parity_refcv8_frozen_stage_bytes: refcv8's registered stage file (sha256 f293b7bd...6f32) is loaded with refcv8's own loader, rebuilt into the payload the freeze path
            writes, and re-serialised by THIS tool's serialiser: the bytes (hence the sha256) must equal the registered file.  That is the parity of the freeze WRITER and of the recipe
            constants / code hashes.  It is NOT a refit parity (no fit rows exist to refit).
  * SYNTHETIC everything else: fit determinism, the freeze-once rule, the apply round trip, the refusal when the freeze sha is missing or wrong.
The refcv8 stage code lives under C:/Users/Admin/refcv8_pf (dev box): every test skips cleanly where that code is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r9e3_read"
for _p in (str(ROOT), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r9e3_h2cn9 as H  # noqa: E402

@pytest.fixture(autouse=True, scope="module")
def _isolate_refcv8_imports():
    """refcv8's setup_paths() PREPENDS its own launch tree (stack / taniteval of 2026-10-15) to sys.path and its modules land in sys.modules: left in place they SHADOW this tip's
    modules for every test file that runs after this one (measured: 7 test_r9e3_floor / test_r9e3_read failures in a combined run, 0 in isolation).  Undo both at module teardown."""
    path0, mods0 = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = path0
    for k in set(sys.modules) - mods0:
        f = str(getattr(sys.modules.get(k), "__file__", "") or "").replace("\\", "/")
        if "/refcv8_pf/" in f or "/qland/hold_r8" in f or "refcv8-ship-r8-h2cn-factored" in f:
            sys.modules.pop(k, None)
    H.R8._loaded = None


R8_STAGE = Path("C:/Users/Admin/refcv8_pf/ship_r8_sub/H2CN_STAGE_FROZEN.pt")


def _r8():
    try:
        return H.R8.get()
    except (SystemExit, ImportError, ModuleNotFoundError, OSError) as e:       # noqa: BLE001
        pytest.skip(f"refcv8 stage code not importable here: {e!r}")


def _rows_file(tmp_path, seed=0, n=240, episodes=8, clock="synthetic", name="rows.npz"):
    rng = np.random.default_rng(seed)
    arrs = {}
    for s in H.SURFS:
        k = len(H.RECIPE_REFCV8["slots"][s])
        X = np.concatenate([np.ones((n, 1)), rng.normal(size=(n, H.D_X - 1))], 1)
        Z = rng.normal(size=(n, H.D_Z))
        Hh = 0.3 * X[:, 1:2] * np.linspace(0.5, 1.5, k)[None] + 0.1 * Z[:, :k] + 0.05 * rng.normal(size=(n, k))
        eid = np.asarray([f"e{i % episodes}" for i in range(n)])
        arrs.update({f"{s}_X": X, f"{s}_Z": Z, f"{s}_H": Hh, f"{s}_eid": eid, f"{s}_sha12": eid})
    meta = {"schema": H.SCHEMA_ROWS, "clock": clock, "synthetic": True}
    p = tmp_path / name
    np.savez_compressed(p, meta_json=np.asarray(json.dumps(meta)), **arrs)
    return p


class _A:                                    # argparse-free namespace
    def __init__(self, **kw):
        self.__dict__.update(kw)


_CACHE = {}


def _fit_freeze(tmp_path, name="a", seed=0):
    """One synthetic fit + freeze per session (a fit is ~30 s); a test that needs its own copy reads the shared dir and writes elsewhere."""
    if "ff" in _CACHE:
        return _CACHE["ff"]
    import tempfile
    base = Path(tempfile.mkdtemp(prefix="h2cn9_ff_"))
    rows = _rows_file(base, seed)
    out = base / name
    assert H.cmd_fit(_A(rows=str(rows), out_dir=str(out), allow_no_disjointness=True, allow_unshifted=False)) == 0
    assert H.cmd_freeze(_A(rows=str(rows), out_dir=str(out))) == 0
    _CACHE["ff"] = (rows, out)
    return rows, out


def _apply_inputs(tmp_path, n=6):
    rng = np.random.default_rng(3)
    t = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
    v = rng.uniform(4, 12, size=(n, 1))
    plan8 = np.stack([v * t[None], np.zeros((n, 8))], -1).astype(np.float32)
    prior8 = np.stack([0.9 * v * t[None], np.zeros((n, 8))], -1).astype(np.float32)
    X = np.concatenate([np.ones((n, 1)), rng.normal(size=(n, H.D_X - 1))], 1)
    Z = rng.normal(size=(n, H.D_Z))
    clip = np.asarray([f"clip{i // 3}" for i in range(n)])
    ws = np.asarray([100 + 5 * (i % 3) for i in range(n)], np.int64)
    p = tmp_path / "apply_inputs.npz"
    np.savez_compressed(p, meta_json=np.asarray(json.dumps({"schema": H.SCHEMA_APPLY})), clip_id=clip, ws=ws, X=X, Z=Z, prior8=prior8, plan8=plan8)
    return p, clip, ws, plan8


def _like_dump(tmp_path, clip, ws, plan8):
    d = tmp_path / "like"
    d.mkdir()
    eps = []
    for fi, c in enumerate(sorted(set(clip.tolist()))):
        m = clip == c
        np.savez_compressed(d / f"ep{fi:03d}.npz", g=plan8[m][:, :4].astype(np.float32), os=plan8[m][:, :4], ws=ws[m], v0=np.ones(int(m.sum()), np.float32),
                            eid=np.array([fi]), clip_index=np.array([fi]))
        eps.append({"clip_id": c, "file_index": fi})
    (d / "manifest.json").write_text(json.dumps({"grid": {"dt_s": 0.5, "k": 4}, "episodes": eps}), encoding="utf-8")
    return d


# ------------------------------------------------------------------------------------------------------------------------------ parity (REAL stage file)
def test_parity_refcv8_frozen_stage_bytes():
    r8 = _r8()
    if not R8_STAGE.is_file():
        pytest.skip("refcv8's frozen stage file is not on this machine")
    assert H.recipe_of(r8) == H.RECIPE_REFCV8
    preds, blob, sha = r8.C.load_stage(R8_STAGE, H.R8_STAGE_SHA256)             # refcv8's own loader, sha256-gated
    assert sha == H.R8_STAGE_SHA256
    fits, prov = H.stage_from_blob(blob)
    rebuilt = H.serialise(H.payload_of(fits, prov, r8))
    assert H.sha256_bytes(rebuilt) == H.R8_STAGE_SHA256, "the freeze writer does not reproduce the registered stage bytes"
    assert rebuilt == R8_STAGE.read_bytes()
    assert {s: (blob["surfaces"][s]["n_params"], blob["surfaces"][s]["wd"], blob["surfaces"][s]["epochs"]) for s in H.SURFS} == {"S2": (67332, 0.1, 27), "S6": (67590, 0.1, 19)}
    # the FIT code (h2n_fit, the recipe) is byte-identical to what fitted the registered stage.  ship_r8_sub_common.py is NOT: Amendments 4b / 4c added to it AFTER the freeze
    # (its freeze-time sha is in the stage's provenance); the functions the stage uses (net_and_stats_of / stage_payload / load_stage) are exercised by the byte parity above.
    assert prov["code_sha256"]["l1_fit_score.py"] == H.sha256_file(r8.F.__file__), "refcv8's h2n_fit code is not the code that fitted the registered stage"


def test_stage_applies_on_real_stage_shapes():
    r8 = _r8()
    if not R8_STAGE.is_file():
        pytest.skip("refcv8's frozen stage file is not on this machine")
    preds, _b, _s = r8.C.load_stage(R8_STAGE, H.R8_STAGE_SHA256)
    p, clip, ws, plan8 = _apply_inputs(Path(pytest.importorskip("tempfile").mkdtemp(prefix="h2cn9_")))
    inp = H.load_apply_inputs(p)
    res = H.apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
    assert res["pos"].shape == (6, 8, 2) and np.isfinite(res["pos64"]).all()
    assert np.all(np.diff(res["s8"], axis=1) >= 0), "running max must make progress monotone"
    assert np.abs(res["pos64"][..., 1]).max() < 1e-9, "re-timing keeps the plan's PATH (a straight plan stays on y = 0)"


# ------------------------------------------------------------------------------------------------------------------------------ fit / freeze (synthetic)
def test_fit_is_deterministic_and_freeze_is_once(tmp_path):
    _r8()
    rows, a = _fit_freeze(tmp_path, "a")
    out_b = tmp_path / "b"
    assert H.cmd_fit(_A(rows=str(rows), out_dir=str(out_b), allow_no_disjointness=True, allow_unshifted=False)) == 0
    assert (a / H.CAND_NAME).read_bytes() == (out_b / H.CAND_NAME).read_bytes()          # same rows -> same bytes (seed 0)
    sha = (a / H.STAGE_NAME).read_bytes()
    assert H.sha256_bytes(sha) == H.read_registered_sha(a / H.REG_NAME) == (a / H.SHA_NAME).read_text().split()[0]
    info = json.loads((a / H.INFO_NAME).read_text())
    assert info["controls"]["ALL_PASS"] is True and info["provenance"]["parent_stage_sha256"] == H.R8_STAGE_SHA256
    with pytest.raises(SystemExit):                                                      # written ONCE
        H.cmd_freeze(_A(rows=str(rows), out_dir=str(a)))
    assert (a / H.STAGE_NAME).read_bytes() == sha
    # different rows -> a different stage (the fit is not a constant)
    rows2 = _rows_file(tmp_path, seed=1, name="rows2.npz")
    out_c = tmp_path / "c"
    assert H.cmd_fit(_A(rows=str(rows2), out_dir=str(out_c), allow_no_disjointness=True, allow_unshifted=False)) == 0
    assert (out_c / H.CAND_NAME).read_bytes() != (a / H.CAND_NAME).read_bytes()


def test_fit_refuses_without_disjointness_and_on_unshifted_clock(tmp_path):
    _r8()
    rows = _rows_file(tmp_path)
    with pytest.raises(SystemExit):
        H.cmd_fit(_A(rows=str(rows), out_dir=str(tmp_path / "o1"), allow_no_disjointness=False, allow_unshifted=False))
    rows_u = _rows_file(tmp_path, clock="unshifted", name="rows_u.npz")
    with pytest.raises(SystemExit):
        H.cmd_fit(_A(rows=str(rows_u), out_dir=str(tmp_path / "o2"), allow_no_disjointness=True, allow_unshifted=False))
    assert not (tmp_path / "o2" / H.CAND_NAME).exists()


# ------------------------------------------------------------------------------------------------------------------------------ apply round trip + refusals
def test_apply_round_trip_and_registration_gate(tmp_path):
    r8 = _r8()
    rows, out = _fit_freeze(tmp_path)
    p, clip, ws, plan8 = _apply_inputs(tmp_path)
    like = _like_dump(tmp_path, clip, ws, plan8)
    o = tmp_path / "staged"
    ns = _A(stage=str(out / H.STAGE_NAME), registered=str(out / H.REG_NAME), inputs=str(p), like_dump_s0=str(like), like_dump_s1=str(like), out_root=str(o), seeds=[0, 1], expect_n=None)
    assert H.cmd_apply(ns) == 0
    assert (o / "REGISTRATION_GATE_H2CN9.json").is_file()
    # the dump's os == the in-memory staged positions, slots 0-3, bit for bit (file round trip)
    preds, _b, _s = r8.C.load_stage(out / H.STAGE_NAME, H.read_registered_sha(out / H.REG_NAME))
    inp = H.load_apply_inputs(p)
    res = H.apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
    got = {}
    man = json.loads((o / "s0" / "manifest.json").read_text())
    for e in man["episodes"]:
        z = np.load(o / "s0" / f"ep{e['file_index']:03d}.npz")
        for w, row in zip(z["ws"], z["os"]):
            got[(e["clip_id"], int(w))] = row
    for i, (c, w) in enumerate(zip(clip.tolist(), ws.tolist())):
        assert got[(c, w)].tobytes() == res["pos"][i, :4, :2].astype(np.float32).tobytes()
    # identity: a zero residual with prior8 == plan8 returns the plan exactly (the re-timer keeps path and arc)
    zero = {"S2": lambda X, Z: np.zeros((len(X), 4)), "S6": lambda X, Z: np.zeros((len(X), 6))}
    ident = H.apply_stage(zero, inp["X"], inp["Z"], inp["plan8"], inp["plan8"], r8)
    assert np.abs(ident["pos64"] - inp["plan8"].astype(np.float64)).max() < 1e-4
    # REFUSALS: missing registration, wrong sha, tampered stage
    for bad in (tmp_path / "nope.sha256",):
        with pytest.raises(SystemExit):
            H.cmd_apply(_A(**{**ns.__dict__, "registered": str(bad), "out_root": str(tmp_path / "r1")}))
    wrong = tmp_path / "wrong.sha256"
    wrong.write_text("0" * 64 + "  x\n")
    with pytest.raises(SystemExit):
        H.cmd_apply(_A(**{**ns.__dict__, "registered": str(wrong), "out_root": str(tmp_path / "r2")}))
    tampered = tmp_path / "tampered.pt"
    b = bytearray((out / H.STAGE_NAME).read_bytes())
    b[-40] ^= 0xFF
    tampered.write_bytes(bytes(b))
    with pytest.raises(SystemExit):
        H.cmd_apply(_A(**{**ns.__dict__, "stage": str(tampered), "out_root": str(tmp_path / "r3")}))
    assert not (tmp_path / "r1").exists() and not (tmp_path / "r2").exists() and not (tmp_path / "r3").exists()


def test_staged_dump_refuses_a_window_mismatch(tmp_path):
    r8 = _r8()
    _rows, out = _fit_freeze(tmp_path)
    p, clip, ws, plan8 = _apply_inputs(tmp_path)
    like = _like_dump(tmp_path, clip, ws, plan8)
    preds, _b, _s = r8.C.load_stage(out / H.STAGE_NAME)
    inp = H.load_apply_inputs(p)
    res = H.apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
    inp2 = {**inp, "ws": inp["ws"] + 1}                                    # shifted windows
    with pytest.raises(SystemExit):
        H.write_staged_dump(res, inp2, like, tmp_path / "bad", 0)
    sub = {k: (v[:-1] if isinstance(v, np.ndarray) and len(v) == len(inp["ws"]) else v) for k, v in inp.items()}
    res_sub = {k: (v[:-1] if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    with pytest.raises(SystemExit):                                         # a like-dump window with no staged row
        H.write_staged_dump(res_sub, sub, like, tmp_path / "bad2", 0)


# ------------------------------------------------------------------------------------------------------------------------------ the optional step script
def _bash():
    import shutil
    b = shutil.which("bash")
    if not b:
        pytest.skip("no bash on PATH")
    return b


def _step_env(extra=None):
    import os
    env = {k: v for k, v in os.environ.items() if k != "R8_NO_POSE_SYNC"}
    for k in "H2_TREE H2_OUT R9E3_OUT R9E3_R9_RUN H2_FRESH_KIT H2_FRESH_REMAP R9E3_PF_CODE PF_R8_CODE R8_EVAL_KIT R9E3_REMAP R9E3_SPLIT H2_CAMBLIND_SCRIPT".split():
        env[k] = "/x/" + k
    env.update(extra or {})
    return env


def test_step_script_dry_run_and_refusals():
    import subprocess
    sh = str(OPS / "r9e3_h2cn9_step.sh")
    b = _bash()
    for phase in ("roll", "fit", "apply", "read"):
        r = subprocess.run([b, sh, phase, "--dry"], env=_step_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        assert r.returncode in (0, 5), (phase, r.returncode, r.stderr[-400:])            # apply: gather is declared unbuilt (rc 5) even in a dry run
        assert "[dry]" in r.stdout, (phase, r.stdout[-300:])
    r = subprocess.run([b, sh, "fit", "--dry"], env=_step_env({"R8_NO_POSE_SYNC": "1"}), capture_output=True, text=True, timeout=60)
    assert r.returncode == 4 and "CORRECTED" in r.stderr                                  # the clock pin
    env = _step_env()
    del env["H2_TREE"]
    r = subprocess.run([b, sh, "fit", "--dry"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 4 and "H2_TREE" in r.stderr
    r = subprocess.run([b, sh, "nope"], env=_step_env(), capture_output=True, text=True, timeout=60)
    assert r.returncode == 4
    # the step must not touch the roll
    assert "r9e3_h2cn9" not in (OPS / "r9e3_roll.sh").read_text(encoding="utf-8")


def test_step_apply_requires_a_committed_registration(tmp_path):
    """MM 4a3d05: `freeze` writes the registration file itself, so only a COMMIT proves the sha was registered before the staged outputs.
    apply refuses: no H2_REG_COMMIT; a commit whose claims register lacks the sha; a commit that is not on the branch. With the sha committed on the
    branch it passes the guard and stops at the (declared unbuilt) gather, rc 5 -- the control that proves the guard is not a blanket refusal."""
    import subprocess
    b, sh = _bash(), str(OPS / "r9e3_h2cn9_step.sh")
    sha = "ab" * 32
    out = tmp_path / "h2out"
    (out / "stage").mkdir(parents=True)
    (out / "banks").mkdir()
    (out / "stage" / "H2CN9_STAGE_FROZEN.pt").write_bytes(b"x")
    (out / "stage" / "REGISTERED_H2CN9_STAGE.sha256").write_text(sha + "  H2CN9_STAGE_FROZEN.pt  REGISTERED\n", encoding="utf-8")
    for s in (0, 1):
        (out / "banks" / f"ztac_eval_s{s}.npz").write_bytes(b"x")
    g = tmp_path / "repo"
    (g / "Project Steering").mkdir(parents=True)

    def git(*a):
        return subprocess.run(["git", "-C", str(g), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()

    git("init", "-q", "-b", "main")
    reg = g / "Project Steering" / "GOALS_AND_CLAIMS.md"
    reg.write_text("no sha here\n", encoding="utf-8")
    git("add", "-A"), git("commit", "-q", "-m", "c0")
    c0 = git("rev-parse", "HEAD")
    reg.write_text("H2cn9 stage sha256 " + sha + "\n", encoding="utf-8")
    git("add", "-A"), git("commit", "-q", "-m", "c1")
    c1 = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "side", c0)
    reg.write_text("off-branch " + sha + "\n", encoding="utf-8")
    git("add", "-A"), git("commit", "-q", "-m", "c2")
    c2 = git("rev-parse", "HEAD")
    git("checkout", "-q", "main")

    def run(extra):
        env = _step_env({"H2_OUT": str(out), "H2_REG_BRANCH": "refs/heads/main", **extra})
        return subprocess.run([b, sh, "apply"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)

    r = run({})
    assert r.returncode == 4 and "H2_REG_COMMIT" in r.stderr, r.stderr[-400:]
    r = run({"H2_GIT": str(g), "H2_REG_COMMIT": c0})                                          # committed on the branch, but the sha is absent
    assert r.returncode == 4 and "not in Project Steering/GOALS_AND_CLAIMS.md" in r.stderr, r.stderr[-400:]
    r = run({"H2_GIT": str(g), "H2_REG_COMMIT": c2})                                          # carries the sha, but not on the branch
    assert r.returncode == 4 and "not an ancestor" in r.stderr, r.stderr[-400:]
    r = run({"H2_GIT": str(g), "H2_REG_COMMIT": c1})                                          # the control: the guard passes, gather (unbuilt) stops it
    assert "registration committed" in r.stdout and r.returncode == 5, (r.returncode, r.stdout[-300:], r.stderr[-300:])
