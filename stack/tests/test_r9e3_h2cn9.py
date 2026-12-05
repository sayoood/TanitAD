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
        assert r.returncode == 0, (phase, r.returncode, r.stderr[-400:])            # apply: gather is wired in (a dry run prints it, rc 0)
        assert "[dry]" in r.stdout, (phase, r.stdout[-300:])
    r = subprocess.run([b, sh, "fit", "--dry"], env=_step_env({"R8_NO_POSE_SYNC": "1"}), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert r.returncode == 4 and "CORRECTED" in r.stderr                                  # the clock pin
    env = _step_env()
    del env["H2_TREE"]
    r = subprocess.run([b, sh, "fit", "--dry"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert r.returncode == 4 and "H2_TREE" in r.stderr
    r = subprocess.run([b, sh, "nope"], env=_step_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert r.returncode == 4
    # the step must not touch the roll
    assert "r9e3_h2cn9" not in (OPS / "r9e3_roll.sh").read_text(encoding="utf-8")


def test_step_apply_requires_a_committed_registration(tmp_path):
    """MM 4a3d05: `freeze` writes the registration file itself, so only a COMMIT proves the sha was registered before the staged outputs.
    apply refuses: no H2_REG_COMMIT; a commit whose claims register lacks the sha; a commit that is not on the branch. With the sha committed on the
    branch it passes the guard and stops at gather (its inputs, a tree and banks, are not there), rc 5 -- the control that proves the guard is not a blanket refusal."""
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
    r = run({"H2_GIT": str(g), "H2_REG_COMMIT": c1})                                          # the control: the guard passes, gather (no tree / bank here) stops it
    assert "registration committed" in r.stdout and r.returncode == 5, (r.returncode, r.stdout[-300:], r.stderr[-300:])


# ------------------------------------------------------------------------------------------------------------------------------ gather (hold_r9_h2cn9_gather, 2026-11-30)
def _tree_rows(clip, ws, plan8, prior_scale=0.9, seed=0, order=None):
    """Rows as ``read_tree_rows`` returns them for one seed: clip INDEX (clipK -> K, the order _like_dump numbers its files), ws, X (col 0 = 1, col 1 = ws so a mis-join is visible), prior8, plan8."""
    n = len(ws)
    rng = np.random.default_rng(10 + seed)
    X = np.concatenate([np.ones((n, 1)), ws[:, None].astype(np.float64), rng.normal(size=(n, H.D_X - 2))], 1)
    ci = np.asarray([int(str(c)[4:]) for c in clip], np.int64)
    rows = {"clip": ci, "ws": ws.astype(np.int64), "X": X, "prior8": (prior_scale * plan8).astype(np.float32), "plan8": plan8.astype(np.float32),
            "clip_sha12": [H.sha12_of(c) for c in clip]}
    if order is not None:
        rows = {k: ([v[i] for i in order] if isinstance(v, list) else v[order]) for k, v in rows.items()}
    return rows


def _bank(keys, z_of=lambda c, w: np.full(H.D_Z, c * 1000.0 + w), traj=None, extra=()):
    """The layout of refcv8's ``l1_fit_score.load_bank`` (idx / z / traj), Z[:, 0] == clip * 1000 + ws: a known answer."""
    ks = list(keys) + list(extra)
    return {"idx": {k: j for j, k in enumerate(ks)}, "z": np.stack([z_of(c, w) for c, w in ks]), "e_i": np.asarray([k[0] for k in ks]), "ws": np.asarray([k[1] for k in ks]),
            "traj": np.zeros((len(ks), 8, 2), np.float32) if traj is None else traj}


def _gather_case(tmp_path, n=6):
    p, clip, ws, plan8 = _apply_inputs(tmp_path, n)
    like = _like_dump(tmp_path, clip, ws, plan8)
    order = np.random.default_rng(5).permutation(n)                    # the tree's row order is NOT the dump's
    rows = _tree_rows(clip, ws, plan8, order=order)
    keys = list(zip(rows["clip"].tolist(), rows["ws"].tolist()))
    return clip, ws, plan8, like, rows, keys


def test_gather_known_answer(tmp_path):
    clip, ws, plan8, like, rows, keys = _gather_case(tmp_path)
    bank = _bank(keys, extra=[(9, 999)], traj=None)
    bank["traj"] = np.zeros((len(bank["idx"]), 8, 2), np.float32)
    out = tmp_path / "g" / "apply_inputs_s0.npz"
    meta = H.build_apply_inputs(rows, bank, like, 0, out, expect_n=6)
    inp = H.load_apply_inputs(out)
    assert meta["seed"] == 0 and meta["n_windows"] == 6 and meta["bank_extra_windows_not_used"] == 1
    assert inp["meta"]["seed"] == 0
    # the known answers: clip ids come from the raw read's dump, Z from the bank BY KEY (Z[:,0] == clip*1000+ws), X / prior8 / plan8 ride through unchanged, in the tree's row order
    exp_ids = [f"clip{c}" for c in rows["clip"]]
    assert inp["clip_id"].tolist() == exp_ids and inp["ws"].tolist() == rows["ws"].tolist()
    assert np.array_equal(inp["Z"][:, 0], rows["clip"] * 1000.0 + rows["ws"])
    assert np.array_equal(inp["X"], rows["X"]) and np.array_equal(inp["plan8"], rows["plan8"]) and np.array_equal(inp["prior8"], rows["prior8"])
    assert inp["Z"].shape == (6, H.D_Z) and inp["Z"].dtype == np.float64
    # K-ID is a recorded diagnostic: a bank trajectory that equals plan8 reads 0.0, one that does not reads the gap and a tolerance turns it into a refusal
    assert meta["K_ID_bank_traj_own_vs_plan8_max_abs_m"] == float(np.abs(plan8).max())          # zeros vs plan8
    bank_id = _bank(keys, traj=np.stack([rows["plan8"][i] for i in range(6)]))
    m2 = H.build_apply_inputs(rows, bank_id, like, 0, tmp_path / "g" / "kid.npz", kid_tol_m=1e-6)
    assert m2["K_ID_bank_traj_own_vs_plan8_max_abs_m"] == 0.0 and m2["K_ID_n_windows_bank_traj_differs_from_plan8"] == 0
    with pytest.raises(SystemExit):
        H.build_apply_inputs(rows, bank, like, 0, tmp_path / "g" / "kid2.npz", kid_tol_m=1e-6)


def test_gather_refuses_wrong_windows_and_bad_banks(tmp_path):
    clip, ws, plan8, like, rows, keys = _gather_case(tmp_path)
    bank = _bank(keys)
    drop = lambda r, i: {k: ([x for j, x in enumerate(v) if j != i] if isinstance(v, list) else np.delete(v, i, axis=0)) for k, v in r.items()}          # noqa: E731

    def refuses(r, b=bank, **kw):
        with pytest.raises(SystemExit):
            H.build_apply_inputs(r, b, like, 0, tmp_path / "bad.npz", **kw)
        assert not (tmp_path / "bad.npz").exists()                    # nothing is written on a refusal

    refuses(drop(rows, 2))                                            # a MISSING window (a raw-read window with no gathered row)
    extra = {k: (v + [v[0]] if isinstance(v, list) else np.concatenate([v, v[:1]])) for k, v in rows.items()}
    extra["ws"][-1] = 777                                             # an EXTRA window the raw read does not hold
    refuses(extra, _bank(keys + [(int(extra["clip"][-1]), 777)]))
    dup = {k: (v + [v[0]] if isinstance(v, list) else np.concatenate([v, v[:1]])) for k, v in rows.items()}
    refuses(dup)                                                      # a DUPLICATE window
    refuses(rows, _bank(keys[:-1]))                                   # a bank that does not cover every window's key
    refuses({**rows, "clip_sha12": ["0" * 12] * len(keys)})           # the tree's own clip digest disagrees with the dump's clip id
    refuses({**rows, "clip": rows["clip"] + 5})                       # clip indices the raw read does not know
    refuses(rows, expect_n=5)
    refuses({**rows, "X": rows["X"][:, :9]})                          # a wrong shape
    # the control: the very same call, untouched, passes
    assert H.build_apply_inputs(rows, bank, like, 0, tmp_path / "ok.npz", expect_n=6)["n_windows"] == 6


def test_window_check_is_what_refuses__mutation_goes_red(tmp_path, monkeypatch):
    """MUTATION: with ``check_windows`` dropped, the missing / extra window rows are no longer refused by ``build_apply_inputs`` (the refusal tests above would go RED); with it, they are."""
    clip, ws, plan8, like, rows, keys = _gather_case(tmp_path)
    bank = _bank(keys + [(int(rows["clip"][0]), 4242)])
    missing = {k: ([x for j, x in enumerate(v) if j != 1] if isinstance(v, list) else np.delete(v, 1, axis=0)) for k, v in rows.items()}
    extra = {k: (v + [v[0]] if isinstance(v, list) else np.concatenate([v, v[:1]])) for k, v in rows.items()}
    extra["ws"][-1] = 4242
    extra["clip_sha12"][-1] = rows["clip_sha12"][0]

    def run(r):
        try:
            H.build_apply_inputs(r, bank, like, 0, tmp_path / "m.npz")
            return "passed"
        except SystemExit:
            return "refused"

    assert run(missing) == "refused" and run(extra) == "refused"       # the shipped check
    monkeypatch.setattr(H, "check_windows", lambda *a, **k: None)      # the mutation
    assert run(missing) == "passed" and run(extra) == "passed"         # RED: the refusal was the check, and without it nothing else catches it at gather time


def _stage_and_two_seed_inputs(tmp_path):
    r8 = _r8()
    _rows, out = _fit_freeze(tmp_path)
    p, clip, ws, plan8 = _apply_inputs(tmp_path)
    like = _like_dump(tmp_path, clip, ws, plan8)
    files = {}
    for s in (0, 1):
        pl = (plan8 * (1.0 if s == 0 else 1.15)).astype(np.float32)                         # the inference seed changes the PLAN (and z_tac); X / prior8 are model-free
        rows = _tree_rows(clip, ws, plan8, seed=0)
        rows["plan8"] = pl
        keys = list(zip(rows["clip"].tolist(), rows["ws"].tolist()))
        bank = _bank(keys, z_of=lambda c, w, s=s: np.full(H.D_Z, 0.01 * (c * 7 + w % 13) + 0.5 * s))
        files[s] = tmp_path / f"apply_inputs_s{s}.npz"
        H.build_apply_inputs(rows, bank, like, s, files[s])
    return r8, out, like, files, clip, ws


def test_gather_apply_round_trip_per_seed(tmp_path):
    r8, out, like, files, clip, ws = _stage_and_two_seed_inputs(tmp_path)
    o = tmp_path / "staged_rt"
    ns = _A(stage=str(out / H.STAGE_NAME), registered=str(out / H.REG_NAME), inputs=None, inputs_s0=str(files[0]), inputs_s1=str(files[1]), like_dump_s0=str(like), like_dump_s1=str(like),
            out_root=str(o), seeds=[0, 1], expect_n=6)
    assert H.cmd_apply(ns) == 0
    preds, _b, _s = r8.C.load_stage(out / H.STAGE_NAME, H.read_registered_sha(out / H.REG_NAME))
    got = {}
    for s in (0, 1):
        inp = H.load_apply_inputs(files[s])
        res = H.apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
        man = json.loads((o / f"s{s}" / "manifest.json").read_text())
        g = {}
        for e in man["episodes"]:
            z = np.load(o / f"s{s}" / f"ep{e['file_index']:03d}.npz")
            for w, row in zip(z["ws"], z["os"]):
                g[(e["clip_id"], int(w))] = row
        for i, (c, w) in enumerate(zip(inp["clip_id"].tolist(), inp["ws"].tolist())):
            assert g[(c, w)].tobytes() == res["pos"][i, :4, :2].astype(np.float32).tobytes()          # gather -> apply -> dump, bit for bit
        got[s] = g
    assert any(got[0][k].tobytes() != got[1][k].tobytes() for k in got[0])                               # each seed used ITS OWN plan / z_tac (a shared input file would make these equal)
    gate = json.loads((o / "REGISTRATION_GATE_H2CN9.json").read_text())
    assert set(gate["inputs_sha256"]) == {"0", "1"}
    # a seed-0 file given to seed 1 is REFUSED (meta.seed), and a missing per-seed input is refused
    with pytest.raises(SystemExit):
        H.cmd_apply(_A(**{**ns.__dict__, "inputs_s1": str(files[0]), "out_root": str(tmp_path / "x1")}))
    with pytest.raises(SystemExit):
        H.cmd_apply(_A(**{**ns.__dict__, "inputs_s1": None, "out_root": str(tmp_path / "x2")}))


def test_cmd_gather_cli_path_and_refusals(tmp_path, monkeypatch):
    """The CLI path with the tree reader stubbed (it needs a real battery tree: see the SMOKE test): bank + like-dump files are read, one file per seed is written; a missing bank or
    like-dump is rc 5 BEFORE refcv8's code is imported; a bank that misses a key refuses."""
    r8 = _r8()
    clip, ws, plan8, like, rows, keys = _gather_case(tmp_path)
    bp = {}
    for s in (0, 1):
        bk = _bank(keys, z_of=lambda c, w, s=s: np.full(H.D_Z, c * 10.0 + w + s))
        bp[s] = tmp_path / f"bank_s{s}.npz"
        np.savez_compressed(bp[s], e_i=bk["e_ids"] if "e_ids" in bk else bk["e_i"], t=bk["ws"] - 7, z_tac=bk["z"].astype(np.float32), traj_own=bk["traj"], sel_own=np.zeros(len(bk["ws"]), np.int64),
                            v0_in=np.zeros(len(bk["ws"])), meta_json=np.asarray(json.dumps({"window_W": 8})))
    monkeypatch.setattr(H, "read_tree_rows", lambda *a, **k: {0: rows, 1: rows})
    ns = _A(tree_root="/x", tree="T", bank_s0=str(bp[0]), bank_s1=str(bp[1]), like_dump_s0=str(like), like_dump_s1=str(like), out_dir=str(tmp_path / "cli"), seeds=[0, 1], expect_n=6)
    assert H.cmd_gather(ns) == 0
    for s in (0, 1):
        inp = H.load_apply_inputs(tmp_path / "cli" / f"apply_inputs_s{s}.npz")
        assert inp["meta"]["seed"] == s and np.array_equal(inp["Z"][:, 0], rows["clip"] * 10.0 + rows["ws"] + s)
        assert inp["meta"]["bank_sha256"] == H.sha256_file(bp[s])
    with pytest.raises(SystemExit) as ei:
        H.cmd_gather(_A(**{**ns.__dict__, "bank_s1": str(tmp_path / "nope.npz")}))
    assert ei.value.code == 5
    with pytest.raises(SystemExit) as ei:
        H.cmd_gather(_A(**{**ns.__dict__, "like_dump_s0": None}))
    assert ei.value.code == 4
    short = _bank(keys[:-1])
    np.savez_compressed(tmp_path / "bank_short.npz", e_i=short["e_i"], t=short["ws"] - 7, z_tac=short["z"].astype(np.float32), traj_own=short["traj"], sel_own=np.zeros(len(short["ws"]), np.int64),
                        v0_in=np.zeros(len(short["ws"])), meta_json=np.asarray(json.dumps({"window_W": 8})))
    with pytest.raises(SystemExit):
        H.cmd_gather(_A(**{**ns.__dict__, "bank_s0": str(tmp_path / "bank_short.npz"), "out_dir": str(tmp_path / "cli2")}))
    assert not (tmp_path / "cli2" / "apply_inputs_s0.npz").exists()


def test_step_apply_phase_wires_gather_with_real_arguments():
    """The apply phase calls gather (per-seed banks, the raw read's own dumps as the window authority) then apply with per-seed inputs; the registration guard is untouched."""
    import subprocess
    b = _bash()
    r = subprocess.run([b, str(OPS / "r9e3_h2cn9_step.sh"), "apply", "--dry"], env=_step_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    assert r.returncode == 0, r.stderr[-300:]
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("[dry]")]
    g = [ln for ln in lines if " gather " in ln]
    a = [ln for ln in lines if " apply " in ln]
    assert len(g) == 1 and len(a) == 1 and "require H2_REG_COMMIT" in r.stdout
    for tok in ("--tree-root /x/R9E3_OUT", "--tree E3_R9_pf", "ztac_eval_s0.npz", "ztac_eval_s1.npz", "E3_R9_pf/dump_s0", "E3_R9_pf/dump_s1", "--seeds 0 1", "--expect-n 4754"):
        assert tok in g[0], (tok, g[0])
    for tok in ("--inputs-s0", "--inputs-s1", "apply_inputs_s0.npz", "apply_inputs_s1.npz", "--like-dump-s0"):
        assert tok in a[0], (tok, a[0])
    assert "--out " not in g[0]                                      # the old single-file stub call is gone
    sh = (OPS / "r9e3_h2cn9_step.sh").read_text(encoding="utf-8")
    assert "--is-ancestor" in sh and "GOALS_AND_CLAIMS.md" in sh and "H2_REG_COMMIT" in sh            # the committed-registration guard is still there


# ------------------------------------------------------------------------------------------------------------------------------ SMOKE on REAL banked data (NOT a result)
REAL_TREE_ROOT = Path("C:/Users/Admin/refcv8_eval_archive/battery")
REAL_TREE = "step48852ema_pf"
REAL_BANK = Path("C:/Users/Admin/refcv8_pf/refcv9_l1/bank")
REAL_REG = Path("C:/Users/Admin/refcv8_pf/ship_r8_sub/REGISTERED_H2CN_STAGE.sha256")
REAL_BANKED_POS = Path("C:/Users/Admin/refcv8_pf/ship_r8_sub/out/arms/h2cn/H2CN_DEPLOY8")


def test_SMOKE_gather_apply_reproduces_refcv8_banked_h2cn_deploy8_on_the_real_tree(tmp_path):
    """SMOKE, not a result: gather on refcv8's REAL banked battery tree (139 clips, 4,754 windows, both seeds) + refcv8's real L1 z_tac banks, apply with refcv8's REGISTERED stage:
    ws / plan8 / prior8 and the float64 positions equal refcv8's own banked H2CN_DEPLOY8 positions (bit for bit in a fresh process, <= 1e-9 m in a long session).  This is a parity of the instrument chain, on refcv8's data."""
    r8 = _r8()
    need = [REAL_TREE_ROOT / REAL_TREE / "dump_s0" / "manifest.json", REAL_BANK / "ztac_eval_s0.npz", REAL_BANK / "ztac_eval_s1.npz", REAL_REG, R8_STAGE,
            REAL_BANKED_POS / "DEPLOY8_POS_step48852ema_pf_s0.npz", REAL_BANKED_POS / "DEPLOY8_POS_step48852ema_pf_s1.npz"]
    if not all(p.is_file() for p in need):
        pytest.skip("refcv8's real tree / banks / banked positions are not on this machine")
    T = REAL_TREE_ROOT / REAL_TREE

    def gather_cli(out_dir, like1):
        """gather in a CLEAN interpreter: refcv8's battery code insists that ``tanitad`` is imported from ITS tree, which an earlier test module in the same session may have pre-empted
        (measured: this test passed alone and failed in a combined test_r9e3_*.py run)."""
        import os
        import subprocess
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT.parent / "taniteval"), str(ROOT.parent)])}
        return subprocess.run([sys.executable, "-X", "utf8", str(OPS / "r9e3_h2cn9.py"), "gather", "--tree-root", str(REAL_TREE_ROOT), "--tree", REAL_TREE, "--bank-s0", str(REAL_BANK / "ztac_eval_s0.npz"),
                               "--bank-s1", str(REAL_BANK / "ztac_eval_s1.npz"), "--like-dump-s0", str(T / "dump_s0"), "--like-dump-s1", str(like1), "--out-dir", str(out_dir)],
                              env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)

    r = gather_cli(tmp_path / "g", T / "dump_s1")
    assert r.returncode == 0, r.stderr[-600:]
    reg = H.read_registered_sha(REAL_REG)
    preds, _b, got = r8.C.load_stage(R8_STAGE, reg)
    assert got == "f293b7bdc06aaeec19a10fd8cac9af993c4116401034a9d4ff9c28649e256f32"
    for s in (0, 1):
        inp = H.load_apply_inputs(tmp_path / "g" / f"apply_inputs_s{s}.npz")
        res = H.apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
        b = np.load(REAL_BANKED_POS / f"DEPLOY8_POS_step48852ema_pf_s{s}.npz", allow_pickle=False)
        assert len(inp["ws"]) == 4754
        assert np.array_equal(inp["ws"], b["S2_ws"]) and np.array_equal(inp["plan8"], b["S2_plan8"]) and np.array_equal(inp["prior8"], b["S2_prior8"])
        # the stage's MLP runs in torch float64: its reduction order follows the process's thread state, so the float64 positions are bit-equal to the banked ones in a fresh process (SMOKE_PARITY.json:
        # 0.0) and agree to <= 1e-9 m (a few ULP) inside a long session that other test modules have touched (measured: 1 ULP in a combined test_r9e3_*.py run).  Gate on the tolerance, not the bits.
        d64 = float(np.abs(res["pos64"][:, :4] - b["S2_pos64"]).max())
        assert d64 <= 1e-9, d64
        assert float(np.abs(res["pos"].astype(np.float64) - b["S2_pos8"].astype(np.float64)).max()) <= 1e-5
    # the staged dumps through the CLI path onto the real like-dumps (window set == the dump's, exactly)
    o = tmp_path / "staged"
    assert H.cmd_apply(_A(stage=str(R8_STAGE), registered=str(REAL_REG), inputs=None, inputs_s0=str(tmp_path / "g" / "apply_inputs_s0.npz"), inputs_s1=str(tmp_path / "g" / "apply_inputs_s1.npz"),
                          like_dump_s0=str(T / "dump_s0"), like_dump_s1=str(T / "dump_s1"), out_root=str(o), seeds=[0, 1], expect_n=4754)) == 0
    assert json.loads((o / "s1" / "manifest.json").read_text())["n_windows"] == 4754
    # refuse a tree whose window set is not the raw read's: point seed 1 at a like-dump with one window removed
    import shutil
    cut = tmp_path / "cut_dump"
    shutil.copytree(T / "dump_s1", cut, ignore=shutil.ignore_patterns("refcv6_extras*"))
    z = dict(np.load(cut / "ep000.npz"))
    z = {k: (v[:-1] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(z["ws"]) else v) for k, v in z.items()}
    np.savez_compressed(cut / "ep000.npz", **z)
    r = gather_cli(tmp_path / "g2", cut)
    assert r.returncode == 4 and "REFUSING" in r.stderr and not (tmp_path / "g2" / "apply_inputs_s1.npz").exists(), (r.returncode, r.stderr[-400:])
