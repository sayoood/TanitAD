#!/usr/bin/env python3
"""Tests for s3fam.py: controls that must read KNOWN values, a RED arm for each, and a mutation check.  Synthetic navtest-like inputs only; CPU; no clip ids.

    REFE_EVAL_DIR=<REFe eval/>  TANITAD_REPO=<repo with stack/ and taniteval/>   (both default to the repo tree when this kit sits inside it)
    python -m pytest -q -p no:cacheprovider tests/test_s3fam.py       |   python tests/test_s3fam.py   (prints ZZS3FAM PASS n/n)
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.modules.setdefault("scipy", None)
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
ROOT = HERE.parents[4]
os.environ.setdefault("TANITAD_REPO", str(ROOT))
os.environ.setdefault("REFE_EVAL_DIR", str(ROOT / "TanitAD Research Lab" / "Architecture & Inference" / "Research" / "2026-09-20-refe-plan" / "eval"))
sys.path.insert(0, str(CODE))
import s3fam as S3  # noqa: E402

NL, PL = 12, 9                                   # logs, tokens per log


# ------------------------------------------------------------------------------------------------------------- synthetic world
def curve(yaw_rate, speed=6.0, n=8, dt=0.5):
    x = y = h = 0.0
    out = []
    for _ in range(n):
        h += yaw_rate * dt
        x += speed * dt * np.cos(h)
        y += speed * dt * np.sin(h)
        out.append((x, y, h))
    return np.array(out)


def world():
    """tokens cycle LEFT / STRAIGHT / RIGHT; human = the matching curve with a per-token speed that CHANGES (accelerating or braking), so a constant-velocity
    extrapolation of the t0 speed is NOT perfect"""
    n = NL * PL
    cmd = np.array([(g * PL + j) % 3 for g in range(NL) for j in range(PL)])
    logs = np.array([f"log{g:02d}" for g in range(NL) for _ in range(PL)])
    rate = {0: 0.35, 1: 0.0, 2: -0.35}
    human, v0 = [], []
    for i in range(n):
        sp0 = 5.0 + (i % 5)                                   # 5..9 m/s at t0
        acc = (-1.5, -0.5, 0.5, 1.5, 2.5)[i % 5]              # m/s^2 over the 4 s
        h = np.zeros((8, 3))
        x = y = hd = 0.0
        for k in range(8):
            sp = max(0.5, sp0 + acc * 0.5 * (k + 1))
            hd += rate[int(cmd[i])] * 0.5
            x += sp * 0.5 * np.cos(hd)
            y += sp * 0.5 * np.sin(hd)
            h[k] = (x, y, hd)
        human.append(h)
        v0.append(sp0)
    human = np.stack(human)
    vel = np.stack([np.array(v0), np.zeros(n)], axis=1)
    toks = [f"tok{i:04d}" for i in range(n)]
    return toks, cmd, logs, human, vel


def make_doc(toks, cmd, logs, human, vel, drop_cmd=False):
    doc = {}
    for i, t in enumerate(toks):
        oh = [0, 0, 0, 0]
        oh[int(cmd[i])] = 1
        st = {"ego_velocity": [float(vel[i, 0]), float(vel[i, 1])]}
        if not drop_cmd:
            st["driving_command"] = oh
        doc[t] = {"stage": 1, "log_name": str(logs[i]), "human_future_poses": human[i].tolist(), "ego_statuses": [st]}
    return doc


def seam(toks, poses, tgp=None, arm="A"):
    return {"path": f"mem://{arm}", "arm": arm, "tokens": list(toks), "poses": np.asarray(poses, np.float64), "tgp": None if tgp is None else np.asarray(tgp, np.float64),
            "tgp_field": None if tgp is None else "tgp_xy", "n_cv_standin_dropped": 0}


def mirrored(p):
    q = np.array(p, copy=True)
    q[..., 1] *= -1
    q[..., 2] *= -1
    return q


# ------------------------------------------------------------------------------------------------------------- TACTICAL goal-setting cell
def test_tgp_columns_known_values():
    human = np.zeros((2, 8, 3))
    human[:, 7, :2] = [[40.0, 0.0], [10.0, 5.0]]
    vel = np.array([[8.0, 0.0], [2.0, 1.0]])
    tgp = np.array([[43.0, 4.0], [10.0, 5.0]])
    c = S3.tgp_columns(tgp, human, vel)
    assert np.allclose(c["tgp_err_m"], [5.0, 0.0])                                   # 3-4-5, and exact
    assert np.allclose(c["cv_err_m"], [8.0, np.hypot(8.0 - 10.0, 4.0 - 5.0) if False else np.hypot(2.0 * 4 - 10.0, 1.0 * 4 - 5.0)])   # |v * 4 s - g|
    assert np.allclose(c["cv_err_m"][0], 8.0) and np.allclose(c["tgp_minus_cv_m"], c["tgp_err_m"] - c["cv_err_m"])
    nan = S3.tgp_columns(np.array([[np.nan, 1.0], [10.0, 5.0]]), human, vel)
    assert np.isnan(nan["tgp_err_m"][0]) and np.isnan(nan["cv_err_m"][0]) and nan["tgp_err_m"][1] == 0.0      # a masked TGP is dropped for the baseline too


def test_tgp_cell_must_beat_the_constant_velocity_baseline():
    toks, cmd, logs, human, vel = world()
    g = human[:, S3.END, :2]
    cv = vel * S3.T_G_S
    assert np.abs(cv - g).mean() > 1.0                                               # the baseline is NOT trivially perfect on this world
    good = S3.tgp_cell(S3.tgp_columns(g + 0.25, human, vel), logs, 200)              # 0.35 m off the human: far below the CV error
    assert good["status"] == "OK" and good["beats_constant_velocity"] is True and good["tgp_minus_cv_m"]["delta"] < 0
    echo = S3.tgp_cell(S3.tgp_columns(cv, human, vel), logs, 200)                    # the TGP IS the CV extrapolation: an ego echo
    assert echo["tgp_minus_cv_m"]["delta"] == 0.0 and echo["tgp_minus_cv_m"]["lo"] == 0.0 and echo["tgp_minus_cv_m"]["hi"] == 0.0
    assert echo["beats_constant_velocity"] is False and "NO goal-setting claim" in echo["reading"]
    worse = S3.tgp_cell(S3.tgp_columns(g + np.array([20.0, 20.0]), human, vel), logs, 200)   # RED arm: a TGP worse than the baseline
    assert worse["beats_constant_velocity"] is False and worse["tgp_minus_cv_m"]["delta"] > 0
    perfect = S3.tgp_cell(S3.tgp_columns(g, human, vel), logs, 200)                  # the human pose as the TGP: error EXACTLY 0
    assert perfect["tgp_err_m"]["mean"] == 0.0 and perfect["beats_constant_velocity"] is True


def test_tgp_mutation_emitting_lines_are_load_bearing():
    toks, cmd, logs, human, vel = world()
    g = human[:, S3.END, :2]
    src = (CODE / "s3fam.py").read_text(encoding="utf-8").split("\n")
    marks = [(i, re.search(r"# EMIT (\w+)", ln).group(1)) for i, ln in enumerate(src) if "# EMIT " in ln]
    assert [m for _, m in marks] == ["tgp_err_m", "cv_err_m"], marks
    for i, name in marks:
        mutated = src[:]
        mutated[i] = re.sub(r"= np\.where\(ok, .*?,\s*np\.nan\)", "= np.where(ok, 0.0, np.nan)", src[i])
        assert mutated[i] != src[i], name
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(f"s3fam_mut_{i}", loader=None))
        mod.__dict__["__file__"] = str(CODE / "s3fam_mutated.py")
        exec(compile("\n".join(mutated), str(CODE / "s3fam_mutated.py"), "exec"), mod.__dict__)
        # a constant-0 emitter reads like a perfect pass: the known value must move, AND the cell's verdict on the matching arm must flip
        c = mod.tgp_columns(g + np.array([3.0, 4.0]), human, vel)
        real = S3.tgp_columns(g + np.array([3.0, 4.0]), human, vel)
        assert abs(real["tgp_err_m"].mean() - 5.0) < 1e-9
        assert not np.allclose(c[name], real[name]), f"mutating {name} changed nothing: the emitting line is not load-bearing"
        if name == "tgp_err_m":          # the RED arm (a TGP far worse than the baseline) would now read as a win
            assert mod.tgp_cell(mod.tgp_columns(g + 20.0, human, vel), logs, 100)["beats_constant_velocity"] is True
            assert S3.tgp_cell(S3.tgp_columns(g + 20.0, human, vel), logs, 100)["beats_constant_velocity"] is False
        else:                            # the baseline reads a perfect 0: a genuinely good TGP can no longer beat it
            assert mod.tgp_cell(mod.tgp_columns(g + 0.25, human, vel), logs, 100)["beats_constant_velocity"] is False
            assert S3.tgp_cell(S3.tgp_columns(g + 0.25, human, vel), logs, 100)["beats_constant_velocity"] is True


# ------------------------------------------------------------------------------------------------------------- STRATEGIC
def test_strategic_paired_known_values_and_regression_red():
    toks, cmd, logs, human, vel = world()
    doc = make_doc(toks, cmd, logs, human, vel)
    good, bad = seam(toks, human, arm="GOOD"), seam(toks, mirrored(human), arm="BAD")
    r = S3.paired_read(good, bad, doc, n_boot=200, n_boot_refe=50, controls=False)
    f = r["families"]["strategic"]
    assert "strategic" not in r["unavailable"]
    dec = f["s_dec_adherent"]                                                          # direction BAD - GOOD
    assert dec["status"] == "OK" and dec["delta"] == -1.0 and dec["separated"] is True and dec["n_windows"] == NL * PL * 2 // 3
    assert f["s_goal_endpoint_error_m"]["delta"] > 3.0 and f["s_goal_endpoint_error_m"]["separated"] is True
    assert f["s_goal_lateral_offset_m"]["delta"] < 0                                   # wrong side is negative
    assert r["arms"]["GOOD"]["strategic"]["arm"]["s_dec_adherent"]["mean"] == 1.0
    assert r["arms"]["GOOD"]["strategic"]["arm"]["s_goal_endpoint_error_m"]["mean"] == 0.0
    nat = r["arms"]["GOOD"]["strategic"]["refe_native"]
    assert nat["S_DEC"]["turn_active"]["accuracy"]["point"] == 1.0 and nat["S_GOAL"]["TURN_ACTIVE"]["route_progress_ratio"]["point"] == 1.0
    assert f["_refe_native_paired"]["S_DEC"]["turn_active"]["accuracy_delta"]["point"] == -1.0
    assert r["strategic_human_ceiling"]["s_dec_turn_active_adherence"] == 1.0          # by construction of this world
    assert "tactical_goal_setting" in r["unavailable"]                                 # no TGP in these seams


def test_controls_p1_p2_p3_p4_and_mutated_pairing_goes_red():
    toks, cmd, logs, human, vel = world()
    doc = make_doc(toks, cmd, logs, human, vel)
    g = human[:, S3.END, :2]
    rng = np.random.default_rng(1)
    plan = human + rng.normal(0, 0.4, human.shape)
    a = seam(toks, plan, tgp=g + rng.normal(0, 1.0, g.shape), arm="A")
    b = seam(toks, human, tgp=g + rng.normal(0, 0.3, g.shape), arm="B")
    r = S3.paired_read(a, b, doc, n_boot=200, n_boot_refe=50, controls=True)
    c = r["controls"]
    assert r["status"] == "OK" and c["all_pass"], c
    assert c["P1_self_pair_zero"]["all_zero"] is True and c["P1_self_pair_zero"]["n_rows"] >= 6        # 5 strategic + the TGP row
    assert c["P2_human_analytic"]["pass"] is True and c["P2_human_analytic"]["route_progress_ratio_min_max"] == [1.0, 1.0]
    assert c["P3_same_tokens"]["pass"] and c["P4_shuffled_pairing_reads_nonzero"]["pass"]
    assert set(r["families_reported"]) == {"strategic", "tactical_goal_setting"}
    # a seam holding the SAME rows in a different order must still self-pair to exactly 0 (join by token) ...
    perm = rng.permutation(len(toks))
    a2 = seam([toks[i] for i in perm], plan[perm], tgp=(g + 0.0)[perm] * 0 + a["tgp"][perm], arm="A2")
    r0 = S3.paired_read(a, a2, doc, n_boot=100, controls=False, refe_native=False)
    rows = list(S3._flat_rows(r0["families"]))
    assert rows and all(x["delta"] == 0.0 and x["lo"] == 0.0 and x["hi"] == 0.0 and x["separated"] is False for _, _, x in rows)
    # ... and a MUTATED pairing (position instead of token) must go RED: the same read now has nonzero deltas
    orig = S3.align
    try:
        S3.align = lambda seam_, toks_: np.arange(len(toks_))
        rb = S3.paired_read(a, a2, doc, n_boot=100, controls=False, refe_native=False)
    finally:
        S3.align = orig
    rowsb = list(S3._flat_rows(rb["families"]))
    assert any(x["delta"] != 0.0 for _, _, x in rowsb), "a position join read zero: the self-pair control cannot detect a broken pairing"


def test_p2_goes_red_when_the_human_reference_is_perturbed():
    toks, cmd, logs, human, vel = world()
    inp = {"tokens": toks, "human": human, "ego_vel": vel, "logs": logs, "cmd": cmd}
    assert S3.run_controls(human, human[:, S3.END, :2], inp, 100)["P2_human_analytic"]["pass"] is True
    # a P2 that cannot fail is not a control: a TGP column that is not the human pose must read error > 0
    bad = S3.tgp_columns(human[:, S3.END, :2] + 1e-3, human, vel)
    assert np.nanmax(bad["tgp_err_m"]) > 0.0


# ------------------------------------------------------------------------------------------------------------- UNAVAILABLE paths
def test_unavailable_paths_carry_reason_and_n(tmp_path):
    toks, cmd, logs, human, vel = world()
    n = len(toks)
    a, b = seam(toks, human, arm="A"), seam(toks, human + 0.1, arm="B")
    r = S3.paired_read(a, b, None)                                                     # no inputs at all
    for fam in ("strategic", "tactical_goal_setting"):
        u = r["unavailable"][fam]
        assert u["status"] == "UNAVAILABLE" and u["n"] == n and "no navtest_inputs" in u["reason"]
    assert r["status"] == "UNAVAILABLE-INPUTS" and r["families"] == {}
    r = S3.paired_read(a, b, make_doc(toks, cmd, logs, human, vel), n_boot=100, n_boot_refe=20, controls=False)       # no TGP field
    u = r["unavailable"]["tactical_goal_setting"]
    assert u["status"] == "UNAVAILABLE" and u["n"] == n and "no TGP field" in u["reason"] and "tgp_xy" in u["reason"] and "strategic" in r["families"]
    r = S3.paired_read(a, b, make_doc(toks, cmd, logs, human, vel, drop_cmd=True), n_boot=100, controls=False, refe_native=False)   # no command
    u = r["unavailable"]["strategic"]
    assert u["status"] == "UNAVAILABLE" and u["n"] == n and "driving_command" in u["reason"]
    allnan = np.full((n, 2), np.nan)                                                  # a TGP that is invalid everywhere
    cell = S3.tgp_cell(S3.tgp_columns(allnan, human, vel), logs)
    assert cell["status"] == "UNAVAILABLE" and cell["n"] == n and "invalid" in cell["reason"]
    few = S3.paired_row(np.arange(10.0), np.arange(10.0) + 1, np.array(list("aabbccddee")), 100, 0)                   # 5 logs < 8
    assert few["status"] == "CANNOT-RULE" and few["n_logs"] == 5 and few["delta"] == 1.0 and "reason" in few
    none = S3.paired_row(np.full(4, np.nan), np.full(4, np.nan), np.array(list("abcd")), 100, 0)
    assert none["status"] == "UNAVAILABLE" and none["n"] == 0


def test_read_seam_drops_cv_standin_and_reads_the_tgp_field(tmp_path):
    p = tmp_path / "s.npz"
    poses = np.zeros((3, 8, 3), np.float32)
    np.savez(p, token=np.array(["t0", "t1", "t2"]), source=np.array(["precomputed", "cv_standin", "precomputed"]), poses=poses,
             tgp_xy=np.array([[1.0, 2.0], [9.0, 9.0], [3.0, 4.0]]), tgp_valid=np.array([True, True, False]))
    s = S3.read_seam(p)
    assert s["tokens"] == ["t0", "t2"] and s["n_cv_standin_dropped"] == 1 and s["tgp_field"] == "tgp_xy"
    assert np.allclose(s["tgp"][0], [1.0, 2.0]) and np.isnan(s["tgp"][1]).all()     # invalid -> NaN, the stand-in row is gone
    q = tmp_path / "t.npz"
    np.savez(q, token=np.array(["t0"]), poses=poses[:1])
    t = S3.read_seam(q)
    assert t["tgp"] is None and t["tgp_field"] is None and t["arm"] == "t"


def test_cli_writes_the_unavailable_record(tmp_path):
    poses = np.zeros((4, 8, 3), np.float32)
    for nm in ("a", "b"):
        np.savez(tmp_path / f"{nm}.npz", token=np.array([f"t{i}" for i in range(4)]), source=np.array(["precomputed"] * 4), poses=poses)
    out = tmp_path / "o.json"
    rc = S3.main(["--seam-a", str(tmp_path / "a.npz"), "--seam-b", str(tmp_path / "b.npz"), "--label", "t", "--out", str(out)])
    d = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and d["status"] == "UNAVAILABLE-INPUTS" and d["unavailable"]["strategic"]["n"] == 4 and d["unavailable"]["tactical_goal_setting"]["n"] == 4


# ------------------------------------------------------------------------------------------------------------- runner
def main() -> int:
    import tempfile
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    ok = 0
    for n, f in fns:
        try:
            if "tmp_path" in f.__code__.co_varnames[:f.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as td:
                    f(Path(td))
            else:
                f()
            print("PASS", n)
            ok += 1
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAIL", n, repr(e))
    print(f"ZZS3FAM PASS {ok}/{len(fns)}")
    return 0 if ok == len(fns) else 1


if __name__ == "__main__":
    sys.exit(main())
