"""tests of the LEVER3 read package.  run: python -I -m pytest -q test_l3_read.py --basetemp F:/TanitAD-scratch/rollhist/lever3/read/tmp_pytest"""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import l3_read_common as C  # noqa: E402
import l3_roll as R  # noqa: E402
import l3_read as RD  # noqa: E402


# ---------- l3_read_common: Amendment 3 inputs
def test_table_has_seven_inputs_and_matches_banked_identity():
    assert len(C.INPUTS) == 7
    assert C.identity_record_matches()                                       # clip digest recomputed from the banked per-clip sha256 equals the AM3 digest


def test_real_inputs_quick_pass():
    r = C.check_inputs(quick=True)                                          # size-only clips; the full re-hash is `python l3_read_common.py` (PASS, 2 min, run before the first rollout)
    assert r["ok"], r["bad"]


@pytest.mark.parametrize("name", ["eval_grid", "eval_join", "grid_p30", "eval_manifest", "eval_meta", "tracks"])
def test_planted_modified_copy_is_refused(tmp_path, name):
    if name == "tracks" and os.path.getsize(C.INPUTS[name][0]) > 3 * 2**30:
        pytest.skip("too large to copy")
    src = C.INPUTS[name][0]
    dst = str(tmp_path / os.path.basename(src))
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:                                              # flip one byte
        f.seek(os.path.getsize(dst) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))
    r = C.check_inputs(paths={name: dst}, quick=True, clip_dir=C.EVAL_DIR + "/clips")
    assert not r["ok"] and any(x.startswith(name) for x in r["bad"]), r["bad"]
    with pytest.raises(SystemExit):
        C.require_inputs(paths={name: dst}, quick=True, clip_dir=C.EVAL_DIR + "/clips")


def test_planted_clip_md5_is_refused(tmp_path):
    rows = [json.loads(x) for x in open(C.INPUTS["eval_manifest"][0], encoding="utf-8") if x.strip()]
    row = min(rows, key=lambda r: r["bytes"])
    src = f"{C.EVAL_DIR}/{row['file']}"
    ok, s, _ = C.clip_check(src, row)
    assert ok and len(s) == 64
    dst = str(tmp_path / "c.pt")
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        f.seek(1000)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))                                           # same size, one byte changed: the manifest md5 must flag it
    ok2, _, why = C.clip_check(dst, row)
    assert not ok2 and "md5" in why


def test_missing_clip_is_refused(tmp_path):
    r = C.check_inputs(quick=True, clip_dir=str(tmp_path))                  # an empty clips folder
    assert not r["ok"] and any(x.startswith("eval_clips") for x in r["bad"])


# ---------- l3_roll: argv equals the box-2 argv of record
def test_all_eight_argv_pass_the_diff():
    res = R.verify()
    assert len(res) == 8 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    assert res["D3K_s0|fresh"]["ref_arm"] == "H_RQ50KE1_s0" and res["D9K_s1|aged"]["ref_arm"] == "H_RQ50KE1_P30_s1"


def test_argv_diff_file_matches_a_fresh_render():
    d = json.load(open(HERE + "/ARGV_DIFF.json"))
    assert d["all_pass"] and set(d["rollouts"]) == set(R.verify())
    for k, v in d["rollouts"].items():
        assert v["diffs"] == R.verify()[k]["diffs"], k


def _mut(arm, age, f):
    a = R.render(arm, age)
    f(a)
    return R.diff(arm, age, a)


def _set(flag, val):
    def f(a):
        a[a.index(flag) + 1] = val
    return f


def _drop(flag):
    def f(a):
        i = a.index(flag)
        del a[i]
    return f


@pytest.mark.parametrize("age", ["fresh", "aged"])
@pytest.mark.parametrize("name,fn", [
    ("rule_every_5", _set("--rule-every", "5")), ("acc_gain_1", _set("--acc-gain", "1")), ("kappa", _set("--kappa-max", "0.3")), ("readout", _set("--readout", "causal")),
    ("drop_path_exec", _drop("--path-exec")), ("replan", _set("--replan-steps", "5")), ("nav", _set("--nav", "route")), ("limit", _set("--limit", "none")),
    ("form", _set("--form", "RLc")), ("device_gpu0", _set("--device", "cuda:0")), ("reader_other_seed", _set("--reader", C.HERE + "/inputs/lr16/TK16_s1/ckpt_last.pt")),
    ("qmap_other", _set("--qmap", R.INP + "/qmap/QMAP_LR16_s1_q50.json")), ("scene", _set("--scene", "none")), ("no_analyze_dropped", _drop("--no-analyze")),
    ("grid", _set("--eval-grid", "F:/x/other_grid.json")), ("tag_wrong", _set("--tag", "bogus")),
])
def test_every_other_flag_difference_fails(age, name, fn):
    d = _mut("D3K_s0", age, fn)
    assert not d["PASS"], name


def test_aged_flags_and_fresh_flags():
    f, g = R.render("D9K_s0", "fresh"), R.render("D9K_s0", "aged")
    assert "--preroll-steps" not in f and g[g.index("--preroll-steps") + 1] == "30"
    assert f[1].endswith("rzgfh.py") and g[1].endswith("rzgfhq.py")
    assert g[g.index("--eval-grid") + 1].endswith("grid_p30.json") and f[f.index("--eval-grid") + 1].endswith("eval_grid_windows.json")


def test_pre_roll_dropped_in_aged_fails():
    d = _mut("D9K_s1", "aged", lambda a: (a.pop(a.index("--preroll-steps") + 1), a.remove("--preroll-steps")))
    assert not d["PASS"]


def test_reader_seed_rule():
    for arm, k in (("D3K_s0", 0), ("D9K_s0", 0), ("D3K_s1", 1), ("D9K_s1", 1)):
        a = R.render(arm, "fresh")
        assert f"/TK16_s{k}/" in a[a.index("--reader") + 1] and a[a.index("--qmap") + 1].endswith(f"QMAP_LR16_s{k}_q50.json")


def test_checkpoint_paths_are_the_trainer_out():
    for arm in C.ARMS:
        a = R.render(arm, "fresh")
        assert a[a.index("--ckpt") + 1] == f"C:/Users/Admin/lever3/runs/{arm}/train/ckpt_last.pt"


def test_form_input_pins_hold():
    assert R.check_form_inputs() == []


def _no_rollout(*a, **k):
    raise AssertionError("a test reached the rollout subprocess")


def test_run_refuses_on_memory_guard_and_missing_checkpoint(monkeypatch):
    # MM 2026-11-30: once the arms' checkpoints existed, the missing-checkpoint branch below started a REAL full rollout (with the input
    # re-hash patched off). The test now names a checkpoint that cannot exist and blocks the subprocess, so it can never launch one.
    monkeypatch.setattr(R.C, "require_inputs", lambda **k: {"ok": True})        # the full re-hash is covered by `python l3_read_common.py`
    monkeypatch.setattr(R.subprocess, "run", _no_rollout)
    monkeypatch.setattr(R, "free_commit_gb", lambda: 5.0)
    with pytest.raises(SystemExit, match="memory guard"):
        R.run_one("D3K_s0", "fresh")
    monkeypatch.setattr(R, "free_commit_gb", lambda: 20.0)
    monkeypatch.setattr(R, "ckpt_of", lambda arm: "C:/Users/Admin/lever3/runs/NO_SUCH_ARM/train/ckpt_last.pt")
    with pytest.raises(SystemExit, match="checkpoint missing"):
        R.run_one("D3K_s0", "fresh")


def test_run_refuses_when_inputs_differ(monkeypatch):
    def bad(**k):
        raise SystemExit("REFUSED (Amendment 3): planted")
    monkeypatch.setattr(R.C, "require_inputs", bad)
    with pytest.raises(SystemExit, match="Amendment 3"):
        R.run_one("D9K_s1", "aged")


# ---------- l3_read: planted arms
def test_selftest_planted_arms():
    r = RD.selftest()
    assert r["PASS"], r
    assert r["planted_plus1m_both_seeds"]["verdict"] == "WORSE" and r["zero_shift"]["verdict"] == "NOT-SEPARATED"


def test_frozen_cmds_use_the_frozen_readers_unchanged():
    cmds = RD.frozen_cmds("T", "O")
    assert len(cmds) == 4
    for name, cmd, cwd in cmds:
        assert os.path.isfile(cmd[2]) and cmd[3] == "read" and "--spread-arm" in cmd
    assert any("--same-sign" in c for _, c, _ in cmds)


# ---------- pass 2: aged read engine (note N4), STRATEGIC family, age-cost pairs
import numpy as np  # noqa: E402
import l3_aged as AG  # noqa: E402


def _free_commit_gb():
    import subprocess
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"], capture_output=True, text=True)
    return float(r.stdout.strip().replace(",", ".") or 0)


@pytest.fixture(scope="module")
def engines():
    if _free_commit_gb() < 12.0:
        pytest.skip("free commit below 12 GB (the brief guard): engine tests not run")
    return AG.setup(HERE + "/rh_dumps")


def test_ref_frozen_readers_are_the_fork_files():
    want = {"read_longroll10k.py": "d80361470856f43d", "read_longroll10k_n3.py": "c288ca8865b7cdc1", "read_longroll10k_n4.py": "1b428c5f7dfddb49", "hierrep_read.py": "2f147e2d17776031",
            "strat_roll_read.py": "23a74d367ca81e15"}
    for f, h in want.items():
        assert C.sha256_file(f"{HERE}/ref/{f}")[:16] == h, f


def test_aged_step1_handling_planted_and_mutated(engines, monkeypatch):
    r = AG.step1_check(engines)                                              # planted start offset through the real engines: this reader reads speed error 0, engines as they were read > 0.1 m/s
    assert r["PASS"] is True, r
    assert r["engines_as_they_were"]["speed_mae_mps"] > 0.1 and r["this_reader"]["speed_mae_mps"] <= 1e-9
    monkeypatch.setattr(engines["N4"], "live", lambda x: None)               # MUTATION: the step-1 handling removed -> the planted check must go RED
    r2 = AG.step1_check(engines)
    assert r2["PASS"] is False and r2["this_reader"]["speed_mae_mps"] > 0.1, r2


def test_aged_step1_handling_on_a_real_aged_dump(engines):
    d = f"{HERE}/rh_dumps/{AG.key('RH', 'aged', 0)}"
    o = engines["R"].load_dump_dir(d + f"/dump_{AG.key('RH', 'aged', 0)}_m10_causal_heads")      # the N4 loader: carries p0 per window
    assert o["p0"].shape == (len(o["cl"]), 2) and np.isfinite(o["p0"]).all() and np.hypot(*o["p0"].T).max() > 1e-6
    n4 = engines["N4"]
    n4.REG[id(o["cl"])] = (o["p0"], n4.sig(o["cl"]))
    moved = engines["RH"].comps(o["cl"], o["g"])["speed_mae_mps"]
    n4.REG.clear()
    plain = engines["RH"].comps(o["cl"], o["g"])["speed_mae_mps"]            # same tracks, p0 not registered: step 1 taken from the frame origin
    assert not np.allclose(moved, plain), "a real aged dump must read differently with and without the own-start handling"


def _zm(x):
    return x - x.mean(axis=0)


def _fake_cells(shift_by_seed, n=240, n_ep=40, seed=3):
    rng = np.random.default_rng(seed)
    eid = np.repeat(np.arange(n_ep), n // n_ep)
    cells = {}
    for s in (0, 1):
        base = [rng.normal(20.0 + 0.3 * s, 2.0, (n, 3)) for _ in range(3)]
        for run, sh in (("B", 0.0), ("A", shift_by_seed[s])):
            pos = [b + sh + (_zm(rng.normal(0, 0.2, (n, 3))) if run == "A" else 0) for b in base]       # zero-mean noise: a seed with no planted shift reads exactly 0
            z = [np.zeros((n, 3)) for _ in range(3)]
            cells[(run, s)] = {"pos": pos, "lat": z, "along": z, "head": z}
    return cells, eid


def _strat(shift):
    import strat_roll_read as S
    cells, eid = _fake_cells(shift)
    pr = S.pair_read(cells, "A", "B", eid, ticks=(2,))
    pos = [{"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "per_seed": b["per_seed"], "verdict": b["verdict"]} for b in pr["tick2"]["pos"]]
    lv = [[float(np.nanmean(cells[("B", s)]["pos"][2][:, m])) for s in (0, 1)] for m in range(3)]
    return AG.strat_decide(pos, lv)


def test_strategic_planted_arm_reads_worse_better_and_not_separated():
    sys.path.insert(0, HERE + "/ref")
    assert _strat({0: 5.0, 1: 5.0})["family"] == "WORSE"                      # +5 m route-goal position error in both seeds, floor 0.3 m
    assert _strat({0: -5.0, 1: -5.0})["family"] == "BETTER"
    assert _strat({0: 0.0, 1: 0.0})["family"] == "NOT-SEPARATED"
    assert _strat({0: 5.0, 1: -0.01})["family"] == "NOT-SEPARATED"              # one seed only: the same-sign rule
    assert _strat({0: 0.1, 1: 0.1})["family"] == "NOT-SEPARATED"              # below the floor of the B arm over seeds (0.3 m)


def test_strategic_floor_off_mutation_reads_separated():
    cells, eid = _fake_cells({0: 0.1, 1: 0.1})
    import strat_roll_read as S
    pr = S.pair_read(cells, "A", "B", eid, ticks=(2,))
    pos = [{"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "per_seed": b["per_seed"], "verdict": b["verdict"]} for b in pr["tick2"]["pos"]]
    assert AG.strat_decide(pos, [[0.0, 0.0]] * 3)["family"] == "WORSE"        # floor 0 (mutation) -> a sub-floor shift reads separated: the instrument sees the floor


def _synth_out(shift_by_seed, seed=7):
    """a read_grid-shaped result for the pair agecost:X (A = aged, B = fresh) with planted tactical age cost, every other cell 0"""
    q3, hw, A, B = RD.synth_json(shift_by_seed, seed=seed)
    pk = list(q3["pairs"])[0]
    fam = q3["pairs"][pk]["families"]
    hc = {c: dict(v) for c, v in hw["pairs"][pk]["cells"].items()}
    hc["F"] = dict(hc["C"])
    lv = {B: {"U": [0.1, 0.11], "C": [0.0, 0.0], "F": [0.0, 0.0]}}
    sp = {c.split(":")[1] + "|all": {"levels": [1.0, 1.01]} for c in fam}
    sp["ade_tac_m|all"] = {"levels": [q3["arm_levels"][f"I10{B}_s0"]["ade_tac_m|all"], q3["arm_levels"][f"I10{B}_s1"]["ade_tac_m|all"]]}
    return {"pairs": {"agecost:X": {"A": A, "B": B, "headway": hc, "family": fam}}, "levels": lv, "spread": {"family": sp}}, B


def test_agecost_planted_arm():
    out, B = _synth_out({0: 14.0, 1: 14.0})                                  # the +14 m of the line model under K (row 206) planted as the age cost of an arm
    r = AG.named_cells(out, "agecost:X", B)
    assert r["cells"]["TACTICAL:ade_tac_m"]["verdict"] == "WORSE" and abs(r["cells"]["TACTICAL:ade_tac_m"]["D"] - 14.0) < 0.1
    assert r["families"]["TACTICAL"] == "WORSE" and r["families"]["LATERAL"] == "NOT-SEPARATED"
    z, B = _synth_out({0: 0.0, 1: 0.0})
    assert AG.named_cells(z, "agecost:X", B)["families"]["TACTICAL"] == "NOT-SEPARATED"
    one, B = _synth_out({0: 14.0, 1: 0.0})
    assert AG.named_cells(one, "agecost:X", B)["families"]["TACTICAL"] == "NOT-SEPARATED"


def test_agecost_names_the_same_windows_and_fresh_is_cut_to_the_grid(engines):
    R_ = engines["R"]
    keys = engines["keys"]
    assert len(keys) == 1271
    d = f"{HERE}/rh_dumps/{AG.key('RH', 'fresh', 0)}/dump_{AG.key('RH', 'fresh', 0)}_m10_causal_heads"
    raw = R_.load_dump_dir(d)
    idx, rep = R_.restrict_idx(raw["clip_index"], raw["ws"], keys)
    assert len(raw["cl"]) == 2399 and rep["missing"] == 0 and len(idx) == 1271   # eval-141 fresh dump (2,399 windows) cut to the grid_p30 windows, none missing


def test_strategic_source_replacements_apply_and_waive_only_when_asked():
    sys.path.insert(0, HERE + "/ref")
    import read_rhacc10k as B
    fn, cap = AG.make_strategic(B, True)                                     # the asserted replacements of the fork's strategic_engine (as read_rhk10k) apply exactly once each
    assert fn.__name__ == "strategic_engine_l3" and cap == {}
    src = __import__("inspect").getsource(B.strategic_engine)
    assert "waive" not in src and "CAP[" not in src                          # the fork's function itself is unchanged


# ---------- card Amendment 5: the FRESH STRATEGIC read of D9K - D3K (MM 2026-11-30)
def test_s5_group_key_replacement_applies_and_its_absence_is_refused(monkeypatch):
    sys.path.insert(0, HERE + "/ref")
    import inspect as _insp
    import read_rhacc10k as B
    src = _insp.getsource(B.strategic_engine)
    assert src.count("            groups.setdefault(run[0], []).append(run)\n") == 1       # the fork's s5 groups by first letter, once
    AG.make_strategic(B, False)                                                          # all four replacements apply exactly once
    real = _insp.getsource
    monkeypatch.setattr(AG.inspect, "getsource", lambda f: real(f).replace("groups.setdefault(run[0]", "groups.setdefault(run[:1]"))
    with pytest.raises(AssertionError):                                                  # MUTATION: target line gone -> refused, never silently skipped
        AG.make_strategic(B, False)


def test_full_grid_module_restores_eval141_after_a_restricted_call():
    sys.path.insert(0, HERE + "/ref")
    import strat_roll_read as S
    orig = S.load_ticks
    S.N_WIN, S.N_ROWS, S.N_EP, S.load_ticks = 1271, 3813, 141, (lambda p: None)          # what a restricted call leaves on the shared module
    S2 = AG.full_grid_module()
    assert S2 is S and (S.N_WIN, S.N_ROWS, S.N_EP) == (2399, 7197, 141)
    assert S.load_ticks.__module__ == "strat_roll_read" and S.load_ticks.__name__ == "load_ticks" and S.load_ticks is not orig


def _fake_aged_read(monkeypatch, fresh_ok=True):
    calls = []

    def fake_strategic(st, runs, pairs, s3_arm, p_of, waive, log=print, grid=True):
        calls.append({"runs": list(runs), "pairs": dict(pairs), "s3": s3_arm, "p_of": dict(p_of), "waive": waive, "grid": grid})
        ok = fresh_ok or grid
        return {"ALL_PASS": ok, "pairs": {nm: {"family": "NOT-SEPARATED", "cells": []} for nm in pairs}}
    monkeypatch.setattr(AG, "read_group", lambda st, runs, pairs, spread, log=print: {"engine_controls_pass": True})
    monkeypatch.setattr(AG, "named_cells", lambda g, nm, sp: {"families": {}})
    monkeypatch.setattr(AG, "strategic", fake_strategic)
    return AG.aged_read({}, log=lambda *a: None), calls


def test_fresh_strategic_is_read_on_all_of_eval141(monkeypatch):
    res, calls = _fake_aged_read(monkeypatch)
    fr = [c for c in calls if not c["grid"]]
    assert len(fr) == 1, calls                                                           # exactly one call on the full eval-141 set
    c = fr[0]
    F = {k: AG.lname(k, "fresh") for k in AG.KINDS}
    assert c["pairs"] == {"fresh:D9K_minus_D3K": (F["D9K"], F["D3K"]), "fresh:D3K_minus_RH": (F["D3K"], F["RH"])}
    assert c["s3"] == F["D3K"] and c["waive"] is False and set(c["p_of"].values()) == {0} and set(c["runs"]) == set(F.values())
    assert all(cc["grid"] for cc in calls if cc is not c)                               # the aged and age-cost calls stay on grid_p30
    assert res["fresh_strategic_families"]["fresh:D9K_minus_D3K"] == "NOT-SEPARATED" and res["ALL_CONTROLS_PASS"] is True


def test_fresh_strategic_control_failure_fails_the_read(monkeypatch):
    res, _ = _fake_aged_read(monkeypatch, fresh_ok=False)                               # MUTATION: the fresh call's controls fail -> the read must not pass
    assert res["ALL_CONTROLS_PASS"] is False and res["fresh_strategic_families"] is None


# ---------- card Amendment 5: section 6 applied mechanically (l3_names.py), planted cases
import l3_names as NM  # noqa: E402


def _cell(v):
    return {"verdict": v, "D": {"BETTER": -0.3, "WORSE": 0.3}.get(v, 0.0)}


def _planted(prim="BETTER", fam_aged=None, fam_fresh=None, u_aged="NOT-SEPARATED", u_fresh="NOT-SEPARATED", strat_fresh="NOT-SEPARATED", ok=True):
    fa = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": prim, "STRATEGIC": "NOT-SEPARATED"}
    fa.update(fam_aged or {})
    ff = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": "NOT-SEPARATED", "STRATEGIC": "NOT-READ-HERE"}
    ff.update(fam_fresh or {})
    aged = {"ALL_CONTROLS_PASS": ok, "aged_pairs": {"aged:D9K_minus_D3K": {"cells": {"TACTICAL:ade_tac_m": _cell(prim), "HEADWAY:U": _cell(u_aged)}, "families": fa}},
            "fresh_strategic_families": {"fresh:D9K_minus_D3K": strat_fresh}}
    fresh = {"pairs": {"fresh:D9K_minus_D3K": {"cells": {"HEADWAY:U": _cell(u_fresh)}, "families": ff}}}
    return aged, fresh


@pytest.mark.parametrize("kw, want", [
    ({}, "LEVER3-LONGER-B-HELPS"),
    ({"prim": "NOT-SEPARATED"}, "LEVER3-NO-GAIN"),
    ({"fam_fresh": {"LATERAL": "WORSE"}}, "LEVER3-COST"),
    ({"fam_aged": {"STRATEGIC": "WORSE"}}, "LEVER3-COST"),
    ({"strat_fresh": "WORSE"}, "LEVER3-COST"),                      # the fresh STRATEGIC family of Amendment 5 counts
    ({"u_aged": "WORSE"}, "LEVER3-COST"),
    ({"u_fresh": "WORSE"}, "LEVER3-COST"),
    ({"strat_fresh": "NOT-COMPUTABLE"}, None),                    # HELPS cannot be named while a family cannot be read
    ({"prim": "WORSE"}, None),                                    # section 6 has no name for a WORSE primary
    ({"ok": False}, None),                                        # a failed read control names nothing
    ({"prim": "NOT-COMPUTABLE"}, None),
])
def test_names_planted(kw, want):
    aged, fresh = _planted(**kw)
    r = NM.name(aged, fresh)
    assert r["name"] == want, r


def test_names_mixed_family_is_listed_not_counted_as_worse():
    aged, fresh = _planted(fam_aged={"LONGITUDINAL": "MIXED"})
    r = NM.name(aged, fresh)
    assert r["name"] == "LEVER3-LONGER-B-HELPS" and r["mixed"] == ["aged:LONGITUDINAL"], r


def test_names_fresh_strategic_absent_reads_not_computable():
    aged, fresh = _planted()
    aged["fresh_strategic_families"] = None                       # MUTATION: the Amendment 5 read missing -> HELPS must not be named
    r = NM.name(aged, fresh)
    assert r["name"] is None and "fresh:STRATEGIC" in r["not_computable"], r


ISOLATED_PROBE = r'''
import sys
sys.path.insert(0, sys.argv[1])
import l3_aged as AG
assert "l3_read" not in sys.modules, "probe must import l3_aged alone"
pos = [{"mean": -1.0, "lo": -1.5, "hi": -0.5, "per_seed": [-1.0, -1.0], "verdict": "x"}] * 3
print("FAMILY", AG.strat_decide(pos, [[0.0, 0.1]] * 3)["family"])
import rh_read
print("RH_READ_FILE", rh_read.__file__)
'''


def test_l3_aged_imports_rh_read_on_its_own(tmp_path):
    """STOP_PLUMB 2026-11-30: plumb_rh.py imports l3_aged ALONE, and l3_aged's strat_decide / named_cells import rh_read lazily; the tests passed only
    because this file imports l3_read first, which puts RH_READ on sys.path.  A fresh -I interpreter, cwd outside the package, imports l3_aged only."""
    import subprocess
    p = tmp_path / "probe.py"
    p.write_text(ISOLATED_PROBE, encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(p), HERE], cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAMILY BETTER" in r.stdout, r.stdout
    assert os.path.normcase(os.path.abspath(r.stdout.split("RH_READ_FILE", 1)[1].strip())) == os.path.normcase(os.path.abspath(C.RH_READ + "/rh_read.py")), r.stdout
