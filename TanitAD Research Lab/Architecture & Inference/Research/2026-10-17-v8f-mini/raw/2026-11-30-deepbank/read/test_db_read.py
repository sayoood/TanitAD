"""tests of the DEEPBANK read package (port of lever 3's test_l3_read.py: arm names D9K->T6, card names, wrapper imports, 4 rollouts not 8; the RH plumbing test is replaced by a decide+names test on all-zero frozen output; new tests for the T6 slot and the identity staging).
run: python -I -m pytest -q test_db_read.py --basetemp F:/TanitAD-scratch/rollhist/deepbank/read/tmp_pytest"""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import db_common as D  # noqa: E402
import db_roll as DR  # noqa: E402,F401  (patches l3_roll for this package)
import l3_read_common as C  # noqa: E402
import l3_roll as R  # noqa: E402
import db_read as RD  # noqa: E402

L3 = D.L3READ                                                            # lever 3's package: ref/, inputs/, rh_dumps/ (read-only)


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
def test_all_four_argv_pass_the_diff():
    res = R.verify()
    assert len(res) == 4 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    assert res["T6_s0|fresh"]["ref_arm"] == "H_RQ50KE1_s0" and res["T6_s1|aged"]["ref_arm"] == "H_RQ50KE1_P30_s1"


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
    d = _mut("T6_s0", age, fn)
    assert not d["PASS"], name


def test_aged_flags_and_fresh_flags():
    f, g = R.render("T6_s0", "fresh"), R.render("T6_s0", "aged")
    assert "--preroll-steps" not in f and g[g.index("--preroll-steps") + 1] == "30"
    assert f[1].endswith("rzgfh.py") and g[1].endswith("rzgfhq.py")
    assert g[g.index("--eval-grid") + 1].endswith("grid_p30.json") and f[f.index("--eval-grid") + 1].endswith("eval_grid_windows.json")


def test_pre_roll_dropped_in_aged_fails():
    d = _mut("T6_s1", "aged", lambda a: (a.pop(a.index("--preroll-steps") + 1), a.remove("--preroll-steps")))
    assert not d["PASS"]


def test_reader_seed_rule():
    for arm, k in (("T6_s0", 0), ("T6_s1", 1)):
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
        R.run_one("T6_s0", "fresh")
    monkeypatch.setattr(R, "free_commit_gb", lambda: 20.0)
    monkeypatch.setattr(R, "ckpt_of", lambda arm: "C:/Users/Admin/lever3/runs/NO_SUCH_ARM/train/ckpt_last.pt")
    with pytest.raises(SystemExit, match="checkpoint missing"):
        R.run_one("T6_s0", "fresh")


def test_run_refuses_when_inputs_differ(monkeypatch):
    def bad(**k):
        raise SystemExit("REFUSED (Amendment 3): planted")
    monkeypatch.setattr(R.C, "require_inputs", bad)
    with pytest.raises(SystemExit, match="Amendment 3"):
        R.run_one("T6_s1", "aged")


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
import db_aged as AG  # noqa: E402
import l3_aged as L3A  # noqa: E402


def _free_commit_gb():
    import subprocess
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"], capture_output=True, text=True)
    return float(r.stdout.strip().replace(",", ".") or 0)


@pytest.fixture(scope="module")
def engines():
    if _free_commit_gb() < 12.0:
        pytest.skip("free commit below 12 GB (the brief guard): engine tests not run")
    return AG.setup(D.L3_RH)


def test_ref_frozen_readers_are_the_fork_files():
    want = {"read_longroll10k.py": "d80361470856f43d", "read_longroll10k_n3.py": "c288ca8865b7cdc1", "read_longroll10k_n4.py": "1b428c5f7dfddb49", "hierrep_read.py": "2f147e2d17776031",
            "strat_roll_read.py": "23a74d367ca81e15"}
    for f, h in want.items():
        assert C.sha256_file(f"{L3}/ref/{f}")[:16] == h, f


def test_aged_step1_handling_planted_and_mutated(engines, monkeypatch):
    r = AG.step1_check(engines)                                              # planted start offset through the real engines: this reader reads speed error 0, engines as they were read > 0.1 m/s
    assert r["PASS"] is True, r
    assert r["engines_as_they_were"]["speed_mae_mps"] > 0.1 and r["this_reader"]["speed_mae_mps"] <= 1e-9
    monkeypatch.setattr(engines["N4"], "live", lambda x: None)               # MUTATION: the step-1 handling removed -> the planted check must go RED
    r2 = AG.step1_check(engines)
    assert r2["PASS"] is False and r2["this_reader"]["speed_mae_mps"] > 0.1, r2


def test_aged_step1_handling_on_a_real_aged_dump(engines):
    d = f"{D.L3_RH}/{AG.key('RH', 'aged', 0)}"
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
    sys.path.insert(0, L3 + "/ref")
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
    d = f"{D.L3_RH}/{AG.key('RH', 'fresh', 0)}/dump_{AG.key('RH', 'fresh', 0)}_m10_causal_heads"
    raw = R_.load_dump_dir(d)
    idx, rep = R_.restrict_idx(raw["clip_index"], raw["ws"], keys)
    assert len(raw["cl"]) == 2399 and rep["missing"] == 0 and len(idx) == 1271   # eval-141 fresh dump (2,399 windows) cut to the grid_p30 windows, none missing


def test_strategic_source_replacements_apply_and_waive_only_when_asked():
    sys.path.insert(0, L3 + "/ref")
    import read_rhacc10k as B
    fn, cap = AG.make_strategic(B, True)                                     # the asserted replacements of the fork's strategic_engine (as read_rhk10k) apply exactly once each
    assert fn.__name__ == "strategic_engine_l3" and cap == {}
    src = __import__("inspect").getsource(B.strategic_engine)
    assert "waive" not in src and "CAP[" not in src                          # the fork's function itself is unchanged


# ---------- card Amendment 5: the FRESH STRATEGIC read of D9K - D3K (MM 2026-11-30)
def test_s5_group_key_replacement_applies_and_its_absence_is_refused(monkeypatch):
    sys.path.insert(0, L3 + "/ref")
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
    sys.path.insert(0, L3 + "/ref")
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
    monkeypatch.setattr(L3A, "read_group", lambda st, runs, pairs, spread, log=print: {"engine_controls_pass": True})
    monkeypatch.setattr(L3A, "named_cells", lambda g, nm, sp: {"families": {}})
    monkeypatch.setattr(L3A, "strategic", fake_strategic)
    return AG.aged_read({}, log=lambda *a: None), calls


def test_fresh_strategic_is_read_on_all_of_eval141(monkeypatch):
    res, calls = _fake_aged_read(monkeypatch)
    fr = [c for c in calls if not c["grid"]]
    assert len(fr) == 1, calls                                                           # exactly one call on the full eval-141 set
    c = fr[0]
    F = {k: AG.lname(k, "fresh") for k in AG.KINDS}
    assert c["pairs"] == {"fresh:T6_minus_D3K": (F["T6"], F["D3K"]), "fresh:D3K_minus_RH": (F["D3K"], F["RH"]), "fresh:T6_minus_D9K": (F["T6"], F["D9K"])}
    assert c["s3"] == F["D3K"] and c["waive"] is False and set(c["p_of"].values()) == {0} and set(c["runs"]) == set(F.values())
    assert all(cc["grid"] for cc in calls if cc is not c)                               # the aged and age-cost calls stay on grid_p30
    assert res["fresh_strategic_families"]["fresh:T6_minus_D3K"] == "NOT-SEPARATED" and res["ALL_CONTROLS_PASS"] is True


def test_fresh_strategic_control_failure_fails_the_read(monkeypatch):
    res, _ = _fake_aged_read(monkeypatch, fresh_ok=False)                               # MUTATION: the fresh call's controls fail -> the read must not pass
    assert res["ALL_CONTROLS_PASS"] is False and res["fresh_strategic_families"] is None


# ---------- card Amendment 5: section 6 applied mechanically (l3_names.py), planted cases
import db_names as NM  # noqa: E402


def _cell(v):
    return {"verdict": v, "D": {"BETTER": -0.3, "WORSE": 0.3}.get(v, 0.0)}


def _planted(prim="BETTER", fam_aged=None, fam_fresh=None, u_aged="NOT-SEPARATED", u_fresh="NOT-SEPARATED", strat_fresh="NOT-SEPARATED", ok=True):
    fa = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": prim, "STRATEGIC": "NOT-SEPARATED"}
    fa.update(fam_aged or {})
    ff = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": "NOT-SEPARATED", "STRATEGIC": "NOT-READ-HERE"}
    ff.update(fam_fresh or {})
    aged = {"ALL_CONTROLS_PASS": ok, "aged_pairs": {"aged:T6_minus_D3K": {"cells": {"TACTICAL:ade_tac_m": _cell(prim), "HEADWAY:U": _cell(u_aged)}, "families": fa}},
            "fresh_strategic_families": {"fresh:T6_minus_D3K": strat_fresh}}
    fresh = {"pairs": {"fresh:T6_minus_D3K": {"cells": {"HEADWAY:U": _cell(u_fresh)}, "families": ff}}}
    return aged, fresh


@pytest.mark.parametrize("kw, want", [
    ({}, "DEEPBANK-HELPS"),
    ({"prim": "NOT-SEPARATED"}, "DEEPBANK-NO-GAIN"),
    ({"fam_fresh": {"LATERAL": "WORSE"}}, "DEEPBANK-COST"),
    ({"fam_aged": {"STRATEGIC": "WORSE"}}, "DEEPBANK-COST"),
    ({"strat_fresh": "WORSE"}, "DEEPBANK-COST"),                      # the fresh STRATEGIC family of Amendment 5 counts
    ({"u_aged": "WORSE"}, "DEEPBANK-COST"),
    ({"u_fresh": "WORSE"}, "DEEPBANK-COST"),
    ({"strat_fresh": "NOT-COMPUTABLE"}, None),                    # HELPS cannot be named while a family cannot be read
    ({"prim": "WORSE"}, "DEEPBANK-HARMS"),                        # card section 6: a WORSE primary is HARMS
    ({"ok": False}, "DEEPBANK-BLOCKED"),                         # a failed read control blocks
    ({"prim": "NOT-COMPUTABLE"}, None),
])
def test_names_planted(kw, want):
    aged, fresh = _planted(**kw)
    r = NM.name(aged, fresh)
    assert r["name"] == want, r


def test_names_mixed_family_is_listed_not_counted_as_worse():
    aged, fresh = _planted(fam_aged={"LONGITUDINAL": "MIXED"})
    r = NM.name(aged, fresh)
    assert r["name"] == "DEEPBANK-HELPS" and r["mixed"] == ["aged:LONGITUDINAL"], r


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
    r = subprocess.run([sys.executable, "-I", str(p), L3], cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAMILY BETTER" in r.stdout, r.stdout
    assert os.path.normcase(os.path.abspath(r.stdout.split("RH_READ_FILE", 1)[1].strip())) == os.path.normcase(os.path.abspath(C.RH_READ + "/rh_read.py")), r.stdout


def _opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_frozen_cmds_name_arms_as_the_stage_folders_and_rh_read_keys():
    """STOP_PLUMB 2026-11-30 (attempt 3): the frozen readers look for <t1-root>/<arm>_s<k>, and the stage folders are I10<run>_s<k>; the pairs were
    passed without I10 ('no pair with data'), while the spread arm had it.  Each arm must be a stage folder less _s<k>, and the readers' pair key
    '<A>_minus_<B>' must be the key rh_read.pk gives decide()."""
    import rh_read as RRk
    want = {}
    for n, a, b in RD.pairs_list():
        age = n.split(":")[0]
        if age in ("fresh", "aged"):
            want.setdefault(age, set()).add(RRk.pk(a, b))
    stage = {AG.key(k, age, 0)[:-3] for k in AG.KINDS for age in ("fresh", "aged")}
    for name, cmd, _ in RD.frozen_cmds("T", "O"):
        age = name.split("_")[1]
        prs = [p.split(":") for p in _opt(cmd, "--pairs").split(",")]
        assert prs and all(A in stage and B in stage for A, B in prs), (name, prs)
        assert {f"{A}_minus_{B}" for A, B in prs} == want[age], (name, prs)
        assert _opt(cmd, "--spread-arm") == AG.key("D3K", age, 0)[:-3], name


def _fake_group_st(n4_controls, grid_pass=True):
    class _R:
        @staticmethod
        def read_grid(*a, **k):
            return {"controls": {"ALL_PASS": grid_pass}, "pairs": {}, "levels": {}, "spread": {}}

    class _N4:
        @staticmethod
        def controls_n4():
            return json.loads(json.dumps(n4_controls))
    return {"R": _R, "N4": _N4, "ns": None, "E": None, "keys": [0] * 1271}


N1K, N2K, N3K = "n1_no_preroll_runs_start_at_the_origin", "n2_prerolled_runs_start_at_p0", "n3_planted_start_offset"


def test_read_group_n1_not_applicable_only_for_a_group_of_prerolled_runs():
    """STOP_PLUMB 2026-11-30 (attempt 3): controls_n4's n1 reads PASS only over at least one fresh run; the AGED group holds pre-rolled runs only,
    so n1 failed with nothing to check.  There, and only there, n1 is NOT APPLICABLE (PASS None).  A fresh run in the group, or an n1 run that
    fails, or a failing n2 / n3 / grid control still fails the group."""
    aged = [AG.lname(k, "aged") for k in AG.KINDS]
    fresh = [AG.lname(k, "fresh") for k in AG.KINDS]
    vac = {N1K: {"runs": {}, "PASS": False}, N2K: {"runs": {"x": {}}, "PASS": True}, N3K: {"PASS": True}}
    g = AG.read_group(_fake_group_st(vac), aged, {}, aged[1], log=lambda *a: None)
    assert g["engine_controls_pass"] is True and g["controls_n4"][N1K]["PASS"] is None and "no fresh run" in g["controls_n4"][N1K]["why"], g["controls_n4"]
    assert AG.read_group(_fake_group_st(vac), aged + fresh, {}, aged[1], log=lambda *a: None)["engine_controls_pass"] is False   # fresh runs, n1 empty: real FAIL
    bad1 = dict(vac, **{N1K: {"runs": {"I10X_s0": {"PASS": False}}, "PASS": False}})
    assert AG.read_group(_fake_group_st(bad1), aged, {}, aged[1], log=lambda *a: None)["engine_controls_pass"] is False             # n1 has a run and it fails
    bad2 = dict(vac, **{N2K: {"runs": {"x": {}}, "PASS": False}})
    assert AG.read_group(_fake_group_st(bad2), aged, {}, aged[1], log=lambda *a: None)["engine_controls_pass"] is False
    bad3 = dict(vac, **{N3K: {"PASS": False}})
    assert AG.read_group(_fake_group_st(bad3), aged, {}, aged[1], log=lambda *a: None)["engine_controls_pass"] is False
    assert AG.read_group(_fake_group_st(vac, grid_pass=False), aged, {}, aged[1], log=lambda *a: None)["engine_controls_pass"] is False
    ok = {N1K: {"runs": {"I10X_s0": {"PASS": True}}, "PASS": True}, N2K: {"runs": {"x": {}}, "PASS": True}, N3K: {"PASS": True}}
    g2 = AG.read_group(_fake_group_st(ok), aged + fresh, {}, fresh[1], log=lambda *a: None)
    assert g2["engine_controls_pass"] is True and g2["controls_n4"][N1K]["PASS"] is True


def _zero_frozen(age, bump=0.0):
    """frozen-reader-shaped q3 and headway JSON for the card's pairs at one age, every cell D = 0 (RH standing in for every arm); bump moves one cell"""
    import rh_read as RRk
    zero = {"D": 0.0, "d_s": [0.0, 0.0], "A_lo": -0.05, "A_hi": 0.05}
    cells = [c for f in RD.NAMED.values() for c in f if c != "HEADWAY:U"]
    q3, hw = {"pairs": {}, "arm_levels": {}}, {"pairs": {}, "levels": {}}
    for n, a, b in RD.pairs_list():
        if not n.startswith(age + ":"):
            continue
        q3["pairs"][RRk.pk(a, b)] = {"families": {c: dict(zero) for c in cells}}
        hw["pairs"][RRk.pk(a, b)] = {"cells": {"U": dict(zero), "C": dict(zero)}}
        for r in (a, b):
            for s in RD.SEEDS:
                q3["arm_levels"][f"I10{r}_s{s}"] = {c.split(":")[1] + "|all": 1.0 + 0.01 * s for c in cells}
            hw["levels"][f"I10{r}"] = {"cells": {"U": {"per_seed": [0.1, 0.11]}}}
    if bump:
        k = RRk.pk(RD.run("T6", age), RD.run("D3K", age))
        q3["pairs"][k]["families"]["LATERAL:heading_mae_deg"] = {"D": bump, "d_s": [bump, bump], "A_lo": bump - 0.01, "A_hi": bump + 0.01}
    return q3, hw


def test_decide_and_names_on_all_zero_frozen_output(tmp_path):
    """replaces lever 3's RH plumbing test: the REAL db_read.py decide (both ages) and db_names on all-zero frozen-reader output -> every cell NOT-SEPARATED;
    one fresh cell moved -> the fresh decide sees it (MUTATION)."""
    import subprocess as sp

    def decide(age, bump, out):
        q3, hw = _zero_frozen(age, bump)
        json.dump(q3, open(f"{tmp_path}/q3_{age}_{bump}.json", "w"))
        json.dump(hw, open(f"{tmp_path}/hw_{age}_{bump}.json", "w"))
        r = sp.run([sys.executable, "-I", f"{HERE}/db_read.py", "decide", "--q3", f"{tmp_path}/q3_{age}_{bump}.json", "--hw", f"{tmp_path}/hw_{age}_{bump}.json", "--out", out],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stderr[-800:]
        return json.load(open(out))
    fr, ag = decide("fresh", 0.0, str(tmp_path / "f.json")), decide("aged", 0.0, str(tmp_path / "a.json"))
    for d, age in ((fr, "fresh"), (ag, "aged")):
        mine = {k: v for k, v in d["pairs"].items() if k.startswith(age + ":")}          # decide_all lists both ages' pairs; the other age had no input here
        assert set(mine) == {f"{age}:T6_minus_D3K", f"{age}:D3K_minus_RH", f"{age}:T6_minus_D9K"}, set(d["pairs"])
        assert all(c["verdict"] == "NOT-SEPARATED" and c["D"] == 0 for p in mine.values() for c in p["cells"].values())
    bumped = decide("fresh", 0.5, str(tmp_path / "fb.json"))
    assert bumped["pairs"]["fresh:T6_minus_D3K"]["cells"]["LATERAL:heading_mae_deg"]["verdict"] != "NOT-SEPARATED"


def test_names_blocked_reason_and_beside_block():
    aged, fresh = _planted()
    r = NM.name(aged, fresh, blocked_reason="coverage 0.31 under 0.5")
    assert r["name"] == "DEEPBANK-BLOCKED" and "coverage" in r["why"], r
    assert set(r["beside"]["agecost"]) == {"T6", "D3K", "D9K"} and "aged:T6_minus_D9K" in r["beside"], r


def test_t6_slot_and_pair_set():
    assert D.KINDS == ("D3K", "T6", "RH", "D9K") and C.ARMS == ("T6_s0", "T6_s1")
    assert [n for n, _, _ in RD.pairs_list()] == ["aged:T6_minus_D3K", "aged:D3K_minus_RH", "aged:T6_minus_D9K", "fresh:T6_minus_D3K", "fresh:D3K_minus_RH", "fresh:T6_minus_D9K"]
    assert RD.PRIMARY == ("aged", "T6_minus_D3K", "TACTICAL:ade_tac_m") and NM.PRIMARY_PAIR == {"aged": "aged:T6_minus_D3K", "fresh": "fresh:T6_minus_D3K"}


def test_package_paths_are_this_packages_and_bytecode_is_off():
    assert sys.dont_write_bytecode is True
    assert R.HERE == D.HERE and R.OUT == D.OUT, (R.HERE, R.OUT)                  # tmp / ARGV_DIFF / rollouts of THIS package, never lever 3's


def test_identity_staging_renames_d9k_into_t6_without_touching_the_source(tmp_path):
    """identity stage: T6 = renamed copy of lever 3's D9K (content identical, names only); D3K/D9K/RH are junctions; the source is untouched"""
    stage = str(tmp_path / "stg").replace("\\", "/")
    rec = AG.stage(stage, identity=True, seeds=(0,), ages=("aged",))
    k6, k9 = AG.key("T6", "aged", 0), AG.key("D9K", "aged", 0)
    t6, src = f"{stage}/{k6}", f"{D.L3_T1}/{k9}"
    assert os.path.isdir(f"{t6}/dump_{k6}_m10_causal_heads") and not os.path.exists(f"{t6}/dump_{k9}_m10_causal_heads")
    f0 = "ep0000.npz"
    assert C.sha256_file(f"{t6}/dump_{k6}_m10_causal_heads/{f0}") == C.sha256_file(f"{src}/dump_{k9}_m10_causal_heads/{f0}")
    assert rec[k6] and all(a == b for _, a, b in rec[k6])
    for kd in ("D3K", "D9K", "RH"):
        assert os.path.isdir(f"{stage}/{AG.key(kd, 'aged', 0)}")
        AG.unlink_dir(f"{stage}/{AG.key(kd, 'aged', 0)}")                        # rmdir of the junction only, never its target
    assert os.path.isdir(src) and os.path.isdir(f"{D.L3_RH}/{AG.key('RH', 'aged', 0)}")


def test_identity_compare_flags_a_changed_number():
    import db_identity_compare as IC
    l3 = {"aged_pairs": {"aged:D9K_minus_D3K": {"cells": {"TACTICAL:ade_tac_m": {"D": -0.769, "verdict": "NOT-SEPARATED"}}}}}
    new = {"aged_pairs": {"aged:T6_minus_D3K": {"cells": {"TACTICAL:ade_tac_m": {"D": -0.769, "verdict": "NOT-SEPARATED"}}}, "aged:T6_minus_D9K": {}}}
    st = IC.compare(l3, new)
    assert st["diff"] == [] and st["n"] == 2
    new["aged_pairs"]["aged:T6_minus_D3K"]["cells"]["TACTICAL:ade_tac_m"]["D"] = 0.769              # MUTATION: pair order swapped -> sign flips
    st = IC.compare(l3, new)
    assert len(st["diff"]) == 1 and abs(st["worst"]["abs_diff"] - 1.538) < 1e-9


def _q3_result(tmp, q1_read, other_fail=None):
    c = {"q5_same_windows": {"PASS": True}, "q1_window_counts": {"PASS": q1_read == {"n_windows": 2399, "n_episodes": 141}, "read": q1_read},
         "q2_self_is_zero": {"PASS": True}, "q3_swap_is_minus": {"PASS": True}, "q4_planted_regression": {"PASS": True}}
    if other_fail:
        c[other_fail]["PASS"] = False
    c["ALL_PASS"] = all(v["PASS"] for v in c.values())
    os.makedirs(tmp, exist_ok=True)
    json.dump({"controls": c, "pairs": {}}, open(f"{tmp}/RESULT_Q3.json", "w"))
    return str(tmp)


def test_frozen_aged_q3_accepts_only_q1_failing_on_the_aged_grid(tmp_path):
    """STOP_PLUMB 2026-11-30 (attempt 4): the frozen q3 reader's q1 compares its window count with eval-141's 2,399; the aged runs are on the
    1,271-window grid, so the aged q3 read exits 2 with its cells written.  Accepted only: q3_aged, exit 2, q1 the only failing control, read = grid."""
    grid = {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "a", grid))[0] is True
    assert RD.q1_only_on_aged_grid("hw_fresh", 0, str(tmp_path))[0] is True
    assert RD.q1_only_on_aged_grid("q3_fresh", 2, _q3_result(tmp_path / "b", grid))[0] is False                       # a fresh reader: never
    assert RD.q1_only_on_aged_grid("hw_aged", 2, _q3_result(tmp_path / "c", grid))[0] is False                        # another reader
    assert RD.q1_only_on_aged_grid("q3_aged", 1, _q3_result(tmp_path / "d", grid))[0] is False                        # another exit (a crash)
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "e", grid, "q2_self_is_zero"))[0] is False     # another control fails too
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "f", dict(grid, n_windows=1200)))[0] is False  # another window count
    assert RD.q1_only_on_aged_grid("q3_aged", 2, str(tmp_path / "none"))[0] is False                                    # no result file


def test_frozen_command_continues_past_the_accepted_aged_q1_and_stops_otherwise(tmp_path, monkeypatch):
    import subprocess as sp
    grid = {"n_windows": 1271, "n_episodes": 141}
    calls = []

    def fake(cmd, cwd=None, **k):
        name = os.path.basename(cmd[cmd.index("--out-dir") + 1])
        calls.append(name)
        if name == "q3_aged":
            _q3_result(cmd[cmd.index("--out-dir") + 1], grid, fail_other.get("x"))
            return sp.CompletedProcess(cmd, 2)
        return sp.CompletedProcess(cmd, 0)
    fail_other = {}
    monkeypatch.setattr(RD.subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["db_read.py", "frozen", "--t1-root", "T", "--out-dir", str(tmp_path), "--run"])
    assert RD.main() == 0 and calls == ["hw_fresh", "q3_fresh", "hw_aged", "q3_aged"]
    st = json.load(open(tmp_path / "FROZEN_STATUS.json"))
    assert st["q3_aged"]["rc"] == 2 and st["q3_aged"]["accepted"] is True and "beside-only" in st["q3_aged"]["why"], st
    fail_other["x"] = "q4_planted_regression"
    assert RD.main() == 2                                                                # the same exit with another failing control: stop


def test_identity_compare_am5_inventory_rule():
    """AM5: the identity read stages T6 (:= D9K) and D9K beside, so `runs` / `n_dumps` / `n_files` must be lever 3's plus EXACTLY the D9K arm; `note` is skipped.
    Any other inventory, and every number, stays a difference."""
    import copy
    import db_identity_compare as IC
    l3 = {"note": "primary = age cost", "s": {"runs": ["D9K_F", "D3K_F", "RH_F"], "c": {"n_files": 6, "pass": True},
                                                "h": {"n_dumps": 12, "D": -0.769}}}
    good = {"note": "primary = aged T6 - D3K", "s": {"runs": ["T6_F", "D3K_F", "RH_F", "D9K_F"], "c": {"n_files": 8, "pass": True},
                                                       "h": {"n_dumps": 16, "D": -0.769}}}
    st = IC.compare(l3, good)
    assert st["diff"] == [] and len(st["inventory"]) == 3 and "/note" in st["skipped"]
    same = copy.deepcopy(good)                                    # lever 3's own inventory (renamed) is exact, so it passes too, without an inventory entry
    same["s"]["runs"], same["s"]["c"]["n_files"], same["s"]["h"]["n_dumps"] = ["T6_F", "D3K_F", "RH_F"], 6, 12
    st = IC.compare(l3, same)
    assert st["diff"] == [] and "inventory" not in st
    per_run = {"runs": {"D9K_F_s0": {"rows": 1271}}, "restriction": {"I10D9K_F_s0": {"n_files": 141}}}   # a per-run dict called `runs`; a per-run count
    ok_new = {"runs": {"T6_F_s0": {"rows": 1271}}, "restriction": {"I10T6_F_s0": {"n_files": 141}}}
    assert IC.compare(per_run, ok_new)["diff"] == []
    bad = copy.deepcopy(ok_new); bad["runs"]["T6_F_s0"]["rows"] = 1270
    assert len(IC.compare(per_run, bad)["diff"]) == 1
    bad = copy.deepcopy(ok_new); bad["restriction"]["I10T6_F_s0"]["n_files"] = 188       # = 141 x 4 / 3, but per run: compared exactly, so a difference
    assert len(IC.compare(per_run, bad)["diff"]) == 1
    for mut in ("extra_run", "count_off", "wrong_order", "number"):
        bad = copy.deepcopy(good)
        if mut == "extra_run":
            bad["s"]["runs"] = ["T6_F", "D3K_F", "RH_F", "D9K_F", "D9K_F"]
        elif mut == "count_off":
            bad["s"]["h"]["n_dumps"] = 15
        elif mut == "wrong_order":
            bad["s"]["runs"] = ["D9K_F", "T6_F", "D3K_F", "RH_F"]
        else:
            bad["s"]["h"]["D"] = 0.769
        assert len(IC.compare(l3, bad)["diff"]) == 1, mut
