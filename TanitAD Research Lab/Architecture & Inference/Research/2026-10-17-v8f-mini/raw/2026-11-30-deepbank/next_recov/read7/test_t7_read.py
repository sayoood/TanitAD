"""tests of the recov_v1 read package (port of deepbank/read/test_db_read.py: slots T7 (A) / T6 (B) / D3K (beside), the card's names, the identity zero-check, the 1e-9 mutant,
the beside cells, the commit gate and the driver's dry run).  Run as a WHOLE file, no skip:
  python -I -m pytest -q -p no:cacheprovider test_t7_read.py --basetemp <dir on F:>"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import r7_common as D  # noqa: E402
import r7_roll as DR  # noqa: E402,F401  (patches l3_roll for this package)
import l3_read_common as C  # noqa: E402
import l3_roll as R  # noqa: E402
import r7_read as RD  # noqa: E402
import r7_aged as AG  # noqa: E402
import l3_aged as L3A  # noqa: E402
import r7_names as NM  # noqa: E402
import r7_zero_check as ZC  # noqa: E402
import r7_beside as BS  # noqa: E402
import r7_gate as G  # noqa: E402
import t7_read_seq as SEQ  # noqa: E402

L3 = D.L3READ
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


# ---------- l3_read_common: Amendment 3 inputs (lever 3's package, unchanged)
def test_table_has_seven_inputs_and_matches_banked_identity():
    assert len(C.INPUTS) == 7
    assert C.identity_record_matches()


def test_real_inputs_quick_pass():
    r = C.check_inputs(quick=True)
    assert r["ok"], r["bad"]


@pytest.mark.parametrize("name", ["eval_grid", "eval_join", "grid_p30", "eval_manifest", "eval_meta", "tracks"])
def test_planted_modified_copy_is_refused(tmp_path, name):
    src = C.INPUTS[name][0]
    assert os.path.getsize(src) < 3 * 2**30, "the tracks file grew past the copy bound: this test must not skip"
    dst = str(tmp_path / os.path.basename(src))
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        f.seek(os.path.getsize(dst) // 2)
        b = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([b[0] ^ 1]))
    r = C.check_inputs(paths={name: dst}, quick=True, clip_dir=C.EVAL_DIR + "/clips")
    assert not r["ok"] and any(x.startswith(name) for x in r["bad"]), r["bad"]
    with pytest.raises(SystemExit):
        C.require_inputs(paths={name: dst}, quick=True, clip_dir=C.EVAL_DIR + "/clips")


def test_missing_clip_is_refused(tmp_path):
    r = C.check_inputs(quick=True, clip_dir=str(tmp_path))
    assert not r["ok"] and any(x.startswith("eval_clips") for x in r["bad"])


# ---------- l3_roll: argv equals the box-2 argv of record, for the T7 arms (and the T6 re-roll arms)
def test_all_eight_argv_pass_the_diff():
    res = R.verify()
    assert len(res) == 8 and all(v["PASS"] for v in res.values()), {k: v["violations"] for k, v in res.items() if not v["PASS"]}
    assert res["T7_s0|fresh"]["ref_arm"] == "H_RQ50KE1_s0" and res["T7_s1|aged"]["ref_arm"] == "H_RQ50KE1_P30_s1"


def test_argv_diff_file_matches_a_fresh_render():
    d = json.load(open(HERE + "/ARGV_DIFF.json"))
    fresh = R.verify()
    assert d["all_pass"] and set(d["rollouts"]) == set(fresh)
    for k, v in d["rollouts"].items():
        assert v["diffs"] == fresh[k]["diffs"], k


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
        del a[a.index(flag)]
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
    assert not _mut("T7_s0", age, fn)["PASS"], name


def test_aged_flags_and_fresh_flags():
    f, g = R.render("T7_s0", "fresh"), R.render("T7_s0", "aged")
    assert "--preroll-steps" not in f and g[g.index("--preroll-steps") + 1] == "30"
    assert f[1].endswith("rzgfh.py") and g[1].endswith("rzgfhq.py")
    assert g[g.index("--eval-grid") + 1].endswith("grid_p30.json") and f[f.index("--eval-grid") + 1].endswith("eval_grid_windows.json")


def test_pre_roll_dropped_in_aged_fails():
    assert not _mut("T7_s1", "aged", lambda a: (a.pop(a.index("--preroll-steps") + 1), a.remove("--preroll-steps")))["PASS"]


def test_reader_seed_rule():
    for arm, k in (("T7_s0", 0), ("T7_s1", 1)):
        a = R.render(arm, "fresh")
        assert f"/TK16_s{k}/" in a[a.index("--reader") + 1] and a[a.index("--qmap") + 1].endswith(f"QMAP_LR16_s{k}_q50.json")


def test_checkpoint_paths_are_the_trainer_out():
    for arm in C.ARMS:
        a = R.render(arm, "fresh")
        assert a[a.index("--ckpt") + 1] == f"C:/Users/Admin/lever3/runs/{arm}/train/ckpt_last.pt"
    assert D.CKPT == {"T7_s0": R.ckpt_of("T7_s0"), "T7_s1": R.ckpt_of("T7_s1")}


def test_form_input_pins_hold():
    assert R.check_form_inputs() == []


def _no_rollout(*a, **k):
    raise AssertionError("a test reached the rollout subprocess")


def test_run_refuses_on_memory_guard_and_missing_checkpoint(monkeypatch):
    monkeypatch.setattr(R.C, "require_inputs", lambda **k: {"ok": True})
    monkeypatch.setattr(R.subprocess, "run", _no_rollout)
    monkeypatch.setattr(R, "free_commit_gb", lambda: 5.0)
    with pytest.raises(SystemExit, match="memory guard"):
        R.run_one("T7_s0", "fresh")
    monkeypatch.setattr(R, "free_commit_gb", lambda: 20.0)
    monkeypatch.setattr(R, "ckpt_of", lambda arm: "C:/Users/Admin/lever3/runs/NO_SUCH_ARM/train/ckpt_last.pt")
    with pytest.raises(SystemExit, match="checkpoint missing"):
        R.run_one("T7_s0", "fresh")


def test_run_refuses_when_inputs_differ(monkeypatch):
    def bad(**k):
        raise SystemExit("REFUSED (Amendment 3): planted")
    monkeypatch.setattr(R.C, "require_inputs", bad)
    with pytest.raises(SystemExit, match="Amendment 3"):
        R.run_one("T7_s1", "aged")


# ---------- THE REUSE DECISION: T7's argv equals T6's banked argv of record except names and paths of the arm
def _norm(tokens):
    out = []
    for t in tokens:
        t = t.replace("\\", "/").replace(D.OUT, "OUT").replace(D.DB_READ + "/out", "OUT")
        out.append(t.replace("T7", "T6"))
    return out


@pytest.mark.parametrize("age,form", [("aged", "RR50E1P30"), ("fresh", "RR50E1")])
@pytest.mark.parametrize("k", [0, 1])
def test_t7_argv_equals_t6_banked_argv_except_names(age, form, k):
    banked = [ln.strip() for ln in open(f"{D.T6_T1}/I10T6_{form}_s{k}/argv.txt", encoding="utf-8") if ln.strip()]
    mine = R.render(f"T7_s{k}", age)
    assert len(banked) == len(mine)
    assert _norm(mine) == _norm(banked), [(a, b) for a, b in zip(_norm(mine), _norm(banked)) if a != b]
    diff_flags = {mine[i - 1] for i in range(1, len(mine)) if mine[i] != banked[i]}
    assert diff_flags <= {"--ckpt", "--tag", "--out-dir", "--dump-ticks", "--readout-log", "--rule-log"}, diff_flags


def test_env_unchanged_premise_real_and_planted(tmp_path):
    ok, detail = SEQ.env_unchanged_since()
    assert ok is True, detail                                                   # the venv was not touched after T6's rollouts (newest entry Sep 2026, T6 rolled Dec 2026)
    t6, sp = tmp_path / "t1", tmp_path / "sp"
    for i in range(4):
        d = t6 / f"I10T6_X_s{i}"
        d.mkdir(parents=True)
        (d / "T1_DONE").write_text("ok\n")
        os.utime(d / "T1_DONE", (1_000_000, 1_000_000))
    sp.mkdir()
    (sp / "numpy-1.dist-info").mkdir()
    os.utime(sp / "numpy-1.dist-info", (900_000, 900_000))
    cfg = tmp_path / "pyvenv.cfg"
    cfg.write_text("x")
    os.utime(cfg, (900_000, 900_000))
    assert SEQ.env_unchanged_since(str(t6), str(sp), str(cfg))[0] is True
    (sp / "torch-9.dist-info").mkdir()                                          # MUTATION: a package installed after T6's rollouts -> the premise fails (T6 would be re-rolled)
    os.utime(sp / "torch-9.dist-info", (2_000_000, 2_000_000))
    assert SEQ.env_unchanged_since(str(t6), str(sp), str(cfg))[0] is False
    assert SEQ.env_unchanged_since(str(tmp_path / "none"), str(sp), str(cfg))[0] is False


# ---------- l3_read: planted arms
def test_selftest_planted_arms():
    r = RD.selftest()
    assert r["PASS"], r
    assert r["planted_plus1m_both_seeds"]["verdict"] == "WORSE" and r["zero_shift"]["verdict"] == "NOT-SEPARATED"


def _opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_frozen_cmds_use_the_frozen_readers_unchanged_and_the_spread_arm_is_t6():
    cmds = RD.frozen_cmds("T", "O")
    assert len(cmds) == 4
    for name, cmd, cwd in cmds:
        assert os.path.isfile(cmd[2]) and cmd[3] == "read" and "--spread-arm" in cmd
        age = name.split("_")[1]
        assert _opt(cmd, "--spread-arm") == AG.key("T6", age, 0)[:-3], name                  # floor = spread of T6 (the card's B arm), not D3K
    assert any("--same-sign" in c for _, c, _ in cmds)


def test_frozen_cmds_name_arms_as_the_stage_folders_and_rh_read_keys():
    import rh_read as RRk
    want = {}
    for n, a, b in RD.pairs_list():
        age = n.split(":")[0]
        want.setdefault(age, set()).add(RRk.pk(a, b))
    stage = {AG.key(k, age, 0)[:-3] for k in AG.KINDS for age in ("fresh", "aged")}
    for name, cmd, _ in RD.frozen_cmds("T", "O"):
        age = name.split("_")[1]
        prs = [p.split(":") for p in _opt(cmd, "--pairs").split(",")]
        assert prs and all(A in stage and B in stage for A, B in prs), (name, prs)
        assert {f"{A}_minus_{B}" for A, B in prs} == want[age], (name, prs)


def test_t7_slot_and_pair_set():
    assert D.KINDS == ("T6", "T7", "D3K") and C.ARMS == ("T7_s0", "T7_s1", "T6_s0", "T6_s1")
    assert [n for n, _, _ in RD.pairs_list()] == ["aged:T7_minus_T6", "aged:T7_minus_D3K", "fresh:T7_minus_T6", "fresh:T7_minus_D3K"]
    assert RD.PRIMARY == ("aged", "T7_minus_T6", "TACTICAL:ade_tac_m") and NM.PRIMARY_PAIR == {"aged": "aged:T7_minus_T6", "fresh": "fresh:T7_minus_T6"}
    a, b = [(a, b) for n, a, b in RD.pairs_list() if n == "aged:T7_minus_T6"][0]
    assert (a, b) == ("T7_RR50E1P30", "T6_RR50E1P30")                                        # A = T7, B = T6


def test_package_paths_are_this_packages_and_bytecode_is_off():
    assert sys.dont_write_bytecode is True
    assert R.HERE == D.HERE and R.OUT == D.OUT and D.OUT.startswith(HERE), (R.HERE, R.OUT)    # tmp / ARGV_DIFF / rollouts of THIS package, never lever 3's or deepbank/read's
    assert D.T6_T1.endswith("deepbank/read/out/t1") and D.T7_T1 == HERE + "/out/t1"


# ---------- aged read engine (note N4), STRATEGIC family, age-cost pairs (lever 3's engine, KINDS = T6, T7, D3K)
def _free_commit_gb():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"], capture_output=True, text=True)
    return float(r.stdout.strip().replace(",", ".") or 0)


@pytest.fixture(scope="module")
def engines():
    if _free_commit_gb() < 12.0:
        pytest.skip("free commit below 12 GB (the brief guard): engine tests not run")
    return AG.setup(L3 + "/rh_dumps")


def test_ref_frozen_readers_are_the_fork_files():
    want = {"read_longroll10k.py": "d80361470856f43d", "read_longroll10k_n3.py": "c288ca8865b7cdc1", "read_longroll10k_n4.py": "1b428c5f7dfddb49", "hierrep_read.py": "2f147e2d17776031",
            "strat_roll_read.py": "23a74d367ca81e15"}
    for f, h in want.items():
        assert C.sha256_file(f"{L3}/ref/{f}")[:16] == h, f


def test_aged_step1_handling_planted_and_mutated(engines, monkeypatch):
    r = AG.step1_check(engines)
    assert r["PASS"] is True, r
    assert r["engines_as_they_were"]["speed_mae_mps"] > 0.1 and r["this_reader"]["speed_mae_mps"] <= 1e-9
    monkeypatch.setattr(engines["N4"], "live", lambda x: None)
    r2 = AG.step1_check(engines)
    assert r2["PASS"] is False and r2["this_reader"]["speed_mae_mps"] > 0.1, r2


def test_aged_step1_handling_on_a_real_aged_dump(engines):
    d = f"{D.T6_T1}/{AG.key('T6', 'aged', 0)}"                                              # T6's banked aged rollout (this card's B arm)
    o = engines["R"].load_dump_dir(d + f"/dump_{AG.key('T6', 'aged', 0)}_m10_causal_heads")
    assert o["p0"].shape == (len(o["cl"]), 2) and np.isfinite(o["p0"]).all() and np.hypot(*o["p0"].T).max() > 1e-6
    n4 = engines["N4"]
    n4.REG[id(o["cl"])] = (o["p0"], n4.sig(o["cl"]))
    moved = engines["RH"].comps(o["cl"], o["g"])["speed_mae_mps"]
    n4.REG.clear()
    plain = engines["RH"].comps(o["cl"], o["g"])["speed_mae_mps"]
    assert not np.allclose(moved, plain), "a real aged dump must read differently with and without the own-start handling"


def test_agecost_names_the_same_windows_and_fresh_is_cut_to_the_grid(engines):
    R_, keys = engines["R"], engines["keys"]
    assert len(keys) == 1271
    raw = R_.load_dump_dir(f"{D.T6_T1}/{AG.key('T6', 'fresh', 0)}/dump_{AG.key('T6', 'fresh', 0)}_m10_causal_heads")
    idx, rep = R_.restrict_idx(raw["clip_index"], raw["ws"], keys)
    assert len(raw["cl"]) == 2399 and rep["missing"] == 0 and len(idx) == 1271


def _zm(x):
    return x - x.mean(axis=0)


def _fake_cells(shift_by_seed, n=240, n_ep=40, seed=3):
    rng = np.random.default_rng(seed)
    eid = np.repeat(np.arange(n_ep), n // n_ep)
    cells = {}
    for s in (0, 1):
        base = [rng.normal(20.0 + 0.3 * s, 2.0, (n, 3)) for _ in range(3)]
        for run, sh in (("B", 0.0), ("A", shift_by_seed[s])):
            pos = [b + sh + (_zm(rng.normal(0, 0.2, (n, 3))) if run == "A" else 0) for b in base]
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
    assert _strat({0: 5.0, 1: 5.0})["family"] == "WORSE"
    assert _strat({0: -5.0, 1: -5.0})["family"] == "BETTER"
    assert _strat({0: 0.0, 1: 0.0})["family"] == "NOT-SEPARATED"
    assert _strat({0: 5.0, 1: -0.01})["family"] == "NOT-SEPARATED"
    assert _strat({0: 0.1, 1: 0.1})["family"] == "NOT-SEPARATED"


def test_strategic_floor_off_mutation_reads_separated():
    cells, eid = _fake_cells({0: 0.1, 1: 0.1})
    import strat_roll_read as S
    pr = S.pair_read(cells, "A", "B", eid, ticks=(2,))
    pos = [{"mean": b["mean"], "lo": b["lo"], "hi": b["hi"], "per_seed": b["per_seed"], "verdict": b["verdict"]} for b in pr["tick2"]["pos"]]
    assert AG.strat_decide(pos, [[0.0, 0.0]] * 3)["family"] == "WORSE"


def _synth_out(shift_by_seed, seed=7):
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
    out, B = _synth_out({0: 14.0, 1: 14.0})
    r = AG.named_cells(out, "agecost:X", B)
    assert r["cells"]["TACTICAL:ade_tac_m"]["verdict"] == "WORSE" and abs(r["cells"]["TACTICAL:ade_tac_m"]["D"] - 14.0) < 0.1
    assert r["families"]["TACTICAL"] == "WORSE" and r["families"]["LATERAL"] == "NOT-SEPARATED"
    z, B = _synth_out({0: 0.0, 1: 0.0})
    assert AG.named_cells(z, "agecost:X", B)["families"]["TACTICAL"] == "NOT-SEPARATED"
    one, B = _synth_out({0: 14.0, 1: 0.0})
    assert AG.named_cells(one, "agecost:X", B)["families"]["TACTICAL"] == "NOT-SEPARATED"


def test_strategic_source_replacements_apply_and_waive_only_when_asked():
    sys.path.insert(0, L3 + "/ref")
    import read_rhacc10k as B
    fn, cap = AG.make_strategic(B, True)
    assert fn.__name__ == "strategic_engine_l3" and cap == {}
    src = __import__("inspect").getsource(B.strategic_engine)
    assert "waive" not in src and "CAP[" not in src


def test_s5_group_key_replacement_applies_and_its_absence_is_refused(monkeypatch):
    sys.path.insert(0, L3 + "/ref")
    import inspect as _insp
    import read_rhacc10k as B
    src = _insp.getsource(B.strategic_engine)
    assert src.count("            groups.setdefault(run[0], []).append(run)\n") == 1
    AG.make_strategic(B, False)
    real = _insp.getsource
    monkeypatch.setattr(L3A.inspect, "getsource", lambda f: real(f).replace("groups.setdefault(run[0]", "groups.setdefault(run[:1]"))
    with pytest.raises(AssertionError):
        AG.make_strategic(B, False)


def test_s5_groups_t6_and_t7_apart():
    """T6 and T7 share their first letter ('T'): the fork's first-letter grouping would compare two models; the model-name key must tell them apart"""
    assert "T7_RR50E1".split("_")[0] != "T6_RR50E1".split("_")[0] and "T7_RR50E1"[0] == "T6_RR50E1"[0]
    import inspect
    assert 'groups.setdefault(run.split("_")[0], []).append(run)' in inspect.getsource(L3A.make_strategic)


def test_full_grid_module_restores_eval141_after_a_restricted_call():
    sys.path.insert(0, L3 + "/ref")
    import strat_roll_read as S
    orig = S.load_ticks
    S.N_WIN, S.N_ROWS, S.N_EP, S.load_ticks = 1271, 3813, 141, (lambda p: None)
    S2 = AG.full_grid_module()
    assert S2 is S and (S.N_WIN, S.N_ROWS, S.N_EP) == (2399, 7197, 141)
    assert S.load_ticks.__module__ == "strat_roll_read" and S.load_ticks.__name__ == "load_ticks" and S.load_ticks is not orig


def _fake_aged_read(monkeypatch, fresh_ok=True):
    calls, groups = [], []

    def fake_strategic(st, runs, pairs, s3_arm, p_of, waive, log=print, grid=True):
        calls.append({"runs": list(runs), "pairs": dict(pairs), "s3": s3_arm, "p_of": dict(p_of), "waive": waive, "grid": grid})
        ok = fresh_ok or grid
        return {"ALL_PASS": ok, "pairs": {nm: {"family": "NOT-SEPARATED", "cells": []} for nm in pairs}}

    def fake_group(st, runs, pairs, spread, log=print):
        groups.append({"runs": list(runs), "pairs": dict(pairs), "spread": spread})
        return {"engine_controls_pass": True}
    monkeypatch.setattr(L3A, "read_group", fake_group)
    monkeypatch.setattr(L3A, "named_cells", lambda g, nm, sp: {"families": {}})
    monkeypatch.setattr(L3A, "strategic", fake_strategic)
    return AG.aged_read({}, log=lambda *a: None), calls, groups


def test_aged_read_wiring_pairs_floor_and_fresh_strategic(monkeypatch):
    res, calls, groups = _fake_aged_read(monkeypatch)
    A = {k: AG.lname(k, "aged") for k in AG.KINDS}
    F = {k: AG.lname(k, "fresh") for k in AG.KINDS}
    g0 = groups[0]                                                                          # the primary read: T7 - T6 (A minus B) and T7 - D3K beside, floor = spread of T6
    assert g0["pairs"] == {"aged:T7_minus_T6": (A["T7"], A["T6"]), "aged:T7_minus_D3K": (A["T7"], A["D3K"])} and g0["spread"] == A["T6"]
    assert groups[1]["spread"] == F["T6"] and set(groups[1]["pairs"]) == {f"agecost:{k}" for k in ("T6", "T7", "D3K")}
    fr = [c for c in calls if not c["grid"]]
    assert len(fr) == 1, calls
    c = fr[0]
    assert c["pairs"] == {"fresh:T7_minus_T6": (F["T7"], F["T6"]), "fresh:T7_minus_D3K": (F["T7"], F["D3K"])}
    assert c["s3"] == F["T6"] and c["waive"] is False and set(c["p_of"].values()) == {0} and set(c["runs"]) == set(F.values())
    assert all(cc["grid"] for cc in calls if cc is not c)
    assert res["fresh_strategic_families"]["fresh:T7_minus_T6"] == "NOT-SEPARATED" and res["ALL_CONTROLS_PASS"] is True


def test_fresh_strategic_control_failure_fails_the_read(monkeypatch):
    res, _, _ = _fake_aged_read(monkeypatch, fresh_ok=False)
    assert res["ALL_CONTROLS_PASS"] is False and res["fresh_strategic_families"] is None


# ---------- the card's names, applied mechanically, planted cases
def _cell(v):
    return {"verdict": v, "D": {"BETTER": -0.3, "WORSE": 0.3}.get(v, 0.0)}


def _planted(prim="BETTER", fam_aged=None, fam_fresh=None, u_aged="NOT-SEPARATED", u_fresh="NOT-SEPARATED", strat_fresh="NOT-SEPARATED", ok=True):
    fa = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": prim, "STRATEGIC": "NOT-SEPARATED"}
    fa.update(fam_aged or {})
    ff = {"LONGITUDINAL": "NOT-SEPARATED", "LATERAL": "NOT-SEPARATED", "TACTICAL": "NOT-SEPARATED", "STRATEGIC": "NOT-READ-HERE"}
    ff.update(fam_fresh or {})
    aged = {"ALL_CONTROLS_PASS": ok, "aged_pairs": {"aged:T7_minus_T6": {"cells": {"TACTICAL:ade_tac_m": _cell(prim), "HEADWAY:U": _cell(u_aged)}, "families": fa}},
            "fresh_strategic_families": {"fresh:T7_minus_T6": strat_fresh}}
    fresh = {"pairs": {"fresh:T7_minus_T6": {"cells": {"HEADWAY:U": _cell(u_fresh)}, "families": ff}}}
    return aged, fresh


@pytest.mark.parametrize("kw, want", [
    ({}, "RECOV-HELPS"),
    ({"prim": "NOT-SEPARATED"}, "RECOV-NO-GAIN"),
    ({"fam_fresh": {"LATERAL": "WORSE"}}, "RECOV-COST"),
    ({"fam_aged": {"STRATEGIC": "WORSE"}}, "RECOV-COST"),
    ({"fam_aged": {"LONGITUDINAL": "WORSE"}}, "RECOV-COST"),
    ({"strat_fresh": "WORSE"}, "RECOV-COST"),
    ({"u_aged": "WORSE"}, "RECOV-COST"),
    ({"u_fresh": "WORSE"}, "RECOV-COST"),
    ({"strat_fresh": "NOT-COMPUTABLE"}, None),
    ({"prim": "WORSE"}, "RECOV-HARMS"),
    ({"ok": False}, "BLOCKED"),
    ({"prim": "NOT-COMPUTABLE"}, None),
])
def test_names_planted(kw, want):
    aged, fresh = _planted(**kw)
    r = NM.name(aged, fresh)
    assert r["name"] == want, r


def test_names_mixed_family_is_listed_not_counted_as_worse():
    aged, fresh = _planted(fam_aged={"LONGITUDINAL": "MIXED"})
    r = NM.name(aged, fresh)
    assert r["name"] == "RECOV-HELPS" and r["mixed"] == ["aged:LONGITUDINAL"], r


def test_names_fresh_strategic_absent_reads_not_computable():
    aged, fresh = _planted()
    aged["fresh_strategic_families"] = None
    r = NM.name(aged, fresh)
    assert r["name"] is None and "fresh:STRATEGIC" in r["not_computable"], r


def test_names_blocked_reason_and_beside_block():
    aged, fresh = _planted()
    r = NM.name(aged, fresh, blocked_reason="identity control D != 0", beside_cells={"x": 1})
    assert r["name"] == "BLOCKED" and "identity" in r["why"], r
    assert set(r["beside"]["agecost"]) == {"T7", "T6", "D3K"} and "aged:T7_minus_D3K" in r["beside"] and r["beside"]["carried_offset_and_pose_only_ade"] == {"x": 1}, r


def test_names_every_card_name_is_a_card_name():
    seen = set()
    for kw in ({}, {"prim": "NOT-SEPARATED"}, {"u_aged": "WORSE"}, {"prim": "WORSE"}, {"ok": False}):
        seen.add(NM.name(*_planted(**kw))["name"])
    assert seen == {"RECOV-HELPS", "RECOV-NO-GAIN", "RECOV-COST", "RECOV-HARMS", "BLOCKED"}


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
    p = tmp_path / "probe.py"
    p.write_text(ISOLATED_PROBE, encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(p), L3], cwd=str(tmp_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAMILY BETTER" in r.stdout, r.stdout
    assert os.path.normcase(os.path.abspath(r.stdout.split("RH_READ_FILE", 1)[1].strip())) == os.path.normcase(os.path.abspath(C.RH_READ + "/rh_read.py")), r.stdout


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
    aged = [AG.lname(k, "aged") for k in AG.KINDS]
    fresh = [AG.lname(k, "fresh") for k in AG.KINDS]
    vac = {N1K: {"runs": {}, "PASS": False}, N2K: {"runs": {"x": {}}, "PASS": True}, N3K: {"PASS": True}}
    g = AG.read_group(_fake_group_st(vac), aged, {}, aged[0], log=lambda *a: None)
    assert g["engine_controls_pass"] is True and g["controls_n4"][N1K]["PASS"] is None and "no fresh run" in g["controls_n4"][N1K]["why"], g["controls_n4"]
    assert AG.read_group(_fake_group_st(vac), aged + fresh, {}, aged[0], log=lambda *a: None)["engine_controls_pass"] is False
    bad1 = dict(vac, **{N1K: {"runs": {"I10X_s0": {"PASS": False}}, "PASS": False}})
    assert AG.read_group(_fake_group_st(bad1), aged, {}, aged[0], log=lambda *a: None)["engine_controls_pass"] is False
    bad2 = dict(vac, **{N2K: {"runs": {"x": {}}, "PASS": False}})
    assert AG.read_group(_fake_group_st(bad2), aged, {}, aged[0], log=lambda *a: None)["engine_controls_pass"] is False
    bad3 = dict(vac, **{N3K: {"PASS": False}})
    assert AG.read_group(_fake_group_st(bad3), aged, {}, aged[0], log=lambda *a: None)["engine_controls_pass"] is False
    assert AG.read_group(_fake_group_st(vac, grid_pass=False), aged, {}, aged[0], log=lambda *a: None)["engine_controls_pass"] is False
    ok = {N1K: {"runs": {"I10X_s0": {"PASS": True}}, "PASS": True}, N2K: {"runs": {"x": {}}, "PASS": True}, N3K: {"PASS": True}}
    assert AG.read_group(_fake_group_st(ok), aged + fresh, {}, fresh[0], log=lambda *a: None)["controls_n4"][N1K]["PASS"] is True


def _zero_frozen(age, bump=0.0):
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
        k = RRk.pk(RD.run("T7", age), RD.run("T6", age))
        q3["pairs"][k]["families"]["LATERAL:heading_mae_deg"] = {"D": bump, "d_s": [bump, bump], "A_lo": bump - 0.01, "A_hi": bump + 0.01}
    return q3, hw


def test_decide_and_names_on_all_zero_frozen_output(tmp_path):
    def decide(age, bump, out):
        q3, hw = _zero_frozen(age, bump)
        json.dump(q3, open(f"{tmp_path}/q3_{age}_{bump}.json", "w"))
        json.dump(hw, open(f"{tmp_path}/hw_{age}_{bump}.json", "w"))
        r = subprocess.run([sys.executable, "-I", f"{HERE}/r7_read.py", "decide", "--q3", f"{tmp_path}/q3_{age}_{bump}.json", "--hw", f"{tmp_path}/hw_{age}_{bump}.json", "--out", out],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stderr[-800:]
        return json.load(open(out))
    fr, ag = decide("fresh", 0.0, str(tmp_path / "f.json")), decide("aged", 0.0, str(tmp_path / "a.json"))
    for d, age in ((fr, "fresh"), (ag, "aged")):
        mine = {k: v for k, v in d["pairs"].items() if k.startswith(age + ":")}
        assert set(mine) == {f"{age}:T7_minus_T6", f"{age}:T7_minus_D3K"}, set(d["pairs"])
        assert all(c["verdict"] == "NOT-SEPARATED" and c["D"] == 0 for p in mine.values() for c in p["cells"].values())
        prim = mine[f"{age}:T7_minus_T6"]["cells"]["TACTICAL:ade_tac_m"]
        assert prim["floor_source"] == "spread of the B arm (T6) over seeds 0,1", prim
        assert mine[f"{age}:T7_minus_D3K"]["cells"]["TACTICAL:ade_tac_m"]["floor_source"].startswith("spread of the B arm (D3K)")
    bumped = decide("fresh", 0.5, str(tmp_path / "fb.json"))
    assert bumped["pairs"]["fresh:T7_minus_T6"]["cells"]["LATERAL:heading_mae_deg"]["verdict"] != "NOT-SEPARATED"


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
    grid = {"n_windows": 1271, "n_episodes": 141, "n_crit": 727, "n_bulk": 544}
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "a", grid))[0] is True
    assert RD.q1_only_on_aged_grid("hw_fresh", 0, str(tmp_path))[0] is True
    assert RD.q1_only_on_aged_grid("q3_fresh", 2, _q3_result(tmp_path / "b", grid))[0] is False
    assert RD.q1_only_on_aged_grid("hw_aged", 2, _q3_result(tmp_path / "c", grid))[0] is False
    assert RD.q1_only_on_aged_grid("q3_aged", 1, _q3_result(tmp_path / "d", grid))[0] is False
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "e", grid, "q2_self_is_zero"))[0] is False
    assert RD.q1_only_on_aged_grid("q3_aged", 2, _q3_result(tmp_path / "f", dict(grid, n_windows=1200)))[0] is False
    assert RD.q1_only_on_aged_grid("q3_aged", 2, str(tmp_path / "none"))[0] is False


def test_frozen_command_continues_past_the_accepted_aged_q1_and_stops_otherwise(tmp_path, monkeypatch):
    grid = {"n_windows": 1271, "n_episodes": 141}
    calls, fail_other = [], {}

    def fake(cmd, cwd=None, **k):
        name = os.path.basename(cmd[cmd.index("--out-dir") + 1])
        calls.append(name)
        if name == "q3_aged":
            _q3_result(cmd[cmd.index("--out-dir") + 1], grid, fail_other.get("x"))
            return subprocess.CompletedProcess(cmd, 2)
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(RD.subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["r7_read.py", "frozen", "--t1-root", "T", "--out-dir", str(tmp_path), "--run"])
    assert RD.main() == 0 and calls == ["hw_fresh", "q3_fresh", "hw_aged", "q3_aged"]
    st = json.load(open(tmp_path / "FROZEN_STATUS.json"))
    assert st["q3_aged"]["rc"] == 2 and st["q3_aged"]["accepted"] is True and "beside-only" in st["q3_aged"]["why"], st
    fail_other["x"] = "q4_planted_regression"
    assert RD.main() == 2


# ---------- identity staging, the zero check, the 1e-9 mutant
def test_identity_staging_renames_t6_into_t7_without_touching_the_source(tmp_path):
    stage = str(tmp_path / "stg").replace("\\", "/")
    rec = AG.stage(stage, identity=True, seeds=(0,), ages=("aged",))
    k7, k6 = AG.key("T7", "aged", 0), AG.key("T6", "aged", 0)
    t7, src = f"{stage}/{k7}", f"{D.T6_T1}/{k6}"
    assert os.path.isdir(f"{t7}/dump_{k7}_m10_causal_heads") and not os.path.exists(f"{t7}/dump_{k6}_m10_causal_heads") and not D.is_reparse(t7)
    f0 = "ep0000.npz"
    assert C.sha256_file(f"{t7}/dump_{k7}_m10_causal_heads/{f0}") == C.sha256_file(f"{src}/dump_{k6}_m10_causal_heads/{f0}")
    assert rec[k7] and all(a == b for _, a, b in rec[k7])
    for kd in ("T6", "D3K"):                                                    # B and the beside arm are junctions, not copies
        assert D.is_reparse(f"{stage}/{AG.key(kd, 'aged', 0)}")
        AG.unlink_dir(f"{stage}/{AG.key(kd, 'aged', 0)}")
    assert os.path.isdir(src) and os.path.isdir(f"{D.L3_T1}/{AG.key('D3K', 'aged', 0)}")


def test_mutant_plants_1e9_in_one_window_of_a_copy_and_refuses_a_junction(tmp_path):
    stage = str(tmp_path / "stg").replace("\\", "/")
    AG.stage(stage, identity=True, seeds=(0,), ages=("aged",))
    k7, k6 = AG.key("T7", "aged", 0), AG.key("T6", "aged", 0)
    rec = RD.mutate_one_window(f"{stage}/{k7}", k7)
    a = np.load(rec["file"])
    b = np.load(f"{D.T6_T1}/{k6}/dump_{k6}_m10_causal_heads/ep0000.npz")
    for k in ("cl", "ol", "fl"):
        d = a[k] - b[k]
        assert (d[0] != 0).all() and np.abs(d[0] - 1e-9).max() < 1e-13 and (d[1:] == 0).all(), k          # one window, +1e-9, nothing else
    for k in ("g", "ws", "eid", "clip_index", "v0", "ha0"):
        assert np.array_equal(a[k], b[k]), k
    with pytest.raises(AssertionError):                                          # the T6 slot is a junction onto the banked dumps: never mutated
        RD.mutate_one_window(f"{stage}/{AG.key('T6', 'aged', 0)}", AG.key("T6", "aged", 0))
    AG.unlink_dir(f"{stage}/{AG.key('T6', 'aged', 0)}")
    AG.unlink_dir(f"{stage}/{AG.key('D3K', 'aged', 0)}")
    assert not np.array_equal(np.load(f"{D.T6_T1}/{k6}/dump_{k6}_m10_causal_heads/ep0000.npz")["cl"], a["cl"])


def _zero_tree(bump=None, drop_cell=None, name="RECOV-NO-GAIN"):
    def cells():
        c = {n: {"D": 0.0, "interval": [0.0, 0.0], "per_seed": [0.0, 0.0], "F": 0.5, "verdict": "NOT-SEPARATED"} for n in ZC.NAMED_CELLS if n != drop_cell}
        if bump and "TACTICAL:ade_tac_m" in c:
            c["TACTICAL:ade_tac_m"]["D"] = bump
        return c
    pair = lambda: {"cells": cells(), "families": {"TACTICAL": "NOT-SEPARATED"}, "beside": {"C": {"D": 0.0, "A_lo": 0.0, "A_hi": 0.0, "d_s": [0.0, 0.0]}}}
    st = lambda key: {"pairs": {key: {"cells": [{"arc_m": a, "D": 0.0, "interval": [0.0, 0.0], "per_seed": [0.0, 0.0], "F": 0.3} for a in (30, 50, 80)]}}}
    aged = {"aged_pairs": {"aged:T7_minus_T6": pair(), "aged:T7_minus_D3K": {"cells": {"TACTICAL:ade_tac_m": {"D": -1.0}}}}, "aged_strategic": st("aged:T7_minus_T6"),
            "fresh_strategic": st("fresh:T7_minus_T6"), "agecost_pairs": {"agecost:T7": {"cells": {"TACTICAL:ade_tac_m": {"D": 13.3}}}}}
    fresh = {"pairs": {"fresh:T7_minus_T6": pair()}}
    adec = {"pairs": {"aged:T7_minus_T6": pair()}}
    return {"aged": aged, "fresh": fresh, "aged_decide": adec}, {"name": name}


def test_zero_check_green_red_and_what_it_ignores():
    trees, nm = _zero_tree()
    r = ZC.check(trees, nm)
    assert r["ALL_ZERO"] is True and r["GREEN"] is True and r["n_checked"] >= ZC.MIN_LEAVES and r["missing_cells"] == [], r
    # the beside pair T7 - D3K (D = -1) and the age costs (D = 13.3) are NOT part of the identity claim
    trees, nm = _zero_tree(bump=1e-9)                                           # MUTANT: 1e-9 in one cell of the primary pair -> RED, and the path is named
    r = ZC.check(trees, nm)
    assert r["ALL_ZERO"] is False and r["GREEN"] is False and r["n_nonzero"] >= 1 and any("TACTICAL:ade_tac_m" in x["path"] for x in r["nonzero"]), r
    trees, nm = _zero_tree(drop_cell="HEADWAY:U")                                # a missing cell is not a zero
    assert ZC.check(trees, nm)["ALL_ZERO"] is False
    trees, nm = _zero_tree(name="RECOV-HELPS")                                  # all zero but the name is one the identity must never give
    r = ZC.check(trees, nm)
    assert r["ALL_ZERO"] is True and r["name_ok"] is False and r["GREEN"] is False
    r = ZC.check({"aged": {}, "fresh": {}, "aged_decide": {}}, {"name": None})  # an empty read cannot pass
    assert r["ALL_ZERO"] is False
    trees, nm = _zero_tree()
    trees["aged"]["aged_pairs"]["aged:T7_minus_T6"]["cells"]["TACTICAL:ade_tac_m"]["D"] = float("nan")
    assert ZC.check(trees, nm)["ALL_ZERO"] is False                              # NaN is not 0


def test_zero_check_cli_expectations(tmp_path):
    for nm, kw, expect, rc in (("g", {}, "green", 0), ("m", {"bump": 1e-9}, "red", 0), ("x", {"bump": 1e-9}, "green", 1), ("y", {}, "red", 1)):
        trees, names = _zero_tree(**kw)
        for k, f in (("aged", "a"), ("fresh", "f"), ("aged_decide", "d")):
            json.dump(trees[k], open(tmp_path / f"{nm}_{f}.json", "w"))
        json.dump(names, open(tmp_path / f"{nm}_n.json", "w"))
        r = subprocess.run([sys.executable, "-I", f"{HERE}/r7_zero_check.py", "--aged", str(tmp_path / f"{nm}_a.json"), "--fresh", str(tmp_path / f"{nm}_f.json"), "--aged-decide", str(tmp_path / f"{nm}_d.json"),
                            "--names", str(tmp_path / f"{nm}_n.json"), "--out", str(tmp_path / f"{nm}_o.json"), "--expect", expect], capture_output=True, text=True)
        assert r.returncode == rc, (nm, r.stdout, r.stderr)


def test_identity_banked_records_are_green_and_mutant_red():
    """the records the driver requires before it starts (written by r7_identity_run.py, on the banked T6 dumps, before any rollout)"""
    for nm, want_zero in (("identity", True), ("identity_mutant", False)):
        z = json.load(open(f"{HERE}/{nm}/ZERO_CHECK.json"))
        assert z["EXPECTATION_HOLDS"] is True, (nm, {k: z[k] for k in ("ALL_ZERO", "n_checked", "n_nonzero", "missing_cells", "name")})
        assert z["ALL_ZERO"] is want_zero and z["n_checked"] >= ZC.MIN_LEAVES
    assert json.load(open(f"{HERE}/identity/ZERO_CHECK.json"))["name"] == "RECOV-NO-GAIN"
    assert json.load(open(f"{HERE}/identity_mutant/ZERO_CHECK.json"))["n_nonzero"] >= 1
    for nm in ("identity", "identity_mutant"):
        assert json.load(open(f"{HERE}/{nm}/IDENTITY_RUN.json"))["banked_inputs_unchanged"] is True


def test_remove_stage_unlinks_junctions_and_never_touches_their_targets(tmp_path):
    import r7_identity_run as IR
    target = tmp_path / "banked"
    target.mkdir()
    (target / "f.npz").write_bytes(b"x" * 10)
    stage = tmp_path / "stage"
    (stage / "copy").mkdir(parents=True)
    (stage / "copy" / "g.bin").write_bytes(b"y" * 7)
    AG.link_dir(str(stage / "linked").replace("\\", "/"), str(target).replace("\\", "/"))
    assert D.is_reparse(str(stage / "linked"))
    n = IR.remove_stage(str(stage).replace("\\", "/"), str(tmp_path).replace("\\", "/"))
    assert n == 7 and not stage.exists() and (target / "f.npz").read_bytes() == b"x" * 10
    with pytest.raises(AssertionError):                                          # outside the allowed prefix: refused
        IR.remove_stage(str(target).replace("\\", "/"), "F:/nothing")


# ---------- beside cells
def _offs(tmp, name, ci, t0, dpos, dpsi):
    os.makedirs(tmp, exist_ok=True)
    p = f"{tmp}/{name}.npz"
    np.savez(p, kind=np.array(["model"] * len(ci)), ci=np.array(ci), t0=np.array(t0), dpos=np.array(dpos, float), dpsi_deg=np.array(dpsi, float))
    return p


def test_carried_offset_pairs_by_window_and_reads_a_planted_shift(tmp_path):
    rng = np.random.default_rng(0)
    ci = np.repeat(np.arange(40), 5)
    t0 = np.tile(np.arange(5), 40)
    base = rng.uniform(1, 9, len(ci))
    psi = rng.uniform(0, 20, len(ci))
    f6 = [_offs(tmp_path, f"a6{k}", ci, t0, base + k, psi) for k in (0, 1)]
    f7 = [_offs(tmp_path, f"a7{k}", ci[::-1], t0[::-1], (base + k)[::-1] - 2.0, psi[::-1] - 3.0) for k in (0, 1)]      # same windows, other row order: paired BY KEY, not by position
    r = BS.carried_offset(f7, f6)
    assert r["n_windows"] == 400 and abs(r["dpos_m"]["D_T7_minus_T6"] + 2.0) < 1e-9 and abs(r["dpsi_deg"]["D_T7_minus_T6"] + 3.0) < 1e-9, r
    assert r["dpos_m"]["ci"][1] < 0 and r["per_seed"][0]["share_T7_lower_dpos"] == 1.0
    z = BS.carried_offset(f6, f6)
    assert z["dpos_m"]["D_T7_minus_T6"] == 0.0 and z["dpos_m"]["ci"] == [0.0, 0.0]                                   # identity
    bad = [_offs(tmp_path, f"b{k}", ci[:-1], t0[:-1], (base + k)[:-1], psi[:-1]) for k in (0, 1)]
    with pytest.raises(AssertionError):                                          # different window sets are refused
        BS.carried_offset(bad, f6)


def test_carried_offset_on_the_banked_t6_files_is_zero_against_itself():
    off = lambda k: f"{D.T6_T1}/I10T6_RR50E1P30_s{k}/ticks/preroll_offsets_I10T6_RR50E1P30_s{k}.npz"
    r = BS.carried_offset([off(0), off(1)], [off(0), off(1)])
    assert r["n_windows"] == 2542 and r["n_episodes"] == 141 and r["dpos_m"]["D_T7_minus_T6"] == 0.0 and r["dpsi_deg"]["ci"] == [0.0, 0.0]


def test_beside_functions_equal_offset_probe_and_t6_pose_only_ade_is_the_banked_8_25():
    import importlib.util
    s = importlib.util.spec_from_file_location("offset_probe", f"{D.NR}/offset_probe.py")
    OP = importlib.util.module_from_spec(s)
    s.loader.exec_module(OP)
    z = np.load(f"{D.NR}/replay/REC_T6_s0.npz")
    Y1, Y2 = OP.targets(z["own"], z["logged"]), BS.targets(z["own"], z["logged"])
    assert all(np.array_equal(Y1[k], Y2[k]) for k in Y1)
    assert np.array_equal(OP.pose_only_ade(Y1, z["gt"]), BS.pose_only_ade(Y2, z["gt"]))
    x = BS.pose_only_ade(Y2, z["gt"])
    assert OP.boot_mean(x, z["ci"]) == BS.boot_mean(x, z["ci"])
    t6 = BS.pose_only([f"{D.NR}/replay/REC_T6_s0.npz", f"{D.NR}/replay/REC_T6_s1.npz"])
    banked = json.load(open(f"{D.NR}/RESULT_OFFSET_PROBE.json"))["beside_pose_only_ade_m"]
    assert t6["mean"] == banked["mean"] and t6["ci"] == banked["ci"] and abs(t6["mean"] - 8.2513) < 1e-4


def test_replay_fidelity_flags_a_changed_dpos(tmp_path):
    off = _offs(tmp_path, "o", [0, 0, 1], [3, 4, 3], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    rec = str(tmp_path / "rec.npz")
    np.savez(rec, ci=np.array([0, 0, 1]), t0=np.array([3, 4, 3]), dpos=np.array([1.0, 2.0, 3.0]))
    assert BS.replay_fidelity(rec, off)["pass"] is True
    np.savez(rec, ci=np.array([0, 0, 1]), t0=np.array([3, 4, 3]), dpos=np.array([1.0, 2.0, 30.0]))            # MUTATION: one window far off
    assert BS.replay_fidelity(rec, off)["pass"] is False


# ---------- the commit gate
def test_wait_free_needs_two_readings_and_a_low_one_resets():
    seq = iter([5.0, 13.0, 4.0, 13.0, 13.5])
    sleeps = []
    v, waited = G.wait_free(12.5, 10**6, gap_s=60, reader=lambda: next(seq), sleeper=sleeps.append)
    assert v == 13.5 and sleeps == [60, 60, 60, 60], sleeps                     # 5.0 low; 13.0 then 4.0 (a single good reading is not enough); 13.0 then 13.5 go
    with pytest.raises(TimeoutError):
        G.wait_free(12.5, 0, gap_s=0, reader=lambda: 1.0, sleeper=lambda s: None)


def test_run_mem_retries_a_memory_stop_and_not_another_failure(tmp_path):
    lf = str(tmp_path / "x.log")
    outcomes = iter([{"rc": 1, "killed": "free commit 0.5 GiB < 1.0", "wall_s": 1, "min_free_gib": 0.5}, {"rc": 1, "killed": None, "wall_s": 1, "min_free_gib": 3}, {"rc": 0, "killed": None, "wall_s": 1, "min_free_gib": 9}])

    def runner(cmd, logf, cwd, floor, kill, maxw, env=None, log=print):
        o = next(outcomes)
        if o["rc"] and not o["killed"]:
            open(logf, "a").write("numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.2 MiB\n")
        return dict(o, start_free_gib=13, waited_s=0)
    cool = []
    r, retries = G.run_mem(["x"], lf, str(tmp_path), 12.5, 1.0, 10, tries=4, cool_s=7, sleeper=cool.append, runner=runner, log=lambda s: None)
    assert r["rc"] == 0 and len(retries) == 2 and retries[0]["killed"] and retries[1]["host_oom"] is True and cool == [7, 7]
    outcomes = iter([{"rc": 3, "killed": None, "wall_s": 1, "min_free_gib": 9}])
    r, retries = G.run_mem(["x"], str(tmp_path / "y.log"), str(tmp_path), 12.5, 1.0, 10, runner=runner, sleeper=cool.append, log=lambda s: None)
    assert r["rc"] == 3 and retries == []                                        # an ordinary failure is returned, never retried
    always = iter([{"rc": 1, "killed": "k", "wall_s": 1, "min_free_gib": 0.1}] * 3)
    with pytest.raises(RuntimeError, match="STOP_MEMORY_3X"):
        G.run_mem(["x"], str(tmp_path / "z.log"), str(tmp_path), 12.5, 1.0, 10, tries=3, runner=lambda *a, **k: dict(next(always), start_free_gib=1, waited_s=0), sleeper=cool.append, log=lambda s: None)


def test_run_guarded_kills_only_its_own_child_below_the_kill_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "wait_free", lambda *a, **k: (20.0, 0))
    monkeypatch.setattr(G, "free_gib", lambda: 0.2)
    r = G.run_guarded([sys.executable, "-c", "import time; time.sleep(60)"], str(tmp_path / "k.log"), str(tmp_path), 12.5, 1.0, 10, log=lambda s: None)
    assert r["killed"] and r["wall_s"] < 30
    monkeypatch.setattr(G, "free_gib", lambda: 9.0)
    r = G.run_guarded([sys.executable, "-c", "print('ok')"], str(tmp_path / "k2.log"), str(tmp_path), 12.5, 1.0, 10, log=lambda s: None)
    assert r["rc"] == 0 and r["killed"] is None and "ok" in open(tmp_path / "k2.log").read()


# ---------- the driver
def test_driver_inputs_table_waits_for_the_t7_arms_by_name_and_everything_else_exists():
    rows = SEQ.inputs_table()
    awaited = {p for p, _, aw in rows if aw}
    assert awaited == {f"C:/Users/Admin/lever3/runs/{a}/{f}" for a in ("T7_s0", "T7_s1") for f in ("ARM_DONE", "train/ckpt_last.pt")} | {f"{HERE}/identity/ZERO_CHECK.json", f"{HERE}/identity_mutant/ZERO_CHECK.json"}
    missing = [p for p, _, aw in rows if not aw and not os.path.exists(p)]
    assert missing == [], missing


def test_driver_dry_run_passes():
    r = subprocess.run([PY, "-I", f"{HERE}/t7_read_seq.py", "--dry"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    assert r.returncode == 0 and "DRY OK" in r.stdout, r.stdout[-3000:] + r.stderr[-1000:]


def test_driver_checks_controls_before_waiting_and_runs_the_steps_in_the_brief_order():
    src = open(f"{HERE}/t7_read_seq.py", encoding="utf-8").read()
    order = ["waiting for the identity and mutant controls", "controls_green", "waiting for ARM_DONE", "reuse_premise", '"pytest"', "r7_roll.py", "offset_replay.py", '"stage"', '"aged_read"', '"frozen_read"', '"beside_cells"', '"names"']
    pos = [src.index(t) for t in order]
    assert pos == sorted(pos), list(zip(order, pos))
    assert "ARM_DONE" in src and "READ_SEQ.done" in src and "READ_SEQ.json" in src
    assert 'for age in ("aged", "fresh")' in src                                  # aged rollouts first
