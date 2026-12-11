"""Level 3 launch-gate profiles / refusals / G-HYG (l3_gate.py).  The regression arms that need a trainer run are in test_l3.py; this file is the profile and refusal logic.  CPU, tiny."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pytest

import l3_train as T3
import l3_gate as G

SHA = G.C1_SHA256


def argv_for(out, arms="s0", seed=0, **over):
    a = {"--index": "idx.csv", "--ckpt": "dummy.pt", "--ckpt-sha256": SHA, "--calib-table": "dummy.json", "--calib": "table", "--out": str(out), "--seed": str(seed), "--arms": arms,
         "--steps": "2000", "--lr": "5e-05", "--lora-lr": "5e-05", "--warmup": "50", "--weight-decay": "0.01", "--lora-weight-decay": "0.0", "--train-scene-proj": "0", "--batch": "8",
         "--micro-batch": "1", "--grad-ckpt": "1", "--gamma": "2.0", "--save-steps": "0,250,500,1000,2000", "--red-seed": "20261127", "--trunk-precision": "bf16", "--scorer-precision": "fp32",
         "--tf32": "on", "--io-threads": "6", "--device": "cuda", "--state-every": "40", "--unit-steps": "80"}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def test_profiles_and_parser_coverage():
    P = G.profiles()
    assert set(P) == {"refe_level3_s0", "refe_level3_s1", "refe_level3_red", "refe_level3_s0red"}
    dests = {x.dest for x in T3.build_train_parser()._actions if x.dest != "help"}
    assert dests == set(G.DVB)
    assert all(P[n]["required_flags"]["--ckpt-sha256"] == SHA and P[n]["runner"] == "l3" and P[n]["l3_rules"] for n in P)
    new = {"lora_lr", "lora_weight_decay", "train_scene_proj", "micro_batch", "grad_ckpt", "state_every", "unit_steps"}
    assert new <= set(G.DVB) and all(G.DVB[k] == "built" for k in new)                              # every Level 3 lever has a G-DVB entry, judged against what the trainer BUILT


def test_every_level2_registered_value_is_kept_and_the_level3_ones_are_named():
    R = G.REGISTERED
    assert (R["--steps"], R["--warmup"], R["--weight-decay"], R["--batch"], R["--gamma"], R["--save-steps"], R["--red-seed"]) == ("2000", "50", "0.01", "8", "2.0", "0,250,500,1000,2000", "20261127")
    assert float(R["--lr"]) == 5e-5 and float(R["--lora-lr"]) == 5e-5 and float(R["--lora-weight-decay"]) == 0.0 and R["--train-scene-proj"] == "0"
    assert G.REGISTERED_LORA == {"lora_rank": 32, "lora_placement": ["q", "v"]}


def test_refusals_exact_flag_set():
    prof = G.profiles()["refe_level3_s0"]
    argv = argv_for("E:/nonexistent_l3_out_dir")
    assert G.refusals(prof, argv) == []
    assert any("does not register" in x for x in G.refusals(prof, argv + ["--smoke-steps", "5"]))
    assert any("PINS --arms" in x for x in G.refusals(prof, argv_for("E:/nonexistent_l3_out_dir", arms="s1")))
    assert any("is carried 2 times" in x for x in G.refusals(prof, argv + ["--steps", "10"]))
    assert any("does not register" in x for x in G.refusals(prof, argv + ["--rank-w", "0.1"]))


def test_hyg_check_and_its_regressions():
    prof = G.profiles()["refe_level3_s0"]
    argv = argv_for("o")
    assert G.check_hyg(prof, argv)["status"] == "PASS"
    assert G.check_hyg(prof, argv, arm="l3_hyg_cfg_guard_removed")["status"] == "FAIL"
    assert G.check_hyg(prof, argv, arm="l3_hyg_undeclared_read")["status"] == "FAIL"


def test_profile_name_for_argv():
    assert G.profile_name_for_argv(argv_for("o", arms="s0", seed=0)) == "refe_level3_s0"
    assert G.profile_name_for_argv(argv_for("o", arms="s1", seed=1)) == "refe_level3_s1"
    assert G.profile_name_for_argv(argv_for("o", arms="red", seed=0)) == "refe_level3_red"
    assert G.profile_name_for_argv(argv_for("o", arms="s0,red", seed=0)) == "refe_level3_s0red"
    with pytest.raises(SystemExit):
        G.profile_name_for_argv(argv_for("o", arms="s0", seed=1))


def test_the_registered_argv_is_the_one_a_launch_would_use():
    prof = G.profiles()["refe_level3_s0"]
    for f, v in prof["required_flags"].items():
        if v is not None:
            got = argv_for("o")
            assert got[got.index(f) + 1] == v, f


def test_launch_gate_profile_refusals_are_clean_for_every_registered_argv():
    """The REAL gate's own refusal pass (launch_gate.profile_refusals), not only l3_gate.refusals: it reads the trainer SOURCE and refuses 'DECLARED, NOT BUILT' for every live term that is not quoted in it
    (found on the pod dry-run 2026-12-04: l3_train.py had `TERMS = L2.TERMS`, so all six qfl_* terms were 'never emitted' and no Level 3 token could ever mint)."""
    import launch_gate as LG
    for name, arms, seed in (("refe_level3_s0", "s0", 0), ("refe_level3_s1", "s1", 1), ("refe_level3_red", "red", 0), ("refe_level3_s0red", "s0,red", 0)):
        got = LG.profile_refusals(LG.PROFILES[name], argv_for("E:/nonexistent_l3_out_dir", arms=arms, seed=seed))
        assert got == [], (name, got)
    src = (HERE / "l3_train.py").read_text(encoding="utf-8")
    for t in G.profiles()["refe_level3_s0"]["live_terms"]:
        assert f'"{t}"' in src, t


def _metrics(path, rows):
    import json
    path.write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8")
    return path


def test_ckpt_determinism_compares_content_not_wall_clock(tmp_path):
    """MM 2026-12-04: the pod mint FAILED G-CKPT because metrics.jsonl carries `step_s` (wall clock).  The compare drops ONLY the declared
    resource keys; a change in any training field (a loss, a gradient, a nested model key, a step count) must still read as a difference."""
    assert G.VOLATILE_METRIC_KEYS == ("step_s", "cuda_max_gb")
    base = {"step": 1, "models": {"s0/f0": {"loss": 0.25, "grad_abs": 3.5}}, "trunk_grad_abs": 0.0, "step_s": 2003.039, "cuda_max_gb": 0.0}
    a = _metrics(tmp_path / "a.jsonl", [base])
    b = _metrics(tmp_path / "b.jsonl", [dict(base, step_s=1971.967, cuda_max_gb=4.5)])
    assert G.metrics_content(a) == G.metrics_content(b)
    for over in ({"trunk_grad_abs": 1e-9}, {"step": 2}, {"models": {"s0/f0": {"loss": 0.25000001, "grad_abs": 3.5}}},
                 {"models": {"s0/f0": {"loss": 0.25, "grad_abs": 3.5, "step_s": 1.0}}}):
        c = _metrics(tmp_path / "c.jsonl", [dict(base, **over)])
        assert G.metrics_content(a) != G.metrics_content(c), over
    assert G.metrics_content(a) != G.metrics_content(_metrics(tmp_path / "d.jsonl", [base, base]))


def test_ckpt_check_uses_the_content_compare():
    import inspect
    src = inspect.getsource(G.check_ckpt)
    assert 'metrics_content(runs["A1"] / "metrics.jsonl") != metrics_content(runs["A2"] / "metrics.jsonl")' in src
    assert "read_bytes()" not in src

if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l3_gate.py --fast`, l3_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL3GATE_PASS")
    sys.exit(int(_rc))
