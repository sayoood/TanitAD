"""scripts/capture_dvb_preflight.py: G-DVB on the model AS THE GATE CAPTURES IT, judged at bind time on CPU (MM 2026-12-08).

WHY (MEASURED 2026-12-08): the R10-SCR launch gate at b2f076ce refused on G-DVB + G-EVAL after the bind (~2 h of Thor GPU) because `train()` attached the heads after
`launch_gate.trainer_capture(T, "model")`'s stop (fixed 1fd86c8c, pinned by test_r10scr_gate_capture.py). The preflight reuses `launch_gate.job_model` (the gate's own model job).

* GREEN  the tiny refcv8 + R10-SCR CPU rig of test_r10scr_gate_capture.py passes: ZZCAPDVB-PASSZZ, exit 0;
* RED    the same rig with `_r10s.attach` a no-op FAILS and names `--online-pdm-scorer` (the gate's measured row), exit 1;
* ERROR  an unreadable argv / a tree that is no tree / an unknown profile -> exit 2, never a PASS;
* KIT    each prelaunch kit's bind runs the preflight AFTER the argv is final, the dry-run exit and its first `gpu_take` -- never Python on a Thor that may be
         training (source order, flips RED on a copy with the call put back before the lock);
* PATHMAP a foreign-path argv ERRORs without --path-map and PASSes with it; TEMP the script leaves no capdvb_* dir behind.
The rig's profile is a COPY of `r10scr` with the Thor launch literals (required values / flags) emptied: the tiny argv is not the launch argv; every G-DVB rule that reads
the built model (declared-vs-built, equalisation, forbidden levers, lever attach, passthrough) stays live.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
REPO = STACK.parent
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import capture_dvb_preflight as CP                                 # noqa: E402
import launch_gate as LG                                           # noqa: E402
import test_g_box_overfit_near_lift as NL                          # noqa: E402
from test_g_box_overfit_r10scr_build import R10_TOKENS, REFCV8     # noqa: E402

PROFILE = "tiny_r10scr_rig"
SENTINELS = ["--nt-token-table", "__unread__/nt_tokens.json", "--r10-metric-cache", "__unread__/metric_cache"]
KITS = ("r10scr", "r10wps", "r10bev")


def _rig_argv(d):
    a = list(NL._argv(d))
    a[a.index("--equalize-bottom-rows") + 1] = "0"           # the tiny rig has no TimmResNetTrunk to equalise (a launch-build fact, not a capture fact)
    return a


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("capdvb_rig")
    NL._synth_inputs(d)
    on = _rig_argv(d) + REFCV8 + R10_TOKENS + SENTINELS
    af = d / "argv_on.json"
    af.write_text(json.dumps({"argv": on}), encoding="utf-8")
    off = d / "argv_off.json"
    off.write_text(json.dumps({"argv": _rig_argv(d) + REFCV8}), encoding="utf-8")
    LG.PROFILES[PROFILE] = dict(LG.PROFILES["r10scr"], name=PROFILE, required_flags=(), required_flags_why={}, required_values={}, required_values_why={},
                                required_positive=(), forbidden_values={}, forbidden_values_why={}, open_items=(),
                                nav_compliance={}, required_on=(), map_hires=None, nav_tau_record_default=None, amendment_ack=None)
    real_ft = LG._find_trunk
    LG._find_trunk = lambda m: None            # the tiny rig has no pretrained trunk: FIX-5 (per-stage pretrained check) is a launch-build fact, not a capture fact
    yield types.SimpleNamespace(d=d, on=af, off=off)
    LG._find_trunk = real_ft
    LG.PROFILES.pop(PROFILE, None)


def _run(rig, argv_file, capsys, out=None, profile=PROFILE, tree=REPO):
    a = ["--tree", str(tree), "--argv-file", str(argv_file), "--profile", profile]
    if out:
        a += ["--out", str(out)]
    rc = CP.main(a)
    return rc, capsys.readouterr().out


def test_GREEN_the_tiny_r10scr_rig_passes_the_captured_model_g_dvb(rig, capsys):
    out = rig.d / "green.json"
    rc, o = _run(rig, rig.on, capsys, out)
    assert rc == 0 and "ZZCAPDVB-PASSZZ" in o and "FAIL" not in o and "ERROR" not in o, o
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["verdict"] == "PASS" and res["reasons"] == [] and res["model_params"] > 0


def test_CONTROL_without_the_switch_the_rig_also_passes(rig, capsys):
    rc, o = _run(rig, rig.off, capsys)
    assert rc == 0 and "ZZCAPDVB-PASSZZ" in o, o


def test_RED_with_the_attach_a_no_op_the_preflight_fails_and_names_the_gate_rows(rig, capsys, monkeypatch):
    T = sys.modules[LG._TRAINER_MOD]                               # the gate's cached trainer module (loaded by the GREEN run); `_r10s` is shared
    monkeypatch.setattr(T._r10s, "attach", lambda model, args, **kw: T._r10s.config_from_args(args))
    rc, o = _run(rig, rig.on, capsys, rig.d / "red.json")
    assert rc == 1 and "ZZCAPDVB-FAILZZ" in o, o
    assert "--online-pdm-scorer" in o and "declared True but BUILT False" in o and "r10_scr" in o, o      # the gate's measured rows (test_r10scr_gate_capture.py)
    res = json.loads((rig.d / "red.json").read_text(encoding="utf-8"))
    assert res["verdict"] == "FAIL" and len(res["reasons"]) >= 1
    monkeypatch.undo()
    rc2, o2 = _run(rig, rig.on, capsys)                            # un-mutated: green again
    assert rc2 == 0 and "ZZCAPDVB-PASSZZ" in o2, o2


def test_ERROR_an_unreadable_argv_is_exit_2_never_a_pass(rig, capsys):
    bad = rig.d / "garbage.json"
    bad.write_text("{not json", encoding="utf-8")
    for af in (bad, rig.d / "missing.json"):
        rc, o = _run(rig, af, capsys)
        assert rc == 2 and "ZZCAPDVB-ERRORZZ" in o and "PASSZZ" not in o, o


def test_ERROR_a_tree_that_is_not_a_tree_an_unknown_profile_and_a_usage_error_are_exit_2(rig, capsys, tmp_path):
    rc, o = _run(rig, rig.on, capsys, tree=tmp_path)
    assert rc == 2 and "ZZCAPDVB-ERRORZZ" in o and "PASSZZ" not in o, o
    rc, o = _run(rig, rig.on, capsys, profile="no_such_profile")
    assert rc == 2 and "ZZCAPDVB-ERRORZZ" in o, o
    assert CP.main(["--tree", str(REPO)]) == 2                     # argparse usage error


def test_ERROR_a_model_that_cannot_be_built_is_a_FAIL_or_error_never_a_pass(rig, capsys):
    a = json.loads(rig.on.read_text(encoding="utf-8"))["argv"]
    a = a + ["--no-such-flag-at-all", "1"]
    p = rig.d / "unknown_flag.json"
    p.write_text(json.dumps(a), encoding="utf-8")
    rc, o = _run(rig, p, capsys)
    assert rc in (1, 2) and "PASSZZ" not in o, o


def test_PATHMAP_an_argv_with_foreign_input_paths_passes_only_with_the_map(rig, capsys):
    """MM 2026-12-08: the dev box judges an argv whose model-build inputs are Thor paths. The same rig argv, its paths rewritten under a
    prefix that does not exist here: ERROR (exit 2) without --path-map, PASS with `--path-map <prefix>=<rig dir>` (launch_gate.map_path)."""
    fake = "/no_such_root/capdvb_rig"
    base = str(rig.d).rstrip("/\\")
    a = [fake + t[len(base):] if t.startswith(base) else t for t in json.loads(rig.on.read_text(encoding="utf-8"))["argv"]]
    assert sum(t.startswith(fake) for t in a) >= 1                 # the rewrite reached at least one input path
    p = rig.d / "argv_foreign.json"
    p.write_text(json.dumps({"argv": a}), encoding="utf-8")
    rc, o = _run(rig, p, capsys)
    assert rc == 2 and "ZZCAPDVB-ERRORZZ" in o and "PASSZZ" not in o, o
    rc = CP.main(["--tree", str(REPO), "--argv-file", str(p), "--profile", PROFILE, "--path-map", f"{fake}={base}"])
    o = capsys.readouterr().out
    assert rc == 0 and "ZZCAPDVB-PASSZZ" in o, o
    rc = CP.main(["--tree", str(REPO), "--argv-file", str(p), "--profile", PROFILE, "--path-map", "no_equals_sign"])
    assert rc == 2 and "ZZCAPDVB-ERRORZZ" in capsys.readouterr().out


def test_TEMP_the_preflight_leaves_no_capdvb_dir_behind(rig, capsys, monkeypatch, tmp_path):
    """MM 2026-12-08: 21 empty capdvb_* dirs had leaked into %TEMP% before the script removed its own work dir (pass AND error paths)."""
    monkeypatch.setattr(CP.tempfile, "tempdir", str(tmp_path))
    rc, _ = _run(rig, rig.on, capsys)
    assert rc == 0
    rc, _ = _run(rig, rig.d / "missing.json", capsys)
    assert rc == 2
    assert not list(tmp_path.glob("capdvb_*")), list(tmp_path.iterdir())


# ------------------------------------------------------------------------------------------------------------ the kits
def _bind_block(src: str) -> str:
    i = src.index("\nbind)")
    return src[i:src.index("\ngate)", i)]


def _kit_order_ok(b: str, kit: str) -> bool:
    """MM 2026-12-08 (placement fix): the preflight runs on the FINAL argv, AFTER the first `gpu_take` (lock held + GPU empty = nothing trains on
    Thor, whose memory is unified) and after the dry-run exit (a --dry-run bind runs no Python), and before the bind's OK marker."""
    pf = b.index('"$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile ' + kit)
    return (b.index('ASHA="$(') < pf and b.index("ZZNTBIND-DRYOKZZ") < pf and b.index("\n  gpu_take") < pf
            and pf < b.index("ZZNTBIND-OKZZ"))


@pytest.mark.parametrize("kit", KITS)
def test_KIT_bind_runs_the_preflight_on_the_final_argv_after_the_dry_exit_and_the_first_gpu_take(kit):
    src = (STACK / "scripts" / f"{kit}_prelaunch.sh").read_text(encoding="utf-8")
    b = _bind_block(src)
    pf = b.index('"$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile ' + kit)
    assert b.index("# MM 2026-12-08 capture-DVB preflight") < pf
    assert _kit_order_ok(b, kit)
    assert 'grep -c \'^ZZCAPDVB-PASSZZ\'' in b and "|| die " in b[pf:pf + 900]          # the marker decides, a refusal dies
    assert "DRY: capture-point G-DVB preflight after the lock" in b                     # the dry run states the call instead of running it
    # RED: a text copy with the python call put back BEFORE the first gpu_take (the pre-fix placement) fails the order check
    lines = b.splitlines(keepends=True)
    c = next(n for n, l in enumerate(lines) if l.lstrip().startswith('"$PY" "$CAPDVB"'))
    call, rest = lines[c], lines[:c] + lines[c + 1:]
    g = next(n for n, l in enumerate(rest) if l.startswith("  gpu_take"))
    early = "".join(rest[:g] + [call] + rest[g:])
    assert not _kit_order_ok(early, kit)


def test_KIT_the_script_names_the_gates_own_model_job():
    src = (STACK / "scripts" / "capture_dvb_preflight.py").read_text(encoding="utf-8")
    assert "LG.job_model(ctx, [\"G-DVB\"])" in src and "child_bootstrap" in src
