"""r10scr_prelaunch.sh + r10scr_fill_argv.py (the R10-SCR pre-launch kit, arm nt-r10scr-s0, profile r10scr). Dev-box, CPU, no Thor, no GPU, no token.

Mirrors test_r10wps_prelaunch.py. The kit runs under Git-bash with --dry-run on a TEMP tree that mimics an SCR launch tree (a directory that is NOT the R10-BEV tree): the real scripts, the real
committed argv, the real launch_gate.py, plus STAND-INS for the Thor-only inputs (a labeller code dir with a NAVSIM-v1.1-shaped `navsim` stub, a tiny metric cache with R10SCR_N_TOKENS=3).
Two facts of the build commit are encoded as MEASURED-from-source, not wished away: (1) the committed argv carries `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python` (PREREG_R10SCR S2; runbook O3, added 2026-12-07) -> the "ready" tree keeps it,
and a test pins the tip's state; (2) `launch_gate.PROFILES["r10scr"]` keeps the open item R10-LABEL-ENV until the MM closes it -> the "closed" gate copy applies exactly that edit.
Every guard has a RED arm (the bad input is refused) AND a MUTANT arm (the guard is deleted from a copy of the kit and the same bad input is no longer refused by it). Run the WHOLE file (module fixtures)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
REPO = STACK.parent
SCRIPTS = STACK / "scripts"
KIT = SCRIPTS / "r10scr_prelaunch.sh"
RUNBOOK = STACK / "ops" / "r10_cal" / "RUNBOOK_R10SCR_LAUNCH.md"
TRAINER = SCRIPTS / "refc_v3_train.py"
ARM = "nt-r10scr-s0"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
C12 = COMMIT[:12]
NT = "/home/nvidia/r8ns/nt"
BEV_TREE = NT + "/launch_tree"
MK_CACHE, MK_CODE = "@@FILL:r10_metric_cache@@", "@@FILL:r10_pdm_code_dir@@"
OPEN_ITEMS_EDIT = ('open_items=tuple(base.get("open_items") or ()) + (_R10_OPEN if _R10_PREREG_BLOB is None else _R10_OPEN[1:]),',
                   'open_items=tuple(base.get("open_items") or ()) + (),')
SEAL_RE = r'_R10_PREREG_BLOB: str \| None = "[0-9a-f]{40}"'
BRIDGE_STUB = "def knots_to_navsim(k):\n    return k\n"


def _git_bash() -> str | None:
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", "/usr/bin/bash", "/bin/bash"):
        if Path(c).exists():
            return c
    return None


BASH = _git_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no Git-bash (the Windows `bash` on PATH may be WSL: never used)")


def _fwd(p) -> str:
    return str(p).replace("\\", "/")


def _argv_doc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _flag(argv, f):
    return argv[argv.index(f) + 1]


def set_flag(argv, f, v):
    argv[argv.index(f) + 1] = v


def sha_list(argv):
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


def make_stubs(root: Path, v11: bool = True) -> dict:
    """Stand-ins for the Thor-only inputs. -> {pd, mc, lp}. The labeller code dir mirrors /home/nvidia/r8ns/nt/r10_code (PREREG_R10SCR S2 table)."""
    pd = root / "r10_code"
    for sub in ("taniteval", "taniteval/bench", "taniteval/bench/navsim"):
        (pd / sub).mkdir(parents=True, exist_ok=True)
        (pd / sub / "__init__.py").write_text("", encoding="utf-8")
    (pd / "taniteval" / "bench" / "navsim" / "bridge.py").write_text(BRIDGE_STUB, encoding="utf-8")
    (pd / "navsim_pdm_targets.py").write_text("# stand-in\n", encoding="utf-8")
    (pd / "navsim_dac.py").write_text("# stand-in\n", encoding="utf-8")
    for sub in ("", "planning", "planning/simulation", "planning/simulation/planner", "planning/simulation/planner/pdm_planner",
                "planning/simulation/planner/pdm_planner/utils"):
        (pd / "navsim" / sub).mkdir(parents=True, exist_ok=True)
        (pd / "navsim" / sub / "__init__.py").write_text("", encoding="utf-8")
    members = "    NC = 0\n    DAC = 1\n    COMFORTABLE = 2\n" if v11 else "    NC = 0\n    DAC = 1\n"
    (pd / "navsim/planning/simulation/planner/pdm_planner/utils/pdm_enums.py").write_text(
        "import enum\n\n\nclass WeightedMetricIndex(enum.IntEnum):\n" + members, encoding="utf-8")
    (pd / "rasterio").mkdir(exist_ok=True)
    (pd / "rasterio" / "__init__.py").write_text("", encoding="utf-8")
    mc = root / "metric_cache_navtrain"
    for i in range(3):
        t = mc / "log_a" / "type_x" / f"tok{i}"
        t.mkdir(parents=True, exist_ok=True)
        (t / "metric_cache.pkl").write_bytes(b"x")
    return dict(pd=pd, mc=mc, lp=Path(sys.executable))


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """-> (CODE, OUT_ROOT, stubs). CODE = `<tmp>/launch_tree_r10scr` (never the BEV tree): the READY tree = the tip + `--r10-label-python` in the argv + the 'R10-LABEL-ENV closed' gate copy."""
    root = tmp_path_factory.mktemp("r10scr_kit_tree")
    code = root / "launch_tree_r10scr"
    (code / "stack" / "scripts").mkdir(parents=True)
    (code / "stack" / "ops" / "runs.d").mkdir(parents=True)
    for n in ("r10scr_prelaunch.sh", "r10scr_fill_argv.py", "refcv8_assemble_argv.py", "launch_gate.py", "refcv8_bind_map.args.tpl", "refcv8nt_bind_box.args.tpl"):
        shutil.copyfile(SCRIPTS / n, code / "stack" / "scripts" / n)
    shutil.copyfile(STACK / "ops" / "refcv8nt_eval_remap_thor.json", code / "stack" / "ops" / "refcv8nt_eval_remap_thor.json")
    sys.path.insert(0, str(SCRIPTS))
    import launch_gate as L
    p = L.PROFILES["r10scr"]
    for rel in [*p["clock_reference"], p["nav_tau_record_default"]]:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    gp = code / "stack" / "scripts" / "launch_gate.py"
    gt = gp.read_text(encoding="utf-8")
    assert OPEN_ITEMS_EDIT[0] in gt, "launch_gate's r10scr open_items line moved: update OPEN_ITEMS_EDIT"
    gp.write_text(gt.replace(*OPEN_ITEMS_EDIT), encoding="utf-8", newline="")
    stubs = make_stubs(root)
    raw = json.loads((STACK / "ops" / "runs.d" / f"{ARM}.argv.json").read_text(encoding="utf-8"))
    argv = raw["argv"]
    for f in ("--join-defect-masks", "--nt-heldout"):
        rel = _flag(argv, f).replace(BEV_TREE + "/", "")
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    if "--r10-label-python" in argv:      # the tip argv names Thor's venv (runbook O3): the dev-box tree points it at the stub interpreter
        argv[argv.index("--r10-label-python") + 1] = _fwd(stubs["lp"])
    else:
        argv += ["--r10-label-python", _fwd(stubs["lp"])]
    (code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json").write_text(json.dumps(raw, indent=1), encoding="utf-8")
    bd = code / "taniteval" / "taniteval" / "bench" / "navsim"
    bd.mkdir(parents=True)
    (bd / "bridge.py").write_text(BRIDGE_STUB, encoding="utf-8")
    return code, root / "out_root", stubs


def _env(stubs, **kw):
    e = dict(os.environ)
    e.update(PYTHON=_fwd(sys.executable), PYTHONPATH=str(STACK), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1",
             R10SCR_METRIC_CACHE=_fwd(stubs["mc"]), R10SCR_PDM_CODE_DIR=_fwd(stubs["pd"]), R10SCR_N_TOKENS="3")
    e.pop("R10SCR_PS_FILE", None)
    e["CAPDVB_PREFLIGHT"] = str(Path(__file__).resolve().parent / "capdvb_fake_preflight.py").replace("\\", "/")   # MM 2026-12-08: the kits run the capture-DVB preflight at bind; a fake here
    e.update(kw)
    return e


def run_kit(code, out_root, mode, stubs, *, env=None, arm=None, dry=True, code_arg=None, extra=()):
    cmd = [BASH, _fwd(code / "stack" / "scripts" / "r10scr_prelaunch.sh")] + (["--dry-run"] if dry else []) + [
        mode, "--code", code_arg if code_arg is not None else _fwd(code), "--commit", COMMIT, "--out-root", _fwd(out_root)]
    if arm:
        cmd += ["--arm", arm]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env if env is not None else _env(stubs), timeout=600)
    return r.stdout + r.stderr


def rebuild_pd(s, v11):
    """replace the stub labeller code dir (same root) by a fresh one"""
    root = s["pd"].parent
    fresh = make_stubs(root / "_rebuild", v11=v11)
    shutil.rmtree(s["pd"])
    shutil.move(str(fresh["pd"]), str(s["pd"]))
    shutil.rmtree(root / "_rebuild", ignore_errors=True)


def mutated(tree, name, *, argv_edit=None, gate_edit=None, kit_edit=None, stub_edit=None):
    """A COPY of the tree (+ its own stubs) with one deliberate regression (the real tree is never touched). -> (code, out_root, stubs)."""
    code, out, stubs = tree
    base = code.parent / ("mut_" + name)
    if base.exists():
        shutil.rmtree(base)
    m = base / "launch_tree_r10scr"
    shutil.copytree(code, m)
    ms = make_stubs(base / "stubs")
    ap = m / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json"
    if argv_edit:
        d = json.loads(ap.read_text(encoding="utf-8"))
        argv_edit(d["argv"])
        ap.write_text(json.dumps(d, indent=1), encoding="utf-8")
    for fname, edit in (("launch_gate.py", gate_edit), ("r10scr_prelaunch.sh", kit_edit)):
        if edit:
            fp = m / "stack" / "scripts" / fname
            fp.write_text(edit(fp.read_text(encoding="utf-8")), encoding="utf-8", newline="")
    if stub_edit:
        stub_edit(ms)
    return m, base / "out_root", ms


def sub1(old, new):
    def f(t):
        assert t.count(old) == 1, (t.count(old), old[:80])
        return t.replace(old, new)
    return f


def unseal(t):
    n = re.subn(SEAL_RE, "_R10_PREREG_BLOB: str | None = None", t, count=1)
    assert n[1] == 1
    return n[0]


def put_token(out):
    tok = out / f"gate_{C12}_{ARM}" / f"PASS_{C12}.json"
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text("{}", encoding="utf-8")        # a DRY-RUN prerequisite in a TEMP dir only (the kit's `[ -s $TOK ]`); never a token anyone uses


# ------------------------------------------------------------------------------------------------------------ dry-run, each mode
@needs_bash
def test_dry_run_bind_prints_the_bind_plan_for_the_filled_copy(tree):
    code, out, stubs = tree
    o = run_kit(code, out, "bind", stubs)
    cp = out / "r10scr_filled" / C12 / f"{ARM}.argv.json"
    assert "ZZNTBIND-DRYOKZZ" in o and "REFUSED" not in o, o
    assert "prereg sealed (blob " in o and "closure_run.py --binding" in o and "map (" in o and "box (" in o
    fa = _argv_doc(cp)["argv"]
    assert _flag(fa, "--r10-metric-cache") == _fwd(stubs["mc"]) and _flag(fa, "--r10-pdm-code-dir") == _fwd(stubs["pd"])
    assert not [t for t in fa if "@@FILL" in t or t.startswith("PENDING")]
    assert f"for argv sha {sha_list(fa)[:16]}" in o                        # the bind's argv sha is the COPY's


@needs_bash
def test_dry_run_gate_prints_the_gate_command_with_profile_r10scr_and_every_scr_preflight_ok(tree):
    code, out, stubs = tree
    ap = out.parent / "approval_ok.json"
    ap.write_text(json.dumps({"max_s_per_step": 12.5, "arm": ARM, "pi_verbatim": "test stand-in, not a real approval"}), encoding="utf-8")
    o = run_kit(code, out, "gate", stubs, extra=["--pi-cost-approval", _fwd(ap)])
    assert "ZZNTGATE-DRYOKZZ" in o and "PF-FAIL" not in o, o
    for ok in ("PF-OK profile-closed", "PF-OK argv-lever-flag", "PF-OK argv-label-backend-pdm", "PF-OK argv-r10-label-python-present", "PF-OK labeller-code-dir",
               "PF-OK bridge-byte-identical", "PF-OK labeller-env-imports", "PF-OK metric-cache-rows:3>=3", "PF-OK cost-approval-file", "PF-OK eval-remap-is-argv",
               "PF-OK profile-inputs-5", "PF-OK argv-code-path--join-defect-masks", "PF-OK argv-code-path--nt-heldout"):
        assert ok in o, (ok, o)
    cp = _fwd(out / "r10scr_filled" / C12 / f"{ARM}.argv.json")
    cmd = re.search(r"gate command: (.*)", o).group(1)
    assert "--profile r10scr " in cmd and "--profile r10wps" not in cmd and "--profile r10bev" not in cmd
    assert f"--argv-file {cp}" in cmd and f"--commit {COMMIT}" in cmd and "--stage thor" in cmd and f"--pi-cost-approval {_fwd(ap)}" in cmd


@needs_bash
def test_dry_run_fire_prints_stage_manifest_lock_and_supervisor(tree):
    code, out, stubs = tree
    put_token(out)
    o = run_kit(code, out, "fire", stubs)
    assert "ZZNTFIRE-DRYOKZZ" in o and "no other nt run is live or unfinished" in o, o
    assert "stage R1 + R2" in o and "ZEROGRAD_ALLOW" in o and f"sup_refcv7.sh {ARM}" in o and "lock+empty-GPU" in o
    k = KIT.read_text(encoding="utf-8")
    assert 'RECORD="$OUTROOT/r10scr_stage_record.json"' in k and "r10wps_stage_record" not in k and "r10bev_stage_record" not in k and "a1x_stage_record.json" not in k
    assert 'ENVF="$OUTROOT/runs.d/$ARM.env"' in k


# ------------------------------------------------------------------------------------------------------------ the arm
@needs_bash
@pytest.mark.parametrize("other", ["nt-r10bev-s0", "nt-r10wps-s0", "nt-a1x-cont-s0", "nt-a1-s0"])
def test_RED_refuses_another_arm(tree, other):
    code, out, stubs = tree
    o = run_kit(code, out, "gate", stubs, arm=other)
    assert "REFUSED: --arm must be nt-r10scr-s0" in o and "ZZNTGATE-DRYOKZZ" not in o, o


# ------------------------------------------------------------------------------------------------------------ R10-PREREG seal
@needs_bash
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_RED_refuses_while_the_prereg_is_unsealed(tree, mode):
    m, out, ms = mutated(tree, "unsealed_" + mode, gate_edit=unseal)
    o = run_kit(m, out, mode, ms)
    assert "REFUSED: R10-PREREG is not sealed" in o and "reads 'NONE'" in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o, o
    assert "DRYOKZZ" not in o and not (out / "r10scr_filled").exists()


@needs_bash
def test_MUTANT_without_the_seal_guard_an_unsealed_prereg_is_not_refused_by_it(tree):
    m, out, ms = mutated(tree, "mut_seal", gate_edit=unseal, kit_edit=sub1('  *) die "R10-PREREG is not sealed:', '  *) true "R10-PREREG is not sealed:'))
    o = run_kit(m, out, "bind", ms)
    assert "R10-PREREG is not sealed" not in o and "ZZNTBIND-DRYOKZZ" in o, o


# ------------------------------------------------------------------------------------------------------------ the @@FILL markers (R10-LABEL-ENV)
@needs_bash
@pytest.mark.parametrize("var", ["R10SCR_METRIC_CACHE", "R10SCR_PDM_CODE_DIR"])
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_RED_refuses_an_unresolved_fill_marker_in_every_mode(tree, mode, var):
    code, out, stubs = tree
    o = run_kit(code, out.parent / f"out_nofill_{mode}_{var}", mode, stubs, env=_env(stubs, **{var: ""}))
    assert "REFUSED" in o and "the R10-SCR argv fill refused" in o and f"set the environment variable {var}" in o, o
    assert "DRYOKZZ" not in o and "ZZNTFIRE-OKZZ" not in o


@needs_bash
def test_RED_refuses_a_relative_or_whitespace_fill_value_and_a_conflict_with_a_literal(tree):
    code, out, stubs = tree
    o = run_kit(code, out.parent / "out_rel", "bind", stubs, env=_env(stubs, R10SCR_METRIC_CACHE="relative/cache"))
    assert "REFUSED" in o and "must be an absolute path without whitespace" in o, o
    o = run_kit(code, out.parent / "out_ws", "bind", stubs, env=_env(stubs, R10SCR_PDM_CODE_DIR="/a b/c"))
    assert "REFUSED" in o and "absolute path without whitespace" in o, o
    m, out2, ms = mutated(tree, "literal", argv_edit=lambda a: set_flag(a, "--r10-metric-cache", "/data/already/literal"))
    o = run_kit(m, out2, "bind", ms)
    assert "REFUSED" in o and "disagrees with the literal '/data/already/literal'" in o, o


@needs_bash
@pytest.mark.parametrize("tok", ["PENDING-CALIBRATION", "@@FILL:something_else@@"])
def test_RED_refuses_a_pending_or_foreign_placeholder_token(tree, tok):
    m, out, ms = mutated(tree, "pend_" + re.sub(r"\W", "", tok), argv_edit=lambda a: set_flag(a, "--w-r10-scorer", tok))
    o = run_kit(m, out, "bind", ms)
    assert "REFUSED" in o and ("PENDING placeholder" in o or "unresolved @@FILL" in o) and "DRYOKZZ" not in o, o


@needs_bash
def test_MUTANT_without_the_fill_guard_the_unresolved_marker_is_not_refused_by_it(tree):
    m, out2, ms = mutated(tree, "mut_fill", kit_edit=sub1('''[ "$(grep -c '^ZZR10SCRFILL-OKZZ' "$WORK/fill_argv.txt")" = 1 ] || die "the R10-SCR argv fill refused''',
                                                          '''true || die "the R10-SCR argv fill refused'''))
    o = run_kit(m, out2, "bind", ms, env=_env(ms, R10SCR_METRIC_CACHE=""))
    assert "the R10-SCR argv fill refused" not in o, o           # the guard is gone (a later backstop may still refuse, with a different message)


@needs_bash
def test_the_copy_is_the_git_argv_with_only_the_two_markers_replaced_and_a_changed_copy_is_refused(tree):
    code, out, stubs = tree
    gp = code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json"
    before = gp.read_bytes()
    o = run_kit(code, out, "bind", stubs)
    assert "ZZNTBIND-DRYOKZZ" in o, o
    cp = out / "r10scr_filled" / C12 / f"{ARM}.argv.json"
    git_argv, fa = json.loads(before.decode("utf-8"))["argv"], _argv_doc(cp)["argv"]
    assert gp.read_bytes() == before                                       # the git argv is untouched
    assert [i for i, (a, b) in enumerate(zip(git_argv, fa)) if a != b] == sorted([git_argv.index(MK_CACHE), git_argv.index(MK_CODE)]) and len(fa) == len(git_argv)
    cb = cp.read_bytes()
    assert "ZZNTBIND-DRYOKZZ" in run_kit(code, out, "bind", stubs) and cp.read_bytes() == cb      # a second run reuses it
    o = run_kit(code, out, "bind", stubs, env=_env(stubs, R10SCR_METRIC_CACHE=_fwd(stubs["mc"]) + "_other"))
    assert "REFUSED" in o and "never rewritten" in o and "DRYOKZZ" not in o, o                    # a changed fill is refused
    assert cp.read_bytes() == cb


# ------------------------------------------------------------------------------------------------------------ --code
@needs_bash
@pytest.mark.parametrize("code_arg", [BEV_TREE, BEV_TREE + "/"])
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_RED_refuses_the_r10bev_tree_as_code(tree, mode, code_arg):
    code, out, stubs = tree
    o = run_kit(code, out.parent / "out_bevtree", mode, stubs, code_arg=code_arg)
    assert "REFUSED" in o and "resolves to R10-BEV's tree" in o and "launch_tree_r10scr_" + C12 in o, o
    assert "DRYOKZZ" not in o and "ZZNTFIRE-OKZZ" not in o and not (out.parent / "out_bevtree" / "r10scr_filled").exists()


@needs_bash
def test_MUTANT_without_the_code_guard_the_bev_tree_is_not_refused_by_it(tree):
    m, out, ms = mutated(tree, "mut_code", kit_edit=sub1('{ [ "${CODE%/}" != "$NT/launch_tree" ] && [ "$CODE_R" != "$BEV_TREE_R" ]; }', "true"))
    o = run_kit(m, out, "bind", ms, code_arg=BEV_TREE)
    assert "resolves to R10-BEV's tree" not in o, o


@needs_bash
def test_the_argv_code_paths_must_be_the_launch_tree_literals_and_present_in_this_tree(tree):
    m, out, ms = mutated(tree, "codepath", argv_edit=lambda a: set_flag(a, "--join-defect-masks", "/somewhere/else/refcv8_join_label_defects_train4572.json"))
    o = run_kit(m, out, "gate", ms)
    assert "PF-FAIL argv-code-path--join-defect-masks" in o and "REFUSED" in o, o


# ------------------------------------------------------------------------------------------------------------ no other run may be training
@needs_bash
def test_RED_refuses_fire_while_another_nt_runs_supervisor_or_trainer_is_live(tree):
    code, out, stubs = tree
    put_token(out)
    for name, line in (("sup", f"bash {NT}/launch_tree/stack/ops/sup_refcv7.sh nt-r10bev-s0 {NT}/runs.d"),
                       ("trainer", f"/home/nvidia/venvs/x/bin/python {BEV_TREE}/stack/scripts/refc_v3_train.py --arm hier --out {NT}/runs/nt-r10bev-s0")):
        ps = out.parent / f"ps_{name}.txt"
        ps.write_text("init\n" + line + "\n", encoding="utf-8")
        o = run_kit(code, out, "fire", stubs, env=_env(stubs, R10SCR_PS_FILE=_fwd(ps)))
        assert "REFUSED: another run's supervisor/trainer is live" in o and "nt-r10bev-s0" in o and "ZZNTFIRE-DRYOKZZ" not in o, o
    ps = out.parent / "ps_own.txt"                                           # control: OUR OWN arm's process, and an idle box, are not "another run"
    ps.write_text(f"bash x/sup_refcv7.sh {ARM} {NT}/runs.d\npython x/refc_v3_train.py --out {NT}/runs/{ARM}\n", encoding="utf-8")
    assert "ZZNTFIRE-DRYOKZZ" in run_kit(code, out, "fire", stubs, env=_env(stubs, R10SCR_PS_FILE=_fwd(ps)))
    assert "ZZNTFIRE-DRYOKZZ" in run_kit(code, out, "fire", stubs)


@needs_bash
def test_RED_refuses_fire_when_another_runs_dir_has_no_done_summary(tree):
    code, out, stubs = tree
    runs = out.parent / "out_runs"
    for a, summ in (("nt-a1-s0", {"done": True}), ("nt-a1x-cont-s0", {"done": True}), ("nt-r10bev-s0", None)):
        (runs / "runs" / a).mkdir(parents=True, exist_ok=True)
        if summ is not None:
            (runs / "runs" / a / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    put_token(runs)
    o = run_kit(code, runs, "fire", stubs)
    assert "REFUSED: another nt run is unfinished" in o and "done:true): nt-r10bev-s0\n" in o and "ZZNTFIRE-DRYOKZZ" not in o, o     # only the unfinished one is named
    (runs / "runs" / "nt-r10bev-s0" / "summary.json").write_text(json.dumps({"done": True}), encoding="utf-8")         # control: the same dirs, all done
    assert "ZZNTFIRE-DRYOKZZ" in run_kit(code, runs, "fire", stubs)
    (runs / "runs" / "nt-r10bev-s0" / "summary.json").write_text(json.dumps({"done": False}), encoding="utf-8")         # done:false is not done
    assert "REFUSED: another nt run is unfinished" in run_kit(code, runs, "fire", stubs)
    (runs / "runs" / "nt-r10bev-s0" / "summary.json").write_text(json.dumps({"done": True}), encoding="utf-8")
    (runs / "runs" / ARM).mkdir()                                                                                       # our own dir (no summary) is never the "other" run
    assert "ZZNTFIRE-DRYOKZZ" in run_kit(code, runs, "fire", stubs)


@needs_bash
def test_MUTANT_without_the_other_run_guard_a_live_bev_run_is_not_refused_by_it(tree):
    m, out, ms = mutated(tree, "mut_other", kit_edit=sub1('if [ "$MODE" = fire ] || [ "$DRY" != 1 ]; then other_runs_guard;', 'if false; then other_runs_guard;'))
    put_token(out)
    ps = out.parent / "ps_bev.txt"
    ps.write_text(f"bash x/sup_refcv7.sh nt-r10bev-s0 {NT}/runs.d\n", encoding="utf-8")
    o = run_kit(m, out, "fire", ms, env=_env(ms, R10SCR_PS_FILE=_fwd(ps)))
    assert "another run's supervisor/trainer is live" not in o and "ZZNTFIRE-DRYOKZZ" in o, o


# ------------------------------------------------------------------------------------------------------------ labeller environment, metric cache, bridge
@needs_bash
def test_RED_a_navsim_v2_labeller_env_fails_the_import_preflight_and_v11_passes(tree):
    m, out, ms = mutated(tree, "v2env", stub_edit=lambda s: rebuild_pd(s, v11=False))
    o = run_kit(m, out, "gate", ms)
    assert "PF-FAIL labeller-env-imports:" in o and "not NAVSIM v1.1" in o and "REFUSED" in o and "ZZNTGATE-DRYOKZZ" not in o, o
    assert "PF-OK labeller-env-imports" in run_kit(tree[0], tree[1], "gate", tree[2])                 # control: the v1.1-shaped stub reads OK through the same probe


@needs_bash
@pytest.mark.parametrize("what", ["navsim_dac.py", "rasterio", "navsim"])
def test_RED_a_missing_labeller_code_dir_entry_fails_the_preflight(tree, what):
    def edit(s):
        p = s["pd"] / what
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    m, out, ms = mutated(tree, "missing_" + what.replace(".", "_"), stub_edit=edit)
    o = run_kit(m, out, "gate", ms)
    assert "PF-FAIL labeller-code-dir:missing" in o and what in o and "REFUSED" in o, o


@needs_bash
def test_RED_a_staged_bridge_that_differs_from_the_launch_trees_fails_the_preflight(tree):
    m, out, ms = mutated(tree, "bridge", stub_edit=lambda s: (s["pd"] / "taniteval" / "bench" / "navsim" / "bridge.py").write_text(BRIDGE_STUB + "# edited\n", encoding="utf-8"))
    o = run_kit(m, out, "gate", ms)
    assert "PF-FAIL bridge-byte-identical" in o and "REFUSED" in o and "PF-OK bridge-byte-identical" not in o, o


@needs_bash
def test_RED_a_metric_cache_that_does_not_cover_every_token_fails_and_a_sample_cache_is_named(tree):
    code, out, stubs = tree
    o = run_kit(code, out.parent / "out_short", "gate", stubs, env=_env(stubs, R10SCR_N_TOKENS="4"))
    assert "PF-FAIL metric-cache-rows:3-of-4" in o and "REFUSED" in o and "ZZNTGATE-DRYOKZZ" not in o, o
    o = run_kit(code, out.parent / "out_ok", "gate", stubs, env=_env(stubs, R10SCR_N_TOKENS="3"))
    assert "PF-OK metric-cache-rows:3>=3" in o                                                       # control: the same cache, the right count
    sample = stubs["mc"].parent / "metric_cache_navtrain_sample"
    if not sample.exists():
        shutil.copytree(stubs["mc"], sample)
    o = run_kit(code, out.parent / "out_sample", "gate", stubs, env=_env(stubs, R10SCR_METRIC_CACHE=_fwd(sample)))
    assert "is a SAMPLE cache" in o and "REFUSED" in o, o


@needs_bash
def test_a_missing_cache_or_code_dir_is_skipped_in_a_dry_run_and_fails_a_real_gate(tree):
    code, out, stubs = tree
    envx = _env(stubs, R10SCR_METRIC_CACHE="/nonexistent/mc", R10SCR_PDM_CODE_DIR="/nonexistent/pd")
    o = run_kit(code, out.parent / "out_absent", "gate", stubs, env=envx)
    assert "PF-SKIP metric-cache:store-not-on-this-box" in o and "PF-SKIP labeller-env:code-dir-not-on-this-box" in o and "ZZNTGATE-DRYOKZZ" in o, o
    o = run_kit(code, out.parent / "out_absent_real", "gate", stubs, dry=False, env=envx)
    assert "PF-FAIL metric-cache-rows:/nonexistent/mc-missing" in o and "PF-FAIL labeller-code-dir:missing" in o and "REFUSED" in o and "gate command:" not in o, o


@needs_bash
def test_RED_an_argv_without_the_label_python_flag_fails_the_preflight(tree):
    def drop(a):
        i = a.index("--r10-label-python")
        del a[i:i + 2]
    m, out, ms = mutated(tree, "nolp", argv_edit=drop)
    o = run_kit(m, out, "gate", ms)
    assert "PF-FAIL argv-r10-label-python:absent" in o and "navsim-cpu/bin/python" in o and "REFUSED" in o and "ZZNTGATE-DRYOKZZ" not in o, o


@needs_bash
def test_MUTANT_without_the_import_probe_assertion_a_v2_env_passes_the_import_preflight(tree):
    m, out, ms = mutated(tree, "mut_probe", kit_edit=sub1('assert "COMFORTABLE" in WI.__members__, "not NAVSIM v1.1"; ', ""),
                         stub_edit=lambda s: rebuild_pd(s, v11=False))
    o = run_kit(m, out, "gate", ms)
    assert "PF-OK labeller-env-imports" in o and "not NAVSIM v1.1" not in o, o


def test_the_tip_argv_state_is_what_the_kit_expects():
    """MEASURED from the committed argv: both markers present and nothing else unresolved; the lever and its dose named."""
    argv = _argv_doc(STACK / "ops" / "runs.d" / f"{ARM}.argv.json")["argv"]
    assert _flag(argv, "--r10-metric-cache") == MK_CACHE and _flag(argv, "--r10-pdm-code-dir") == MK_CODE
    assert [t for t in argv if "@@FILL" in t] == [MK_CACHE, MK_CODE] and not [t for t in argv if t.startswith("PENDING")]
    assert "--online-pdm-scorer" in argv and _flag(argv, "--r10-label-backend") == "pdm" and float(_flag(argv, "--w-r10-scorer")) > 0
    assert _flag(argv, "--out") == NT + "/runs/" + ARM
    assert _flag(argv, "--steps") == "24956" and _flag(argv, "--seed") == "0"
    assert _flag(argv, "--r10-label-python") == "/home/nvidia/venvs/navsim-cpu/bin/python"                     # PREREG_R10SCR S2 (runbook O3)


@needs_bash
def test_the_real_gate_keeps_r10_label_env_open_until_the_mm_closes_it_and_the_kit_says_so(tree):
    """The REAL launch_gate (no edit): while r10scr carries open items the kit's `profile-closed` preflight FAILS and names them; once the MM closes them it passes."""
    import launch_gate as L
    ids = [i["id"] for i in L.PROFILES["r10scr"]["open_items"]]
    m, out2, ms = mutated(tree, "realgate", gate_edit=lambda t: t.replace(OPEN_ITEMS_EDIT[1], OPEN_ITEMS_EDIT[0]))
    o = run_kit(m, out2, "gate", ms)
    if ids:
        assert f"PF-FAIL profile-open-items:{len(ids)} {','.join(ids)}" in o and "REFUSED" in o and "ZZNTGATE-DRYOKZZ" not in o, o
    else:
        assert "PF-OK profile-closed" in o


# ------------------------------------------------------------------------------------------------------------ the cost line
@needs_bash
def test_RED_a_real_gate_without_a_cost_approval_fails_its_preflight_and_the_kit_never_writes_one(tree):
    code, out, stubs = tree
    o = run_kit(code, out.parent / "out_cost", "gate", stubs, dry=False)
    assert "PF-FAIL cost-approval:--pi-cost-approval-required" in o and "REFUSED" in o and "gate command:" not in o, o
    assert not list((out.parent / "out_cost").rglob("pi_cost*"))                              # the kit wrote no approval anywhere
    k = re.sub(r"^\s*#.*$", "", KIT.read_text(encoding="utf-8"), flags=re.M)
    assert '> "$PICOST"' not in k and 'tee "$PICOST"' not in k and ">> \"$PICOST\"" not in k    # no redirect INTO the approval path


@needs_bash
@pytest.mark.parametrize("body,why", [
    ({"max_s_per_step": 9.8, "arm": "nt-a1-s0", "pi_verbatim": "A1's"}, "arm='nt-a1-s0'"),
    ({"max_s_per_step": 10.5, "arm": "nt-r10bev-s0", "pi_verbatim": "BEV's"}, "arm='nt-r10bev-s0'"),
    ({"max_s_per_step": 0, "arm": ARM, "pi_verbatim": "x"}, "max_s_per_step=0"),
    ({"max_s_per_step": True, "arm": ARM, "pi_verbatim": "x"}, "max_s_per_step=True"),
    ({"max_s_per_step": 12.5, "arm": ARM}, "pi_verbatim=False"),
])
def test_RED_refuses_a_cost_approval_that_is_not_for_this_arm_with_the_pi_words(tree, body, why):
    code, out, stubs = tree
    f = out.parent / "approval_bad.json"
    f.write_text(json.dumps(body), encoding="utf-8")
    o = run_kit(code, out.parent / "out_badcost", "gate", stubs, extra=["--pi-cost-approval", _fwd(f)])
    assert "REFUSED" in o and "is not an approval for nt-r10scr-s0" in o and why in o and "ZZNTGATE-DRYOKZZ" not in o, o
    o = run_kit(code, out.parent / "out_nocostfile", "gate", stubs, extra=["--pi-cost-approval", _fwd(out.parent / "does_not_exist.json")])
    assert "REFUSED" in o and "is not a readable file" in o, o


@needs_bash
def test_MUTANT_without_the_approval_arm_check_another_arms_file_is_not_refused_by_it(tree):
    m, out, ms = mutated(tree, "mut_cost", kit_edit=sub1('[ "$CA" = OK ] || die "--pi-cost-approval', 'true || die "--pi-cost-approval'))
    f = out.parent / "approval_a1.json"
    f.write_text(json.dumps({"max_s_per_step": 9.8, "arm": "nt-a1-s0", "pi_verbatim": "A1's"}), encoding="utf-8")
    o = run_kit(m, out, "gate", ms, extra=["--pi-cost-approval", _fwd(f)])
    assert "is not an approval for" not in o and "ZZNTGATE-DRYOKZZ" in o, o


# ------------------------------------------------------------------------------------------------------------ the fill module on its own
def test_fill_module_rejects_non_scr_argv_and_out_equal_git(tmp_path):
    sys.path.insert(0, str(SCRIPTS))
    import r10scr_fill_argv as F
    good = {"argv": ["--online-pdm-scorer", "--r10-metric-cache", MK_CACHE, "--r10-pdm-code-dir", MK_CODE]}
    new, subs = F.fill(good, {"--r10-metric-cache": "/a/mc", "--r10-pdm-code-dir": "C:/x/code"})
    assert new["argv"] == ["--online-pdm-scorer", "--r10-metric-cache", "/a/mc", "--r10-pdm-code-dir", "C:/x/code"] and good["argv"][2] == MK_CACHE and len(subs) == 2
    for bad in ({"argv": ["--r10-metric-cache", MK_CACHE, "--r10-pdm-code-dir", MK_CODE]},          # no lever flag
                {"argv": ["--online-pdm-scorer", "--r10-pdm-code-dir", MK_CODE]},                       # a marker flag missing
                {"argv": ["--online-pdm-scorer", "--r10-metric-cache", "@@FILL:wrong@@", "--r10-pdm-code-dir", MK_CODE]},
                {"argv": "not a list"}):
        with pytest.raises(SystemExit):
            F.fill(bad, {"--r10-metric-cache": "/a/mc", "--r10-pdm-code-dir": "/b"})
    g = tmp_path / "git.argv.json"
    g.write_text(json.dumps(good), encoding="utf-8")
    with pytest.raises(SystemExit):
        F.main(["--git-argv", str(g), "--out", str(g), "--env-metric-cache", "/a/mc", "--env-pdm-code-dir", "/b"])
    assert json.loads(g.read_text(encoding="utf-8")) == good                                              # the git file is never rewritten


# ------------------------------------------------------------------------------------------------------------ provenance
def test_the_kit_keeps_the_thor_protocol_lines_and_has_no_wps_or_bev_executable_leftovers():
    k = KIT.read_text(encoding="utf-8")
    for needle in ("/home/nvidia/refcv7_post/thor_gpu.lock", "flock -w 7200 9", "nvidia-smi --query-compute-apps", "9>&- 200>&-", "ZZNTFIRE-OKZZ",
                   "a1x_stage.sh", "a1x_r2_check.py", "sup_refcv7.sh", "launch_gate.py\" verify", "ZEROGRAD_ALLOW", "--profile r10scr", "the GPU is not empty under the lock",
                   "r10scr_fill_argv.py", "other_runs_guard", "R10SCR_METRIC_CACHE"):
        assert needle in k, needle
    assert not re.search(r"\bpgrep\s+-f|\bpkill\s+-f", k.replace("no pgrep -f / pkill -f", ""))
    code_lines = re.sub(r"^\s*#.*$", "", k, flags=re.M)
    for bad in ("--profile r10wps", "--profile r10bev", "r10wps_filled", "r10wps_fill", "R10BEV_LABELS", "r10bev_fill_argv", "r10-bev-labels", "r10-wps-labels", "_R10W_DOSE_CAL"):
        assert bad not in code_lines, bad
    assert "ARM=nt-r10scr-s0" in code_lines and "ps -eo args" in code_lines and "sup_refcv[7]" in code_lines            # the bracket keeps the guard from matching itself


def test_the_trainer_warm_restart_line_and_head_count_are_what_the_runbook_quotes():
    t = TRAINER.read_text(encoding="utf-8")
    line = '[r10] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position'
    assert line in t
    lineno = next(i for i, ln in enumerate(t.splitlines(), 1) if line in ln)
    sys.path.insert(0, str(STACK))
    import tanitad.refs.refcv10_resume as R
    import tanitad.refs.refcv10_scorer as S
    assert R.NEW_PREFIX == "core.decoder.r10_scr."
    assert len(S.PdmTermHeads(8).state_dict()) == 6          # 3 Linear x (weight, bias); ONE head set (refcv10_scorer.attach sets a single `decoder.r10_scr`), not one per decoder layer
    scorer_src = (STACK / "tanitad" / "refs" / "refcv10_scorer.py").read_text(encoding="utf-8")
    for key in ("r10_n_labelled", "r10_n_failed", "r10_n_no_parts", "r10_scorer", "r10_label_cpu_s"):
        assert key in scorer_src, key
    assert RUNBOOK.is_file()
    rb = RUNBOOK.read_text(encoding="utf-8")
    # MM 4a3d05 2026-12-11 (refcv10 S3 WP8 moved the line, 11,495 -> 11,666): R10-SCR trained (registry sec. 23); the runbook is the RECORD of that
    # launch and quotes its launch tree's line, which no later trainer edit may rewrite. So: the message must still exist in today's trainer (above),
    # and the runbook must quote the launch tree's line literally.
    R10SCR_LAUNCH_TREE_LINE = 11495
    assert lineno >= R10SCR_LAUNCH_TREE_LINE, (lineno, "the message moved UP: re-read the runbook against its launch tree")
    assert "[r10] warm restart: 6 new `core.decoder.r10_scr.*` tensors admitted" in rb and f"refc_v3_train.py:{R10SCR_LAUNCH_TREE_LINE}" in rb
    assert "launch_tree_r10scr_" in rb and "gpu_take" in rb and "R10-BEV" in rb and "r10scr_prelaunch.sh" in rb and "metric_cache.pkl" in rb


# ------------------------------------------------------------------------------------------------------------ MM 2026-12-08: capture-point G-DVB preflight runs ONLY under the Thor GPU lock
# Thor is unified memory: no Python / RAM job while an arm trains. So the preflight sits right AFTER gpu_take (lock held + GPU empty); a --dry-run bind runs no Python and takes no lock.
LOCK_MARK = "GPU_TAKE-LOCK-HELD"
PRE_ANCHOR = '  if [ "$DRY" = 1 ]; then say "DRY: capture-point G-DVB preflight after the lock:'
_STUB_TAKE = ("gpu_take() {  # the protocol", 'gpu_take() { echo "' + LOCK_MARK + '" >> "$CAPDVB_FAKE_LOG"; return 0; }\ngpu_take_real() {  # the protocol')
_STOP_AFTER_PASS = ('  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"', '  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"; exit 0')
_FALL_THROUGH = (PRE_ANCHOR, '  if false; then say "DRY: capture-point G-DVB preflight after the lock:')   # the kit's Thor-only staging (real bind) cannot run on the dev box: fall through the dry-run exit instead, so the REAL post-branch flow (gpu_take, then the preflight) is what executes
_EARLY_CALL = (PRE_ANCHOR, '  "$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile r10scr --out "$BD/capture_dvb.json" > "$BD/capture_dvb.txt" 2>&1 9>&- 200>&-\n' + PRE_ANCHOR)


def _kit_copy(code, tmp_path, *edits):
    """A COPY of the tree whose kit is edited (the real tree is never touched). _STUB_TAKE makes gpu_take a logged stub (no flock / nvidia-smi / Thor paths); _STOP_AFTER_PASS ends a REAL bind right after the preflight."""
    m = tmp_path / "kitcopy" / code.name
    if m.parent.exists():
        shutil.rmtree(m.parent)
    shutil.copytree(code, m)
    kp = m / "stack" / "scripts" / "r10scr_prelaunch.sh"
    t = kp.read_text(encoding="utf-8")
    for old, new in edits:
        assert t.count(old) == 1, (t.count(old), old[:80])
        t = t.replace(old, new)
    kp.write_text(t, encoding="utf-8", newline="")
    return m


def _assert_dry_ran_no_preflight(o, log):
    assert "DRY: capture-point G-DVB preflight after the lock:" in o and "--profile r10scr" in o and "ZZNTBIND-DRYOKZZ" in o and "REFUSED" not in o, o
    assert "capture-point G-DVB preflight PASS" not in o, o
    assert not log.is_file() or log.read_text(encoding="utf-8") == "", (log.read_text(encoding="utf-8"), o)       # the fake writes its log when INVOKED: a dry run must not invoke it


def _assert_real_order(log, o):
    calls = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    assert len(calls) == 2 and calls[0] == LOCK_MARK and "--profile r10scr" in calls[1] and "--tree" in calls[1] and f"{ARM}.argv.json" in calls[1], (calls, o)   # lock FIRST, then the preflight


@needs_bash
def test_dry_run_bind_does_not_run_the_preflight_it_only_prints_the_command(tree, tmp_path):
    code, out, stubs = tree
    log = tmp_path / "capdvb_calls.txt"
    o = run_kit(code, out, "bind", stubs, env=_env(stubs, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    _assert_dry_ran_no_preflight(o, log)


@needs_bash
@pytest.mark.parametrize("mode", ["pass", "fail", "error"])
def test_real_bind_runs_the_capture_dvb_preflight_after_the_lock_and_refuses_unless_it_passes(tree, tmp_path, mode):
    code, out, stubs = tree
    log = tmp_path / "capdvb_calls.txt"
    code = _kit_copy(code, tmp_path, _STUB_TAKE, _STOP_AFTER_PASS, _FALL_THROUGH)
    o = run_kit(code, out, "bind", stubs, env=_env(stubs, CAPDVB_FAKE_MODE=mode, CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    _assert_real_order(log, o)
    if mode == "pass":
        assert "capture-point G-DVB preflight PASS" in o and "REFUSED" not in o, o
    else:
        assert "REFUSED" in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o and "ZZNTBIND-DRYOKZZ" not in o, o     # die AFTER gpu_take: the exit closes fd 9, so the lock is released
        assert "capture-point G-DVB preflight did NOT pass" in o, o
        if mode == "fail":
            assert "--online-pdm-scorer: declared True but BUILT False" in o, o


@needs_bash
def test_mutant_preflight_called_before_gpu_take_turns_both_placement_checks_red(tree, tmp_path):
    """Deliberate regression: the preflight is ALSO invoked before the lock / before the dry-run exit (the old placement). Both placement assertions must catch it."""
    code, out, stubs = tree
    log = tmp_path / "capdvb_calls.txt"
    mcode = _kit_copy(code, tmp_path / "d", _EARLY_CALL)
    o = run_kit(mcode, out, "bind", stubs, env=_env(stubs, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    with pytest.raises(AssertionError):
        _assert_dry_ran_no_preflight(o, log)
    log2 = tmp_path / "capdvb_calls2.txt"
    mcode = _kit_copy(code, tmp_path / "r", _STUB_TAKE, _STOP_AFTER_PASS, _EARLY_CALL, _FALL_THROUGH)
    o = run_kit(mcode, out, "bind", stubs, env=_env(stubs, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log2)), dry=True)
    with pytest.raises(AssertionError):
        _assert_real_order(log2, o)


@needs_bash
def test_bind_refuses_when_the_preflight_script_is_missing_never_skips(tree, tmp_path):
    code, out, stubs = tree
    o = run_kit(code, out, "bind", stubs, env=_env(stubs, CAPDVB_PREFLIGHT=_fwd(tmp_path / "nope.py")))
    assert "REFUSED" in o and "preflight script is missing" in o and "ZZNTBIND-DRYOKZZ" not in o, o
