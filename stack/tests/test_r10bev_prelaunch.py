"""r10bev_prelaunch.sh / r10bev_fill_argv.py (the R10-BEV pre-launch kit). Dev-box, CPU, no Thor, no GPU, no token.

The kit runs under Git-bash with --dry-run on a TEMP tree that mimics the launch tree: the real scripts, the real argv with the Thor launch_tree paths pointed at the
temp tree, and a COPY of launch_gate.py patched to the state tonight's pin edit produces (_R10B_DOSE_CAL set; R10B-LABELS is already CLOSED at the tip, 2026-12-06) so the profile-closed preflight can
read 0 -- the committed tip is deliberately NOT patched (its open items are the point of the PENDING / open-item refusals).  Run the WHOLE file (module fixtures)."""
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
KIT = SCRIPTS / "r10bev_prelaunch.sh"
FILL = SCRIPTS / "r10bev_fill_argv.py"
GEN = REPO / "FlyWheels" / "TanitAD_EvalFlyWheel" / "incoming" / "2026-12-06-r10bev-launch-kit" / "gen" / "mk_r10bev_prelaunch.py"
ARM = "nt-r10bev-s0"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
C12 = COMMIT[:12]
LABELS = "/home/nvidia/r8ns/nt/labels/r10_bev/r10_bev_navtrain.npz"
MD5 = "25dad256e424e31b4ec2a27018c793c3"
THOR_TREE = "/home/nvidia/r8ns/nt/launch_tree"


def _git_bash() -> str | None:
    for c in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", "/usr/bin/bash", "/bin/bash"):
        if Path(c).exists():
            return c
    return None


BASH = _git_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no Git-bash (the Windows `bash` on PATH may be WSL: never used)")


def _fwd(p) -> str:
    return str(p).replace("\\", "/")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """-> (CODE, OUT_ROOT, argv_text_unpatched, argv_text_calibrated)."""
    root = tmp_path_factory.mktemp("r10bev_kit_tree")
    code = root / "launch_tree"
    (code / "stack" / "scripts").mkdir(parents=True)
    (code / "stack" / "ops" / "runs.d").mkdir(parents=True)
    for n in ("r10bev_prelaunch.sh", "r10bev_fill_argv.py", "r10bev_provider.py", "r10bev_calibrate.py", "refcv8_assemble_argv.py",
              "refcv8_bind_map.args.tpl", "refcv8nt_bind_box.args.tpl"):
        shutil.copyfile(SCRIPTS / n, code / "stack" / "scripts" / n)
    lg = (SCRIPTS / "launch_gate.py").read_text(encoding="utf-8")
    old, new = '_R10B_DOSE_CAL: dict | None = None', '_R10B_DOSE_CAL: dict | None = {"w": "0.5", "bounds": "0.417,0.583"}'
    if lg.count(old) == 1:                               # pin open (the committed state): plant the calibrated state into the COPY
        lg = lg.replace(old, new)
    else:                                                # pin already written (the filled rehearsal / the landed state): the copy keeps it
        assert lg.count('_R10B_DOSE_CAL: dict | None = {') == 1
    (code / "stack" / "scripts" / "launch_gate.py").write_text(lg, encoding="utf-8")
    shutil.copyfile(STACK / "ops" / "refcv8nt_eval_remap_thor.json", code / "stack" / "ops" / "refcv8nt_eval_remap_thor.json")
    # the profile's repo-relative inputs (5) and the two in-tree argv paths
    sys.path.insert(0, str(SCRIPTS))
    import launch_gate as L
    p = L.PROFILES["r10bev"]
    for rel in [*p["clock_reference"], p["nav_tau_record_default"]]:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    raw = (STACK / "ops" / "runs.d" / f"{ARM}.argv.json").read_text(encoding="utf-8")
    argv_doc = json.loads(raw)["argv"]
    for f in ("--join-defect-masks", "--nt-heldout"):
        rel = argv_doc[argv_doc.index(f) + 1].replace(THOR_TREE + "/", "")
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    local = raw.replace(THOR_TREE, _fwd(code))
    if '"PENDING-CALIBRATION"' in local:                 # pins open (the committed state): the argv carries the placeholder; plant a stand-in dose for the calibrated copy
        unpatched = local
        calibrated = local.replace('"PENDING-CALIBRATION"', "@@CAL@@", 1).replace("@@CAL@@", '"0.5"').replace('"PENDING-CALIBRATION"', '"0.417,0.583"', 1)
    else:                                                # pins written (filled rehearsal / landed state): the argv is already calibrated; PLANT the placeholder for the refusal tests
        import re as _re
        calibrated = local
        unpatched = _re.sub(r'("--(?:w-r10-bev-sem|r10-bev-w-bounds)",\s*)"[^"]*"', lambda m: m.group(1) + '"PENDING-CALIBRATION"', local)
        assert unpatched.count('"PENDING-CALIBRATION"') == 2
    assert "PENDING" not in json.dumps(json.loads(calibrated)["argv"])
    (code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json").write_text(calibrated, encoding="utf-8")
    return code, root / "out_root", unpatched, calibrated


def _env(**kw):
    e = dict(os.environ)
    e.update(PYTHON=_fwd(sys.executable), PYTHONPATH=str(STACK), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1")
    for k in ("R10BEV_LABELS", "R10BEV_LABELS_MD5"):
        e.pop(k, None)
    e["CAPDVB_PREFLIGHT"] = str(Path(__file__).resolve().parent / "capdvb_fake_preflight.py").replace("\\", "/")   # MM 2026-12-08: the kits run the capture-DVB preflight at bind; a fake here
    e.update(kw)
    return e


def run_kit(code, out_root, mode, *, env=None, arm=None, dry=True, extra=()):
    cmd = [BASH, _fwd(code / "stack" / "scripts" / "r10bev_prelaunch.sh")] + (["--dry-run"] if dry else []) + [mode, "--code", _fwd(code), "--commit", COMMIT,
                                                                                                               "--out-root", _fwd(out_root)]
    if arm:
        cmd += ["--arm", arm]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env if env is not None else _env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5), timeout=600)
    return r.stdout + r.stderr


def sha_list(argv):
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------ dry-run, each mode
@needs_bash
def test_dry_run_bind_prints_the_bind_plan_for_the_filled_argv(tree):
    code, out, _u, cal = tree
    o = run_kit(code, out, "bind")
    filled = out / "r10bev_filled" / C12 / f"{ARM}.argv.json"
    assert "ZZNTBIND-DRYOKZZ" in o, o
    assert "REFUSED" not in o, o
    assert f"filled argv: " in o and "FILL-OK" in o
    assert "map (" in o and "box (" in o and "closure_run.py --binding" in o
    fa = json.loads(filled.read_text(encoding="utf-8"))["argv"]
    assert f"for argv sha {sha_list(fa)[:16]}" in o                    # the bind's argv sha is the FILLED copy's
    assert f"for argv sha {sha_list(json.loads(cal)['argv'])[:16]}" not in o     # ... never the git argv's (which still carries the markers)


@needs_bash
def test_dry_run_gate_prints_the_gate_command_on_the_filled_argv_with_profile_r10bev(tree):
    code, out, _u, _c = tree
    o = run_kit(code, out, "gate")
    filled = _fwd(out / "r10bev_filled" / C12 / f"{ARM}.argv.json")
    assert "ZZNTGATE-DRYOKZZ" in o, o
    assert "PF-FAIL" not in o, o
    assert "PF-OK profile-closed" in o                                  # r10bev's open items read 0 on the patched copy
    m = re.search(r"gate command: (.*)", o)
    assert m, o
    cmd = m.group(1)
    assert "--profile r10bev " in cmd and "--profile refcv8-nt-x4c" not in cmd
    assert f"--argv-file {filled}" in cmd and f"--commit {COMMIT}" in cmd and "--stage thor" in cmd
    assert f"/gate_{C12}_{ARM}" in cmd


@needs_bash
def test_dry_run_fire_prints_stage_manifest_lock_and_supervisor(tree):
    code, out, _u, _c = tree
    tok = out / f"gate_{C12}_{ARM}" / f"PASS_{C12}.json"
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text("{}", encoding="utf-8")                              # a DRY-RUN prerequisite in a TEMP dir only (the kit's `[ -s $TOK ]`); never a token anyone uses
    o = run_kit(code, out, "fire")
    assert "ZZNTFIRE-DRYOKZZ" in o, o
    assert "stage R1 + R2" in o and "ZEROGRAD_ALLOW" in o and f"sup_refcv7.sh {ARM}" in o and "lock+empty-GPU" in o
    assert f"r10bev_prelaunch" not in o.replace("[r10bev-prelaunch:", "")      # no foreign tag
    kit = KIT.read_text(encoding="utf-8")
    assert 'RECORD="$OUTROOT/r10bev_stage_record.json"' in kit and "a1x_stage_record.json" not in kit      # A1X-C's stage record is never overwritten


# ------------------------------------------------------------------------------------------------------------ refusals
@needs_bash
@pytest.mark.parametrize("other", ["nt-a1x-cont-s0", "nt-a1-s0", "nt-r10scr-s0"])
def test_refuses_another_arm(tree, other):
    code, out, *_ = tree
    o = run_kit(code, out, "gate", arm=other)
    assert "REFUSED: --arm must be nt-r10bev-s0" in o and "ZZNTGATE-DRYOKZZ" not in o, o


@needs_bash
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_refuses_a_pending_calibration_argv_in_every_mode(tree, mode):
    code, out, unpatched, _c = tree
    pend = code.parent / "pend_tree"
    shutil.copytree(code, pend, dirs_exist_ok=True)
    (pend / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json").write_text(unpatched.replace(_fwd(code), _fwd(pend)), encoding="utf-8")
    assert "PENDING-CALIBRATION" in (pend / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json").read_text(encoding="utf-8")
    o = run_kit(pend, out.parent / "out_pend", mode)
    assert "REFUSED" in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o, o
    assert "PENDING placeholder" in o and "--w-r10-bev-sem = PENDING-CALIBRATION" in o and "--r10-bev-w-bounds = PENDING-CALIBRATION" in o, o
    assert "DRYOKZZ" not in o and "ZZNTFIRE-OKZZ" not in o


@needs_bash
@pytest.mark.parametrize("which", ["R10BEV_LABELS", "R10BEV_LABELS_MD5", "both"])
def test_refuses_missing_label_env(tree, which):
    code, out, *_ = tree
    env = _env(**({"R10BEV_LABELS_MD5": MD5} if which == "R10BEV_LABELS" else {"R10BEV_LABELS": LABELS} if which == "R10BEV_LABELS_MD5" else {}))
    o = run_kit(code, out.parent / ("out_env_" + which), "bind", env=env)
    assert "REFUSED" in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o and "DRYOKZZ" not in o, o
    assert "set the environment variable " + ("R10BEV_LABELS_MD5" if which == "R10BEV_LABELS_MD5" else "R10BEV_LABELS") in o, o


@needs_bash
def test_refuses_a_malformed_md5(tree):
    code, out, *_ = tree
    o = run_kit(code, out.parent / "out_badmd5", "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5="25DAD256"))
    assert "REFUSED" in o and "32 lowercase hex" in o, o


# ------------------------------------------------------------------------------------------------------------ the filled copy
@needs_bash
def test_filled_copy_differs_from_the_git_argv_only_in_the_two_markers_and_the_git_file_is_untouched(tree):
    code, out, _u, cal = tree
    git_path = code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json"
    before = git_path.read_bytes()
    o = run_kit(code, out, "bind")
    assert "ZZNTBIND-DRYOKZZ" in o, o
    assert git_path.read_bytes() == before                                       # the git argv is byte-identical
    gdoc = json.loads(before.decode("utf-8"))
    fdoc = json.loads((out / "r10bev_filled" / C12 / f"{ARM}.argv.json").read_text(encoding="utf-8"))
    ga, fa = gdoc["argv"], fdoc["argv"]
    assert len(ga) == len(fa)
    diff = [(a, b) for a, b in zip(ga, fa) if a != b]
    assert diff == [("@@FILL:r10_bev_labels@@", LABELS), ("@@FILL:r10_bev_labels_md5@@", MD5)]
    assert {k: v for k, v in gdoc.items() if k != "argv"} == {k: v for k, v in fdoc.items() if k != "argv"}   # note/run untouched
    assert "@@FILL" not in json.dumps(fa) and "PENDING" not in json.dumps(fa)
    # the printed shas are the formula the gate and the harnesses use
    txt = (out / f"gate_{C12}_{ARM}" / "prelaunch" / "fill_argv.txt").read_text(encoding="utf-8")
    assert f"filled_argv_sha256={sha_list(fa)}" in txt and f"git_argv_sha256={sha_list(ga)}" in txt


@needs_bash
def test_a_second_run_reuses_the_same_filled_bytes_and_a_changed_fill_is_refused(tree):
    code, out, *_ = tree
    f = out / "r10bev_filled" / C12 / f"{ARM}.argv.json"
    assert "ZZNTBIND-DRYOKZZ" in run_kit(code, out, "bind")
    b1 = f.read_bytes()
    assert "ZZNTBIND-DRYOKZZ" in run_kit(code, out, "bind") and f.read_bytes() == b1
    o = run_kit(code, out, "bind", env=_env(R10BEV_LABELS=LABELS + ".other", R10BEV_LABELS_MD5=MD5))
    assert "REFUSED" in o and "never rewritten" in o and f.read_bytes() == b1, o


def test_fill_module_rejects_non_r10bev_and_out_equal_git(tmp_path):
    spec_path = SCRIPTS / "r10bev_fill_argv.py"
    sys.path.insert(0, str(SCRIPTS))
    import importlib
    m = importlib.import_module("r10bev_fill_argv")
    with pytest.raises(SystemExit):
        m.fill({"argv": ["--arm", "hier"]}, LABELS, MD5)
    g = tmp_path / "g.json"
    g.write_text(json.dumps({"argv": ["--r10-bev-sem", "--r10-bev-labels", "@@FILL:x@@", "--r10-bev-labels-md5", "@@FILL:y@@", "--w-r10-bev-sem", "0.5"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main(["--git-argv", str(g), "--out", str(g), "--env-labels", LABELS, "--env-md5", MD5])
    out = tmp_path / "f.json"
    assert m.main(["--git-argv", str(g), "--out", str(out), "--env-labels", LABELS, "--env-md5", MD5]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["argv"][2:5:2] == [LABELS, MD5]
    assert spec_path.is_file()


# ------------------------------------------------------------------------------------------------------------ provenance
def test_the_tip_argv_carries_exactly_the_two_markers_the_kit_fills():
    argv = json.loads((STACK / "ops" / "runs.d" / f"{ARM}.argv.json").read_text(encoding="utf-8"))["argv"]
    marks = [t for t in argv if "@@FILL" in t]
    assert marks == ["@@FILL:r10_bev_labels@@", "@@FILL:r10_bev_labels_md5@@"]


@pytest.mark.skipif(not GEN.is_file() or not (SCRIPTS / "a1x_prelaunch.sh").is_file(), reason="generator or its source not in this export")
def test_the_kit_is_exactly_what_the_generator_derives_from_a1x_prelaunch(tmp_path):
    out = tmp_path / "r10bev_prelaunch.sh"
    r = subprocess.run([sys.executable, str(GEN), "--src", str(SCRIPTS / "a1x_prelaunch.sh"), "--out", str(out)], capture_output=True, text=True, encoding="utf-8")
    assert "edits:" in r.stdout, r.stdout + r.stderr
    assert out.read_bytes() == KIT.read_bytes()


def test_the_kit_keeps_the_thor_protocol_lines():
    k = KIT.read_text(encoding="utf-8")
    for needle in ("/home/nvidia/refcv7_post/thor_gpu.lock", "flock -w 7200 9", "nvidia-smi --query-compute-apps", "9>&- 200>&-", "ZZNTFIRE-OKZZ",
                   "a1x_stage.sh", "a1x_r2_check.py", "sup_refcv7.sh", "launch_gate.py\" verify", "ZEROGRAD_ALLOW", "--profile r10bev"):
        assert needle in k, needle
    assert not re.search(r"\bpgrep\s+-f|\bpkill\s+-f", k.replace("no pgrep -f / pkill -f", ""))
    assert "refcv8-nt-x4c" not in re.sub(r"^#.*$", "", k, flags=re.M)             # no x4c profile left in executable lines


# ------------------------------------------------------------------------------------------------------------ MM 2026-12-08: capture-point G-DVB preflight runs ONLY under the Thor GPU lock
# Thor is unified memory: no Python / RAM job while an arm trains. So the preflight sits right AFTER gpu_take (lock held + GPU empty); a --dry-run bind runs no Python and takes no lock.
LOCK_MARK = "GPU_TAKE-LOCK-HELD"
PRE_ANCHOR = '  if [ "$DRY" = 1 ]; then say "DRY: capture-point G-DVB preflight after the lock:'
_STUB_TAKE = ("gpu_take() {  # the protocol", 'gpu_take() { echo "' + LOCK_MARK + '" >> "$CAPDVB_FAKE_LOG"; return 0; }\ngpu_take_real() {  # the protocol')
_STOP_AFTER_PASS = ('  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"', '  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"; exit 0')
_FALL_THROUGH = (PRE_ANCHOR, '  if false; then say "DRY: capture-point G-DVB preflight after the lock:')   # the kit's Thor-only staging (real bind) cannot run on the dev box: fall through the dry-run exit instead, so the REAL post-branch flow (gpu_take, then the preflight) is what executes
_EARLY_CALL = (PRE_ANCHOR, '  "$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile r10bev --out "$BD/capture_dvb.json" > "$BD/capture_dvb.txt" 2>&1 9>&- 200>&-\n' + PRE_ANCHOR)


def _kit_copy(code, tmp_path, *edits):
    """A COPY of the tree whose kit is edited (the real tree is never touched). _STUB_TAKE makes gpu_take a logged stub (no flock / nvidia-smi / Thor paths); _STOP_AFTER_PASS ends a REAL bind right after the preflight."""
    m = tmp_path / "kitcopy" / code.name
    if m.parent.exists():
        shutil.rmtree(m.parent)
    shutil.copytree(code, m)
    kp = m / "stack" / "scripts" / "r10bev_prelaunch.sh"
    t = kp.read_text(encoding="utf-8")
    for old, new in edits:
        assert t.count(old) == 1, (t.count(old), old[:80])
        t = t.replace(old, new)
    kp.write_text(t, encoding="utf-8", newline="")
    return m


def _assert_dry_ran_no_preflight(o, log):
    assert "DRY: capture-point G-DVB preflight after the lock:" in o and "--profile r10bev" in o and "ZZNTBIND-DRYOKZZ" in o and "REFUSED" not in o, o
    assert "capture-point G-DVB preflight PASS" not in o, o
    assert not log.is_file() or log.read_text(encoding="utf-8") == "", (log.read_text(encoding="utf-8"), o)       # the fake writes its log when INVOKED: a dry run must not invoke it


def _assert_real_order(log, o):
    calls = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    assert len(calls) == 2 and calls[0] == LOCK_MARK and "--profile r10bev" in calls[1] and "--tree" in calls[1] and f"{ARM}.argv.json" in calls[1], (calls, o)   # lock FIRST, then the preflight


@needs_bash
def test_dry_run_bind_does_not_run_the_preflight_it_only_prints_the_command(tree, tmp_path):
    code, out, _u, cal = tree
    log = tmp_path / "capdvb_calls.txt"
    o = run_kit(code, out, "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    _assert_dry_ran_no_preflight(o, log)


@needs_bash
@pytest.mark.parametrize("mode", ["pass", "fail", "error"])
def test_real_bind_runs_the_capture_dvb_preflight_after_the_lock_and_refuses_unless_it_passes(tree, tmp_path, mode):
    code, out, _u, cal = tree
    log = tmp_path / "capdvb_calls.txt"
    code = _kit_copy(code, tmp_path, _STUB_TAKE, _STOP_AFTER_PASS, _FALL_THROUGH)
    o = run_kit(code, out, "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5, CAPDVB_FAKE_MODE=mode, CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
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
    code, out, _u, cal = tree
    log = tmp_path / "capdvb_calls.txt"
    mcode = _kit_copy(code, tmp_path / "d", _EARLY_CALL)
    o = run_kit(mcode, out, "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    with pytest.raises(AssertionError):
        _assert_dry_ran_no_preflight(o, log)
    log2 = tmp_path / "capdvb_calls2.txt"
    mcode = _kit_copy(code, tmp_path / "r", _STUB_TAKE, _STOP_AFTER_PASS, _EARLY_CALL, _FALL_THROUGH)
    o = run_kit(mcode, out, "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5, CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log2)), dry=True)
    with pytest.raises(AssertionError):
        _assert_real_order(log2, o)


@needs_bash
def test_bind_refuses_when_the_preflight_script_is_missing_never_skips(tree, tmp_path):
    code, out, _u, cal = tree
    o = run_kit(code, out, "bind", env=_env(R10BEV_LABELS=LABELS, R10BEV_LABELS_MD5=MD5, CAPDVB_PREFLIGHT=_fwd(tmp_path / "nope.py")))
    assert "REFUSED" in o and "preflight script is missing" in o and "ZZNTBIND-DRYOKZZ" not in o, o
