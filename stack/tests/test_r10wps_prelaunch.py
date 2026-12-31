"""r10wps_prelaunch.sh (the R10-WPS pre-launch kit, arm nt-r10wps-s0, profile r10wps). Dev-box, CPU, no Thor, no GPU, no token.

Mirrors test_r10bev_prelaunch.py. The kit runs under Git-bash with --dry-run on a TEMP tree that mimics a WPS launch tree (a directory that is NOT the R10-BEV tree): the real
scripts, the real committed argv (its two code-config paths are the LITERAL /home/nvidia/r8ns/nt/launch_tree paths, which the gate requires as a VALUE), and the real launch_gate.py
(the tip is calibrated: `_R10W_DOSE_CAL = {"w": "93.4"}`, no open items). Every refusal is a deliberate-regression arm: a PENDING weight, a weight that differs from the pin, a wrong
labels md5, `--code` equal to R10-BEV's tree, the wrong arm. Run the WHOLE file (module fixtures)."""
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
KIT = SCRIPTS / "r10wps_prelaunch.sh"
RUNBOOK = STACK / "ops" / "r10_cal" / "RUNBOOK_R10WPS_LAUNCH.md"
TRAINER = SCRIPTS / "refc_v3_train.py"
ARM = "nt-r10wps-s0"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
C12 = COMMIT[:12]
NT = "/home/nvidia/r8ns/nt"
BEV_TREE = NT + "/launch_tree"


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


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """-> (CODE, OUT_ROOT). CODE is `<tmp>/launch_tree_r10wps` (never the BEV tree), holding the scripts the kit calls and the files the dry preflights read."""
    root = tmp_path_factory.mktemp("r10wps_kit_tree")
    code = root / "launch_tree_r10wps"
    (code / "stack" / "scripts").mkdir(parents=True)
    (code / "stack" / "ops" / "runs.d").mkdir(parents=True)
    for n in ("r10wps_prelaunch.sh", "refcv8_assemble_argv.py", "launch_gate.py", "refcv8_bind_map.args.tpl", "refcv8nt_bind_box.args.tpl"):
        shutil.copyfile(SCRIPTS / n, code / "stack" / "scripts" / n)
    shutil.copyfile(STACK / "ops" / "refcv8nt_eval_remap_thor.json", code / "stack" / "ops" / "refcv8nt_eval_remap_thor.json")
    sys.path.insert(0, str(SCRIPTS))
    import launch_gate as L
    p = L.PROFILES["r10wps"]
    for rel in [*p["clock_reference"], p["nav_tau_record_default"]]:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    raw = (STACK / "ops" / "runs.d" / f"{ARM}.argv.json").read_text(encoding="utf-8")
    argv = json.loads(raw)["argv"]
    for f in ("--join-defect-masks", "--nt-heldout"):
        rel = _flag(argv, f).replace(BEV_TREE + "/", "")
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, code / rel)
    (code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json").write_text(raw, encoding="utf-8")     # the argv is NOT rewritten: its code paths stay the Thor literals
    return code, root / "out_root"


def _env(**kw):
    e = dict(os.environ)
    e.update(PYTHON=_fwd(sys.executable), PYTHONPATH=str(STACK), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1")
    e["CAPDVB_PREFLIGHT"] = str(Path(__file__).resolve().parent / "capdvb_fake_preflight.py").replace("\\", "/")   # MM 2026-12-08: the kits run the capture-DVB preflight at bind; a fake here
    e.update(kw)
    return e


def run_kit(code, out_root, mode, *, env=None, arm=None, dry=True, code_arg=None, extra=()):
    cmd = [BASH, _fwd(code / "stack" / "scripts" / "r10wps_prelaunch.sh")] + (["--dry-run"] if dry else []) + [
        mode, "--code", code_arg if code_arg is not None else _fwd(code), "--commit", COMMIT, "--out-root", _fwd(out_root)]
    if arm:
        cmd += ["--arm", arm]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env if env is not None else _env(), timeout=600)
    return r.stdout + r.stderr


def mutated(tree, name, *, argv_edit=None, gate_edit=None):
    """A COPY of the tree with one deliberate regression (the real tree is never touched). -> (code, out_root)."""
    code, out = tree
    m = code.parent / ("mut_" + name) / "launch_tree_r10wps"
    if m.parent.exists():
        shutil.rmtree(m.parent)
    shutil.copytree(code, m)
    ap = m / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json"
    if argv_edit:
        d = json.loads(ap.read_text(encoding="utf-8"))
        argv_edit(d["argv"])
        ap.write_text(json.dumps(d, indent=1), encoding="utf-8")
    if gate_edit:
        gp = m / "stack" / "scripts" / "launch_gate.py"
        t = gate_edit(gp.read_text(encoding="utf-8"))
        gp.write_text(t, encoding="utf-8", newline="")
    return m, m.parent / "out_root"


def set_flag(argv, f, v):
    argv[argv.index(f) + 1] = v


def sha_list(argv):
    return hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------------------------ dry-run, each mode
@needs_bash
def test_dry_run_bind_prints_the_bind_plan_for_the_argv_copy(tree):
    code, out = tree
    o = run_kit(code, out, "bind")
    cp = out / "r10wps_filled" / C12 / f"{ARM}.argv.json"
    assert "ZZNTBIND-DRYOKZZ" in o, o
    assert "REFUSED" not in o, o
    assert "dose OK: --w-r10-wps=93.4 == _R10W_DOSE_CAL" in o
    assert "map (" in o and "box (" in o and "closure_run.py --binding" in o
    fa = _argv_doc(cp)["argv"]
    assert f"for argv sha {sha_list(fa)[:16]}" in o                    # the bind's argv sha is the COPY's (= the git argv's bytes)


@needs_bash
def test_dry_run_gate_prints_the_gate_command_with_profile_r10wps(tree):
    code, out = tree
    o = run_kit(code, out, "gate")
    cp = _fwd(out / "r10wps_filled" / C12 / f"{ARM}.argv.json")
    assert "ZZNTGATE-DRYOKZZ" in o, o
    assert "PF-FAIL" not in o, o
    assert "PF-OK profile-closed" in o                                  # r10wps open items read 0 at the tip
    assert "PF-OK argv-code-path--join-defect-masks" in o and "PF-OK argv-code-path--nt-heldout" in o
    assert "PF-OK eval-remap-is-argv" in o and "PF-OK profile-inputs-5" in o
    # the store lives on Thor only. A dry run where it is absent SKIPs (never OK); where it exists (Thor) the md5 is checked for real and must be OK
    # (MM 2026-12-06: this line asserted SKIP unconditionally and failed on Thor, where the store is present and its md5 matches the argv).
    lpw = _flag(_argv_doc(Path(cp))["argv"], "--r10-wps-labels")
    if Path(lpw).exists():
        assert "PF-OK md5--r10-wps-labels" in o and "PF-SKIP md5--r10-wps-labels" not in o, o
    else:
        assert "PF-SKIP md5--r10-wps-labels" in o and "PF-OK md5--r10-wps-labels" not in o, o
    m = re.search(r"gate command: (.*)", o)
    assert m, o
    cmd = m.group(1)
    assert "--profile r10wps " in cmd and "--profile r10bev" not in cmd and "--profile refcv8-nt-x4c" not in cmd
    assert f"--argv-file {cp}" in cmd and f"--commit {COMMIT}" in cmd and "--stage thor" in cmd
    assert f"/gate_{C12}_{ARM}" in cmd


@needs_bash
def test_dry_run_fire_prints_stage_manifest_lock_and_supervisor(tree):
    code, out = tree
    tok = out / f"gate_{C12}_{ARM}" / f"PASS_{C12}.json"
    tok.parent.mkdir(parents=True, exist_ok=True)
    tok.write_text("{}", encoding="utf-8")                              # a DRY-RUN prerequisite in a TEMP dir only (the kit's `[ -s $TOK ]`); never a token anyone uses
    o = run_kit(code, out, "fire")
    assert "ZZNTFIRE-DRYOKZZ" in o, o
    assert "stage R1 + R2" in o and "ZEROGRAD_ALLOW" in o and f"sup_refcv7.sh {ARM}" in o and "lock+empty-GPU" in o
    assert "r10bev-prelaunch" not in o                                  # no foreign tag
    k = KIT.read_text(encoding="utf-8")
    assert 'RECORD="$OUTROOT/r10wps_stage_record.json"' in k and "r10bev_stage_record" not in k and "a1x_stage_record.json" not in k    # neither BEV's nor A1X-C's record is overwritten
    assert 'ENVF="$OUTROOT/runs.d/$ARM.env"' in k and ARM in k


# ------------------------------------------------------------------------------------------------------------ the deliberate-regression arms (each must REFUSE)
@needs_bash
@pytest.mark.parametrize("other", ["nt-r10bev-s0", "nt-a1x-cont-s0", "nt-a1-s0", "nt-r10scr-s0"])
def test_RED_refuses_another_arm(tree, other):
    code, out = tree
    o = run_kit(code, out, "gate", arm=other)
    assert "REFUSED: --arm must be nt-r10wps-s0" in o and "ZZNTGATE-DRYOKZZ" not in o, o


@needs_bash
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_RED_refuses_a_pending_weight_in_every_mode(tree, mode):
    m, out = mutated(tree, "pending_" + mode, argv_edit=lambda a: set_flag(a, "--w-r10-wps", "PENDING-CALIBRATION"))
    o = run_kit(m, out, mode)
    assert "REFUSED" in o and "ZZNTPRELAUNCH-REFUSEDZZ" in o, o
    assert "PENDING placeholder" in o and "--w-r10-wps = PENDING-CALIBRATION" in o, o
    assert "DRYOKZZ" not in o and "ZZNTFIRE-OKZZ" not in o and not (out / "r10wps_filled").exists()      # nothing was copied for a refused argv


@needs_bash
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
@pytest.mark.parametrize("w", ["93.5", "93.40", "1.0", "0"])
def test_RED_refuses_a_weight_that_differs_from_the_pin(tree, mode, w):
    m, out = mutated(tree, f"wdiff_{mode}_{w}", argv_edit=lambda a: set_flag(a, "--w-r10-wps", w))
    o = run_kit(m, out, mode)
    assert "REFUSED" in o and "is not launch_gate._R10W_DOSE_CAL['w'] '93.4'" in o and f"'{w}'" in o, o
    assert "DRYOKZZ" not in o and not (out / "r10wps_filled").exists()


@needs_bash
def test_RED_refuses_when_the_pin_moves_but_the_argv_does_not(tree):
    m, out = mutated(tree, "pinmoved", gate_edit=lambda t: t.replace('_R10W_DOSE_CAL: dict | None = {"w": "93.4"}', '_R10W_DOSE_CAL: dict | None = {"w": "50.1"}'))
    assert '"50.1"' in (m / "stack" / "scripts" / "launch_gate.py").read_text(encoding="utf-8")
    o = run_kit(m, out, "gate")
    assert "REFUSED" in o and "'93.4' is not launch_gate._R10W_DOSE_CAL['w'] '50.1'" in o, o


@needs_bash
def test_RED_refuses_when_the_pin_is_open(tree):
    m, out = mutated(tree, "pinopen", gate_edit=lambda t: t.replace('_R10W_DOSE_CAL: dict | None = {"w": "93.4"}', '_R10W_DOSE_CAL: dict | None = None'))
    o = run_kit(m, out, "bind")
    assert "REFUSED" in o and "_R10W_DOSE_CAL is not set" in o, o


@needs_bash
def test_RED_refuses_any_other_placeholder_token(tree):
    m, out = mutated(tree, "fillmark", argv_edit=lambda a: set_flag(a, "--r10-wps-labels", "@@FILL:r10_wps_labels@@"))
    o = run_kit(m, out, "bind")
    assert "REFUSED" in o and "unresolved placeholder" in o and "@@FILL" in o, o


@needs_bash
def test_a_wrong_labels_md5_fails_the_preflight_and_the_right_one_passes(tree):
    store = tree[0].parent / "labels_store.bin"
    store.write_bytes(b"r10-wps label store stand-in")
    good = hashlib.md5(store.read_bytes()).hexdigest()

    def edit(md5):
        def f(a):
            set_flag(a, "--r10-wps-labels", _fwd(store))
            set_flag(a, "--r10-wps-labels-md5", md5)
        return f
    m, out = mutated(tree, "md5good", argv_edit=edit(good))
    o = run_kit(m, out, "gate")
    assert "PF-OK md5--r10-wps-labels" in o and "PF-FAIL md5--r10-wps-labels" not in o, o      # the control: the SAME check reads OK on the right md5
    m, out = mutated(tree, "md5bad", argv_edit=edit("0" * 32))
    o = run_kit(m, out, "gate")
    assert "PF-FAIL md5--r10-wps-labels:" + good in o and "REFUSED" in o and "ZZNTGATE-DRYOKZZ" not in o, o                     # RED


@needs_bash
@pytest.mark.parametrize("code_arg", [BEV_TREE, BEV_TREE + "/"])
@pytest.mark.parametrize("mode", ["bind", "gate", "fire"])
def test_RED_refuses_the_r10bev_tree_as_code(tree, mode, code_arg):
    code, out = tree
    o = run_kit(code, out.parent / "out_bevtree", mode, code_arg=code_arg)
    assert "REFUSED" in o and "resolves to R10-BEV's tree" in o and "launch_tree_r10wps_" + C12 in o, o
    assert "DRYOKZZ" not in o and "ZZNTFIRE-OKZZ" not in o
    assert not (out.parent / "out_bevtree" / "r10wps_filled").exists()


@needs_bash
def test_the_argv_code_paths_must_be_the_launch_tree_literals_and_present_in_this_tree(tree):
    m, out = mutated(tree, "codepath", argv_edit=lambda a: set_flag(a, "--join-defect-masks", "/somewhere/else/refcv8_join_label_defects_train4572.json"))
    o = run_kit(m, out, "gate")
    assert "PF-FAIL argv-code-path--join-defect-masks" in o and "REFUSED" in o, o
    m, out = mutated(tree, "codepath2")
    (m / "stack" / "tanitad" / "configs" / "refcv8_nt" / "nt_heldout.json").unlink()
    o = run_kit(m, out, "gate")
    assert "PF-FAIL argv-code-path--nt-heldout:not-in-this-tree" in o and "REFUSED" in o, o


# ------------------------------------------------------------------------------------------------------------ the argv copy
@needs_bash
def test_the_copy_is_byte_identical_to_the_git_argv_which_is_untouched_and_a_changed_copy_is_refused(tree):
    code, out = tree
    gp = code / "stack" / "ops" / "runs.d" / f"{ARM}.argv.json"
    before = gp.read_bytes()
    o = run_kit(code, out, "bind")
    assert "ZZNTBIND-DRYOKZZ" in o, o
    cp = out / "r10wps_filled" / C12 / f"{ARM}.argv.json"
    assert gp.read_bytes() == before and cp.read_bytes() == before        # git argv untouched; the copy is the same bytes
    toks = json.loads(before.decode("utf-8"))["argv"]                       # (the free-text `note` still says PENDING-CALIBRATION: stale prose, not an argv token)
    assert not [x for x in toks if "@@FILL" in x or x.startswith("PENDING")]
    assert "ZZNTBIND-DRYOKZZ" in run_kit(code, out, "bind") and cp.read_bytes() == before     # a second run reuses it
    cp.write_bytes(before + b" ")                                          # tamper with the bound copy
    o = run_kit(code, out, "bind")
    assert "REFUSED" in o and "never rewritten" in o and "DRYOKZZ" not in o, o
    cp.write_bytes(before)


# ------------------------------------------------------------------------------------------------------------ provenance
def test_the_tip_argv_carries_the_literals_the_kit_checks():
    argv = _argv_doc(STACK / "ops" / "runs.d" / f"{ARM}.argv.json")["argv"]
    import launch_gate as L
    assert _flag(argv, "--w-r10-wps") == str(L._R10W_DOSE_CAL["w"])
    assert _flag(argv, "--r10-wps-labels-md5") == L.R10W_LABELS_MD5 and re.fullmatch(r"[0-9a-f]{32}", _flag(argv, "--r10-wps-labels-md5"))
    assert "--r10-wps" in argv and not [t for t in argv if "@@FILL" in t or t.startswith("PENDING")]
    assert _flag(argv, "--out") == NT + "/runs/" + ARM


def test_the_kit_keeps_the_thor_protocol_lines_and_has_no_bev_executable_leftovers():
    k = KIT.read_text(encoding="utf-8")
    for needle in ("/home/nvidia/refcv7_post/thor_gpu.lock", "flock -w 7200 9", "nvidia-smi --query-compute-apps", "9>&- 200>&-", "ZZNTFIRE-OKZZ",
                   "a1x_stage.sh", "a1x_r2_check.py", "sup_refcv7.sh", "launch_gate.py\" verify", "ZEROGRAD_ALLOW", "--profile r10wps", "the GPU is not empty under the lock"):
        assert needle in k, needle
    assert not re.search(r"\bpgrep\s+-f|\bpkill\s+-f", k.replace("no pgrep -f / pkill -f", ""))
    code_lines = re.sub(r"^#.*$", "", k, flags=re.M)
    assert "--profile r10bev" not in code_lines and "R10BEV_LABELS" not in code_lines and "r10bev_fill_argv" not in code_lines and "r10-bev-labels" not in code_lines
    assert "ARM=nt-r10wps-s0" in code_lines


def test_the_trainer_warm_restart_line_is_what_the_runbook_quotes():
    t = TRAINER.read_text(encoding="utf-8")
    line = '[r10-wps] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position'
    assert line in t
    sys.path.insert(0, str(STACK))
    import tanitad.refs.refcv10_wps_resume as R
    assert R.NEW_PREFIX == "_perception.r10_wps."
    assert RUNBOOK.is_file()
    if True:
        rb = RUNBOOK.read_text(encoding="utf-8")
        assert "[r10-wps] warm restart: " in rb and "_perception.r10_wps.*" in rb and "refc_v3_train.py:" in rb
        assert "launch_tree_r10wps_" in rb and "gpu_take" in rb and "R10-BEV" in rb


# ------------------------------------------------------------------------------------------------------------ MM 2026-12-08: capture-point G-DVB preflight runs ONLY under the Thor GPU lock
# Thor is unified memory: no Python / RAM job while an arm trains. So the preflight sits right AFTER gpu_take (lock held + GPU empty); a --dry-run bind runs no Python and takes no lock.
LOCK_MARK = "GPU_TAKE-LOCK-HELD"
PRE_ANCHOR = '  if [ "$DRY" = 1 ]; then say "DRY: capture-point G-DVB preflight after the lock:'
_STUB_TAKE = ("gpu_take() {  # the protocol", 'gpu_take() { echo "' + LOCK_MARK + '" >> "$CAPDVB_FAKE_LOG"; return 0; }\ngpu_take_real() {  # the protocol')
_STOP_AFTER_PASS = ('  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"', '  say "capture-point G-DVB preflight PASS ($BD/capture_dvb.json)"; exit 0')
_FALL_THROUGH = (PRE_ANCHOR, '  if false; then say "DRY: capture-point G-DVB preflight after the lock:')   # the kit's Thor-only staging (real bind) cannot run on the dev box: fall through the dry-run exit instead, so the REAL post-branch flow (gpu_take, then the preflight) is what executes
_EARLY_CALL = (PRE_ANCHOR, '  "$PY" "$CAPDVB" --tree "$CODE" --argv-file "$ARGV" --profile r10wps --out "$BD/capture_dvb.json" > "$BD/capture_dvb.txt" 2>&1 9>&- 200>&-\n' + PRE_ANCHOR)


def _kit_copy(code, tmp_path, *edits):
    """A COPY of the tree whose kit is edited (the real tree is never touched). _STUB_TAKE makes gpu_take a logged stub (no flock / nvidia-smi / Thor paths); _STOP_AFTER_PASS ends a REAL bind right after the preflight."""
    m = tmp_path / "kitcopy" / code.name
    if m.parent.exists():
        shutil.rmtree(m.parent)
    shutil.copytree(code, m)
    kp = m / "stack" / "scripts" / "r10wps_prelaunch.sh"
    t = kp.read_text(encoding="utf-8")
    for old, new in edits:
        assert t.count(old) == 1, (t.count(old), old[:80])
        t = t.replace(old, new)
    kp.write_text(t, encoding="utf-8", newline="")
    return m


def _assert_dry_ran_no_preflight(o, log):
    assert "DRY: capture-point G-DVB preflight after the lock:" in o and "--profile r10wps" in o and "ZZNTBIND-DRYOKZZ" in o and "REFUSED" not in o, o
    assert "capture-point G-DVB preflight PASS" not in o, o
    assert not log.is_file() or log.read_text(encoding="utf-8") == "", (log.read_text(encoding="utf-8"), o)       # the fake writes its log when INVOKED: a dry run must not invoke it


def _assert_real_order(log, o):
    calls = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    assert len(calls) == 2 and calls[0] == LOCK_MARK and "--profile r10wps" in calls[1] and "--tree" in calls[1] and f"{ARM}.argv.json" in calls[1], (calls, o)   # lock FIRST, then the preflight


@needs_bash
def test_dry_run_bind_does_not_run_the_preflight_it_only_prints_the_command(tree, tmp_path):
    code, out = tree
    log = tmp_path / "capdvb_calls.txt"
    o = run_kit(code, out, "bind", env=_env(CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    _assert_dry_ran_no_preflight(o, log)


@needs_bash
@pytest.mark.parametrize("mode", ["pass", "fail", "error"])
def test_real_bind_runs_the_capture_dvb_preflight_after_the_lock_and_refuses_unless_it_passes(tree, tmp_path, mode):
    code, out = tree
    log = tmp_path / "capdvb_calls.txt"
    code = _kit_copy(code, tmp_path, _STUB_TAKE, _STOP_AFTER_PASS, _FALL_THROUGH)
    o = run_kit(code, out, "bind", env=_env(CAPDVB_FAKE_MODE=mode, CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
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
    code, out = tree
    log = tmp_path / "capdvb_calls.txt"
    mcode = _kit_copy(code, tmp_path / "d", _EARLY_CALL)
    o = run_kit(mcode, out, "bind", env=_env(CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log)), dry=True)
    with pytest.raises(AssertionError):
        _assert_dry_ran_no_preflight(o, log)
    log2 = tmp_path / "capdvb_calls2.txt"
    mcode = _kit_copy(code, tmp_path / "r", _STUB_TAKE, _STOP_AFTER_PASS, _EARLY_CALL, _FALL_THROUGH)
    o = run_kit(mcode, out, "bind", env=_env(CAPDVB_FAKE_MODE="pass", CAPDVB_FAKE_LOG=_fwd(log2)), dry=True)
    with pytest.raises(AssertionError):
        _assert_real_order(log2, o)


@needs_bash
def test_bind_refuses_when_the_preflight_script_is_missing_never_skips(tree, tmp_path):
    code, out = tree
    o = run_kit(code, out, "bind", env=_env(CAPDVB_PREFLIGHT=_fwd(tmp_path / "nope.py")))
    assert "REFUSED" in o and "preflight script is missing" in o and "ZZNTBIND-DRYOKZZ" not in o, o
