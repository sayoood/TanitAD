"""The FAM-1 FL launch kit (stack/ops/r9e3_kit/k2dc02_fl/: records queue + prep, restart, split pinned driver, forked gate scripts, the argv guard): CPU only, no ssh, no GPU, nothing is run on Thor.

Mirror of test_r9e3_kit_k2dc02.py for the two FAM-1 lateral-lever arms (study e3, ARM = K2DC02_<fl>_filled, profile refcv9-full-fl1 / -fl2, 73,280 steps branched from E3's captured step-60,500 ckpt.pt):

  * every script has LF endings and valid bash syntax; none uses pgrep / pkill; none writes into runs.d (a template is never overwritten);
  * NAMING: the ARM is the stem of the LANDED FILLED doc (r9_fam1_make_argv.py's `_filled.argv.json`), and every place that derives a name from the ARM agrees (argv, approval, records dir, manifest, profile);
  * the forked gate scripts differ from the D1 originals ONLY in lines marked FLFORK / the profile variable, and the forked study maps *_fl1_filled / *_fl2_filled to the FL profiles (the D1 original does not: regression arm);
  * the argv guard accepts the landed templates once filled and refuses every mutation of the rig or the lever;
  * DRY on a fake Thor root + a real temp git repo lists exactly the expected guard, one per breakage, and ALL of them at once; a MUTATION that drops a guard turns its test RED (the capture-sha guard is the named one);
  * the queue binds map-banded then box with --argv-prefix r9e3, waits for the lock, and skips a bind already OK at this REC.
"""
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "ops" / "r9e3_kit" / "k2dc02_fl"
G3F = KIT / "gate3"
D1KIT = ROOT / "ops" / "r9e3_kit" / "k2dc02"
G3 = ROOT / "ops" / "r9e1_gate3"
RUNS = ROOT / "ops" / "runs.d"
SH = ("r9_recqueue_fl.sh", "prep_flrec.sh", "fl_restart.sh", "fl_pinned_split.sh")
FORKS = ("r9gate3_study.sh", "r9gate3_restart.sh", "r9gate3_thor_pinned_half.sh", "r9gate3_devbox_complement.sh")
PY = sys.executable.replace("\\", "/")
COMMIT_FREE = 5632


def _bash():
    for c in ("C:/Program Files/Git/usr/bin/bash.exe", "C:/Program Files/Git/bin/bash.exe"):      # never System32's WSL bash
        if Path(c).exists():
            return c
    w = shutil.which("bash")
    if w and "system32" not in w.lower():
        return w
    pytest.skip("no usable bash")


def _t(path):
    return Path(path).read_bytes().decode("utf-8")


def _code(t):
    return [ln for ln in t.splitlines() if not ln.lstrip().startswith("#")]


def _all_scripts():
    return [KIT / n for n in SH] + [G3F / n for n in FORKS]


def _tpl(fl):
    return json.loads((RUNS / f"r9e3_K2DC02_{fl}.argv.json").read_text(encoding="utf-8"))


def _filled(fl, text="3.5"):
    d = _tpl(fl)
    name = "W_MAP_HIRES_AT_60500" if fl == "fl1" else "L2SP_LAMBDA"
    d = json.loads(json.dumps(d).replace("@@FILL:%s@@" % name, text))
    d["placeholders"] = []
    d["filled"] = {name: {"value": text}}
    return d


def _guard(doc, fl, mode="capture"):
    r = subprocess.run([PY, "-I", str(KIT / "fl_argv_guard.py"), "-", fl, mode], input=json.dumps(doc), capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout


# ---------------------------------------------------------------------------------------------------------------- hygiene
@pytest.mark.parametrize("p", _all_scripts(), ids=lambda p: p.name)
def test_script_has_lf_endings_and_valid_bash_syntax(p):
    assert b"\r" not in p.read_bytes()
    r = subprocess.run([_bash(), "-n", str(p)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("p", _all_scripts(), ids=lambda p: p.name)
def test_no_pgrep_pkill_and_no_write_into_runs_d(p):
    code = "\n".join(_code(_t(p)))
    assert "pgrep" not in code and "pkill" not in code
    assert not re.search(r">\s*\S*runs\.d/(?!\$ARM\.env)", code.replace("$R/runs.d/r9e3_$V.env", "")), "a script writes into runs.d"


@pytest.mark.parametrize("p", [KIT / n for n in SH], ids=lambda p: p.name)
def test_no_executable_line_names_another_arms_queue_or_profile(p):
    code = "\n".join(_code(_t(p)))
    for other in ("recqueue28", "q27_after_read", "K2DC02cl", "K2DC02s1", "r9e2_K", "r9e1/rectree", "R9_STUDY=e2", "refcv9-full-d1", "K2DC02_d1"):
        assert other not in code, other


def test_py_helpers_are_stdlib_only_and_commit_probe_returns_an_int():
    for n in ("fl_argv_guard.py", "fl_commit_free.py"):
        assert "\r" not in _t(KIT / n)
    r = subprocess.run([PY, "-I", str(KIT / "fl_commit_free.py")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and int(r.stdout.strip()) >= -1
    if sys.platform == "win32":
        assert int(r.stdout.strip()) > 0


# -------------------------------------------------------------------------------------------------------------- naming
def test_the_filled_doc_name_is_the_arm_every_script_derives():
    sys.path.insert(0, str(ROOT / "scripts"))
    import r9_fam1_make_argv as M
    for fl in ("fl1", "fl2"):
        tpl = f"r9e3_K2DC02_{fl}.argv.json"
        filled = tpl[: -len(".argv.json")] + M.FILLED_SUFFIX
        assert filled == f"r9e3_K2DC02_{fl}_filled.argv.json"
        # the gate scripts derive "<prefix>_<ARM>.argv.json": ARM = K2DC02_<fl>_filled gives exactly the filled doc's name
        assert f"r9e3_K2DC02_{fl}_filled" + ".argv.json" == filled
    for n in SH:
        t = _t(KIT / n)
        assert "ARM=${V}_${FL}_filled" in t or "ARM=K2DC02" in t, n
    # the derivations the ARM drives, in the unmodified D1 chain scripts
    chain = _t(G3 / "r9gate3_chain.sh")
    assert 'ARGV=$T/stack/ops/runs.d/${R9_PREFIX}_${A}.argv.json; ARM=${R9_PREFIX}_$A' in chain
    assert "$R/runs.d/$ARM.env" in chain and "sup_refcv7.sh $ARM $R/runs.d" in chain
    tg = _t(G3 / "r9gate3_thor_gate.sh")
    assert "ARGV=$T/stack/ops/runs.d/${R9_PREFIX}_${ARM}.argv.json" in tg and "PICOST=$T/stack/ops/runs.d/${R9_PREFIX}_${ARM}.pi_cost_approval.json" in tg
    assert "OV=$R/ovf_${ARM}_$REC12" in tg
    assert 'BD="$ROOT/ovf_${ARM}_$C12"' in _t(ROOT / "ops" / "r9e1_bind.sh")
    # a missing approval is SILENT in the gate (`[ -f ] && A+=`): so the kit's own guards must name it
    assert '[ -f "$PICOST" ] && A+=(--pi-cost-approval "$PICOST")' in tg
    assert "NOAPPROVAL" in _t(KIT / "fl_restart.sh") and "NOAPPROVAL" in _t(KIT / "prep_flrec.sh") and "NOAPPROVAL" in _t(KIT / "r9_recqueue_fl.sh")


def test_the_landed_templates_carry_the_expected_run_dirs_and_cap():
    for fl in ("fl1", "fl2"):
        a = _tpl(fl)["argv"]
        assert a[a.index("--out") + 1].endswith(f"/r9e3/runs/r9e3-K2DC02-{fl}")
        assert a[a.index("--wsd-branch-from") + 1] == "/home/nvidia/r8ns/r9e3/fl_src/e3_s60500/ckpt.pt"
        assert (a[a.index("--steps") + 1], a[a.index("--wsd-branch-decay") + 1]) == ("73280", "12780")
    cap = json.loads((RUNS / "r9e3_K2DC02_d1.pi_cost_approval.json").read_text(encoding="utf-8"))["max_s_per_step"]
    assert cap == 10.5 and "CAP=10.5" in _t(KIT / "fl_restart.sh")


# ------------------------------------------------------------------------------------------------------------ the forks
ALLOWED_REMOVED = ("refcv9-full-d1", "$HERE/r9gate3_", "launch_pinned", "_base=", "scp -q", "powershell", 'say "launch_gate run --pinned-half')


@pytest.mark.parametrize("name", FORKS)
def test_fork_differs_from_the_d1_original_only_in_marked_lines(name):
    a = _t(G3 / name).splitlines()
    b = _t(G3F / name).splitlines()
    assert any("FLFORK" in ln for ln in b)
    for d in difflib.unified_diff(a, b, lineterm="", n=0):
        if d.startswith(("+++", "---", "@@")):
            continue
        body = d[1:]
        if d[0] == "+":
            assert "FLFORK" in body or body.lstrip().startswith("#") or '--profile "$PROF"' in body, f"unmarked added line in {name}: {body[:100]}"
        else:
            assert body.lstrip().startswith("#") or any(t in body for t in ALLOWED_REMOVED), f"unexpected removed line in {name}: {body[:100]}"


def _profile(study_path, arm, pre=""):
    code = f'R9_STUDY=e3; . "{study_path.as_posix()}"; {pre} r9_profile_of_arm {arm}'
    return subprocess.run([_bash(), "-c", code], capture_output=True, text=True, encoding="utf-8").stdout.strip()


def test_forked_study_maps_the_fl_arms_and_the_d1_original_does_not():
    for fl in ("fl1", "fl2"):
        assert _profile(G3F / "r9gate3_study.sh", f"K2DC02_{fl}_filled") == f"refcv9-full-{fl}"
        assert _profile(G3 / "r9gate3_study.sh", f"K2DC02_{fl}_filled") == "refcv9-full", "REGRESSION ARM: the original would gate a FL arm under the study profile"
    for arm, want in (("K2DC02", "refcv9-full"), ("K2DC02_d1", "refcv9-full-d1")):
        assert _profile(G3F / "r9gate3_study.sh", arm) == want
    # idempotent inside the chain's per-arm loop: an FL profile left in R9_PROFILE must not leak into the next arm's base
    assert _profile(G3F / "r9gate3_study.sh", "K2DC02_d1", pre="R9_PROFILE=refcv9-full-fl1;") == "refcv9-full-d1"
    assert _profile(G3F / "r9gate3_study.sh", "K2DC02", pre="R9_PROFILE=refcv9-full-fl2;") == "refcv9-full"
    assert _profile(G3F / "r9gate3_study.sh", "K2DC02_fl1_filled", pre="R9_PROFILE=refcv9-full-fl1;") == "refcv9-full-fl1"


def test_forked_halves_take_the_arms_profile_and_refuse_a_d1_arm():
    for n in ("r9gate3_thor_pinned_half.sh", "r9gate3_devbox_complement.sh"):
        code = "\n".join(_code(_t(G3F / n)))
        assert 'PROF="$(r9_profile_of_arm "$ARM")"' in code and '--profile "$PROF"' in code
        assert "refcv9-full-d1" not in code.replace("a D1 arm uses", "") or "D1 arm" in code
        assert "refcv9-full-fl1|refcv9-full-fl2" in code
    assert "NOPC_SHIM" in _t(G3F / "r9gate3_devbox_complement.sh")                       # the 2026-11-28 --path-map fix is carried


def test_forked_restart_ships_the_fork_study_and_skips_the_full_pinned_driver():
    code = "\n".join(_code(_t(G3F / "r9gate3_restart.sh")))
    assert "scp -q $HERE/r9gate3_study.sh $GATE3/r9gate3_chain.sh $GATE3/r9gate3_thor_gate.sh $GATE3/r9gate3_rec_explore.sh $GATE3/r9gate3_zg_env.sh" in code
    assert "launch_pinned" not in code and "powershell" not in code
    assert '"$(cd "$HERE/../../../r9e1_gate3" && pwd)"' in code
    assert (G3F / ".." / ".." / ".." / "r9e1_gate3" / "r9gate3_chain.sh").resolve().exists()


# ------------------------------------------------------------------------------------------------------------ the guard
@pytest.mark.parametrize("fl", ("fl1", "fl2"))
def test_argv_guard_accepts_the_filled_landed_templates_and_refuses_the_templates(fl):
    assert _guard(_filled(fl), fl) == (0, "")
    rc, out = _guard(_tpl(fl), fl)
    assert rc == 1 and "placeholders" in out and "@@FILL" in out


def _mut(fl, f):
    d = _filled(fl)
    f(d["argv"], d)
    return d


def _setv(a, k, v):
    a[a.index(k) + 1] = v


def test_argv_guard_refuses_mutated_rigs_and_levers():
    cases = {
        "fl1": [lambda a, d: _setv(a, "--steps", "36000"), lambda a, d: _setv(a, "--wsd-branch-decay", "6000"), lambda a, d: a.extend(["--save-at", "30000"]),
                lambda a, d: _setv(a, "--wsd-branch-from", "/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/ckpt_full_30000.pt"), lambda a, d: _setv(a, "--out", "/x/r9e3-K2DC02-fl2"),
                lambda a, d: a.remove("--r9-map-hires-detach-trunk"), lambda a, d: _setv(a, "--w-map-hires", "0"), lambda a, d: _setv(a, "--w-map-hires", "nan"),
                lambda a, d: a.extend(["--map-hires-share-target", "0.02"]), lambda a, d: a.extend(["--w-trunk-l2sp", "1.0"]), lambda a, d: d.update(profile="refcv9-full-fl2"),
                lambda a, d: d.update(filled={}), lambda a, d: _setv(a, "--seed", "1")],
        "fl2": [lambda a, d: a.remove("--r9-trunk-l2sp-ref"), lambda a, d: _setv(a, "--w-trunk-l2sp", "-1"), lambda a, d: a.append("--r9-map-hires-detach-trunk"),
                lambda a, d: _setv(a, "--steps", "73281"), lambda a, d: _setv(a, "--out", "/x/r9e3-K2DC02-fl1")],
    }
    for fl, fs in cases.items():
        for f in fs:
            rc, out = _guard(_mut(fl, f), fl)
            assert rc == 1 and out.strip(), (fl, out)
    # the other arm's doc is not this arm
    assert _guard(_filled("fl2"), "fl1")[0] == 1 and _guard(_filled("fl1"), "fl2")[0] == 1
    # the named fallback mode states the D1 rig and refuses the capture rig's doc
    assert _guard(_filled("fl1"), "fl1", "d1rig")[0] == 1


def test_argv_guard_d1rig_mode_states_the_d1_rig():
    d = _filled("fl1")
    a = d["argv"]
    _setv(a, "--wsd-branch-from", "/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/ckpt_full_30000.pt")
    _setv(a, "--steps", "36000")
    _setv(a, "--wsd-branch-decay", "6000")
    assert _guard(d, "fl1", "d1rig") == (0, "")
    assert _guard(d, "fl1", "capture")[0] == 1


# ------------------------------------------------------------------------------------------------------------ guard sets
def test_guard_names_are_all_in_the_scripts():
    r = _t(KIT / "fl_restart.sh")
    for g in ("NOE3DONE", "NOCAPTURE", "CAPSHA", "NOMANIFEST", "NOKIT", "NOZGCTRL", "CHAINLIVE", "SUPLIVE", "PRIORARM", "GPULOCK", "THORDISK", "FDISK", "THORSHM", "NOTIP", "NOTHORGIT",
              "TREEMISMATCH", "PRESEXISTS", "NORECORDS", "CLOSUREMOVED", "NOFILLED", "NOARM", "NOAPPROVAL", "NOFORK", "NOZGENV"):
        assert re.search(rf"bad {g}\b", "\n".join(_code(r))), g
    code = "\n".join(_code(r))
    # GPULOCK is REAL-only: its test carries the DRY escape; the DRY exit comes before the first REAL action
    assert '[ "$MODE" = DRY ] || [ -n "$(th "flock -n $LOCKF true && echo FREE")" ] || bad GPULOCK' in code
    assert code.index('if [ "$MODE" = DRY ]; then say "ZZFLRESTART-DRYENDZZ') < code.index("mkdir -p \"$D\"") < code.index("PRESERVED E3's tree") < code.index("r9gate3_restart.sh\" \"$TIP\"")
    assert 'R9_STUDY=e3 R9_PRECHECK_ARMS="$ARM" bash' in code and "gate3/r9gate3_restart.sh" in code and "ZZFLRESTART-OKZZ" in code and "SUITE-STARTED" in code
    p = _t(KIT / "prep_flrec.sh")
    for g in ("NOREC", "NOTREMOTE", "RECINPUT", "NOFILLED", "NOARM", "NOAPPROVAL", "NOROOT", "EXISTS", "DISK", "FDISK", "RECTREE", "QSHIP", "DRY", "START"):
        assert re.search(rf"bad {g}\b", "\n".join(_code(p))), g
    s = _t(KIT / "fl_pinned_split.sh")
    for g in ("NOFORK", "NOCOMMIT", "NOTREE", "NOCHAIN", "NOTHORGIT", "NOPYTEST", "THORDISK", "WORKDISK", "MEMGATE"):
        assert re.search(rf"bad {g}\b", "\n".join(_code(s))), g
    assert "MEMFLOOR=5632" in s and "fl_commit_free.py" in s


def test_record_input_lists_are_the_same_in_prep_and_restart_and_follow_d1s():
    def lst(t):
        m = re.search(r"diff --quiet \$REC \$TIP -- (.*?)\|\| ", t.replace("\\\n", " "), re.S)
        return m.group(1).split()
    a, b = lst(_t(KIT / "prep_flrec.sh")), lst(_t(KIT / "fl_restart.sh"))
    assert a == b and "stack/tanitad" in a and "taniteval" in a and "stack/scripts/refc_v3_train.py" in a and "$RD/r9e3_$ARM.argv.json" in a
    d1 = lst(_t(D1KIT / "d1_restart.sh"))
    assert [x for x in a if not x.startswith("$RD/")] == [x for x in d1 if not x.startswith("$RD/")]


def test_preserve_fingerprint_is_byte_identical_to_the_d1_kits():
    def fp(t):
        return re.search(r'^FPSH="(.*)"$', t, re.M).group(1)
    assert fp(_t(KIT / "fl_restart.sh")) == fp(_t(D1KIT / "d1_restart.sh")) == fp(_t(D1KIT / "resume_e3.sh"))


def test_restart_preserves_e3s_tree_by_rename_and_renames_the_pause_stamp_and_never_touches_e3s_run_dir():
    code = "\n".join(_code(_t(KIT / "fl_restart.sh")))
    assert 'mv $R/launch_tree $PRES' in code and "PAUSE_AT_STEP.e3_spent_" in code
    # E3's run dir is only ever READ (grep / test / sha256sum / cat), never moved, written or deleted
    for ln in code.splitlines():
        if "$OUTD" in ln:
            assert not re.search(r"\b(mv|rm|cp|tee|>)\b", ln.replace("2>/dev/null", "")), ln
    assert " rm " not in code and "rm -" not in code
    chain = _t(G3 / "r9gate3_chain.sh")
    assert "*_d1) ;;" in chain and "gate3/PAUSE_AT_STEP" in chain      # the chain skips the stamp ONLY for *_d1 arms: the reason the kit renames it


def test_queue_waits_for_the_lock_never_forces_it_and_binds_in_order():
    code = "\n".join(_code(_t(KIT / "r9_recqueue_fl.sh")))
    assert "flock -n $LOCKF true" in code and "sleep 60" in code and "flock -u" not in code and "kill" not in code and "rm -" not in code
    gpu = re.findall(r"^gpu (mapb|box)_\$ARM (map-banded|box) \$ARM \$RE3 --commit \$X --code \$LT", code, re.M)
    assert gpu == [("mapb", "map-banded"), ("box", "box")]
    assert 'RE3="--argv-prefix r9e3"' in code and "R3=${R9QFL_ROOT:-/home/nvidia/r8ns/r9e3}" in code
    assert code.index("dry mapb_$ARM") < code.index('"${R9QFL_DRY:-}" = 1') < code.index("gpu mapb_$ARM")
    pats = re.findall(r"grep -oE '(ZZR9E1BIND-[^']*ZZ)'", _t(KIT / "r9_recqueue_fl.sh"))
    assert len(pats) == 2 and all("_" in p.split("[", 1)[1].split("]", 1)[0] for p in pats)


# ---------------------------------------------------------------------------------------- the fake Thor root + a real repo
_GITENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true", "GIT_PAGER": "cat", "GIT_ASKPASS": "echo", "GCM_INTERACTIVE": "never", "GIT_OPTIONAL_LOCKS": "0"}


def _run(cmd, cwd=None, env=None, inp=None, timeout=300):
    if cmd and cmd[0] == "git":                                  # every git call: never prompts, never waits on an editor/pager/credential helper, bounded
        env = {**os.environ, **(env or {}), **_GITENV}
        timeout = min(timeout, 90)
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", input=inp if inp is not None else "", timeout=timeout)


def _git(repo, *a):
    r = _run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=" + os.devnull, "-c", "commit.gpgsign=false", "-c", "credential.helper=", "-c", "core.safecrlf=false", "-c", "user.name=t", "-c", "user.email=t@t", *a])
    assert r.returncode == 0, (a, r.stderr)
    return r.stdout.strip()


BR = "fltestbr"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = tmp_path_factory.mktemp("flworld")
    origin, work, thorgit = w / "origin.git", w / "work", w / "thor.git"
    _run(["git", "init", "-q", "--bare", str(origin)])
    _run(["git", "init", "-q", "-b", BR, str(work)])
    rd = work / "stack" / "ops" / "runs.d"
    rd.mkdir(parents=True)
    (work / "stack" / "tanitad").mkdir(parents=True)
    (work / "taniteval").mkdir()
    (work / "stack" / "scripts").mkdir(parents=True)
    g3 = work / "stack" / "ops" / "r9e1_gate3"
    g3.mkdir(parents=True)
    kd = work / "stack" / "ops" / "r9e3_kit" / "k2dc02_fl"
    (kd / "gate3").mkdir(parents=True)
    for f in ("r9gate3_restart.sh", "r9gate3_study.sh", "r9gate3_thor_pinned_half.sh", "r9gate3_devbox_complement.sh"):
        (kd / "gate3" / f).write_text("#fork\n", encoding="utf-8")
    (kd / "fl_pinned_split.sh").write_text("#x\n", encoding="utf-8")
    (g3 / "r9gate3_zg_env.sh").write_text("#z\n", encoding="utf-8")
    (work / "stack" / "ops" / "r9e1_bind.sh").write_text("#!/bin/bash\n# comment\necho bind\n", encoding="utf-8")
    (work / "stack" / "scripts" / "refc_v3_train.py").write_text("x=1\n", encoding="utf-8")
    (work / "stack" / "scripts" / "map_hires_overfit.py").write_text("x=1\n", encoding="utf-8")
    (work / "stack" / "scripts" / "g_box_overfit.py").write_text("x=1\n", encoding="utf-8")
    (work / "stack" / "tanitad" / "m.py").write_text("v=1\n", encoding="utf-8")
    (work / "taniteval" / "e.py").write_text("v=1\n", encoding="utf-8")
    (work / "doc.md").write_text("a\n", encoding="utf-8")
    (rd / "r9e3_K2DC02_fl1_filled.argv.json").write_text(json.dumps(_filled("fl1")), encoding="utf-8")
    (rd / "r9e3_K2DC02_fl1_filled.pi_cost_approval.json").write_text('{\n "max_s_per_step": 10.5,\n "date": "2026-11-30"\n}\n', encoding="utf-8")
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "A")
    A = _git(work, "rev-parse", "HEAD")
    (work / "stack" / "tanitad" / "m.py").write_text("v=2\n", encoding="utf-8")
    _git(work, "commit", "-qam", "B closure change")
    B = _git(work, "rev-parse", "HEAD")
    (work / "doc.md").write_text("b\n", encoding="utf-8")
    _git(work, "commit", "-qam", "C docs only")
    C = _git(work, "rev-parse", "HEAD")
    bad = json.loads((rd / "r9e3_K2DC02_fl1_filled.argv.json").read_text(encoding="utf-8"))
    bad["placeholders"] = ["@@FILL:W_MAP_HIRES_AT_60500@@"]
    (rd / "r9e3_K2DC02_fl1_filled.argv.json").write_text(json.dumps(bad), encoding="utf-8")
    _git(work, "commit", "-qam", "D unfilled doc")
    Dc = _git(work, "rev-parse", "HEAD")
    _git(work, "remote", "add", "origin", str(origin))
    _git(work, "push", "-q", "origin", f"{C}:refs/heads/{BR}")
    _run(["git", "clone", "-q", "--bare", str(origin), str(thorgit)])
    _git(work, "fetch", "-q", "origin")
    return {"w": w, "work": work, "origin": origin, "thorgit": thorgit, "A": A, "B": B, "C": C, "D": Dc}


def _fake_root(w, name, *, c_e3="e" * 40, rec12=None, fl="fl1", sha_ok=True, status="CAPTURED", done=True, records=True, pause=False):
    r = w / name
    if r.exists():
        shutil.rmtree(r)
    ckpt = b"fake-e3-checkpoint-bytes"
    import hashlib
    h = hashlib.sha256(ckpt).hexdigest()
    (r / "runs" / "r9e3-K2DC02").mkdir(parents=True)
    (r / "runs" / "r9e3-K2DC02" / "summary.json").write_text(json.dumps({"done": done, "zerograd_gate": {"ok": True}}), encoding="utf-8")
    sd = r / "fl_src" / "e3_s60500"
    sd.mkdir(parents=True)
    (sd / "ckpt.pt").write_bytes(ckpt)
    (sd / "config.json").write_text("{}", encoding="utf-8")
    (sd / "SHA256").write_text(("%s  ckpt.pt\n" % (h if sha_ok else "0" * 64)), encoding="utf-8")
    (sd / "STATUS").write_text(status + "\n", encoding="utf-8")
    (r / "runs.d").mkdir()
    (r / "runs.d" / "r9e3_K2DC02.env").write_text("export COMMIT=%s\nPYTHON=x\n" % c_e3, encoding="utf-8")
    (r / "kit").mkdir()
    (r / "kit" / "r9w_gsuite_precheck.py").write_text("#", encoding="utf-8")
    (r / "gate3").mkdir()
    (r / "gate3" / "zerograd_controls.env").write_text("ZEROGRAD_CONTROL=(a)\n", encoding="utf-8")
    if pause:
        (r / "gate3" / "PAUSE_AT_STEP").write_text("30000\n", encoding="utf-8")
    lt = r / "launch_tree"
    (lt / "stack" / "ops").mkdir(parents=True)
    (lt / "stack" / "scripts").mkdir(parents=True)
    (lt / "taniteval").mkdir()
    (lt / "stack" / "ops" / "sup_refcv7.sh").write_text("#s", encoding="utf-8")
    (lt / "stack" / "scripts" / "refc_v3_train.py").write_text("t", encoding="utf-8")
    (r / "launch_tree.commit").write_text(c_e3 + "\n", encoding="utf-8")
    (r / "logs").mkdir()
    if records and rec12:
        (r / "logs" / f"recqfl_{rec12}_{fl}.status").write_text("2026-12-04T00:00:00Z K2DC02_%s_filled-RECORDS-READY at %s (map-banded + box own, FL argv)\n" % (fl, rec12), encoding="utf-8")
    return r


def _env(world, root, extra=None):
    w = world["w"]
    # Thor's /dev/shm is a tmpfs; the dev box has none, and `df --output=used` on any F: folder reads the whole drive (MEASURED 2026-12-01: 1,831 GB).
    # So the fake Thor's `df` answers for the shm marker path only (R9FL_TEST_SHM_GB, default 1 GB used) and hands every other call to the real df:
    # the kit's own parsing of df's output still runs.
    fakebin = w / "fakebin"
    fakebin.mkdir(exist_ok=True)
    shm = (w / "fake_thor_shm").as_posix()
    # MM 2026-12-05: the fake Thor's `df` ALSO answers for the Thor-root path (R9FL_TEST_THOR_FREE_GB, default 100 GB avail). Before this, the
    # THORDISK guard (floors 22 in fl_restart.sh, 18 in fl_pinned_split.sh) read the REAL free space of the drive holding the test's temp dir:
    # the A1X-C dev-box half at cf8a7513 FAILED 5 tests here with C: at 17 GB free, while Thor (35 GB) passed them. The local FDISK/WORKDISK
    # guards still read the real temp drive (floors 10 and 6).
    # MM 2026-12-07: FDISK too -- R10-BEV's dev-box half at 1eaeb36a FAILED 6 tests here with C: at 9 GB free (fl_restart.sh's local
    # `df -BG $R9FL_F_DF` read the temp drive). The kit's local df is now this fake as well, through the test hook R9FL_DF (a PATH entry
    # cannot win: fl_restart.sh exports PATH=/usr/bin:/bin first, which is why the first form of this fix never fired): it answers for its
    # own F: marker path (R9FL_TEST_F_FREE_GB, default 100 GB avail, in df's full 6-column form, which the kit parses with awk $4) and
    # hands every other path to the real df. WORKDISK (floor 6, fl_pinned_split.sh) still reads the real temp drive.
    dfroot = (w / "dfroot").as_posix()
    dff = (w / "dfroot_f").as_posix()
    (fakebin / "df").write_bytes(('#!/bin/bash\nfor a in "$@"; do [ "$a" = "%s" ] && { printf \' Used\\n  %%sG\\n\' "${R9FL_TEST_SHM_GB:-1}"; exit 0; }; done\n'
                                  'for a in "$@"; do [ "$a" = "%s" ] && { printf \' Avail\\n  %%sG\\n\' "${R9FL_TEST_THOR_FREE_GB:-100}"; exit 0; }; done\n'
                                  'for a in "$@"; do [ "$a" = "%s" ] && { printf \'Filesystem 1G-blocks Used Available Use%%%% Mounted on\\nF: 2000G 1900G %%sG 95%%%% /f\\n\' "${R9FL_TEST_F_FREE_GB:-100}"; exit 0; }; done\n'
                                  'exec /usr/bin/df "$@"\n' % (shm, dfroot, dff)).encode("utf-8"))
    (fakebin / "df").chmod(0o755)                         # Linux (Thor's suite) execs by mode; git-bash ignores it
    fakessh = w / "fakessh.sh"
    # a PATH entry may not carry the drive colon of F:/..., so the fake ssh converts it with cygpath where one exists (git-bash); on Linux it is used as is
    fakessh.write_bytes(('#!/bin/bash\nB="%s"; command -v cygpath >/dev/null 2>&1 && B=$(cygpath -u "$B")\nPATH="$B:$PATH" exec bash -c "$1"\n'
                         % fakebin.as_posix()).encode("utf-8"))
    fakessh.chmod(0o755)
    df = w / "dfroot"
    df.mkdir(exist_ok=True)
    (w / "dfroot_f").mkdir(exist_ok=True)
    e = {**os.environ, **_GITENV}
    e.update({"R9FL_SSH": str(fakessh).replace("\\", "/"), "R9FL_ROOT": root.as_posix(), "R9FL_GD": (world["work"] / ".git").as_posix(), "R9FL_BR": BR, "R9FL_PY": PY,
              "R9FL_THOR_DF": df.as_posix(), "R9FL_THOR_SHM": shm, "R9FL_F_DF": dff, "R9K_LOG": (w / "log").as_posix(), "R9_THOR_GIT_DIR": world["thorgit"].as_posix(),
              "R9FL_LOCKF": (w / "lock").as_posix(), "MSYS_NO_PATHCONV": "1"})
    e["R9FL_DF"] = (fakebin / "df").as_posix()      # the LOCAL df (FDISK) is the fake too (the kit's test hook)
    e.update(extra or {})
    return e


def _restart(world, root, tip, rec, fl="fl1", script=None, extra=None):
    r = _run([_bash(), str(script or (KIT / "fl_restart.sh")), "DRY", tip, rec, fl], env=_env(world, root, extra), timeout=900)
    return r.stdout + r.stderr


def _guards(out):
    return set(re.findall(r"ZZFLRESTART-([A-Z0-9]+)ZZ", out)) - {"DRYEND"}


@pytest.fixture(scope="module")
def good(world):
    rec12 = world["B"][:12]
    root = _fake_root(world["w"], "root_good", rec12=rec12)
    out = _restart(world, root, world["C"], world["B"])
    return root, out


def test_dry_on_a_complete_fake_root_has_zero_failing_guards(good, world):
    _, out = good
    assert "ZZFLRESTART-DRYENDZZ" in out and "0 failing guard(s)" in out, out
    assert "E3 tree state: INPLACE" in out and not _guards(out), out


def test_THORSHM_fires_when_thor_shm_holds_more_than_5_GB(world):
    """the deliberate-regression arm of the shm guard: the same complete fake root, with the fake Thor's /dev/shm at 6 GB used, lists THORSHM (and only it)"""
    root = _fake_root(world["w"], "root_shm", rec12=world["B"][:12])
    out = _restart(world, root, world["C"], world["B"], extra={"R9FL_TEST_SHM_GB": "6"})
    assert _guards(out) == {"THORSHM"} and "'6' GB (> 5)" in out, out


def test_THORDISK_fires_below_the_22_GB_floor_and_not_at_it(world):
    """the deliberate-regression arm of the Thor disk guard, independent of the host's own free space: the fake Thor's / at 21 GB avail
    lists THORDISK (and only it); at exactly 22 it does not."""
    root = _fake_root(world["w"], "root_tdisk", rec12=world["B"][:12])
    out = _restart(world, root, world["C"], world["B"], extra={"R9FL_TEST_THOR_FREE_GB": "21"})
    assert _guards(out) == {"THORDISK"} and "free '21' GB < 22" in out, out
    out = _restart(world, root, world["C"], world["B"], extra={"R9FL_TEST_THOR_FREE_GB": "22"})
    assert "THORDISK" not in _guards(out), out


def test_FDISK_fires_below_the_10_GB_floor_and_not_at_it(world):
    """the deliberate-regression arm of the local disk guard, independent of the host's own free space (MM 2026-12-07): the fake F: at
    9 GB avail lists FDISK (and only it); at exactly 10 it does not."""
    root = _fake_root(world["w"], "root_fdisk", rec12=world["B"][:12])
    out = _restart(world, root, world["C"], world["B"], extra={"R9FL_TEST_F_FREE_GB": "9"})
    assert _guards(out) == {"FDISK"} and "free '9' GB < 10" in out, out
    out = _restart(world, root, world["C"], world["B"], extra={"R9FL_TEST_F_FREE_GB": "10"})
    assert "FDISK" not in _guards(out), out


def test_dry_changes_nothing_on_the_fake_thor(good, world):
    root, _ = good
    assert (root / "launch_tree.commit").read_text().strip() == "e" * 40 and not list(root.glob("launch_tree_e3_*")) and (root / "launch_tree").is_dir()
    assert (root / "runs" / "r9e3-K2DC02" / "summary.json").exists()


CASES = [  # guard, fixture kwargs, tip key, rec key, fl
    ("NOE3DONE", {"done": False}, "C", "B", "fl1"),
    ("NOCAPTURE", {"status": "MISSED"}, "C", "B", "fl1"),
    ("CAPSHA", {"sha_ok": False}, "C", "B", "fl1"),
    ("NORECORDS", {"records": False}, "C", "B", "fl1"),
    ("NOTIP", {}, "B", "B", "fl1"),
    ("CLOSUREMOVED", {"rec12": "A"}, "C", "A", "fl1"),
    ("NOARM", {}, "D", "B", "fl1"),
    ("NOFILLED", {"fl": "fl2"}, "C", "B", "fl2"),
    ("NOAPPROVAL", {"fl": "fl2"}, "C", "B", "fl2"),
]


@pytest.mark.parametrize("guard,kw,tipk,reck,fl", CASES, ids=[c[0] for c in CASES])
def test_dry_lists_the_guard_for_its_breakage(world, guard, kw, tipk, reck, fl):
    kw = dict(kw)
    kw2 = {k: v for k, v in kw.items() if k != "rec12"}
    rec12 = world[kw["rec12"]][:12] if "rec12" in kw else world[reck][:12]
    root = _fake_root(world["w"], "root_" + guard, rec12=rec12, fl=fl, **{k: v for k, v in kw2.items() if k != "fl"})
    out = _restart(world, root, world[tipk], world[reck], fl=fl)
    assert guard in _guards(out), out
    assert "ZZFLRESTART-DRYENDZZ" in out, out


def test_dry_lists_every_failing_guard_at_once_not_just_the_first(world):
    root = _fake_root(world["w"], "root_multi", rec12=world["B"][:12], done=False, status="MISSED", sha_ok=False, records=False)
    out = _restart(world, root, world["C"], world["B"])
    assert {"NOE3DONE", "NOCAPTURE", "CAPSHA", "NORECORDS"} <= _guards(out), out


def test_dry_names_the_tree_mismatch_and_notes_the_pause_stamp(world):
    root = _fake_root(world["w"], "root_tree", rec12=world["B"][:12], c_e3="e" * 40, pause=True)
    (root / "launch_tree.commit").write_text("f" * 40 + "\n", encoding="utf-8")        # launch_tree is another commit and E3's tree is not preserved
    out = _restart(world, root, world["C"], world["B"])
    assert "TREEMISMATCH" in _guards(out), out
    root2 = _fake_root(world["w"], "root_pause", rec12=world["B"][:12], pause=True)
    out2 = _restart(world, root2, world["C"], world["B"])
    assert "NOTE" in out2 and "PAUSE_AT_STEP exists" in out2 and "0 failing guard(s)" in out2, out2


def test_fl2_dry_requires_fl1_to_have_finished(world):
    rec12 = world["B"][:12]
    root = _fake_root(world["w"], "root_fl2", rec12=rec12, fl="fl2")
    out = _restart(world, root, world["C"], world["B"], fl="fl2")
    assert "PRIORARM" in _guards(out), out


def _mutated(tmp, name, old, new):
    d = tmp / "mut"
    d.mkdir(exist_ok=True)
    t = _t(KIT / name)
    assert old in t, old
    (d / name).write_bytes(t.replace(old, new).encode("utf-8"))
    shutil.copy(KIT / "fl_argv_guard.py", d / "fl_argv_guard.py")
    return d / name


def test_MUTATION_dropping_the_capture_sha_guard_goes_red(world, tmp_path):
    """The named mutation: a restart whose CAPSHA guard is neutralised no longer lists CAPSHA on a checkpoint whose bytes do not match the SHA256 file, so the guard test turns RED against it."""
    root = _fake_root(world["w"], "root_mut", rec12=world["B"][:12], sha_ok=False)
    orig = _restart(world, root, world["C"], world["B"])
    assert "CAPSHA" in _guards(orig), orig                                              # the real script catches it
    mut = _mutated(tmp_path, "fl_restart.sh", "|| bad CAPSHA ", "|| : CAPSHA ")
    out = _restart(world, root, world["C"], world["B"], script=mut)
    assert "CAPSHA" not in _guards(out), out                                            # the mutated one is blind: the assertion above would FAIL for it = RED
    assert "0 failing guard(s)" in out


def test_MUTATION_dropping_the_filled_arm_guard_goes_red(world, tmp_path):
    root = _fake_root(world["w"], "root_mut2", rec12=world["B"][:12])
    assert "NOARM" in _guards(_restart(world, root, world["D"], world["B"]))
    mut = _mutated(tmp_path, "fl_restart.sh", '[ -z "$GR" ] || bad NOARM', '[ -z "$GR" ] || : NOARM')
    assert "NOARM" not in _guards(_restart(world, root, world["D"], world["B"], script=mut))


# ------------------------------------------------------------------------------------------------------- prep / pinned split DRY
def _prep(world, root, rec, fl="fl1", extra=None):
    r = _run([_bash(), str(KIT / "prep_flrec.sh"), "DRY", rec, fl], env=_env(world, root, extra), timeout=900)
    return r.stdout + r.stderr


def test_prep_dry_guards(world):
    root = _fake_root(world["w"], "root_prep", rec12=world["B"][:12])
    out = _prep(world, root, world["B"])
    assert "ZZPREPFL-DRYENDZZ" in out and "0 failing guard(s)" in out, out
    out = _prep(world, root, world["D"])                                                # an unfilled doc at REC
    assert "ZZPREPFL-NOARMZZ" in out, out
    out = _prep(world, root, world["A"])                                                # the closure moved A..tip
    assert "ZZPREPFL-RECINPUTZZ" in out, out
    out = _prep(world, root, world["B"], fl="fl2")
    assert "ZZPREPFL-NOFILLEDZZ" in out and "ZZPREPFL-NOAPPROVALZZ" in out, out
    shutil.rmtree(root / "kit")
    assert "ZZPREPFL-NOROOTZZ" in _prep(world, root, world["B"])
    root = _fake_root(world["w"], "root_prep2", rec12=world["B"][:12])
    (root / f"rectree_{world['B'][:12]}" / "launch_tree").mkdir(parents=True)
    assert "ZZPREPFL-EXISTSZZ" in _prep(world, root, world["B"])


def test_prep_FDISK_fires_below_the_10_GB_floor_and_not_at_it(world):
    """the deliberate-regression arm of prep_flrec.sh's F: guard, independent of the host's own free space (MM 2026-12-08: R10-SCR's
    dev-box pinned half at 1c8da6a0 FAILED test_prep_dry_guards with the temp drive at 8 GB -- prep_flrec.sh called the real df and
    ignored the R9FL_DF hook that fl_restart.sh honours). The fake F: at 9 GB avail trips FDISK; at exactly 10 it does not."""
    root = _fake_root(world["w"], "root_prep_fdisk", rec12=world["B"][:12])
    out = _prep(world, root, world["B"], extra={"R9FL_TEST_F_FREE_GB": "9"})
    assert "ZZPREPFL-FDISKZZ" in out and "'9' GB free (< 10)" in out, out
    out = _prep(world, root, world["B"], extra={"R9FL_TEST_F_FREE_GB": "10"})
    assert "ZZPREPFL-FDISKZZ" not in out and "0 failing guard(s)" in out, out


def _split(world, root, c40, fl="fl1", mem="9000", extra=None):
    e = _env(world, root, dict({"R9FL_COMMIT_FREE_MB": mem, "R9_COMPLEMENT_W": (world["w"] / "cw").as_posix(), "R9_COMPLEMENT_SW": (world["w"] / "csw").as_posix(),
                                "R9_THOR_PYTEST_PATH": (world["w"] / "pyt").as_posix()}, **(extra or {})))
    (world["w"] / "pyt" / "pytest").mkdir(parents=True, exist_ok=True)
    (world["w"] / "pyt" / "pytest" / "__init__.py").write_text("", encoding="utf-8")
    r = _run([_bash(), str(KIT / "fl_pinned_split.sh"), "DRY", c40, fl], env=e, timeout=900)
    return r.stdout + r.stderr


def test_pinned_split_dry_guards_and_the_memgate(world):
    c = world["C"]
    root = _fake_root(world["w"], "root_split", rec12=world["B"][:12], c_e3=c)
    (root / "gate3" / "CHAIN_STATUS.txt").write_text("2026-12-05T00:00:00Z ZZ START commit %s tree x arms [K2DC02_fl1_filled]\n" % c[:12], encoding="utf-8")
    out = _split(world, root, c)
    assert "ZZFLPINNED-DRYENDZZ" in out and "0 failing guard(s)" in out, out
    out = _split(world, root, c, mem="4000")
    assert "ZZFLPINNED-MEMGATEZZ" in out and "1 failing guard(s)" in out, out
    out = _split(world, root, c, mem="5631")
    assert "ZZFLPINNED-MEMGATEZZ" in out, out
    out = _split(world, root, c, mem="5632")
    assert "ZZFLPINNED-MEMGATEZZ" not in out, out
    root2 = _fake_root(world["w"], "root_split2", rec12=world["B"][:12], c_e3=world["B"])       # the chain's tree is another commit and no chain started
    out = _split(world, root2, c)
    assert "ZZFLPINNED-NOTREEZZ" in out and "ZZFLPINNED-NOCHAINZZ" in out, out


# --------------------------------------------------------------------------------------------------------- the queue, end to end
def _queue_world(tmp, *, cap="10.5", filled=True, fl="fl1", stub_marker=True):
    rec = "b" * 40
    c12 = rec[:12]
    r3 = tmp / "r3"
    lt = r3 / f"rectree_{c12}" / "launch_tree"
    rd = lt / "stack" / "ops" / "runs.d"
    rd.mkdir(parents=True)
    (r3 / f"rectree_{c12}" / "launch_tree.commit").write_text(rec + "\n", encoding="utf-8")
    doc = _filled(fl) if filled else _tpl(fl)
    (rd / f"r9e3_K2DC02_{fl}_filled.argv.json").write_text(json.dumps(doc), encoding="utf-8")
    (rd / f"r9e3_K2DC02_{fl}_filled.pi_cost_approval.json").write_text('{\n "max_s_per_step": %s,\n "date": "x"\n}\n' % cap, encoding="utf-8")
    calls = tmp / "calls.txt"
    arm = f"K2DC02_{fl}_filled"
    stub = lt / "stack" / "ops" / "r9e1_bind.sh"
    stub.write_bytes(("#!/bin/bash\necho \"$@\" >> '%s'\nif [ \"$1\" = --dry-run ]; then echo ZZR9E1BIND-DRYOKZZ; exit 0; fi\necho ZZR9E1BIND-$1-%s-OKZZ\n" % (calls.as_posix(), arm)).encode())
    (r3 / "kit").mkdir()
    shutil.copy(KIT / "fl_argv_guard.py", r3 / "kit" / "fl_argv_guard.py")
    bindir = tmp / "bin"
    bindir.mkdir()
    (bindir / "flock").write_bytes(b"#!/bin/bash\nexit 0\n")
    e = dict(os.environ)
    e.update({"R9QFL_ROOT": r3.as_posix(), "R9QFL_LOCKF": (tmp / "lock").as_posix(), "R9QFL_PY": PY, "PATH": bindir.as_posix() + os.pathsep + os.environ["PATH"]})
    return rec, c12, r3, calls, e


def _queue(tmp, **kw):
    rec, c12, r3, calls, e = _queue_world(tmp, **{k: v for k, v in kw.items() if k != "dry"})
    if kw.get("dry"):
        e["R9QFL_DRY"] = "1"
    r = _run([_bash(), str(KIT / "r9_recqueue_fl.sh"), rec, kw.get("fl", "fl1")], env=e, timeout=300)
    st = r3 / "logs" / f"recqfl_{c12}_{kw.get('fl', 'fl1')}.status"
    return (st.read_text(encoding="utf-8") if st.exists() else ""), (calls.read_text(encoding="utf-8") if calls.exists() else ""), r


def test_queue_real_binds_map_banded_then_box_with_the_e3_prefix_and_ends_done(tmp_path):
    st, calls, r = _queue(tmp_path)
    assert "ZZRECFL-DONEZZ" in st and "K2DC02_fl1_filled-RECORDS-READY at " + "b" * 12 in st, (st, r.stderr)
    lines = [ln for ln in calls.splitlines() if ln]
    assert [ln.split()[0:3] for ln in lines] == [["--dry-run", "map-banded", "K2DC02_fl1_filled"], ["--dry-run", "box", "K2DC02_fl1_filled"],
                                                   ["map-banded", "K2DC02_fl1_filled", "--argv-prefix"], ["box", "K2DC02_fl1_filled", "--argv-prefix"]], lines
    assert all("--argv-prefix r9e3" in ln and f"--commit {'b' * 40}" in ln for ln in lines)


def test_queue_dry_runs_no_gpu_step(tmp_path):
    st, calls, _ = _queue(tmp_path, dry=True)
    assert "ZZRECFL-DRYONLYZZ" in st and "ZZRECFL-DONEZZ" not in st
    assert all(ln.startswith("--dry-run") for ln in calls.splitlines() if ln)


@pytest.mark.parametrize("kw,fail", [({"cap": "8.0"}, "NOCAP"), ({"filled": False}, "NOARM")])
def test_queue_refuses_a_bad_approval_or_an_unfilled_doc_before_any_bind(tmp_path, kw, fail):
    st, calls, _ = _queue(tmp_path, **kw)
    assert f"ZZRECFL-FAIL-{fail}ZZ" in st and calls == ""


def test_queue_skips_a_bind_already_ok_at_this_rec(tmp_path):
    rec, c12, r3, calls, e = _queue_world(tmp_path)
    (r3 / "logs").mkdir()
    (r3 / "logs" / f"recqfl_{c12}_fl1_mapb_K2DC02_fl1_filled.1.out").write_text("ZZR9E1BIND-map-banded-K2DC02_fl1_filled-OKZZ\n", encoding="utf-8")
    _run([_bash(), str(KIT / "r9_recqueue_fl.sh"), rec, "fl1"], env=e, timeout=300)
    st = (r3 / "logs" / f"recqfl_{c12}_fl1.status").read_text(encoding="utf-8")
    assert "OK already" in st and "ZZRECFL-DONEZZ" in st
    real = [ln for ln in calls.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("--dry-run")]
    assert [ln.split()[0] for ln in real] == ["box"], real


def test_queue_refuses_a_rectree_at_another_commit(tmp_path):
    rec, c12, r3, calls, e = _queue_world(tmp_path)
    (r3 / f"rectree_{c12}" / "launch_tree.commit").write_text("c" * 40 + "\n", encoding="utf-8")
    _run([_bash(), str(KIT / "r9_recqueue_fl.sh"), rec, "fl1"], env=e, timeout=300)
    assert "ZZRECFL-FAIL-TREEZZ" in (r3 / "logs" / f"recqfl_{c12}_fl1.status").read_text(encoding="utf-8")
