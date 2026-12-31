"""r10s3_devbox_pinned.sh end to end against a tiny repo, a stub gate and a stub ssh: each refusal, the PASS path (evidence shipped, own temp gone), the FAIL path."""
import json, os, shutil, subprocess
from pathlib import Path

import pytest

SH = Path(__file__).resolve().parents[1] / "r10s3_devbox_pinned.sh"
BASH = shutil.which("bash") or "bash"
if os.name == "nt" and "system32" in BASH.lower():
    BASH = r"C:\Program Files\Git\bin\bash.exe"
GATE = '''import json, os, sys
a = sys.argv; g = lambda k: a[a.index(k) + 1]
sw = g("--suite-work"); c = g("--commit"); os.makedirs(sw + "/f" + c[:10] + "/x"); open(os.environ["TEMP"] + "/t", "w").write("t")
assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1" and os.environ["OPENBLAS_NUM_THREADS"] == "1" and "--cpu-only" in a
import time; time.sleep(float(os.environ.get("STUB_SLEEP", "0")))
o = g("--out-dir") + "/evidence"; os.makedirs(o); p = os.environ.get("STUB_PROFILE") or g("--profile")
json.dump({"status": os.environ.get("STUB_STATUS", "PASS"), "reasons": [], "binding": {"profile": p, "commit": c}}, open(o + "/G-SUITE-PINNED.json", "w"))
'''
SSH = '#!/usr/bin/env bash\nfor a in "$@"; do last="$a"; done\nexec bash -c "$last"\n'


def doc(arm, x):     # the real file's shape: a comment that names the markers even in a filled copy, then the argv list
    return json.dumps({"comment": "@@FILL markers are filled at launch by r10s3_prelaunch.sh; PENDING none; runs/nt-r10s3h-s0", "argv": ["--out", "/home/nvidia/r8ns/nt/runs/" + arm, "--x", x]})


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *a], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@pytest.fixture()
def rig(tmp_path):
    r = tmp_path / "mir"; (r / "stack/scripts").mkdir(parents=True); (r / "taniteval").mkdir()
    (r / "stack/scripts/launch_gate.py").write_text(GATE, encoding="utf-8"); (r / "taniteval/a.txt").write_text("a", encoding="utf-8"); (r / "other.txt").write_text("o", encoding="utf-8")
    git(r, "init", "-q"); git(r, "add", "-A"); git(r, "commit", "-q", "-m", "c")
    b = tmp_path / "bin"; b.mkdir(); (b / "ssh").write_text(SSH, encoding="utf-8", newline="\n"); os.chmod(b / "ssh", 0o755)
    for d in ("ntg", "tmp", "thor"): (tmp_path / d).mkdir()
    argv = tmp_path / "h.argv.json"; argv.write_text(doc("nt-r10s3h-s0", "1"), encoding="utf-8")
    return tmp_path, git(r, "rev-parse", "HEAD"), argv


def run(rig, arm="nt-r10s3h-s0", commit=None, argv=None, **env):
    t, c, a = rig; p = lambda x: str(x).replace("\\", "/"); e = {k: v for k, v in os.environ.items() if not k.startswith("R10S3DEV_")}
    thor = subprocess.run([BASH, "-c", 'cygpath -u "$0" 2>/dev/null || echo "$0"', p(t / "thor")], capture_output=True, text=True, encoding="utf-8").stdout.strip()
    import sys
    e.update(R10S3DEV_MIR=p(t / "mir"), R10S3DEV_PY=p(sys.executable), R10S3DEV_NTG=p(t / "ntg"), R10S3DEV_TMP=p(t / "tmp"), R10S3DEV_THOR_NT=thor, R10S3DEV_FAKE_COMMIT_GB="20",
             R10S3DEV_MIN_F_GB="0", R10S3DEV_MIN_C_GB="0", R10S3DEV_POLL_S="0", R10S3DEV_MAX_POLLS="3", STUBBIN=p(t / "bin")); e.update(env)
    r = subprocess.run([BASH, "-c", 'export PATH="$(cygpath -u "$STUBBIN" 2>/dev/null || echo "$STUBBIN"):$PATH"; exec bash "$0" "$@"', p(SH), commit or c, arm, p(argv or a)], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=120)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("arm,profile", [("nt-r10s3h-s0", "r10s3-h"), ("nt-r10s3f-s0", "r10s3-f")])
def test_PASS_ships_the_evidence_and_deletes_only_its_own_temp(rig, arm, profile):
    t, c, a = rig; a.write_text(a.read_text(encoding="utf-8").replace("nt-r10s3h-s0", arm), encoding="utf-8"); rc, out = run(rig, arm=arm)
    assert rc == 0 and "ZZR10S3DEV-SHIP-OK" in out, out
    n = f"devbox_evidence_{c[:12]}_{arm}"; e = json.loads((t / "thor" / n / "evidence/G-SUITE-PINNED.json").read_text(encoding="utf-8")); assert e["binding"] == {"profile": profile, "commit": c}
    assert (t / "ntg/ntev" / n).is_dir() and (t / f"ntg/ntlt_{c[:12]}/stack").is_dir() and not list((t / "ntg/gsw").iterdir()) and not list((t / "tmp").iterdir())
    rc, out = run(rig, arm=arm); assert rc == 3 and "exists" in out      # never overwrites a record


def test_REFUSALS_come_before_any_work(rig):
    t, c, a = rig; bad = t / "bad.json"
    bad.write_text(doc("nt-r10s3h-s0", "@@FILL:r10_str_labels@@"), encoding="utf-8"); other = t / "f.json"; other.write_text(doc("nt-r10s3f-s0", "1"), encoding="utf-8"); pend = t / "p.json"; pend.write_text(doc("nt-r10s3h-s0", "PENDING-x"), encoding="utf-8")
    junk = t / "j.json"; junk.write_text("not json", encoding="utf-8")
    for kw, want in ((dict(arm="nt-r10bev-s0"), "no S3 profile"), (dict(commit=c[:12]), "40 characters"), (dict(commit="0" * 40), "not in the mirror"), (dict(argv=t / "none.json"), "no argv"), (dict(argv=bad), "open fill"), (dict(argv=pend), "open fill"), (dict(argv=junk), "cannot read the argv"),
                     (dict(argv=other), "not this arm's argv"), (dict(R10S3DEV_MIN_F_GB="99999999"), "GB free under"), (dict(R10S3DEV_MIN_C_GB="99999999"), "GB free under")):
        rc, out = run(rig, **kw); assert rc == 3 and want in out, (kw, out)
        assert not (t / "ntg/ntev").exists() and not list((t / "thor").iterdir())
    (t / "ntg/gsw").mkdir(exist_ok=True); (t / "ntg/gsw/fother").mkdir(); rc, out = run(rig); assert rc == 3 and "not empty" in out and (t / "ntg/gsw/fother").is_dir()


def test_LOW_MEMORY_waits_then_refuses(rig):
    rc, out = run(rig, R10S3DEV_FAKE_COMMIT_GB="7"); assert rc == 4 and "WAIT-MEM" in out and "START" not in out
    rc, out = run(rig, R10S3DEV_FAKE_COMMIT_GB="8"); assert rc == 0, out


def test_GUARD_kills_only_this_run_and_ships_nothing(rig):
    t, c, _ = rig; rc, out = run(rig, R10S3DEV_GUARD_GB="9999", STUB_SLEEP="3")
    assert rc == 9 and "ZZR10S3DEV-GUARD-KILLED" in out and "SHIP" not in out, out
    assert not list((t / "thor").iterdir()) and not (t / "ntg/ntev" / f"devbox_evidence_{c[:12]}_nt-r10s3h-s0/evidence").exists()


@pytest.mark.parametrize("env,want", [(dict(STUB_STATUS="FAIL"), "ZZR10S3DEV-FAIL FAIL"), (dict(STUB_PROFILE="r10bev"), "WRONG-BINDING")])
def test_a_FAIL_or_a_foreign_record_is_never_shipped(rig, env, want):
    t, c, _ = rig; rc, out = run(rig, **env); assert rc == 6 and want in out, out
    assert not list((t / "thor").iterdir()) and list((t / "ntg/gsw").iterdir()) and list((t / "tmp").iterdir())      # kept for diagnosis
