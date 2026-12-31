"""The refcv7 supervisor honours the gated argv's ``--stop-at-step K`` (refcv10 S3, WP12), CPU only.

An S3 arm's gated argv carries ``--steps 10`` (the LR schedule) AND ``--stop-at-step 6``. The trainer leaves after step 6, writes
its own ``summary.json`` (with ``r10_stop``) and exits. Before WP12 the supervisor judged completion by ``--steps``: the run read as
unfinished, was relaunched, the trainer REFUSED ("nothing to do"), and after ``MAX_RELAUNCH`` the supervisor exited 4 with no
done-marker and no zero-gradient gate. Under test: the REAL ``stack/ops/sup_refcv7.sh`` (bash) against a fake launch gate, a fake
trainer and a fake zero-gradient gate.

* a stop run finalises after ONE launch: gate run, done-marker with ``final_step`` = K, ``stop_at_step``, the trainer's ``r10_stop``;
* RED arm: the tip's completion test (target = ``--steps``) makes that test fail;
* a stop run whose metrics stop short of K is relaunched exactly as before;
* OFF identity: with no ``--stop-at-step`` the done-marker keys and the log lines equal the TIP's script
  (``_data/sup_refcv7_tip_9c699263.sh``, the script at commit 9c699263).
Skipped, not failed, when bash is unusable.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / "ops" / "sup_refcv7.sh"
TIP = Path(__file__).resolve().parent / "_data" / "sup_refcv7_tip_9c699263.sh"
ARM = "stoptest"
STEPS = 10
STOP = 6
R10_STOP = {"schema": "r10-s3-run-v1", "stopped_at_step": STOP, "steps": STEPS,
            "lr_schedule_reads": "--steps (unchanged)", "complete": False}


def _find_bash():
    for p in (os.environ.get("TANITAD_TEST_BASH"), r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")):
        if p and os.path.isfile(p) and "system32" not in p.replace("\\", "/").lower():
            try:
                r = subprocess.run([p, "-c", "command -v tee date grep sleep nohup >/dev/null && echo ok"],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            except Exception:
                continue
            if r.returncode == 0 and "ok" in r.stdout:
                return p
    return None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no usable bash on this box")


def _posix(p) -> str:
    return Path(p).as_posix()


def _lf(dst: Path, text: str) -> Path:
    dst.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    return dst


def _src(p: Path) -> str:
    return p.read_bytes().decode("utf-8").replace("\r\n", "\n")


FAKE_LAUNCH_GATE = '''\
import json, os, runpy, sys
def arg(flag):
    a = sys.argv
    return a[a.index(flag) + 1] if flag in a else None
out = arg("--json")
if out:
    with open(out, "w") as f:
        json.dump({"verdict": "MATCH", "reasons": []}, f)
if sys.argv[1] == "exec":
    argv = json.load(open(arg("--argv-file")))
    argv = argv["argv"] if isinstance(argv, dict) else argv
    sys.argv = [os.environ["FAKE_TRAINER"]] + argv
    runpy.run_path(os.environ["FAKE_TRAINER"], run_name="__main__")
sys.exit(0)
'''

# The zero-gradient gate: a verdict from FAKE_ZG (PASS | FAIL) with the checkpoint's step read from ckpt.pt (the fake trainer writes it).
FAKE_ZG = '''\
import json, os, sys
a = sys.argv
ckpt = a[a.index("--ckpt") + 1]
jout = a[a.index("--json-out") + 1]
step = int(open(ckpt).read().strip())
v = os.environ.get("FAKE_ZG", "PASS")
json.dump({"gate": "zerograd_gate", "verdict": v, "gate_version": "fake", "optimizer": {"ckpt_step": step, "n_registered": 3, "n_trained": 3 if v == "PASS" else 2},
           "offenders": [] if v == "PASS" else [{"names": ["x"], "case": "never", "numel_lo": 1, "numel_hi": 1}], "controls": []}, open(jout, "w"))
print("VERDICT " + v)
sys.exit(0 if v == "PASS" else 1)
'''

# Launch counter; the trainer obeys StopPlan: a resume with start_step >= stop REFUSES (exit 1, "nothing to do"). ckpt.pt holds the step.
# FAKE_SHORT_FIRST=1: the first launch dies at step 4 (< stop) and the resume finishes. FAKE_STOP_SUMMARY=0: no r10_stop in summary.json.
FAKE_TRAINER = '''\
import json, os, sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
steps = int(a[a.index("--steps") + 1])
stop = int(a[a.index("--stop-at-step") + 1]) if "--stop-at-step" in a else None
with open(os.environ["FAKE_LAUNCH_LOG"], "a") as f:
    f.write("launch\\n")
os.makedirs(out, exist_ok=True)
ck = os.path.join(out, "ckpt.pt")
start = int(open(ck).read().strip()) if os.path.exists(ck) else 0
end = stop if stop is not None else steps
if stop is not None and start >= stop:
    print("[r10_s3] --stop-at-step %d REFUSED: the run starts at step %d, nothing to do" % (stop, start))
    sys.exit(1)
if os.environ.get("FAKE_SHORT_FIRST") == "1" and start == 0:
    end = 4
with open(os.path.join(out, "metrics.jsonl"), "a") as f:
    for s in range(start + 1, end + 1):
        f.write(json.dumps({"step": s, "loss": 1.0 / s}) + "\\n")
open(ck, "w").write(str(end))
if end >= (stop if stop is not None else steps):
    summ = {"done": True, "step": end, "arm": "x", "seed": 1, "wallclock_s": 1.0}
    if stop is not None and os.environ.get("FAKE_STOP_SUMMARY", "1") == "1":
        summ["r10_stop"] = {"schema": "r10-s3-run-v1", "stopped_at_step": end, "steps": steps,
                            "lr_schedule_reads": "--steps (unchanged)", "complete": False}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"))
sys.exit(0)
'''


class Rig:
    def __init__(self, tmp: Path, stop=STOP, zg="on", extra_argv=()):
        self.tmp = tmp
        self.code = tmp / "code"
        (self.code / "stack" / "scripts").mkdir(parents=True)
        (self.code / "stack" / "scripts" / "launch_gate.py").write_text(FAKE_LAUNCH_GATE)
        (self.code / "stack" / "scripts" / "zerograd_gate.py").write_text(FAKE_ZG)
        self.out = tmp / "out"
        self.runs = tmp / "runs.d"
        self.runs.mkdir()
        self.trainer = tmp / "fake_trainer.py"
        self.trainer.write_text(FAKE_TRAINER)
        self.launch_log = tmp / "launches.log"
        (tmp / "tok.json").write_text("{}")
        argv = ["--out", _posix(self.out), "--steps", str(STEPS), "--arm", "x"]
        if stop is not None:
            argv += ["--stop-at-step", str(stop)]
        (tmp / "argv.json").write_text(json.dumps({"argv": argv + list(extra_argv)}))
        (self.runs / ("%s.env" % ARM)).write_text(
            "CODE='%s'\nPYTHON='%s'\nGATE_TOKEN='%s'\nGATE_ARGV_FILE='%s'\nPOLL_S=1\nMAX_RELAUNCH=3\nZEROGRAD_GATE=%s\n"
            % (_posix(self.code), _posix(sys.executable), _posix(tmp / "tok.json"), _posix(tmp / "argv.json"), zg))
        stub = tmp / "stubbin"
        stub.mkdir()
        if shutil.which("flock") is None:
            f = stub / "flock"
            f.write_bytes(b"#!/bin/sh\nexit 0\n")
            f.chmod(f.stat().st_mode | stat.S_IEXEC)
        s = stub / "sleep"                              # the supervisor's 30 s relaunch pause is not under test
        s.write_bytes(b"#!/bin/sh\nexec /usr/bin/sleep 0.2\n")
        s.chmod(s.stat().st_mode | stat.S_IEXEC)
        self.stub = stub
        self.script = _lf(tmp / "sup.sh", _src(SUP))

    @property
    def launches(self) -> int:
        return len(self.launch_log.read_text().split()) if self.launch_log.exists() else 0

    def marker(self, name):
        p = self.out / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    @property
    def suplog(self) -> str:
        p = self.out / ("sup_%s.log" % ARM)
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""

    def run(self, script=None, **env):
        e = dict(os.environ)
        e.update(FAKE_TRAINER=_posix(self.trainer), FAKE_LAUNCH_LOG=_posix(self.launch_log),
                 PATH=str(self.stub) + os.pathsep + e.get("PATH", ""))
        e.update({k: str(v) for k, v in env.items()})
        r = subprocess.run([BASH, _posix(script or self.script), ARM, _posix(self.runs)], env=e,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        self.last = r
        return r.returncode


def _mutant(tmp: Path, old: str, new: str) -> Path:
    text = _src(SUP)
    assert text.count(old) == 1, "the line moved (%d hits): update this test with it: %r" % (text.count(old), old)
    return _lf(tmp / "sup_mutant.sh", text.replace(old, new))


def _tip_script(tmp: Path) -> Path:
    return _lf(tmp / "sup_tip.sh", _src(TIP))


def _finalised_in_one_launch(r: Rig, rc: int) -> bool:
    m = r.marker("summary.json")
    return (rc == 0 and r.launches == 1 and m is not None and m.get("final_step") == STOP and m.get("stop_at_step") == STOP
            and m.get("r10_stop") == {**R10_STOP} and m["zerograd_gate"]["status"] == "PASS")


# ------------------------------------------------------------------ A / B: a stop run finalises after one launch
def test_stop_run_finalises_after_one_launch_with_the_stop_recorded_and_r10_stop_carried(tmp_path):
    r = Rig(tmp_path)
    rc = r.run()
    assert _finalised_in_one_launch(r, rc), (rc, r.launches, r.marker("summary.json"), r.suplog)
    m = r.marker("summary.json")
    assert m["done"] is True and m["steps_requested"] == STEPS and m["arm"] == ARM
    zg = r.marker("zerograd_summary.json")
    assert zg["status"] == "PASS" and zg["ckpt_step"] == STOP and zg["ckpt_step_is_final"] is True and zg["stop_at_step"] == STOP
    assert zg["steps_requested"] == STEPS and r.marker("ZEROGRAD_FAIL.json") is None
    assert "ARTIFACT CHECK PASSED" in r.suplog and "relaunching" not in r.suplog and "below the requested" not in r.suplog
    assert ">= %d." % STOP in r.suplog


def test_stop_run_without_a_trainer_r10_stop_still_finalises_and_carries_nothing(tmp_path):
    r = Rig(tmp_path)
    assert r.run(FAKE_STOP_SUMMARY=0) == 0
    m = r.marker("summary.json")
    assert m["stop_at_step"] == STOP and "r10_stop" not in m and m["final_step"] == STOP and r.launches == 1


def test_stop_run_with_no_trainer_summary_at_all_is_not_an_error(tmp_path):
    r = Rig(tmp_path)
    (r.out).mkdir(parents=True)
    (r.out / "metrics.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in range(1, STOP + 1)))
    (r.out / "ckpt.pt").write_text(str(STOP))
    assert r.run() == 0 and r.launches == 0                              # already complete: gated, marker written, no launch
    m = r.marker("summary.json")
    assert m["stop_at_step"] == STOP and "r10_stop" not in m and m["final_step"] == STOP


def test_zerograd_fail_on_a_stop_run_records_stop_at_step(tmp_path):
    r = Rig(tmp_path)
    rc = r.run(FAKE_ZG="FAIL")
    assert rc == 6 and r.launches == 1 and r.marker("ZEROGRAD_FAIL.json")["stop_at_step"] == STOP
    assert r.marker("ZEROGRAD_FAIL.json")["final_step"] == STOP and r.marker("zerograd_summary.json")["stop_at_step"] == STOP
    assert r.marker("summary.json")["done"] is True and "stop_at_step" not in r.marker("summary.json")   # the trainer's own, untouched


def test_a_stop_run_whose_metrics_stop_short_is_relaunched_as_before(tmp_path):
    r = Rig(tmp_path)
    rc = r.run(FAKE_SHORT_FIRST=1)
    assert rc == 0 and r.launches == 2, (rc, r.launches, r.suplog)
    assert "ARTIFACT CHECK FAILED: metrics.jsonl reaches 4, wanted >= %d." % STOP in r.suplog
    m = r.marker("summary.json")
    assert m["final_step"] == STOP and m["stop_at_step"] == STOP and m["r10_stop"]["stopped_at_step"] == STOP


def test_a_stop_run_one_step_short_is_not_complete(tmp_path):
    """Target is >= K, not >= K-1: the trainer always logs step K itself."""
    r = Rig(tmp_path)
    r.out.mkdir(parents=True)
    (r.out / "metrics.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in range(1, STOP)))   # up to K-1
    (r.out / "ckpt.pt").write_text(str(STOP - 1))
    assert r.run() == 0 and r.launches == 1 and r.marker("summary.json")["final_step"] == STOP


def test_stop_equal_to_steps_is_the_trainers_no_stop_and_the_supervisor_agrees(tmp_path):
    r = Rig(tmp_path, stop=STEPS)
    assert r.run() == 0 and r.launches == 1
    m = r.marker("summary.json")
    assert "stop_at_step" not in m and m["final_step"] == STEPS


@pytest.mark.parametrize("bad", ["abc", "0", "-3", str(STEPS + 1), "1.5"])
def test_a_bad_stop_step_refuses_before_any_launch(tmp_path, bad):
    r = Rig(tmp_path, stop=bad)
    assert r.run() == 5 and r.launches == 0 and "REFUSED" in r.last.stdout and r.marker("summary.json") is None


# ------------------------------------------------------------------ RED arm: the tip's completion test
def test_RED_the_tips_completion_target_steps_leaves_a_finished_stop_run_unfinalised(tmp_path):
    m = _mutant(tmp_path, "if sys.argv[3]:                      # --stop-at-step K: the trainer's last row is step K itself",
                "if False:")
    r = Rig(tmp_path)
    rc = r.run(script=m)
    assert rc == 4 and r.marker("summary.json").get("final_step") is None and "r10_stop" in r.marker("summary.json")
    assert r.launches > 1 and not _finalised_in_one_launch(r, rc)         # relaunched, refused by the trainer, no gate, no marker
    assert r.marker("zerograd_summary.json") is None


def test_RED_without_the_r10_stop_carry_the_marker_loses_the_trainers_record(tmp_path):
    m = _mutant(tmp_path, '            extra["r10_stop"] = r10', "            pass")
    r = Rig(tmp_path)
    assert r.run(script=m) == 0 and "r10_stop" not in r.marker("summary.json")


def test_RED_without_the_target_in_the_gate_a_stop_checkpoint_reads_as_not_final(tmp_path):
    m = _mutant(tmp_path, "int(ckstep) >= int(target)", "int(ckstep) >= int(steps)")
    r = Rig(tmp_path)
    assert r.run(script=m) == 0 and r.marker("zerograd_summary.json")["ckpt_step_is_final"] is False


# ------------------------------------------------------------------ C: OFF identity against the tip's script
def _norm(text: str, tmp: Path) -> list:
    t = text.replace(_posix(tmp), "<T>").replace(str(tmp), "<T>")
    t = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", "<TS>", t)
    t = re.sub(r"pid \d+", "pid <N>", t)
    return [ln for ln in t.splitlines()]


def _off_run(tmp: Path, script_of, **env):
    tmp.mkdir()
    r = Rig(tmp, stop=None)
    # no stop in the argv: the fake trainer runs the whole schedule
    rc = r.run(script=script_of(tmp), **env)
    return r, rc


@pytest.mark.parametrize("zg", ["PASS", "FAIL"])
def test_OFF_identity_no_stop_flag_is_byte_identical_to_the_tip(tmp_path, zg):
    a, rca = _off_run(tmp_path / "new", lambda t: _lf(t / "sup.sh", _src(SUP)), FAKE_ZG=zg)
    b, rcb = _off_run(tmp_path / "tip", _tip_script, FAKE_ZG=zg)
    assert rca == rcb and (rca == 0 if zg == "PASS" else rca == 6), (rca, rcb)
    assert a.launches == b.launches == 1
    names = ("summary.json", "zerograd_summary.json", "ZEROGRAD_FAIL.json")
    for n in names:
        ma, mb = a.marker(n), b.marker(n)
        assert (ma is None) == (mb is None), n
        if ma is not None:
            ma.pop("written_utc", None), mb.pop("written_utc", None)
            assert list(ma) == list(mb), (n, list(ma), list(mb))           # same keys, same ORDER
            assert _norm(json.dumps(ma, indent=2), a.tmp) == _norm(json.dumps(mb, indent=2), b.tmp), n
    assert "stop_at_step" not in json.dumps([a.marker(n) for n in names]) and "r10_stop" not in json.dumps(a.marker("summary.json"))
    la, lb = _norm(a.suplog, a.tmp), _norm(b.suplog, b.tmp)
    assert la == lb, "\n".join(x for x in la + ["---"] + lb)


def test_OFF_a_no_stop_run_short_of_steps_minus_one_is_still_relaunched(tmp_path):
    r = Rig(tmp_path, stop=None)
    r.out.mkdir(parents=True)
    (r.out / "metrics.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in range(1, STEPS - 1)))   # up to STEPS-2
    (r.out / "ckpt.pt").write_text(str(STEPS - 2))
    assert r.run() == 0 and r.launches == 1
    assert "stop_at_step" not in r.marker("summary.json") and r.marker("summary.json")["final_step"] == STEPS
