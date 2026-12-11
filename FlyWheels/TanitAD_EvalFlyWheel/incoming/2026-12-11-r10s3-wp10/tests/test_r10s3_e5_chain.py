"""Tests for thor/r10s3_e5_chain.sh (fake runner, fake python wrapper, fake /proc, fake flock + nvidia-smi; Git bash, no real Python in the chain, no network).
Run whole file, one process:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=C:/Users/Admin/wp17/bt_<n> <this file>
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

BASH = r"C:\Program Files\Git\bin\bash.exe"
KIT = Path(__file__).resolve().parents[1]
CHAIN = KIT / "thor" / "r10s3_e5_chain.sh"

FAKE_RUNNER = r'''#!/bin/bash
# fake measure_r10_e5.py: --config --ckpt --out --n-windows --batch --seed --device --split
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2;; --ckpt) CK=$2;; --n-windows) N=$2;; --device) DV=$2;; esac; shift; done
echo "$OUT $CK" >> "$FAKE_CALLS"
[ -n "${FAKE_RUNNER_FAIL:-}" ] && { echo "ZZE5-REFUSE_NONFINITE fake"; exit 2; }
printf '{"schema": "r10-e5-v1", "n": %s, "ckpt": "%s", "device": "%s"}\n' "$N" "$(basename $CK)" "$DV" > "$OUT"
'''
FAKE_PY = '#!/bin/bash\nscript=$1; shift; exec bash "$script" "$@"\n'
FAKE_FLOCK = '#!/bin/bash\necho "flock $*" >> "$FAKE_CALLS"\nexit ${FAKE_FLOCK_RC:-0}\n'
FAKE_SMI = '#!/bin/bash\necho "smi" >> "$FAKE_CALLS"\n[ -n "${FAKE_SMI_PIDS:-}" ] && echo "$FAKE_SMI_PIDS"\nexit 0\n'


def put(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode())
    return p


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


class Rig:
    def __init__(self, root: Path):
        self.root = root
        self.tree = root / "tools"
        put(self.tree / "stack/scripts/measure_r10_e5.py", FAKE_RUNNER)
        put(self.tree / "TREE_COMMIT.txt", "c" * 40 + " fake\n")
        put(root / "py.sh", FAKE_PY)
        put(root / "bin" / "flock", FAKE_FLOCK)
        put(root / "bin" / "nvidia-smi", FAKE_SMI)
        self.calls = root / "calls.log"
        self.runs = root / "runs"
        self.models = []
        lines = []
        for arm, ck in (("arm-a", "ckpt_ema_1.pt"), ("arm-b", "model_ema.pt"), ("arm-c", "ckpt_ema_3.pt")):
            c = put(self.runs / arm / ck, f"weights-{arm}")
            g = put(self.runs / arm / "config.json", f'{{"arm":"{arm}"}}')
            self.models.append(f"{arm}|{c.as_posix()}|{g.as_posix()}")
            lines += [f"{md5(c.read_bytes())}  {c.as_posix()}", f"{md5(g.read_bytes())} *{g.as_posix()}"]
        put(root / "md5s.txt", "\n".join(lines) + "\n")
        self.proc = root / "proc"; self.proc.mkdir()
        self.out = root / "labels" / "r10_s3"; self.out.parent.mkdir()
        self.hier = self.out / "hier_aux_chain.status"

    def env(self, **kw):
        e = dict(os.environ)
        e.update(TOOLS_TREE=self.tree.as_posix(), PYTHON=(self.root / "py.sh").as_posix(), OUT_DIR=self.out.as_posix(), INPUT_MD5S=(self.root / "md5s.txt").as_posix(),
                 MODELS="\n".join(self.models), PROC_ROOT=self.proc.as_posix(), WAIT_SEC="1", WAIT_MAX_SEC="60", MIN_FREE_GB="0",
                 LOCK_FILE=(self.root / "gpu.lock").as_posix(), NVIDIA_SMI=(self.root / "bin" / "nvidia-smi").as_posix(), FAKE_CALLS=self.calls.as_posix(),
                 PATH=(self.root / "bin").as_posix() + os.pathsep + e["PATH"])
        e.update(kw)
        return e

    def hier_done(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.hier.write_text("2026-12-11T00:00:00Z r10s3_hier_aux_chain mode=RUN\n2026-12-11T01:00:00Z ZZHIERAUX-DONE aux_md5=a const_md5=b record=x\n")

    def start_trainer(self, pid="4242"):
        d = self.proc / pid; d.mkdir(exist_ok=True)
        (d / "cmdline").write_bytes(b"/venv/bin/python\0/x/stack/scripts/refc_v3_train.py\0--arm\0hier\0")

    def stop_trainer(self, pid="4242"):
        (self.proc / pid / "cmdline").unlink(); (self.proc / pid).rmdir()

    def run_chain(self, mode, chain=CHAIN, timeout=60, **kw):
        return subprocess.run([BASH, str(chain), mode], env=self.env(**kw), capture_output=True, text=True, encoding="utf-8", timeout=timeout)

    def popen(self, mode, chain=CHAIN, **kw):
        return subprocess.Popen([BASH, str(chain), mode], env=self.env(**kw), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def e5files(r):
    return sorted(p.name for p in (r.out / "e5").glob("*")) if (r.out / "e5").exists() else []


def test_dry_prints_every_command_and_writes_nothing(rig):
    p = rig.run_chain("DRY")
    assert p.returncode == 0, p.stdout + p.stderr
    for needle in ("DRY_CMD arm-a", "DRY_CMD arm-b", "DRY_CMD arm-c", "--n-windows 64", "--batch 8", "--device cuda", "--split val", "nice -n 10", "model_ema.pt",
                   "ZZE5-DRY-END", "DRY_NOW hieraux_done=no", "gpu.lock"):
        assert needle in p.stdout, needle
    assert not rig.out.exists() and rig.called() == [] and "ZZE5-DONE" not in p.stdout


def test_default_models_are_the_three_named_arms():
    src = CHAIN.read_text(encoding="utf-8")
    for needle in ("nt-a1x-cont-s0/ckpt_ema_21837.pt", "nt-a1-s0/model_ema.pt", "nt-r10wps-s0/ckpt_ema_21837.pt", "/home/nvidia/r8ns/nt/runs", "/home/nvidia/refcv7_post/thor_gpu.lock",
                   "refc_v3_train.py v8f_mini_train.py refcv8_train.py", "ZZHIERAUX-DONE"):
        assert needle in src, needle


@pytest.mark.parametrize("var", ["TOOLS_TREE", "PYTHON", "OUT_DIR", "INPUT_MD5S"])
def test_required_variables_have_no_default(rig, var):
    p = rig.run_chain("DRY", **{var: ""})
    assert p.returncode == 9 and f"ZZE5-REFUSE_missing_var_{var}" in p.stdout, p.stdout


def test_bad_mode_and_bad_numbers_refused(rig):
    assert "ZZE5-REFUSE_bad_mode" in rig.run_chain("GO").stdout
    assert "ZZE5-REFUSE_bad_number" in rig.run_chain("DRY", BATCH="1").stdout


def test_refuses_a_bad_md5_a_missing_input_and_an_unlisted_file(rig):
    ck = rig.runs / "arm-b" / "model_ema.pt"
    ck.write_bytes(b"tampered")
    p = rig.run_chain("DRY")
    assert p.returncode == 11 and "ZZE5-REFUSE_input_md5" in p.stdout and "model_ema.pt" in p.stdout
    ck.write_bytes(b"weights-arm-b")
    ck2 = rig.runs / "arm-a" / "ckpt_ema_1.pt"; ck2.unlink()
    assert "ZZE5-REFUSE_input_missing" in rig.run_chain("DRY").stdout
    put(ck2, "weights-arm-a")
    (rig.root / "md5s.txt").write_text("")
    assert "ZZE5-REFUSE_no_md5_list" in rig.run_chain("DRY").stdout
    (rig.root / "md5s.txt").write_text(f"{md5(b'x')}  /nowhere\n")
    assert "ZZE5-REFUSE_md5_not_listed" in rig.run_chain("DRY").stdout


def test_run_refuses_on_existing_output_without_overwriting(rig):
    rig.hier_done(); (rig.out / "e5").mkdir(); (rig.out / "e5" / "arm-b.json").write_text("old")
    p = rig.run_chain("RUN")
    assert "ZZE5-REFUSE_output_exists" in p.stdout and (rig.out / "e5" / "arm-b.json").read_text() == "old" and rig.called() == []


def test_run_full_chain_takes_the_lock_first_then_measures_each_model_and_records(rig):
    rig.hier_done()
    p = rig.run_chain("RUN")
    assert p.returncode == 0, p.stdout
    assert e5files(rig) == ["arm-a.json", "arm-a.log", "arm-b.json", "arm-b.log", "arm-c.json", "arm-c.log", "e5_record.json"]
    calls = rig.called()
    assert calls[0].startswith("flock -w 7200 9") and calls[1] == "smi" and len(calls) == 5      # lock, empty-GPU read, then the three runner calls
    assert [c.split()[1] for c in calls[2:]] == [f"{rig.runs.as_posix()}/{a}/{c}" for a, c in (("arm-a", "ckpt_ema_1.pt"), ("arm-b", "model_ema.pt"), ("arm-c", "ckpt_ema_3.pt"))]
    rec = json.loads((rig.out / "e5" / "e5_record.json").read_text())
    assert rec["tools_commit"] == "c" * 40 and [a["arm"] for a in rec["arms"]] == ["arm-a", "arm-b", "arm-c"] and rec["n_windows"] == 64
    for a in rec["arms"]:
        assert a["output"]["md5"] == md5(Path(a["output"]["path"]).read_bytes()) and a["ckpt"]["md5"] == md5(Path(a["ckpt"]["path"]).read_bytes()) and "--split val" in a["argv"]
    st = (rig.out / "e5_chain.status").read_text()
    assert st.rstrip().endswith(f"ZZE5-DONE models=3 record={rig.out.as_posix()}/e5/e5_record.json")
    assert "fail" not in st.lower() and "error" not in st.lower()
    assert rig.hier.read_text().count("ZZHIERAUX-DONE") == 1                      # only read, never written


def test_a_failing_measurement_stops_the_chain_with_a_named_refusal(rig):
    rig.hier_done()
    p = rig.run_chain("RUN", FAKE_RUNNER_FAIL="1")
    assert p.returncode == 14 and "ZZE5-REFUSE_measure_rc" in p.stdout and "ZZE5-DONE" not in p.stdout
    assert not (rig.out / "e5" / "e5_record.json").exists() and len(rig.called()) == 3      # lock, smi, ONE runner call: it did not go on to arm-b


def test_a_held_lock_and_a_busy_gpu_stop_the_chain_before_any_runner_call(rig):
    rig.hier_done()
    p = rig.run_chain("RUN", FAKE_FLOCK_RC="1")
    assert p.returncode == 13 and "ZZE5-REFUSE_lock_timeout" in p.stdout and all(c.startswith("flock") for c in rig.called())
    p = rig.run_chain("RUN", FAKE_SMI_PIDS="1234")
    assert p.returncode == 13 and "ZZE5-REFUSE_gpu_not_empty" in p.stdout and not (rig.out / "e5" / "arm-a.json").exists()


def _scenario_waits(rig, chain):
    """True iff the chain calls NOTHING while (a) hier_aux_chain.status holds no ZZHIERAUX-DONE, and (b) a trainer process runs; and proceeds once both clear."""
    rig.out.mkdir(parents=True, exist_ok=True)
    rig.hier.write_text("r10s3_hier_aux_chain mode=RUN\nZZHIERAUX-STEP wait_wp10_chain t=0s\n")
    proc = rig.popen("RUN", chain=chain)
    try:
        time.sleep(4)
        waited_hier = proc.poll() is None and rig.called() == []
        rig.hier_done(); rig.start_trainer()
        time.sleep(4)
        waited_tr = proc.poll() is None and rig.called() == []
        rig.stop_trainer()
        out, _ = proc.communicate(timeout=60)
        proceeded = proc.returncode == 0 and "ZZE5-DONE" in out and (rig.out / "e5" / "arm-c.json").exists()
        return waited_hier, waited_tr, proceeded
    finally:
        if proc.poll() is None:
            proc.kill(); proc.communicate()


def test_run_waits_for_the_hier_aux_chain_and_for_trainer_exit(rig):
    assert _scenario_waits(rig, CHAIN) == (True, True, True)


def test_wait_times_out_with_a_named_refusal(rig):
    p = rig.run_chain("RUN", WAIT_MAX_SEC="2")
    assert p.returncode == 12 and "ZZE5-REFUSE_wait_timeout" in p.stdout and rig.called() == []


def test_trainer_match_ignores_other_processes(rig):
    rig.hier_done()
    d = rig.proc / "77"; d.mkdir(); (d / "cmdline").write_bytes(b"/usr/bin/vim\0notes_refc_v3.txt\0")
    assert rig.run_chain("RUN").returncode == 0


def _mutant(tmp: Path, old: str, new: str) -> Path:
    src = CHAIN.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    m = tmp / "mutant_chain.sh"
    m.write_bytes(src.replace(old, new).encode("utf-8"))
    return m


def test_RED_wait_that_ignores_the_hier_aux_chain_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, 'if ! hieraux_done; then st "ZZE5-STEP wait_hier_aux_chain t=${t}s"', 'if false; then st "ZZE5-STEP wait_hier_aux_chain t=${t}s"')
    assert _scenario_waits(rig, m)[0] is False


def test_RED_wait_that_ignores_the_trainer_process_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, "elif pid=$(trainer_running); then", "elif false; then")
    assert _scenario_waits(rig, m)[1] is False


def test_RED_a_chain_that_skips_the_md5_guard_is_caught(rig, tmp_path):
    (rig.runs / "arm-a" / "ckpt_ema_1.pt").write_bytes(b"tampered")
    assert rig.run_chain("DRY").returncode == 11                                   # the real chain refuses
    m = _mutant(tmp_path, '[ "$got" = "$want" ] || refuse input_md5', '[ "$got" = "$got" ] || refuse input_md5')
    assert rig.run_chain("DRY", chain=m).returncode == 0                           # the mutant lets a tampered checkpoint through: the refusal test above goes red on it


def test_RED_a_chain_that_skips_the_lock_is_caught(rig, tmp_path):
    rig.hier_done()
    m = _mutant(tmp_path, 'flock -w "$LOCK_WAIT_SEC" 9 ||', 'true ||')
    p = rig.run_chain("RUN", chain=m)
    assert p.returncode == 0 and not any(c.startswith("flock") for c in rig.called())      # no lock call: the lock-order assertion of the full-chain test fails on this
