"""MM 2026-12-13: thor_start_reads.sh fires the read queue once, and only after R10-BEV has properly finished. Fake root, fake /proc, stub queue."""
import os
import shutil
import subprocess
import threading
import time

import pytest

from conftest import BASH, THOR

DONE = '{"done": true, "final_step": 24956, "zerograd_gate": {"verdict": "PASS"}}'
TRAIN = ["/venv/bin/python", "/x/stack/scripts/refc_v3_train.py", "--arm", "hier"]


@pytest.fixture
def w(tmp_path):
    nt, kit = tmp_path / "nt", tmp_path / "nt" / "r10read_kit"
    kit.mkdir(parents=True)
    for f in ("thor_queue.sh", "thor_start_reads.sh"):
        shutil.copy(os.path.join(THOR, f), kit / f)
    run = nt / "runs" / "nt-r10bev-s0"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(DONE, encoding="utf-8")
    (run / "zerograd_gate.json").write_text('{"verdict": "PASS"}', encoding="utf-8")
    for a in ("A1XC", "R10BEV", "R10WPS"):
        (nt / f"AMENDMENT_ACK_THOR_{a}.txt").write_text("go (test)\n", encoding="utf-8")
    (kit / "stub_queue.sh").write_text('echo fired >> "$NTD_OVERRIDE/fired"\nmkdir -p "$NTD_OVERRIDE/thor_read/a1xc"\necho "ZZNT_ALL_DONE chosen=21837" > "$NTD_OVERRIDE/thor_read/a1xc/THOR_MARKERS.txt"\n'
                                       'echo "ZZREFUSE_disk_lt15G"\n', encoding="utf-8", newline="\n")
    (tmp_path / "proc").mkdir()
    sums(tmp_path)
    return tmp_path


def sums(w):
    subprocess.run([BASH, "-c", 'cd "$1" && sha256sum *.sh > "$2"', "x", (w / "nt/r10read_kit").as_posix(), (w / "sums").as_posix()], check=True)


def proc(w, pid, argv):
    d = w / "proc" / str(pid)
    d.mkdir()
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")


def go(w, mode="RUN", max_s="2"):
    env = dict(os.environ, NTD_OVERRIDE=(w / "nt").as_posix(), PROC_ROOT=(w / "proc").as_posix(), KIT_SUMS=(w / "sums").as_posix(), READS_STATUS=(w / "status").as_posix(), READS_POLL_S="1",
               READS_MAX_S=max_s, READS_QUEUE=(w / "nt/r10read_kit/stub_queue.sh").as_posix())
    env.pop("THOR_KIT", None)
    r = subprocess.run([BASH, (w / "nt/r10read_kit/thor_start_reads.sh").as_posix(), mode], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    return r, (w / "nt" / "fired").exists()


def test_a_finished_run_fires_once_and_reports(w):
    r, fired = go(w)
    assert fired and "ZZREADS-FIRE" in r.stdout and "ZZREADS-RESULT a1xc ZZNT_ALL_DONE" in r.stdout and "ZZREADS-RESULT r10bev NOT_DONE" in r.stdout, r.stdout + r.stderr
    assert "ZZREADS-END ZZREFUSE_disk_lt15G" in r.stdout
    r2, _ = go(w)
    assert "ZZREADS-REFUSE_already_fired" in r2.stdout and (w / "nt/fired").read_text(encoding="utf-8").count("fired") == 1


def test_RED_a_running_trainer_blocks_even_with_a_done_summary(w):
    proc(w, 4242, TRAIN)
    r, fired = go(w)
    assert not fired and "ZZREADS-WAIT TRAINING 4242:refc_v3_train.py" in r.stdout and "ZZREADS-REFUSE_timeout" in r.stdout


@pytest.mark.parametrize("text", ['{"done": false, "final_step": 24956, "zerograd_gate": {}}', '{"done": true, "final_step": 21837, "zerograd_gate": {}}', '{"done": true, "final_step": 24956}', None])
def test_RED_an_unfinished_or_ungated_run_is_waited_for(w, text):
    p = w / "nt/runs/nt-r10bev-s0/summary.json"
    p.unlink() if text is None else p.write_text(text, encoding="utf-8")
    r, fired = go(w)
    assert not fired and "ZZREADS-WAIT BEV_DEAD_UNFINISHED" in r.stdout and "ZZREADS-REFUSE_timeout" in r.stdout


def test_RED_no_zerograd_record_file(w):
    (w / "nt/runs/nt-r10bev-s0/zerograd_gate.json").unlink()
    r, fired = go(w)
    assert not fired and "BEV_DEAD_UNFINISHED" in r.stdout


def test_RED_a_zerograd_fail_stops(w):
    (w / "nt/runs/nt-r10bev-s0/ZEROGRAD_FAIL.json").write_text("{}", encoding="utf-8")
    r, fired = go(w)
    assert not fired and "ZZREADS-REFUSE_zerograd_fail" in r.stdout


def test_RED_a_changed_kit_stops(w):
    with open(w / "nt/r10read_kit/thor_queue.sh", "a", encoding="utf-8", newline="\n") as f:
        f.write("# edit\n")
    r, fired = go(w)
    assert not fired and "ZZREADS-REFUSE_kit_changed" in r.stdout and "ZZREADS-ARMED" not in r.stdout


@pytest.mark.parametrize("a", ["A1XC", "R10BEV", "R10WPS"])
def test_RED_an_empty_go_file_stops(w, a):
    (w / f"nt/AMENDMENT_ACK_THOR_{a}.txt").write_text("", encoding="utf-8")
    r, fired = go(w)
    assert not fired and f"ZZREADS-REFUSE_no_go_file AMENDMENT_ACK_THOR_{a}.txt" in r.stdout and "ZZREADS-ARMED" not in r.stdout


def test_dry_fires_nothing(w):
    r, fired = go(w, "DRY")
    assert not fired and "DRY trainer=none finished=yes kit=ok go=ok" in r.stdout and not (w / "nt/thor_read").exists()


@pytest.mark.parametrize("what,marker", [("kit", "ZZREADS-REFUSE_kit_changed"), ("go", "ZZREADS-REFUSE_no_go_file"), ("nothing", "ZZREADS-FIRE")])
def test_RED_a_change_during_the_wait_is_caught_at_the_fire(w, what, marker):
    """The checks at arming are repeated at the fire, ~30 h later."""
    p = w / "nt/runs/nt-r10bev-s0/summary.json"
    p.unlink()

    def later():
        while not (w / "status").exists() or "ZZREADS-WAIT" not in (w / "status").read_text(encoding="utf-8"):
            time.sleep(0.1)
        if what == "kit":
            with open(w / "nt/r10read_kit/stub_queue.sh", "a", encoding="utf-8", newline="\n") as f:
                f.write("# edit\n")
        if what == "go":
            (w / "nt/AMENDMENT_ACK_THOR_R10BEV.txt").write_text("", encoding="utf-8")
        p.write_text(DONE, encoding="utf-8")

    t = threading.Thread(target=later)
    t.start()
    r, fired = go(w, max_s="60")
    t.join()
    assert marker in r.stdout and fired == (what == "nothing"), r.stdout
