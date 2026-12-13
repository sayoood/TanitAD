"""MM 2026-12-13: the arm runners' own guards, exercised on a fake Thor root (the kit's copy with `R=` pointed at a temp dir). Before this file, deleting the go check, the finished-run check or
either comparator check of thor_r10_nt.sh left every test green (MM mutations). Each guard: absent input -> its named refusal; full state -> that refusal is NOT printed."""
import os
import shutil
import subprocess

import pytest

from conftest import BASH, THOR

STEP = 21837
GUARDS = ("ZZREFUSE_no_go_ack", "ZZREFUSE_run_not_done", "ZZREFUSE_run_not_final", "ZZREFUSE_missing_zerograd", "ZZREFUSE_missing_metrics", "ZZREFUSE_missing_ckpt", "ZZREFUSE_a1xc_read_not_done",
          "ZZREFUSE_step_not_the_control_step")


@pytest.fixture
def fake(tmp_path):
    root, kit = tmp_path / "r8ns", tmp_path / "kit"
    shutil.copytree(THOR, kit, ignore=shutil.ignore_patterns("__pycache__", "trees"))
    p = kit / "x2x3" / "x2x3_env.sh"
    s = p.read_bytes()
    assert s.count(b"R=/home/nvidia/r8ns; C=$R/code") == 1
    p.write_bytes(s.replace(b"R=/home/nvidia/r8ns; C=$R/code", b"R=" + root.as_posix().encode() + b"; C=$R/code"))
    nt = root / "nt"
    for run in ("nt-r10bev-s0", "nt-a1x-cont-s0"):
        d = nt / "runs" / run
        d.mkdir(parents=True)
        (d / "summary.json").write_text('{"done": true, "final_step": 24956}', encoding="utf-8")
        for f in ("metrics.jsonl", "zerograd_gate.json", "config.json", f"ckpt_ema_{STEP}.pt"):
            (d / f).write_text("{}\n", encoding="utf-8")
    for arm in ("R10BEV", "A1XC"):
        (nt / f"AMENDMENT_ACK_THOR_{arm}.txt").write_text("go (test)\n", encoding="utf-8")
    m = nt / "thor_read" / "a1xc"
    m.mkdir(parents=True)
    (m / "THOR_MARKERS.txt").write_text(f"ZZNT_ALL_DONE chosen={STEP} backend=thor\n", encoding="utf-8")
    (tmp_path / "proc").mkdir()
    return tmp_path


def go(fake, script, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("THOR_QUEUE_DRY", "R10_ADMIT_STOPPED", "NTD_OVERRIDE")}
    env.update(THOR_KIT=(fake / "kit").as_posix(), PROC_ROOT=(fake / "proc").as_posix())
    return subprocess.run([BASH, (fake / "kit" / script).as_posix(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)


def named(out):
    return {g for g in GUARDS if f"DRY_WOULD_REFUSE {g} " in out}


def test_the_full_state_trips_none_of_these_guards(fake):
    r = go(fake, "thor_r10_nt.sh", "r10bev", "--dry")
    assert "ZZDRY_END" in r.stdout and named(r.stdout) == set(), named(r.stdout)


RUN = "r8ns/nt/runs/nt-r10bev-s0/"
BREAK = [
    ("ZZREFUSE_run_not_done", RUN + "summary.json", '{"done": false, "final_step": 24956}'),
    ("ZZREFUSE_run_not_final", RUN + "summary.json", '{"done": true, "final_step": 21837}'),
    ("ZZREFUSE_missing_zerograd", RUN + "zerograd_gate.json", None),
    ("ZZREFUSE_missing_metrics", RUN + "metrics.jsonl", None),
    ("ZZREFUSE_missing_ckpt", RUN + f"ckpt_ema_{STEP}.pt", None),
    ("ZZREFUSE_a1xc_read_not_done", "r8ns/nt/thor_read/a1xc/THOR_MARKERS.txt", None),
    ("ZZREFUSE_a1xc_read_not_done", "r8ns/nt/thor_read/a1xc/THOR_MARKERS.txt", "ZZROLLED_xc_FULL\n"),
    ("ZZREFUSE_step_not_the_control_step", "r8ns/nt/thor_read/a1xc/THOR_MARKERS.txt", "ZZNT_ALL_DONE chosen=18717 backend=thor\n"),
]


@pytest.mark.parametrize("marker,rel,text", BREAK)
def test_RED_each_broken_input_is_refused_by_its_own_name(fake, marker, rel, text):
    p = fake / rel
    p.unlink() if text is None else p.write_text(text, encoding="utf-8")
    r = go(fake, "thor_r10_nt.sh", "r10bev", "--dry")
    assert named(r.stdout) == {marker}, (named(r.stdout), r.stdout[-600:])


@pytest.mark.parametrize("script,args,ack", [("thor_r10_nt.sh", ("r10bev",), "R10BEV"), ("thor_r10_nt.sh", ("r10wps",), "R10WPS"), ("thor_a1xc_nt.sh", (), "A1XC")])
def test_RED_a_LIVE_run_without_the_go_stops_at_the_go_before_anything_else(fake, script, args, ack):
    """Live, not dry: the launcher's preflight repeats the go check for the FULL roll only, so the runner's own check is what keeps the 20-token SMOKE off navtest."""
    p = fake / "r8ns" / "nt" / f"AMENDMENT_ACK_THOR_{ack}.txt"
    if p.exists():
        p.unlink()
    r = go(fake, script, *args)
    refusals = [x.split()[0] for x in r.stdout.splitlines() if x.startswith("ZZREFUSE_")]
    assert refusals == ["ZZREFUSE_no_go_ack"] and r.returncode == 10, (refusals, r.returncode, r.stdout[-400:])
    assert not (fake / "r8ns" / "nt" / "thor_read" / args[0] if args else fake / "r8ns" / "nt" / "thor_read" / "a1xc" / "navtest").exists()


def test_an_empty_go_file_is_not_a_go(fake):
    (fake / "r8ns" / "nt" / "AMENDMENT_ACK_THOR_R10BEV.txt").write_text("", encoding="utf-8")
    r = go(fake, "thor_r10_nt.sh", "r10bev")
    assert "ZZREFUSE_no_go_ack" in r.stdout and r.returncode == 10
