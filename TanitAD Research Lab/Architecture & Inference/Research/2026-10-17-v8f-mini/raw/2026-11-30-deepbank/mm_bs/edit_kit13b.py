K = "F:/TanitAD-scratch/rollhist/deepbank/kit13/"
p = K + "run_bs_chain.py"; s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
a = 'gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},' + nl + '                 check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE")'
assert s.count(a) == 1
s = s.replace(a, a.replace('"0.05"},', '"0.05"}, oom_logs=(f"{L3}/runs/{arm}/train.log",), before_retry=lambda arm=arm: set_aside_dead_train(arm),'))
open(p, "w", encoding="utf-8", newline="").write(s)
t = K + "test_bs_gate.py"; s = open(t, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
add = '''

# ------------------------------------------------------------------------------------------------ MM 2026-12-12, kit13: three chain fixes found in the B-s run
def test_mm13_tail_green_reads_this_attempt_only(tmp_path):
    CH = _load("run_bs_chain_mm13a", CHAIN_PATH)
    log = tmp_path / "x.log"
    log.write_text("1 failed, 50 passed in 3 s\\n", encoding="utf-8")
    start = log.stat().st_size
    with open(log, "a", encoding="utf-8") as f:
        f.write("51 passed in 3 s\\n")
    assert CH.tail_green(str(log))() is not None, "without a start the older FAILED line must still be read"
    CH._S0[str(log)] = start
    assert CH.tail_green(str(log))() is None
    CH._S0[str(log)] = log.stat().st_size
    assert CH.tail_green(str(log))() is not None, "an attempt that wrote nothing is not green"


def test_mm13_a_dead_train_folder_is_set_aside_only_when_it_is_empty_of_results(tmp_path):
    CH = _load("run_bs_chain_mm13b", CHAIN_PATH)
    CH.L3 = str(tmp_path).replace("\\\\", "/")
    d = tmp_path / "runs" / "BS4_s0" / "train"
    assert CH.set_aside_dead_train("BS4_s0") is None                                  # nothing there: nothing to do
    d.mkdir(parents=True); (d / "argv.json").write_text("{}")
    assert CH.set_aside_dead_train("BS4_s0") is None and not d.exists()
    left = [p.name for p in (tmp_path / "runs" / "BS4_s0").iterdir()]
    assert len(left) == 1 and left[0].startswith("train_oom_")
    d.mkdir(); (d / "ckpt_last.pt").write_bytes(b"x")
    assert CH.set_aside_dead_train("BS4_s0") and d.exists(), "a folder with a checkpoint was moved"
    (d / "ckpt_last.pt").unlink(); (d / "train_log.jsonl").write_text("{}\\n")
    assert CH.set_aside_dead_train("BS4_s0") and d.exists(), "a folder with log lines was moved"


def test_mm13_a_memory_error_in_the_trainers_own_log_is_retried(tmp_path, monkeypatch):
    CH = _load("run_bs_chain_mm13c", CHAIN_PATH)
    CH.DONE, CH.OOM_COOLDOWN_S = str(tmp_path), 0
    monkeypatch.setattr(CH, "wait_commit", lambda *a, **k: None)
    tl, sl, calls = tmp_path / "train.log", tmp_path / "step.log", []

    class R:
        def __init__(self, rc): self.returncode = rc

    def run(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            tl.write_text("Traceback\\nMemoryError\\n"); return R(1)
        return R(0)
    monkeypatch.setattr(CH.subprocess, "run", run)
    CH.step("t", ["x"], str(sl), 0, oom_logs=(str(tl),), before_retry=lambda: None)
    assert len(calls) == 2
    calls.clear(); (tmp_path / "t.done").unlink(); tl.unlink()
    try:
        CH.step("t", ["x"], str(sl), 0, oom_logs=(str(tl),), before_retry=lambda: "holds a checkpoint")
        raise AssertionError("a refused set-aside must stop the chain")
    except CH.StepFail as e:
        assert "holds a checkpoint" in str(e) and len(calls) == 1
'''
open(t, "w", encoding="utf-8", newline="").write(s.rstrip() + nl + add.replace("\n", nl))
