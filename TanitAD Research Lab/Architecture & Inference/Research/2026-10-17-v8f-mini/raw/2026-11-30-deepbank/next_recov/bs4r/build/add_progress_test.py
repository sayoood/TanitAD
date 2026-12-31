P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
assert "test_mm13_a_broken_replay_goes_on_only_while_it_adds_batches" not in s
nl = "\r\n" if "\r\n" in s else "\n"
new = '''

@pytest.mark.parametrize("adds, calls_s0, status", [([320, 1271], 2, "STOP_REPLAY BS4_s1"), ([320, 320], 2, "STOP_REPLAY BS4_s0"), ([0], 1, "STOP_REPLAY BS4_s0")])
def test_mm13_a_broken_replay_goes_on_only_while_it_adds_batches(tmp_path, monkeypatch, adds, calls_s0, status):
    """rc 120 (the log handle broke when F: dropped out, 2026-12-13 14:53Z): the record grew -> another try; it did not -> STOP_REPLAY.  adds = the windows in s0's record after each try; s1 never adds any"""
    runs, chain = tmp_path / "runs", tmp_path / "bs4_chain.rc"
    for a in ("BS4_s0", "BS4_s1"):
        (runs / a / "train").mkdir(parents=True)
        (runs / a / "ARM_DONE").write_text("x")
        (runs / a / "train" / "ckpt_last.pt").write_text("x")
        for form in RUN.FORM.values():
            d = tmp_path / "out" / f"I10{a.split('_s')[0]}_{form}_s{a[-1]}"
            d.mkdir(parents=True)
            (d / "T1_DONE").write_text("ok")
    chain.write_text("RC 0\\n")
    args = _seq_args(tmp_path, runs, chain)
    monkeypatch.setattr(RUN, "HERE", str(tmp_path))
    (tmp_path / "ARGV_DIFF.json").write_text(json.dumps({"all_pass": True, "n_runs": 12}))
    seen = {"s0": 0, "s1": 0}
    res = {"killed": None, "wall_s": 0.1, "min_free_gib": 99.0, "start_free_gib": 99.0, "waited_s": 0}

    def fake(cmd, logf, *a, **k):
        if "offset_replay_resume.py" not in " ".join(cmd):
            return dict(res, rc=0)
        recf = cmd[-1]
        k = "s0" if "BS4_s0" in recf else "s1"
        n = adds[seen[k]] if k == "s0" else 0
        seen[k] += 1
        if n:
            np.savez(recf, ci=np.zeros(n))
        return dict(res, rc=0 if n == 1271 else 120)
    monkeypatch.setattr(RUN.G, "run_guarded", fake)
    monkeypatch.setattr(RUN.G, "run_mem", lambda cmd, lf, cwd, floor, kill, wait, **k: (fake(cmd, lf), []))
    monkeypatch.setattr(RUN, "f_free_gib", lambda path=None: 50.0)
    rc = RUN.main(args)
    done = (tmp_path / "BS4.done").read_text()
    assert rc == 1 and status in done and seen["s0"] == calls_s0 and seen["s1"] == (1 if status.endswith("s1") else 0), (done, seen)
'''
s = s.rstrip("\r\n") + nl + new.replace("\n", nl)
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok", s.count("def test_"))
