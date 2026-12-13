P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
assert "test_mm13_resumed_replay" not in s
nl = "\r\n" if "\r\n" in s else "\n"
new = '''

# ------------------------------------------------------------------ 2026-12-13: the replay keeps the batches a stopped run finished (offset_replay_resume.py; the bitwise proof is build/resume_proof.py)
def _resume_tool():
    import importlib.util as iu
    sp = iu.spec_from_file_location("offset_replay_resume", os.path.dirname(HERE) + "/offset_replay_resume.py")
    m = iu.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def _toy_record(tmp_path, n, ckpt="C:/x/ckpt.pt", keyed=None, bad=0):
    av = str(tmp_path / "argv.txt")
    open(av, "w").write("py\\nbuild.py\\nrun\\n--ckpt\\nC:/x/ckpt.pt\\n")
    rec = str(tmp_path / "REC.npz")
    np.savez(rec, ci=np.arange(n) // 9, t0=np.arange(n) % 9, own=np.zeros((n, 31, 4)), logged=np.zeros((n, 31, 4)), gt=np.zeros((n, 30, 2)), dpos=np.arange(n) * 1.0, dpsi_deg=np.zeros(n), dv=np.zeros(n), argv_txt=av, ckpt=ckpt, build="b")
    part = str(tmp_path / "REC_part_key.npz")
    if keyed is not None:
        np.savez(part, n_bad=bad, calls_after_batch=np.arange(keyed // 32) + 1, **{k: np.arange(keyed) * 1.0 for k in ("k_ci", "k_t0", "k_dv", "k_own_v", "k_dv_hat", "k_base_err", "k_base_err_next")})
    return av, rec, part


def test_mm13_resumed_replay_keeps_whole_batches_of_the_same_run_only(tmp_path):
    T = _resume_tool()
    av, rec, part = _toy_record(tmp_path, 100)
    rows, kr, n = T.load_rows(rec, av)
    assert n == 96 and kr is None and len(rows["dpos"]) == 96 and rows["dpos"][-1] == 95.0
    assert T.load_rows(str(tmp_path / "none.npz"), av)[2] == 0
    assert T.load_rows(rec, av, part)[2] == 0                                           # a record without its keyed rows starts over
    av, rec, part = _toy_record(tmp_path, 100, keyed=64)
    rows, kr, n = T.load_rows(rec, av, part)
    assert n == 64 and len(kr["k_dv"]) == 64 and len(kr["calls_after_batch"]) == 2 and len(rows["own"]) == 64
    av, rec, part = _toy_record(tmp_path, 100, keyed=64, bad=1)
    with pytest.raises(SystemExit, match="REFUSED"):
        T.load_rows(rec, av, part)
    av, rec, _ = _toy_record(tmp_path, 100, ckpt="C:/other.pt")
    with pytest.raises(SystemExit, match="REFUSED"):
        T.load_rows(rec, av)


def test_mm13_resumed_replay_drops_exactly_the_finished_windows():
    T = _resume_tool()
    wins = [(1, 5, 0, 0), (1, 9, 0, 0), (2, 5, 0, 0)]

    def mod():
        return type("D", (), {"eval_grid_windows": staticmethod(lambda g, J: list(wins))})
    d = mod()
    T.skip_windows(d, {"ci": [1, 1], "t0": [5, 9]}, 2, say=lambda *a, **k: None)
    assert d.eval_grid_windows("g", {}) == wins[2:]
    d = mod()
    T.skip_windows(d, None, 0, say=lambda *a, **k: None)
    assert d.eval_grid_windows("g", {}) == wins
    for rows, n in (({"ci": [1, 1], "t0": [9, 5]}, 2), ({"ci": [1, 1, 2], "t0": [5, 9, 5]}, 3)):
        d = mod()
        T.skip_windows(d, rows, n, say=lambda *a, **k: None)
        with pytest.raises(SystemExit, match="REFUSED"):
            d.eval_grid_windows("g", {})


def test_mm13_driver_replays_resume_and_memory_stops_do_not_end_the_sequence_after_six():
    src = open(HERE + "/run_bs4_read.py", encoding="utf-8").read()
    i = src.index("def replays(arms):")
    body = src[i:src.index("# ---- 0. P0", i)]
    assert body.count('[PY, "-I", NR + "/offset_replay_resume.py"') == 1 and '"/offset_replay.py"' not in body
    assert "tries=MEM_TRIES, cool_s=MEM_COOL_S" in src and RUN.MEM_TRIES == 40 and RUN.MEM_COOL_S == 120
    dv = open(os.path.dirname(HERE) + "/dvkey/run_dvkey.py", encoding="utf-8").read()
    assert '[H + "/offset_replay_resume.py"]' in dv and '["--key"]' in dv
'''
s = s.rstrip("\r\n") + nl + new.replace("\n", nl)
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok", s.count("def test_"))
