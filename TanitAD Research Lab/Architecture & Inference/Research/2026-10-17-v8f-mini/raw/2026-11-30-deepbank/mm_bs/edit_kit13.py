"""edit_kit13.py -- MM edits on kit13 after mk_kit13.py: weight tests for BS4, and three chain fixes found in the B-s run (stale appended log, the trainer's own log in the memory retry, own chain.out)."""
K = "F:/TanitAD-scratch/rollhist/deepbank/kit13/"
def ed(f, pairs):
    s = open(K + f, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    for a, b in pairs:
        a, b = a.replace("\n", nl), b.replace("\n", nl)
        assert s.count(a) == 1, (f, s.count(a), a[:90])
        s = s.replace(a, b)
    open(K + f, "w", encoding="utf-8", newline="").write(s)
ed("test_bs_gate.py", [
    ('for wv in ("0.0", "-1.0", "nan", "0.5", "1", "2.0"):', 'for wv in ("0.0", "-1.0", "nan", "0.5", "1.0", "4", "2.0"):                  # 1.0 = B-s\'s own weight under the BS4 name'),
    ('"w_other": setf(t, "--w-along-sup", "0.5"),', '"w_other": setf(t, "--w-along-sup", "0.5"), "w_is_bs": setf(t, "--w-along-sup", "1.0"),'),
    ('bad = ar.along_sup_problems(summ, str(log), 1.0, "swap")', 'bad = ar.along_sup_problems(summ, str(log), 4.0, "swap")')])
ed("run_bs_chain.cmd", [(r"deepbank\bs_chain.out", r"deepbank\bs4_chain.out")])
ed("run_bs_chain.py", [
    ('_T0 = {}   # step name', '_S0 = {}   # log path -> its size when the (last) attempt started: a check reads this attempt\'s bytes only (B-s attempt 1 read an older FAILED line)\n_T0 = {}   # step name'),
    ('def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,)):',
     'def set_aside_dead_train(arm):\n'
     '    """Before a memory retry of a training step: an attempt that died before its first log line left runs/ARM/train behind, and bs_arm_run.py refuses to write into it. Moved aside (never deleted),\n'
     '    and only when it holds no checkpoint and no log line; otherwise a problem string (the chain then stops for the MM)."""\n'
     '    d = f"{L3}/runs/{arm}/train"\n'
     '    if not os.path.isdir(d):\n'
     '        return None\n'
     '    lg = d + "/train_log.jsonl"\n'
     '    if any(f.endswith(".pt") for f in os.listdir(d)) or (os.path.isfile(lg) and os.path.getsize(lg) > 0):\n'
     '        return f"{d} holds a checkpoint or log lines: not moved, no automatic retry"\n'
     '    os.replace(d, f"{d}_oom_{time.strftime(\'%Y%m%dT%H%M%SZ\', time.gmtime())}")\n'
     '    return None\n\n\n'
     'def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,), oom_logs=(), before_retry=None):'),
    ('        _T0[name] = time.time()\n', '        _T0[name], _S0[log_path] = time.time(), start\n        oom_at = {p: (os.path.getsize(p) if os.path.isfile(p) else 0) for p in oom_logs}\n'),
    ('        if rc != 0 and host_oom(log_path, start) and attempt < OOM_RETRIES:\n',
     '        oom = host_oom(log_path, start) or any(host_oom(p, n if os.path.isfile(p) and os.path.getsize(p) >= n else 0) for p, n in oom_at.items())      # the trainer\'s traceback is in its own log\n'
     '        if rc != 0 and oom and attempt < OOM_RETRIES:\n'
     '            stop = before_retry() if before_retry else None\n'
     '            if stop:\n'
     '                raise StepFail(f"{name} rc={rc} host MemoryError; {stop}")\n'),
    ('        t = open(log, encoding="utf-8", errors="replace").read()[-600:]\n', '        with open(log, "rb") as f:\n            f.seek(_S0.get(log, 0))\n            t = f.read().decode("utf-8", errors="replace")[-600:]\n'),
])
