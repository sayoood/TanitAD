"""patch_dvkey.py -- run_dvkey.py: --early (do not wait for run_bs4_read.rc; the read has a name since 2026-12-14T04:10Z), a pid lock so that two copies never write the same record,
and a memory rule by own cap: start with cap + 6 GiB free, stop above the cap or below 6 GiB free; caps 3.5, 5.0, 7.0."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey/run_dvkey.py"
s = open(P, encoding="utf-8", newline="").read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)


rep("def replay(tag, kind, k, need, extra=()):", '''LOCK = "C:/Users/Admin/deepbank/sup/dvkey.lock"; CAPS = (3.5, 5.0, 7.0); CAP_I = [0]
import psutil  # noqa: E402
def take_lock():                                                                     # 2026-12-14: one copy at a time (the early copy and the supervisor's)
    while True:
        try:
            pid = int(open(LOCK).read().split()[0]); alive = any("run_dvkey.py" in c for c in psutil.Process(pid).cmdline())
        except (OSError, ValueError, IndexError, psutil.Error): alive = False
        if not alive: break
        say(f"another copy runs (pid {pid}), waiting"); time.sleep(300)
    open(LOCK, "w").write(str(os.getpid()))
def tree_gib(pid):
    n = 0
    try:
        p = psutil.Process(pid)
        for q in [p] + p.children(recursive=True):
            try: n += q.memory_info().private
            except psutil.Error: pass
    except psutil.Error: pass
    return n / 2**30
def capped(cmd, lg):                                                                  # start with cap + 6 GiB free; stop the own tree above the cap or below 6 GiB free
    cap = CAPS[CAP_I[0]]; G.wait_free(cap + KILL_GIB, 172800, 30); t0, peak, why = time.time(), 0.0, None
    with open(lg, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, cwd=T, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            peak, v = max(peak, tree_gib(p.pid)), free()
            why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {KILL_GIB}" if v < KILL_GIB else None
            if why: subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); break
            time.sleep(1.0)
        rc = p.wait()
    if why and why.startswith("own") and CAP_I[0] < len(CAPS) - 1: CAP_I[0] += 1
    say(f"  own peak {peak:.2f} GiB, {time.time() - t0:.0f} s, rc {rc}" + (f", stopped: {why}" if why else ""))
    return {"rc": rc, "killed": why}
def replay(tag, kind, k, need, extra=()):''')
rep('''        wait(need); say(f"{tag}: start, free {free():.1f} GiB"); lg = f"{D}/out/{tag}.att{att}.log"''', '''        say(f"{tag}: attempt {att}, free {free():.1f} GiB, own cap {CAPS[CAP_I[0]]}"); lg = f"{D}/out/{tag}.att{att}.log"''')
rep('''*(extra or ["--key"])], lg, T, need, KILL_GIB, 172800, env=env, log=lambda m: None); rc = r["rc"]''', '''*(extra or ["--key"])], lg); rc = r["rc"]''')
rep("r = G.run_guarded([PY,", "r = capped([PY,")
rep('if not replay("SMOKE_BS_s0"', 'take_lock()\nif not replay("SMOKE_BS_s0"')
rep("while not read_done(): time.sleep(120)", 'while "--early" not in sys.argv and not read_done(): time.sleep(120)')
open(P, "w", encoding="utf-8", newline="").write(s)
import ast
ast.parse(s); print("ok")
