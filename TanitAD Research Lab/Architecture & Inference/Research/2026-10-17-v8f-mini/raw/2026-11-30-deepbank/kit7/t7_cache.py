#!/usr/bin/env python3
"""t7_cache.py sK -- write the recov_v1 label cache of bank sK through tree_recov's own trainer load path (v8f_mini_train.load_dagger_bank: the labeller + write_label_cache),
with T7_sK's argv, on CPU (CUDA hidden with -1; --device cpu; --out a scratch dir), never in the GPU lock. Then load a SECOND time (a fresh process) and require the
"read ... the labeller did not run" path with the same sha256. Records kit7/CACHE_sK.json and the done file C:/Users/Admin/deepbank/done_t7/cache_sK.done.
The parent waits for free commit (two readings 60 s apart) before each attempt and retries after a host MemoryError / own memory-guard exit (at most 6 times, 600 s apart).
The child never edits a file of the tree: it wraps v8f_mini_train.load_dagger_bank in process, lets the original run, records the bank, and stops the trainer right after it.
usage: t7_cache.py sK [--tree F:/TanitAD-scratch/rollhist/recov/tree_recov] [--need-gib 6.0]"""
import argparse, ctypes, hashlib, json, os, subprocess, sys, threading, time

sys.dont_write_bytecode = True
KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
R = "C:/Users/Admin/deepbank"
DONE = R + "/done_t7"
WORK = R + "/t7_cache_work"
TREE_DEFAULT = "F:/TanitAD-scratch/rollhist/recov/tree_recov"
GUARD_GIB = 0.25         # the child exits (rc 75) when the box's free commit stays below this for GUARD_N readings 5 s apart (a transient dip of the shared box must not kill hours of labelling)
GUARD_N = 4
OOM_RETRIES, OOM_COOLDOWN_S = 6, 600
LOW_COMMIT_GIB = 1.0     # MM 2026-12-04: a failed attempt during which the box's free commit fell below this is treated as a memory failure and retried


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def wait_commit(name, need, max_s=24 * 3600):
    t0, prev = time.time(), False
    while True:
        fc = free_commit_gib()
        if fc >= need and prev:
            say(f"{name}: free commit {fc:.1f} GiB (need {need}) after {time.time() - t0:.0f} s of waiting")
            return
        prev = fc >= need
        if time.time() - t0 > max_s:
            say(f"ZZ T7 CACHE FAIL ZZ {name}: free commit {fc:.1f} GiB < {need} for {max_s} s")
            sys.exit(3)
        time.sleep(60)


def host_oom(log_path, start=0):
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            tail = f.read().decode("utf-8", errors="replace")[-8000:]
    except OSError:
        return False
    lines = [ln.strip() for ln in tail.splitlines()]
    host = any(ln == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln for ln in lines)
    return host and not any("CUDA out of memory" in ln for ln in lines)


def t7_argv(seed, workdir):
    toks = json.load(open(f"C:/Users/Admin/lever3/runs/T7_s{seed}/argv.json"))["argv"]
    toks = list(toks)
    toks[toks.index("--device") + 1] = "cpu"
    toks[toks.index("--out") + 1] = workdir
    return toks


# ------------------------------------------------------------------------------------------------ child
class _Stop(BaseException):
    pass


def child(seed, tree, mode, out_json):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for p in (tree + "/stack", tree + "/stack/scripts", tree):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    import psutil
    peak = {"private_gib": 0.0, "min_free_commit_gib": 1e9}
    stop = threading.Event()

    low = [0]

    def watch():
        me = psutil.Process()
        while not stop.is_set():
            try:
                peak["private_gib"] = max(peak["private_gib"], getattr(me.memory_info(), "private", me.memory_info().rss) / 2**30)
            except Exception:
                pass
            fc = free_commit_gib()
            peak["min_free_commit_gib"] = min(peak["min_free_commit_gib"], fc)
            low[0] = low[0] + 1 if fc < GUARD_GIB else 0
            if low[0] >= GUARD_N:
                print(f"MEMORY-GUARD: free commit {fc:.2f} GiB < {GUARD_GIB} for {GUARD_N} readings: this job yields (exit 75)", flush=True)
                os._exit(75)
            stop.wait(5)
    threading.Thread(target=watch, daemon=True).start()
    import v8f_mini_train as T
    from tanitad.data import v8f_dagger as DG
    from tanitad.data import v8f_recovery as DR
    assert os.path.realpath(T.__file__).replace("\\", "/").startswith(os.path.realpath(tree).replace("\\", "/") + "/stack/"), T.__file__
    rec = {}
    orig = T.load_dagger_bank

    def wrapped(a, J, wins, clips, info, store=None):
        t0 = time.time()
        bank, ctl = orig(a, J, wins, clips, info, store)
        rec.update(bank=bank, ctl=ctl, wall_s=round(time.time() - t0, 1), label_cache_arg=a.dagger_label_cache, label=a.dagger_label)
        raise _Stop()
    T.load_dagger_bank = wrapped
    workdir = f"{WORK}/s{seed}_{mode}"
    os.makedirs(workdir, exist_ok=True)
    argv = t7_argv(seed, workdir)
    try:
        T.main(argv)
    except _Stop:
        pass
    except SystemExit as e:
        print("TRAINER EXIT BEFORE/AROUND THE LOAD:", str(e.code)[:1500], flush=True)
        raise
    stop.set()
    if "bank" not in rec:
        print("ZZ no bank was loaded", flush=True)
        sys.exit(1)
    bank, ctl = rec["bank"], rec["ctl"]
    sl = ctl["speed_label"]
    a = bank.a
    tick = np.asarray(a["tick"]) if "tick" in a else np.zeros(bank.n, np.int8)
    reason = np.asarray(bank.reason)
    has = bank.rl["has"]
    ok = reason == DG.OK
    elig = bank.eligible_mask
    per_tick = {}
    for tk in sorted(int(x) for x in np.unique(tick)):
        m = tick == tk
        n = int(m.sum())
        per_tick[str(tk)] = {"n_records": n, "n_ok_before": int((m & ok).sum()), "n_labelled": int((m & has).sum()), "n_labelled_on_ok": int((m & has & ok).sum()),
                             "n_labelled_off_route": int((m & has & ~ok).sum()), "n_eligible_after": int((m & elig).sum()),
                             "kept_before": round(float((m & ok).sum()) / n, 4), "kept_after": round(float((m & elig).sum()) / n, 4),
                             "labels_per_record": round(float((m & has).sum()) / n, 4)}
    out = {"seed": seed, "mode": mode, "label": rec["label"], "cache_path": rec["label_cache_arg"], "cache_sha256": sl["label_cache"]["sha256"], "cache_read": sl["label_cache"]["read"],
           "cache_bytes": os.path.getsize(rec["label_cache_arg"]), "n_records": int(bank.n), "n_eligible": sl["n_eligible"], "n_eligible_after": sl["n_eligible_after"],
           "n_labelled": sl["n_labelled"], "n_emitted": sl["n_emitted"], "status_counts": sl["status_counts"], "census": sl["census"], "per_tick": per_tick,
           "header": sl["label_cache"]["header"], "load_wall_s": rec["wall_s"], "labeller_wall_s": sl["wall_s"], "peak_private_gib": round(peak["private_gib"], 2),
           "min_free_commit_gib_seen": round(peak["min_free_commit_gib"], 2), "tree": tree,
           "labeller_sha256": DG.sha256_file(DR.__file__), "dagger_sha256": DG.sha256_file(DG.__file__), "trainer_sha256": DG.sha256_file(T.__file__)}
    json.dump(out, open(out_json, "w"), indent=1)
    print("T7-CACHE-CHILD", mode, "sha", out["cache_sha256"][:16], "read", out["cache_read"], "eligible", out["n_eligible"], "->", out["n_eligible_after"], flush=True)


# ------------------------------------------------------------------------------------------------ parent
def run_child(seed, tree, mode, log_path, need):
    out_json = f"{WORK}/s{seed}_{mode}.json"
    if os.path.isfile(out_json):
        os.remove(out_json)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1", HF_HUB_DISABLE_XET="1")
    for attempt in range(OOM_RETRIES + 1):
        wait_commit(f"cache_s{seed}_{mode}", need)
        say(f"cache s{seed} {mode}: start" + (f" (retry {attempt})" if attempt else ""))
        start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        # MM 2026-12-04: also sample the box's free commit during the attempt. On 12-03 both caches' second attempts died at the commit limit
        # without a MemoryError line (s0: ZZDVB-REFUSEDZZ ... SystemError readinto; s1: rc 3221225477, an access violation), so host_oom() missed them.
        low = {"min": 1e9}
        stop = threading.Event()

        def _sample():
            while not stop.is_set():
                low["min"] = min(low["min"], free_commit_gib())
                stop.wait(2.0)
        th = threading.Thread(target=_sample, daemon=True)
        th.start()
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u", KIT7 + "/t7_cache.py", "--child", mode, f"s{seed}", "--tree", tree], env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        stop.set()
        th.join(5)
        starved = low["min"] < LOW_COMMIT_GIB
        if rc != 0 and (rc == 75 or host_oom(log_path, start) or starved) and attempt < OOM_RETRIES:
            say(f"cache s{seed} {mode}: rc {rc}, memory (min free commit {low['min']:.2f} GiB); retry after {OOM_COOLDOWN_S} s")
            time.sleep(OOM_COOLDOWN_S)
            continue
        break
    if rc != 0 or not os.path.isfile(out_json):
        say(f"ZZ T7 CACHE FAIL ZZ s{seed} {mode} rc={rc} (log {log_path})")
        sys.exit(1)
    return json.load(open(out_json))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed")
    ap.add_argument("--child", default=None)
    ap.add_argument("--tree", default=TREE_DEFAULT)
    ap.add_argument("--need-gib", type=float, default=6.0)
    a = ap.parse_args()
    if a.child:                                    # internal: t7_cache.py --child MODE sK
        mode = a.child
        seed = int(a.seed.lstrip("s"))
        return child(seed, a.tree, mode, f"{WORK}/s{seed}_{mode}.json")
    seed = int(a.seed.lstrip("s"))
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(DONE, exist_ok=True)
    if os.path.isfile(f"{DONE}/cache_s{seed}.done"):
        say("cache done already")
        return 0
    log = f"{WORK}/s{seed}.log"
    first = run_child(seed, a.tree, "write", log, a.need_gib)
    second = run_child(seed, a.tree, "reread", log, a.need_gib)
    txt = open(log, encoding="utf-8", errors="replace").read()
    probs = []
    if first["cache_read"] is not False:
        probs.append(f"the first load reports read={first['cache_read']}: the cache already existed, so the labeller did not write it in this run (remove nothing; inspect)")
    if second["cache_read"] is not True or "the labeller did not run" not in txt:
        probs.append("the second load did not take the cache-read path")
    if second["cache_sha256"] != first["cache_sha256"]:
        probs.append(f"cache sha256 differs between the loads: {first['cache_sha256']} vs {second['cache_sha256']}")
    if not (first["n_eligible_after"] > first["n_eligible"]):
        probs.append("eligibility did not widen")
    sha_disk = hashlib.sha256(open(first["cache_path"], "rb").read()).hexdigest() if os.path.getsize(first["cache_path"]) < 8 * 2**30 else None
    if sha_disk != first["cache_sha256"]:
        probs.append("the file's sha256 on disk differs from the recorded one")
    rec = {"first_load": first, "second_load": second, "second_took_read_path": second["cache_read"] is True and "the labeller did not run" in txt, "problems": probs,
           "pass": not probs, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(rec, open(f"{KIT7}/CACHE_s{seed}.json", "w"), indent=1)
    if probs:
        say(f"ZZ T7 CACHE FAIL ZZ s{seed}: {probs}")
        return 1
    open(f"{DONE}/cache_s{seed}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + first["cache_sha256"] + "\n")
    say(f"ZZ T7 CACHE DONE ZZ s{seed} sha256 {first['cache_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
