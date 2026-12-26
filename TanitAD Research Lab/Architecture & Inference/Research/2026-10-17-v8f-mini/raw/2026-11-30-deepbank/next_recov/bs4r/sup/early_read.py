"""early_read.py -- run the B-s block check, the family engine and the pre-registered read of BS4 before the head fit of BS4_s1 (a BESIDE read that never blocks the name; it needs 14.5 GiB free).
The scripts and the environment are the driver's own; the driver (run_bs4_read.py) runs the same three steps again after the head fit, and the two results are then compared.
Memory rule (agreed with the REFe session): a step starts only with its own CAP + 6 GiB free, its tree is stopped when it uses more than CAP, and when free commit falls below 6 GiB.
The caps grow 3.0 -> 5.0 -> 8.0 GiB if a step needs more.  Never beside a head fit of mine."""
import json, os, shutil, subprocess, sys, time
import psutil
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7")
import r7_gate as G  # noqa: E402

H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r"; S = "C:/Users/Admin/deepbank/sup"; E = S + "/early"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KEEP, CAPS = 6.0, (3.0, 5.0, 8.0)
os.makedirs(E, exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TMP=H + "/tmp", TEMP=H + "/tmp")


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def tree_gib(pid):
    try:
        p = psutil.Process(pid); n = 0
        for q in [p] + p.children(recursive=True):
            try:
                n += q.memory_info().private
            except psutil.Error:
                pass
        return n / 2**30
    except psutil.Error:
        return 0.0


def fit_running():
    for q in psutil.process_iter(["cmdline"]):
        if any("bs4r/headfit.py" in (c or "") for c in (q.info["cmdline"] or [])):
            return True
    return False


def step(tag, args):
    peaks = []
    for cap in CAPS:
        for att in range(60):
            G.wait_free(cap + KEEP, 172800, 30)
            if fit_running():
                say(f"{tag}: a head fit of mine is running, waiting"); time.sleep(60); continue
            say(f"{tag}: start, free {G.free_gib():.1f} GiB, own cap {cap}")
            t0, peak, lo, why = time.time(), 0.0, 1e9, None
            with open(f"{E}/{tag}.log", "a", encoding="utf-8") as fh:
                p = subprocess.Popen([PY, "-I", H + "/bs4_read.py" if args[0] == "read" else H + "/bs4_engine.py", *args[1:]], cwd=H, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    peak, v = max(peak, tree_gib(p.pid)), G.free_gib(); lo = min(lo, v)
                    why = f"own {peak:.1f} GiB > cap {cap}" if peak > cap else f"free {v:.1f} GiB < {KEEP}" if v < KEEP else None
                    if why:
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); break
                    time.sleep(1.0)
                rc = p.wait()
            peaks.append(round(peak, 2))
            say(f"{tag}: rc {rc} wall {time.time() - t0:.0f} s, own peak {peak:.2f} GiB, lowest free {lo:.1f} GiB" + (f", STOPPED: {why}" if why else ""))
            if why and why.startswith("own"):
                break
            if why:
                time.sleep(120); continue
            return rc, max(peaks)
    return None, max(peaks)


def main():
    out = {}
    rc, pk = step("bs_block_check", ["read", "--bs-check-only"]); out["bs_block_check"] = [rc, pk]
    rc, pk = step("engine", ["engine"]); out["engine"] = [rc, pk]
    rc, pk = step("read", ["read"]); out["read"] = [rc, pk]
    for n in ("BS_BLOCK_CHECK.json", "BESIDE_FAMILIES.json", "RESULT_BS4.json"):
        if os.path.isfile(f"{H}/{n}"):
            shutil.copy2(f"{H}/{n}", f"{E}/{n}")
    json.dump(out, open(E + "/early.json", "w", encoding="utf-8"), indent=1)
    say("EARLY END " + json.dumps(out))
    return 0 if out["read"][0] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
