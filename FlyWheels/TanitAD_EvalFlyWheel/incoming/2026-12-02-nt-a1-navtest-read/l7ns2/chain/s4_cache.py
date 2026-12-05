"""S4: NAVSIM metric cache for the 5,000 bank tokens (navtrain_cache_score.py, UNCHANGED vendored tool; W3's wrapper from the F:-archive copy code/w3_ef).
Sequential worker (the tool's only mode), measured ~3.1 s/token. Gates: C: >= 10 GB, available RAM >= 3.5 GB, free commit >= 6 GB before each attempt.

MM 2026-12-04, run 3 (the reason this file changed twice):
 * run 1 (one full-sample `cache` call per attempt, 1,000-token chunks): all 5 attempts died on the tool's own RAM guard (system available 1.8-1.95 GB < its 2 GB
   hard floor) while S5's GPU dump and other sessions' jobs held RAM; 1,576 pickles survived (the devkit skips cached tokens, force_feature_computation false).
 * run 2 (250-token chunks, 12 attempts): attempt 1 cached 2 chunks, then other sessions' jobs pushed available memory under 2 GB again; every later chunk aborts
   in 0.3 s, and each new attempt re-loads the scenes of the chunks already cached (~60-90 s per chunk) before reaching new work.
 * run 3 (this file): each attempt runs the tool's `cache` on a FIXED subset file of ONLY the bank tokens that have no pickle yet (cut from
   TRAINBANK_TOKENS.json; run_cache_smoke.py lowers the tool's 1,000-token floor when fewer remain, nothing else). The subset run's own verify is
   expected to fail (the cache dir holds more than the subset) and is ignored; progress is counted in pickles. When all 5,000 exist: the tool's own
   `finalize-metadata` on the FULL bank sample (re-emits the one metadata CSV from the pickles; refuses unless the pickles are exactly the sample), then
   the tool's own `verify_cache` on the full sample -> {LABEL}.verify.json; S4.DONE iff it is ok. The tool's RAM guard is NOT lowered (it protects the
   other sessions sharing this box)."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

EXP = W + "/exp_bank/r8sel_navtrain"
CACHE_DIR = EXP + "/metric_cache_navtrain_sample"
LABEL = "r8sel_trainbank5k"
OUTD = W + "/cache_out"
BANK_TOK = f"{BUILD}/trainbank/TRAINBANK_TOKENS.json"
REST_TOK = W + "/cache_out/S4_REST_TOKENS.json"
ATTEMPTS = 40
CHUNK = 250


def wait_mem(max_h=6.0):
    t0 = time.time()
    while True:
        need_free("S4", 3.0)
        a, c = mem_gb()
        if a >= 3.5 and c >= 6.0:
            return a, c
        if time.time() - t0 > max_h * 3600:
            marker("S4.FAILED", f"memory gate timeout avail {a:.1f} commit {c:.1f}")
            status("S4 FAILED: memory gate timeout")
            sys.exit(61)
        status(f"S4 waiting for memory: avail {a:.1f} GB (>=3.5), free commit {c:.1f} GB (>=6)")
        time.sleep(60)


def cached():
    if not os.path.isdir(CACHE_DIR):
        return set()
    return {os.path.basename(r) for r, _, fs in os.walk(CACHE_DIR) if "metric_cache.pkl" in fs}


def rest_file(missing):
    """A FIXED-schema sample of the missing bank tokens (the tool's loader checks FIXED, count, token_log and the sorted-token sha)."""
    sys.path.insert(0, VENDOR)
    from navtrain_common import sha256_tokens
    d = json.load(open(BANK_TOK, encoding="utf-8"))
    st = sorted(missing)
    logs = sorted({d["token_log"][t] for t in st})
    doc = {"rule": "S4 run 3: the bank tokens of " + os.path.basename(BANK_TOK) + " without a metric_cache.pkl yet", "status": "FIXED", "count": len(st),
           "target_tokens": len(st), "min_tokens": 1, "target_reached": True, "n_logs": len(logs), "sha256_sorted_tokens": sha256_tokens(st), "tokens": st,
           "log_names": logs, "token_log": {t: d["token_log"][t] for t in st}, "map_locations": d.get("map_locations", {}),
           "parent_sha256_sorted_tokens": d["sha256_sorted_tokens"], "tool": "s4_cache.py rest_file"}
    os.makedirs(os.path.dirname(REST_TOK), exist_ok=True)
    json.dump(doc, open(REST_TOK, "w", encoding="utf-8"), indent=0)
    return doc


def finalize_and_verify(tokens):
    """The tool's own finalize-metadata (navsim venv) on the FULL bank sample, then its own verify_cache; writes {LABEL}.verify.json."""
    rc, txt = sh([NSPY, f"{VENDOR}/navtrain_cache_score.py", "finalize-metadata", "--cache-dir", CACHE_DIR, "--sample", BANK_TOK, "--split", "navtrain"],
                 "s4_cache", timeout=3600, cwd=VENDOR, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))  # as the tool's own cmd_cache calls it
    log(f"S4 finalize-metadata rc={rc}: {txt[-400:]}", "s4_cache")
    sys.path.insert(0, VENDOR)
    import navtrain_cache_score as CS
    ver = CS.verify_cache(CACHE_DIR, tokens)
    ver.update(finalize_rc=rc, route="S4 run 3: subset caching of missing tokens + the tool's finalize-metadata + verify_cache on the full bank sample",
               sample=BANK_TOK, sample_sha256_sorted_tokens=CS.sha256_tokens(tokens))
    os.makedirs(f"{OUTD}/cache", exist_ok=True)
    json.dump(ver, open(f"{OUTD}/cache/{LABEL}.verify.json", "w", encoding="utf-8"), indent=1)
    return rc == 0 and bool(ver.get("ok")), ver


def main():
    if has("S4.DONE"):
        return
    os.makedirs(EXP, exist_ok=True)
    tokens = list(json.load(open(BANK_TOK, encoding="utf-8"))["tokens"])
    want = set(tokens)
    for attempt in range(1, ATTEMPTS + 1):
        missing = want - cached()
        if not missing:
            break
        a, c = wait_mem()
        doc = rest_file(missing)
        n0 = len(want & cached())
        log(f"S4 attempt {attempt}: {len(missing)} tokens / {doc['n_logs']} logs to cache; avail {a:.1f} GB, commit free {c:.1f} GB, C: free {free_gb():.1f} GB", "s4_cache")
        marker(f"S4.attempt{attempt}.start", f"missing {len(missing)} avail {a:.1f} commit {c:.1f}")
        t0 = time.time()
        cmd = [PY, f"{BUILD}/code/run_cache_smoke.py", "--min-tokens", "1", "cache", "--profile", "devbox", "--sample", REST_TOK, "--split", "navtrain",
               "--nv-py", NSPY, "--v11-tree", V11, "--exp", EXP, "--data", W + "/openscene", "--maps", "C:/Users/Admin/navsim-crun/data/maps",
               "--wrap", f"{BUILD}/code/w3_ef/navsim_v1_win.py", "--w3-code", f"{BUILD}/code/w3_ef", "--out", OUTD, "--label", LABEL + "_rest", "--chunk-tokens", str(CHUNK)]
        with open(f"{LOGS}/s4_cache_tool.log", "ab") as lf:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, cwd=VENDOR, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            while p.poll() is None:
                status(f"S4 cache attempt {attempt}: {len(want & cached())}/5000 metric_cache.pkl on disk, {time.time() - t0:.0f} s, C: free {free_gb():.1f} GB")
                if free_gb() < MIN_FREE_GB:
                    p.kill()
                    marker("STOPPED_C_LOW", "S4 killed the cache tool: C: below floor")
                    sys.exit(40)
                time.sleep(120)
        n1 = len(want & cached())
        log(f"S4 attempt {attempt} rc={p.returncode} (subset verify ignored): pickles {n0} -> {n1} (+{n1 - n0}) in {time.time() - t0:.0f} s", "s4_cache")
        if n1 < len(want):
            time.sleep(120)
    missing = want - cached()
    if missing:
        marker("S4.FAILED", f"{ATTEMPTS} attempts; {len(missing)} tokens still without a metric cache")
        status(f"S4 FAILED after {ATTEMPTS} attempts ({len(missing)} missing)")
        sys.exit(62)
    ok, ver = finalize_and_verify(tokens)
    log(f"S4 full-sample verify ok={ok} rows={ver.get('n_rows')} pickles={ver.get('n_pickles')} problems={ver.get('problems')}", "s4_cache")
    if ok:
        marker("S4.DONE", f"metric cache {CACHE_DIR}")
        status("S4 DONE")
        return
    marker("S4.FAILED", f"full-sample verify failed: {ver.get('problems')}")
    status("S4 FAILED: full-sample verify")
    sys.exit(63)


if __name__ == "__main__":
    main()
