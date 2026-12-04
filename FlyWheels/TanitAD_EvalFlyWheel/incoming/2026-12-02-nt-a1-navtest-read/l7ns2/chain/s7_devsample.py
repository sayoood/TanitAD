"""S7: the DEV-BOX sample evaluation set (MM 2026-12-04). K5 read FAIL (controls/K5.json: sel_idx agreement 0.99569 >= 0.995 but the max candidate-endpoint
difference 32.3 m > 0.01 m; distribution: median anchor endpoint diff 0.0100 m, p99 0.089 m, 0.074 % of candidates > 1 m, 9 / 2,089 picks differ). The sealed
rule (PREREG_L7NS2_TRAINBANK.md, K5): "the dev-box sample fans (both seeds) are re-scored with the sample metric cache and BOTH evaluations are reported, the
dev-box one deciding (the scorer is then trained and applied on one device)". This stage builds that set; it changes nothing that exists.
 a. GPU (devbox_gpu.lock, wait_idle rule, never pre-empts): the 2,089 sample tokens at bridge arm R8_LEGAL_s1 (seed 1; refcv8_bridge.py ARMS), S5's exact dump
    call with only the arm changed, 4 chunks of 525 -> fans/sample_s1/{fan,q}_R8_LEGAL_s1.npz. s0 = fans/sample (S5, the K5 dump).
 b. CPU: the sample metric cache built ON THIS BOX for all 2,089 tokens (K6: this pipeline reproduced the pod's per-candidate scores with max |diff| 0.0):
    navtrain_cache_score.py cache with S4's arguments, the sample token file (FIXED, 2,089 >= the tool's 1,000 floor) and the sample's log pickles.
 c. CPU: fan_headroom.py score (UNCHANGED, the E-NS-HEAD scorer) for s0 and s1 -> scores_devsample_s0 / scores_devsample_s1.
 d. coverage record controls/DEVSAMPLE_coverage.json (deliberately NOT named K*: the read matches K<n>*.json and must not see it as a K-record).
Markers S7.<step>.done, S7.DONE at the end; S7.FAILED on a failure. Detached via launch.py s7_devsample.py."""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa
import s5_gpu as S5  # noqa: E402  (dump-call constants: CK, CFG, ROAD, ENV, ...; its main() is not run)

ARM = "R8_LEGAL_s1"
SMP_TOK = W + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json"
EXP = W + "/devsample/exp/r8sel_navtrain"
CACHE_DIR = EXP + "/metric_cache_navtrain_sample"
LABEL = "r8sel_devsample2089"
OUTD = W + "/devsample/cache_out"
FAN = {"s0": S5.FANS + "/sample/fan_R8_LEGAL.npz", "s1": S5.FANS + "/sample_s1/fan_R8_LEGAL_s1.npz"}
SCORES = {"s0": W + "/scores_devsample_s0", "s1": W + "/scores_devsample_s1"}
SUBS = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")
NAME = "s7_devsample"
_P1 = np.load(S5.BANKED_FAN.replace("fan_R8_LEGAL.npz", "fan_R8_LEGAL_s1.npz"))
POD_S1_SEED = {str(t): int(s) for t, s in zip(_P1["token"], _P1["seed"])}


def done(step):
    return has(f"S7.{step}.done")


def fail(why, rc):
    marker("S7.FAILED", why)
    status(f"S7 FAILED: {why}")
    sys.exit(rc)


def acquire():
    sys.path.insert(0, S5.R7CODE)
    import gpu_lock
    t0, n = time.time(), 0
    while True:
        if time.time() - t0 > 24 * 3600:
            fail("24 h without an idle GPU / lock", 71)
        # MM 2026-12-04 07:20Z: a transient C: dip (10.3 GB at 07:17Z, back to 17 GB minutes later, not this stage's writes) killed the stage
        # WHILE WAITING via need_free(). Waiting holds nothing, so a low reading now waits; the floor still stops the dump itself (gpu_stage).
        if free_gb() < MIN_FREE_GB + 1.0:
            status(f"S7 waiting: C: free {free_gb():.1f} GB < {MIN_FREE_GB + 1.0:.0f} GB (not taking the lock)")
            time.sleep(60)
            continue
        n += 1
        # MM 2026-12-04 06:00Z: the wait_idle pre-check (4 idle polls) + a 300 s sleep lost the lock to three other jobs in a row. gpu_lock.acquire
        # itself only takes the lock when it is ABSENT and NO other python computes on the card (re-checked after creation), which is the
        # never-pre-empt rule; it is now called directly with a 15 s poll.
        status(f"S7 waiting for the GPU lock (round {n}, gpu_lock.acquire poll 15 s)")
        if mem_gb()[1] >= 5.0:
            tok = gpu_lock.acquire("l7ns2-devsample-s1", 600, poll_s=15, log=lambda m: None)
            if tok:
                log(f"S7 lock acquired {tok}", NAME)
                return gpu_lock, tok
        else:
            time.sleep(60)


def dump(step, toks, out, tok, ds):
    """S5.dump with the arm changed (and its file names); everything else is S5's call."""
    os.makedirs(out, exist_ok=True)
    tf = f"{out}/tokens.json"
    json.dump({"tokens": list(toks)}, open(tf, "w"))
    cmd = [PY, BUILD + "/../l7ns1_build/code/fan_dump_q.py", S5.G + "/pkg/code", "--fan-dump", "on", "--expect-n", "149", "--q-expect-passes", "2", "--q-expect-parts", "117,32", "--",
           "--split", "navtrain", "--arms", ARM, "--inputs", ds["inputs"], "--bank1", ds["bank1"], "--bank1-kind", "navtest", "--logs-root", ds["logs"],
           "--road-plane", S5.ROAD, "--ckpt", S5.CK, "--config", S5.CFG, "--ckpt-md5", S5.CK_MD5, "--label", f"L7-NS-2 {step} (dev-box sample s1; K5 = devbox)",
           "--device", "cuda", "--precision", "auto", "--threads", "6", "--out", out, "--tokens-file", tf, "--gpu-lock-token", tok]
    t0 = time.time()
    with open(f"{out}/bridge.log", "ab") as lf:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=S5.ENV, timeout=8 * 3600).returncode
    wall = time.time() - t0
    ok = rc == 0 and os.path.exists(f"{out}/fan_{ARM}.npz") and os.path.exists(f"{out}/q_{ARM}.npz")
    if ok:
        z = np.load(f"{out}/fan_{ARM}.npz")
        # the fan's `seed` is the per-token derived seed (device-independent: the dev-box s0 seeds equal the pod's s0 seeds on all 2,089 tokens, and the pod's
        # s0 and s1 seeds differ on all 2,089), so seed 1 is proven by equality with the banked pod s1 fan's per-token seeds
        ok = len(z["token"]) == len(toks) and set(map(str, z["token"])) == set(toks) and all(POD_S1_SEED[str(t)] == int(s) for t, s in zip(z["token"], z["seed"]))
    json.dump({"tag": step, "arm": ARM, "n_tokens": len(toks), "rc": rc, "wall_s": round(wall, 1), "ok": bool(ok)}, open(f"{out}/RUN.json", "w"))
    log(f"S7 dump {step}: n={len(toks)} rc={rc} wall {wall:.0f} s ok={ok}", NAME)
    if not ok:
        raise RuntimeError(f"dump {step} failed rc={rc}; see {out}/bridge.log")


def merge(ds):
    out = S5.FANS + "/sample_s1"
    os.makedirs(out, exist_ok=True)
    dirs = sorted(os.listdir(S5.FANS + "/sample_s1_chunks"))
    fz = [np.load(f"{S5.FANS}/sample_s1_chunks/{d}/fan_{ARM}.npz") for d in dirs]
    qz = [np.load(f"{S5.FANS}/sample_s1_chunks/{d}/q_{ARM}.npz") for d in dirs]
    fan = {k: np.concatenate([z[k] for z in fz]) for k in S5.ARRAYS_FAN}
    q = {k: np.concatenate([z[k] for z in qz]) for k in ("token", "seed", "q", "refined_logits", "conf_pre")}
    order = np.argsort(fan["token"])
    assert list(fan["token"][order]) == list(ds["tokens"]), "merged token set != expected"
    assert list(q["token"]) == list(fan["token"]), "q token order != fan order"
    fan = {k: v[order] for k, v in fan.items()}
    q = {k: v[order] for k, v in q.items()}
    fan["arm"], fan["n_candidates"] = fz[0]["arm"], fz[0]["n_candidates"]
    np.savez(f"{out}/fan_{ARM}.npz", **fan)
    np.savez(f"{out}/q_{ARM}.npz", **q)
    f2, q2 = np.load(f"{out}/fan_{ARM}.npz"), np.load(f"{out}/q_{ARM}.npz")
    ok = all(np.array_equal(f2[k], fan[k]) for k in S5.ARRAYS_FAN) and all(np.array_equal(q2[k], q[k]) for k in q) and len(f2["token"]) == len(ds["tokens"])
    json.dump({"name": "sample_s1", "arm": ARM, "n_tokens": len(ds["tokens"]), "chunks": dirs, "merged_reread_equal": bool(ok), "q_shape": list(q["q"].shape)},
              open(f"{out}/MERGE.json", "w"))
    if not ok:
        raise RuntimeError("merge sample_s1 re-read mismatch")


def gpu_stage():
    if done("gpu"):
        return
    ds = S5.sample_ds()
    toks = ds["tokens"]
    chunks = [toks[i:i + 525] for i in range(0, len(toks), 525)]
    todo = [i for i in range(len(chunks)) if not done(f"s1_c{i:02d}")]
    if todo:
        gpu_lock, tok = acquire()
        try:
            for i in todo:
                if free_gb() < MIN_FREE_GB:
                    fail("C: below floor in the GPU stage", 40)
                status(f"S7 GPU: sample s1 chunk {i + 1}/{len(chunks)}")
                dump(f"s1_c{i:02d}", chunks[i], f"{S5.FANS}/sample_s1_chunks/c{i:02d}", tok, ds)
                marker(f"S7.s1_c{i:02d}.done")
        finally:
            log(f"S7 lock release: {gpu_lock.release(tok)}", NAME)
    merge(ds)
    marker("S7.gpu.done", "fans/sample_s1 merged + re-read equal")


def wait_mem(max_h=6.0):
    t0 = time.time()
    while True:
        need_free("S7", 2.0)
        a, c = mem_gb()
        if a >= 3.5 and c >= 6.0:
            return a, c
        if time.time() - t0 > max_h * 3600:
            fail(f"memory gate timeout avail {a:.1f} commit {c:.1f}", 61)
        status(f"S7 cache waiting for memory: avail {a:.1f} GB, commit {c:.1f} GB")
        time.sleep(60)


REST_TOK = OUTD + "/S7_REST_TOKENS.json"


def cached():
    return {os.path.basename(r) for r, _, fs in os.walk(CACHE_DIR) if "metric_cache.pkl" in fs} if os.path.isdir(CACHE_DIR) else set()


def rest_file(missing):
    """FIXED-schema subset of the sample tokens without a pickle yet (S4 run 3's route: no attempt re-loads the scenes of tokens already cached)."""
    sys.path.insert(0, VENDOR)
    from navtrain_common import sha256_tokens
    d = json.load(open(SMP_TOK, encoding="utf-8"))
    st = sorted(missing)
    logs = sorted({d["token_log"][t] for t in st})
    doc = {"rule": "S7: the sample tokens of " + os.path.basename(SMP_TOK) + " without a dev-box metric_cache.pkl yet", "status": "FIXED", "count": len(st),
           "target_tokens": len(st), "min_tokens": 1, "target_reached": True, "n_logs": len(logs), "sha256_sorted_tokens": sha256_tokens(st), "tokens": st,
           "log_names": logs, "token_log": {t: d["token_log"][t] for t in st}, "map_locations": d.get("map_locations", {}),
           "parent_sha256_sorted_tokens": d["sha256_sorted_tokens"], "tool": "s7_devsample.py rest_file"}
    os.makedirs(os.path.dirname(REST_TOK), exist_ok=True)
    json.dump(doc, open(REST_TOK, "w", encoding="utf-8"), indent=0)
    return doc


def cache_stage():
    """Per attempt: the tool's `cache` on the missing tokens only (run_cache_smoke.py lowers the 1,000 floor when fewer remain; the subset run's own verify is
    ignored). Then the tool's own finalize-metadata + verify_cache on the FULL 2,089-token sample -> {LABEL}.verify.json; S7.cache.done iff ok."""
    if done("cache"):
        return
    os.makedirs(EXP, exist_ok=True)
    toks = list(json.load(open(SMP_TOK, encoding="utf-8"))["tokens"])
    want = set(toks)
    for attempt in range(1, 41):
        missing = want - cached()
        if not missing:
            break
        a, c = wait_mem()
        doc = rest_file(missing)
        n0 = len(want & cached())
        log(f"S7 cache attempt {attempt}: {len(missing)} tokens / {doc['n_logs']} logs; avail {a:.1f} GB, commit {c:.1f} GB", NAME)
        cmd = [PY, f"{BUILD}/code/run_cache_smoke.py", "--min-tokens", "1", "cache", "--profile", "devbox", "--sample", REST_TOK, "--split", "navtrain", "--nv-py", NSPY,
               "--v11-tree", V11, "--exp", EXP, "--data", W + "/sample/openscene", "--maps", "C:/Users/Admin/navsim-crun/data/maps",
               "--wrap", f"{BUILD}/code/w3_ef/navsim_v1_win.py", "--w3-code", f"{BUILD}/code/w3_ef", "--out", OUTD, "--label", LABEL + "_rest", "--chunk-tokens", "250"]
        t0 = time.time()
        with open(f"{LOGS}/s7_cache_tool.log", "ab") as lf:
            p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, cwd=VENDOR, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            while p.poll() is None:
                status(f"S7 cache attempt {attempt}: {len(want & cached())}/2089 metric_cache.pkl, {time.time() - t0:.0f} s")
                if free_gb() < MIN_FREE_GB:
                    p.kill()
                    fail("C: below floor during the cache build", 40)
                time.sleep(120)
        n1 = len(want & cached())
        log(f"S7 cache attempt {attempt} rc={p.returncode} (subset verify ignored): pickles {n0} -> {n1}", NAME)
        if n1 < len(want):
            time.sleep(120)
    missing = want - cached()
    if missing:
        fail(f"cache: 40 attempts, {len(missing)} tokens without a metric cache", 62)
    rc, txt = sh([NSPY, f"{VENDOR}/navtrain_cache_score.py", "finalize-metadata", "--cache-dir", CACHE_DIR, "--sample", SMP_TOK, "--split", "navtrain"],
                 NAME, timeout=3600, cwd=VENDOR, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    log(f"S7 finalize-metadata rc={rc}: {txt[-300:]}", NAME)
    sys.path.insert(0, VENDOR)
    import navtrain_cache_score as CS
    ver = CS.verify_cache(CACHE_DIR, toks)
    ver.update(finalize_rc=rc, route="S7: subset caching of missing tokens + the tool's finalize-metadata + verify_cache on the full sample", sample=SMP_TOK)
    os.makedirs(f"{OUTD}/cache", exist_ok=True)
    json.dump(ver, open(f"{OUTD}/cache/{LABEL}.verify.json", "w", encoding="utf-8"), indent=1)
    if rc != 0 or not ver.get("ok"):
        fail(f"cache verify failed: {ver.get('problems')}", 62)
    marker("S7.cache.done", f"{CACHE_DIR}")


def score_stage():
    env = dict(os.environ, PYTHONPATH=V11, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    for sd in ("s0", "s1"):
        if done(f"score_{sd}"):
            continue
        need_free(f"S7-score-{sd}", 1.0)
        status(f"S7 scoring the dev-box sample {sd}")
        cmd = [NSPY, X2 + "/fanhead_build/code/fan_headroom.py", "score", "--fan-npz", FAN[sd], "--cache-dir", CACHE_DIR, "--refe-dir", X2 + "/fanhead_build/ship/refe",
               "--bridge-py", W + "/gpu/lgs_tree/taniteval/taniteval/bench/navsim/bridge.py", "--out", SCORES[sd], "--workers", "4"]
        rc, txt = sh(cmd, NAME, timeout=12 * 3600, env=env)
        log(f"S7 score {sd} rc={rc}: {txt[-300:]}", NAME)
        if rc != 0:
            fail(f"score {sd} rc={rc}", 63)
        marker(f"S7.score_{sd}.done")


def coverage():
    rec = {"record": "DEV-BOX sample evaluation set coverage (K5 = devbox; PREREG_L7NS2 K5 rule)", "cache_dir": CACHE_DIR, "per_seed": {}}
    idx = {os.path.basename(os.path.dirname(p)) for p in glob.glob(CACHE_DIR + "/**/metric_cache.pkl", recursive=True)}
    ok = True
    for sd in ("s0", "s1"):
        z = np.load(FAN[sd])
        toks = [str(t) for t in z["token"]]
        miss = bad = nonfin = 0
        own, orc = [], []
        for i, t in enumerate(toks):
            p = f"{SCORES[sd]}/{t}.npz"
            if not os.path.exists(p):
                miss += 1
                continue
            s = np.load(p)
            if any(s[k].shape != (149,) for k in SUBS):
                bad += 1
                continue
            if any(not np.isfinite(s[k]).all() for k in SUBS):
                nonfin += 1
                continue
            own.append(float(s["pdms"][int(z["sel_idx"][i])]))
            orc.append(float(s["pdms"].max()))
        r = {"fan": FAN[sd], "fan_md5": md5(FAN[sd]), "n_tokens": len(toks), "n_score_missing": miss, "n_bad_shape": bad, "n_nonfinite": nonfin,
             "n_without_cache": sum(1 for t in toks if t not in idx), "seed_values": sorted(set(int(x) for x in z["seed"])),
             "info_own_pdms_x100": round(100 * float(np.mean(own)), 4) if own else None, "info_oracle_pdms_x100": round(100 * float(np.mean(orc)), 4) if orc else None}
        r["pass"] = bool(len(toks) == 2089 and not miss and not bad and not nonfin and not r["n_without_cache"])
        ok = ok and r["pass"]
        rec["per_seed"][sd] = r
    rec["pass"] = bool(ok)
    json.dump(rec, open(f"{CONTROLS}/DEVSAMPLE_coverage.json", "w", encoding="utf-8"), indent=1)
    return rec


def main():
    if has("S7.DONE"):
        return
    for need in ("S5.DONE", "S6a.DONE"):
        if not has(need):
            raise SystemExit(f"S7 needs {need}")
    # the GPU stage waits for the 4060 (another session's job may hold it for hours) while the CPU cache builds: run it in a thread, join before scoring
    import threading
    err = []

    def gpu_thread():
        try:
            gpu_stage()
        except BaseException as e:  # noqa: BLE001  (fail() raises SystemExit after writing S7.FAILED)
            err.append(repr(e))
    th = threading.Thread(target=gpu_thread, daemon=False)
    th.start()
    cache_stage()
    th.join()
    if err or not done("gpu"):
        fail(f"GPU stage did not finish: {err[:1]}", 72)
    score_stage()
    rec = coverage()
    if not rec["pass"]:
        fail("coverage record not pass; see controls/DEVSAMPLE_coverage.json", 64)
    marker("S7.DONE", "dev-box sample evaluation set: fans s0/s1 + dev-box cache + scores")
    status("S7 DONE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        fail(f"exception {e!r}"[:300], 70)
