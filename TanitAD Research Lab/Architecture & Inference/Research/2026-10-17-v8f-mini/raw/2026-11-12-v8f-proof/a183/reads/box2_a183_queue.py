"""box2_a183_queue.py -- card ADD183 (+AM1) step 8 on box 2: (A) the two eval-141 4 x 10 re-encodes (E0 for CTLr, E1_s0 for INT; add176_eval_reencode.py, resumable), (B) the identity check of each
eval cache, (C) the four T1-kin four-family rollouts, ONE each, in the order INTW_s0, CTLrW_s0, INTW_s1, CTLrW_s1.
Rollouts: box2_rhacc_queue.py (card ADD139, imported unedited from its own folder; pinned v8f_t1_eval.py 61e140ed...) with ONLY its tables replaced, exactly as box2_acfam_queue.py (ADD156/ADD174) does:
form R0, readout K (--acc-gain 0, --readout causal_g, --kappa-max 0.2, --path-exec), --replan-steps 10 (2.0 s), --nav deadreckon --scene logged --schedule periodic --limit causal, grid141.
The ONE change from the CTL rollouts: --eval-cache points at the arm's own eval cache (INT -> cache_E1_s0, CTLr -> cache_E0) instead of D:/tanitad/cache. --tracks stays D:/tanitad/cache/native_tracks.pt.
Evaluated checkpoint = the trained train/ckpt_last.pt, or its cfg-stripped export where the pinned class refuses the trained cfg (A183_SHA.json holds the sha of the file that is shipped; mk_a183_sha.py).
Stop rules: those of the base queue, plus: an eval cache whose ADD176_EVAL_CACHE.json names another arm / another LoRA sha, has failed or missing clips, a failed c5, a manifest md5 that does not match its clip files,
a pool4x10-vs-source distance that does not fit its arm (E0 must sit within E0_MAX_REL_L2 of the source cache; E1_s0 must sit at least E1_MIN_REL_L2 away); D: free space below 8 GB before a re-encode.
--dry lists the runs and the eval-cache plan and runs nothing. --check-cache DIR ARM runs only the identity check (exit 0 / 3). Markers on stdout: QUEUE-COMPLETE / QUEUE-PAUSED (chain_rhacc.sh)."""
import hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("ACFAM_KIT", HERE))
import box2_rhacc_queue as Q

A183_ROOT = os.environ.get("A183_ROOT", "D:/tanitad/add176")   # the ADD183 eval-141 re-encodes (cache_E0, cache_E1_s0, identity file ADD176_EVAL_CACHE.json) are REUSED; if they are gone ensure_eval_caches re-makes them
ENC_PY = os.environ.get("A183_ENC_SCRIPT", HERE.replace("\\", "/") + "/add176_eval_reencode.py")
LORA = "D:/tanitad/encdist/run/E1_s0/lora_head_E1_s0.pt"
LORA_SHA = "a13d99db565b4fd19ee6b7f585296c5b6031da2e5f3dd529c48da30e4122df42"
N_EVAL = 141
E0_MAX_REL_L2 = 0.05                  # E0 re-encoded on the same device and route as the source cache: expected exact (N2's i0-4x10 on box 2 read max abs 0.0); the AM1 pod route gap was 0.023-0.026
E1_MIN_REL_L2 = 0.10                  # E1_s0 vs the frozen cache: 0.375-0.484 measured elsewhere
MIN_FREE_ENC_GB = 8.0
ARM_CACHE = {"INTW": ("E1_s0", "cache_E1_s0"), "CTLrW": ("E0", "cache_E0")}
SHA = json.load(open(os.path.join(HERE, "A183_SHA.json"))) if os.path.exists(os.path.join(HERE, "A183_SHA.json")) else {}
Q.CKPT_SHA = dict(SHA)
Q.MODEL_SEEDS = (0, 1)
Q.ROWS = {"i": ("AC_INTW", "ACX_INTW", "R0", 0, None, "grid141", None), "c": ("AC_CTLrW", "ACX_CTLrW", "R0", 0, None, "grid141", None)}
Q.ROW_ORDER = ("i", "c")            # per model seed: INT then CTLr -> INTW_s0, CTLrW_s0, INTW_s1, CTLrW_s1 (AM1 run order)


def cache_root(arm_enc):
    return "%s/cache_%s" % (A183_ROOT, arm_enc)


def expected_cache(run_arm):
    """'AC_INTW_s0' -> ('E1_s0', '<root>/cache_E1_s0'); 'AC_CTLrW_s1' -> ('E0', '<root>/cache_E0')."""
    k = run_arm.split("_")[1]
    enc, d = ARM_CACHE[k]
    return enc, "%s/%s" % (A183_ROOT, d)


def runs_of(root):
    out = []
    for r in Q.build_runs(root):
        if r["ckpt"] not in SHA:
            continue
        enc, cdir = expected_cache(r["arm"])
        argv = list(r["argv"]); i = argv.index("--eval-cache"); argv[i + 1] = cdir
        r = dict(r); r["argv"] = argv; r["eval_enc"] = enc; r["eval_cache"] = cdir
        out.append(r)
    return out


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_eval_cache(cdir, want_enc, verify_md5=True, n_eval=N_EVAL):
    """Identity check of one eval cache. -> list of problems ([] = PASS). The wrong-encoder regression (an INT run pointed at the E0 cache, or the reverse) must read RED here."""
    idf = cdir + "/ADD176_EVAL_CACHE.json"
    if not os.path.isfile(idf):
        return ["NO-IDENTITY-FILE %s" % idf]
    d = json.load(open(idf))
    p = []
    if d.get("arm") != want_enc:
        p.append("WRONG-ENCODER cache holds arm %s, the run needs %s" % (d.get("arm"), want_enc))
    want_l = LORA_SHA if want_enc == "E1_s0" else None
    if d.get("lora_sha256") != want_l:
        p.append("WRONG-LORA cache lora %s, expected %s" % (d.get("lora_sha256"), want_l))
    if d.get("fails") or d.get("n_ok") != n_eval or d.get("n_rows") != n_eval:
        p.append("CLIPS n_ok %s n_rows %s fails %s, expected %d clips and no failure" % (d.get("n_ok"), d.get("n_rows"), len(d.get("fails") or []), n_eval))
    if d.get("c5_every_field_but_pool4x10_identical") is not True:
        p.append("C5-NOT-TRUE")
    rl2 = (d.get("pool4x10_vs_source") or {}).get("rel_l2")
    if rl2 is None:
        p.append("NO-POOL-STATS")
    elif want_enc == "E0" and not rl2 <= E0_MAX_REL_L2:
        p.append("E0-NOT-FROZEN rel_l2 vs source %.4f > %.2f" % (rl2, E0_MAX_REL_L2))
    elif want_enc == "E1_s0" and not rl2 >= E1_MIN_REL_L2:
        p.append("E1-NOT-SHIFTED rel_l2 vs source %.4f < %.2f" % (rl2, E1_MIN_REL_L2))
    mp = cdir + "/eval/manifest.jsonl"
    if not os.path.isfile(mp):
        p.append("NO-MANIFEST")
    elif verify_md5:
        rows = [json.loads(x) for x in open(mp, encoding="utf-8") if x.strip()]
        if len(rows) != n_eval:
            p.append("MANIFEST-ROWS %d" % len(rows))
        for r in rows:
            f = "%s/eval/clips/%s.pt" % (cdir, r["clip"])
            if not os.path.isfile(f):
                p.append("MISSING-CLIP %s" % r["clip"]); break
            if md5_file(f) != r["md5"] or (d.get("files") or {}).get(r["clip"], {}).get("md5") != r["md5"]:
                p.append("MD5-MISMATCH %s" % r["clip"]); break
    return p


def ensure_eval_caches(env, root_check=True):
    for enc in ("E0", "E1_s0"):
        cdir = cache_root(enc)
        if not check_eval_cache(cdir, enc, verify_md5=False):
            print("eval cache %s already complete" % enc, flush=True); continue
        fd = Q.free_disk_gb(os.path.dirname(cdir) if os.path.isdir(os.path.dirname(cdir)) else "D:/")
        if fd < MIN_FREE_ENC_GB:
            raise Q.Stop("DISK-LOW-FOR-REENCODE %.2f GB" % fd)
        vr = Q.free_vram_mib()
        if vr is None or vr < Q.MIN_FREE_VRAM_MIB:
            raise Q.Stop("VRAM %s" % vr)
        os.makedirs(os.path.dirname(cdir), exist_ok=True)
        argv = [Q.PY, "-I", ENC_PY, "--arm", enc, "--out-cache", cdir]
        if enc == "E1_s0":
            argv += ["--lora", LORA, "--lora-sha256", LORA_SHA]
        os.makedirs(Q.paths()["logs"], exist_ok=True)
        rc = Q.execute(argv, env, "%s/logs/a183_reencode_%s.log" % (os.path.dirname(Q.paths()["logs"]), enc), 4 * 3600)
        if rc != 0:
            raise Q.Stop("REENCODE-RC %s %s" % (rc, enc))
        pr = check_eval_cache(cdir, enc)
        if pr:
            raise Q.Stop("EVAL-CACHE-CHECK %s: %s" % (enc, "; ".join(pr)))


def preflight_a183(root, runs):
    """Before each rollout the run's own eval cache must pass its identity check (the md5 verify reads the cache once)."""
    seen = {}
    for r in runs:
        if r["eval_cache"] not in seen:
            seen[r["eval_cache"]] = check_eval_cache(r["eval_cache"], r["eval_enc"])
        if seen[r["eval_cache"]]:
            raise Q.Stop("EVAL-CACHE-CHECK %s: %s" % (r["arm"], "; ".join(seen[r["eval_cache"]])))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--root", default=Q.ROOT); ap.add_argument("--no-sha", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0); ap.add_argument("--check-cache", nargs=2, metavar=("DIR", "ENC"))
    ap.add_argument("--skip-reencode", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    if a.check_cache:
        pr = check_eval_cache(a.check_cache[0], a.check_cache[1]); print("CACHE-OK" if not pr else "CACHE-BAD " + "; ".join(pr)); return 0 if not pr else 3
    runs = runs_of(a.root)
    if a.dry:
        for i, r in enumerate(runs, 1):
            print("RUN %02d %s ckpt %s grid %s eval-cache %s (%s)" % (i, r["arm"], r["ckpt"], r["grid"], r["eval_cache"], r["eval_enc"])); print("CMD: " + " ".join(r["argv"]))
        for enc in ("E0", "E1_s0"):
            print("DRY: eval cache %s -> %s %s" % (enc, cache_root(enc), "complete" if not check_eval_cache(cache_root(enc), enc, verify_md5=False) else "to build"))
        miss = [Q.ckpt_path(a.root, r["ckpt"]) for r in runs if not os.path.isfile(Q.ckpt_path(a.root, r["ckpt"]))]
        print("DRY: %d runs listed, nothing executed; checkpoints missing: %d" % (len(runs), len(miss)))
        return 0
    P = Q.paths(a.root); env = Q.safe_env(a.root)
    try:
        Q.preflight(a.root, runs, check_sha=not a.no_sha)
        os.makedirs(P["runs"], exist_ok=True); os.makedirs(P["logs"], exist_ok=True)
        with open(P["busy"], "w", encoding="utf-8") as f:
            f.write("card ADD183 queue (eval re-encodes + 4 rollouts), started %s. Do NOT launch box 2 jobs while this file exists.\n" % Q.now())
        if not a.skip_reencode:
            ensure_eval_caches(env)
        preflight_a183(a.root, runs)
        todo = runs[:a.max_runs] if a.max_runs > 0 else runs
        for r in todo:
            Q.run_one(a.root, r, env)
    except Q.Stop as e:
        Q.write_stop(P, str(e)); return 3
    try:
        os.remove(P["busy"])
    except OSError:
        pass
    print("QUEUE-COMPLETE" if len(todo) == len(runs) else "QUEUE-PAUSED after %d of %d runs" % (len(todo), len(runs)), Q.now(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
