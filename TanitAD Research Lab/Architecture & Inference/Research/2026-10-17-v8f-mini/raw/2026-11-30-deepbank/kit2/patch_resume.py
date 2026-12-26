"""DEEPBANK AM2 (execution only): chunk-level resume inside a bank shard.

Patches the tree copy's stack/scripts/v8f_dagger_bank.py (C:/Users/Admin/deepbank/tree_db) and kit2/db_bank_gen.py + kit2/db_bank_chain.py.
Every chunk is an independent computation (fresh planner per chunk; K-B1 proves a chunk re-run reproduces its rows bit for bit), so a
shard resumed at a chunk boundary from its banked segments yields the same rows. The cross-chunk state is restored exactly:
K-B0 / K-B1 counters, T1.CAUSAL_STATS (JSON), and K-B5 (re-fed from the segments' pose / log_now / reason in record order).
Default (no --resume-dir) is byte-for-byte today's behaviour."""
import sys

GEN = "C:/Users/Admin/deepbank/tree_db/stack/scripts/v8f_dagger_bank.py"
DRV = "F:/TanitAD-scratch/rollhist/deepbank/kit2/db_bank_gen.py"
CHN = "F:/TanitAD-scratch/rollhist/deepbank/kit2/db_bank_chain.py"


def sub(text, old, new, count=1):
    n = text.count(old)
    if n != count:
        sys.exit(f"PATCH REFUSED: expected {count} occurrence(s), found {n}: {old[:90]!r}")
    return text.replace(old, new)


g = open(GEN, encoding="utf-8", newline="").read()
if "resume_state" in g:
    sys.exit("already patched: " + GEN)

# 1. run_windows: resume parameter, restore, per-segment checkpoint
g = sub(g, "def run_windows(wins, *, planner_factory, store, tracks, J, ds_log, ds_own, proxy, hmax, batch=32, device=\"cpu\", replay_chunks=(), tick0_check=True, state_cls=None, log=None, kb5=None, ticks=None):",
        "def run_windows(wins, *, planner_factory, store, tracks, J, ds_log, ds_own, proxy, hmax, batch=32, device=\"cpu\", replay_chunks=(), tick0_check=True, state_cls=None, log=None, kb5=None, ticks=None, resume=None):")
g = sub(g, """    for c in range(n_chunks):
        chunk = wins[c * batch:(c + 1) * batch]
        recs, t0c = rollout_chunk(chunk, planner=planner_factory(), **kw)""",
        """    c_start, seg_parts, seg_lognow, seg_from = 0, [], [], 0
    if resume is not None:                                        # DEEPBANK AM2 (execution only): resume at a banked chunk boundary
        c_start, rp, k0, replay = resume_load(resume, kb5, log)
        parts.extend(rp)
        seg_from = c_start
    for c in range(c_start, n_chunks):
        chunk = wins[c * batch:(c + 1) * batch]
        recs, t0c = rollout_chunk(chunk, planner=planner_factory(), **kw)""")
g = sub(g, """        parts.append(arr)
        if log and ((c + 1) % 25 == 0 or c + 1 == n_chunks):""",
        """        parts.append(arr)
        if resume is not None:
            seg_parts.append(arr)
            seg_lognow.append(np.stack([np.asarray(r["log_now"], np.float64) for r in recs]) if recs else np.zeros((0, 3), np.float64))
            if (c + 1) % resume["every"] == 0 and c + 1 < n_chunks:
                resume_save(resume, seg_from, c + 1, seg_parts, seg_lognow, k0, replay)
                seg_parts, seg_lognow, seg_from = [], [], c + 1
                if resume.get("stop_after") and c + 1 >= resume["stop_after"]:
                    raise SystemExit(75)                          # test hook: stop right after a checkpoint
        if log and ((c + 1) % 25 == 0 or c + 1 == n_chunks):""")

HELPERS = '''

# ------------------------------------------------------------------------------------------------ DEEPBANK AM2: chunk-level resume
def _resume_state_path(resume):
    return os.path.join(resume["dir"], "resume_state.json")


def resume_save(resume, c_from, c_to, seg_parts, seg_lognow, k0, replay):
    """Bank chunks [c_from, c_to) as one segment, then the state (atomically). The state lists every segment with its sha256."""
    import copy
    os.makedirs(resume["dir"], exist_ok=True)
    seg = {k: np.concatenate([p[k] for p in seg_parts]) for k in G.RECORD_FIELDS}
    seg["log_now"] = np.concatenate(seg_lognow) if seg_lognow else np.zeros((0, 3), np.float64)
    name = f"seg_{c_from:06d}_{c_to:06d}.npz"
    path = os.path.join(resume["dir"], name)
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, **seg)
    os.replace(path + ".tmp", path)
    sp = _resume_state_path(resume)
    st = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {"key": resume["key"], "segments": []}
    if st.get("key") != resume["key"]:
        st = {"key": resume["key"], "segments": []}
    st["segments"].append({"name": name, "from": c_from, "to": c_to, "sha256": G.sha256_file(path), "n_records": int(len(seg["ci"]))})
    st.update({"c_done": c_to, "k0": dict(k0), "replay": dict(replay), "causal_stats": copy.deepcopy(T1.CAUSAL_STATS)})
    with open(sp + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    os.replace(sp + ".tmp", sp)


def resume_load(resume, kb5, log):
    """(c_start, parts, k0, replay) from the banked state, or a fresh start when there is none or its key differs. Restores
    T1.CAUSAL_STATS and re-feeds K-B5 with the banked records in record order (its maxima and counts are chunking-invariant, its
    sha256 runs in record order)."""
    fresh = (0, [], {"checked": 0, "mismatch": 0}, {"chunks": 0, "windows": 0, "mismatch_chunks": 0})
    sp = _resume_state_path(resume)
    if not os.path.exists(sp):
        return fresh
    st = json.load(open(sp, encoding="utf-8"))
    if st.get("key") != resume["key"]:
        if log:
            log(f"RESUME ignored: state key {st.get('key')} != {resume['key']} (a different shard argv); starting at chunk 0")
        return fresh
    segs = list(st["segments"])
    if resume.get("mutant") == "drop-first-segment":
        segs = segs[1:]
    parts, c_expect = [], 0
    for s in st["segments"]:
        if s["from"] != c_expect:
            raise SystemExit(f"RESUME REFUSED: segment {s['name']} starts at {s['from']}, expected {c_expect}")
        c_expect = s["to"]
    for s in segs:
        p = os.path.join(resume["dir"], s["name"])
        if G.sha256_file(p) != s["sha256"]:
            raise SystemExit(f"RESUME REFUSED: {s['name']} sha256 differs from the state")
        z = np.load(p)
        arr = {k: np.asarray(z[k]) for k in G.RECORD_FIELDS}
        ln = np.asarray(z["log_now"], np.float64)
        if kb5 is not None:
            kb5.update([{"pose": arr["pose"][i], "log_now": ln[i], "reason": arr["reason"][i]} for i in range(len(ln))])
        parts.append(arr)
    T1.CAUSAL_STATS.clear()
    T1.CAUSAL_STATS.update(st["causal_stats"])
    resume["resumed_at"] = int(st["c_done"])
    resume["segments_loaded"] = len(segs)
    if log:
        log(f"RESUMED at chunk {st['c_done']} from {len(segs)} banked segment(s)")
    return int(st["c_done"]), parts, dict(st["k0"]), dict(st["replay"])

'''
g = sub(g, "\n\n# ------------------------------------------------------------------------------------------------ inputs", HELPERS + "\n# ------------------------------------------------------------------------------------------------ inputs")

# 2. cmd_gen: build the resume dict, pass it, record it, clean up
g = sub(g, """    kb5 = G.Kb5Accumulator()                                                            # K-B5, measured on the records this run makes
""", """    kb5 = G.Kb5Accumulator()                                                            # K-B5, measured on the records this run makes
    resume = None
    if getattr(a, "resume_dir", ""):                                                    # DEEPBANK AM2 (execution only)
        import hashlib
        drop = {"--resume-dir", "--resume-every", "--resume-stop-after", "--resume-mutant", "--out-dir"}
        av, skip = [], False
        for t in sys.argv[1:]:
            if skip:
                skip = False
                continue
            if t in drop:
                skip = True
                continue
            av.append(t)
        key = hashlib.sha256(json.dumps({"argv": av, "wsha": wsha, "n_wins_shard": len(wins_shard), "n_chunks": n_chunks, "ckpt": ckpt_sha,
                                         "replay": sorted(replay_chunks)}, sort_keys=True).encode()).hexdigest()[:16]
        resume = {"dir": a.resume_dir, "every": max(1, a.resume_every), "key": key, "stop_after": a.resume_stop_after, "mutant": a.resume_mutant}
""")
g = sub(g, "hmax=cfg.hmax, batch=a.batch, device=device, replay_chunks=replay_chunks, log=log, kb5=kb5, ticks=ticks)",
        "hmax=cfg.hmax, batch=a.batch, device=device, replay_chunks=replay_chunks, log=log, kb5=kb5, ticks=ticks, resume=resume)")
g = sub(g, """            "content_sha256": G.content_sha256(arrays), "seconds": {"rollout": t_roll, "total": time.time() - t_all}, "warnings": warnings}
""", """            "content_sha256": G.content_sha256(arrays), "seconds": {"rollout": t_roll, "total": time.time() - t_all}, "warnings": warnings}
    if resume is not None and resume.get("resumed_at"):
        prov["resume"] = {"resumed_at_chunk": resume["resumed_at"], "segments_loaded": resume["segments_loaded"], "key": resume["key"]}
""")
g = sub(g, """    log(f"wrote {stem}.npz  records {prov['n_records']}  coverage {cov['fraction']:.4f}  K-B0 {k0}  K-B1 {replay}")
""", """    log(f"wrote {stem}.npz  records {prov['n_records']}  coverage {cov['fraction']:.4f}  K-B0 {k0}  K-B1 {replay}")
    if resume is not None and os.path.isdir(resume["dir"]):                             # the shard is written: its resume segments are temp
        import shutil
        n_b = sum(os.path.getsize(os.path.join(resume["dir"], f)) for f in os.listdir(resume["dir"]))
        shutil.rmtree(resume["dir"])
        log(f"deleted resume temp {resume['dir']} ({n_b} B)")
""")

# 3. argparse
g = sub(g, """    g.add_argument("--dry-run", action="store_true", help="apply every guard, print the plan, write nothing")
""", """    g.add_argument("--resume-dir", default="", help="DEEPBANK AM2: bank the shard every --resume-every chunks here and resume from it after a kill (rows unchanged; deleted once the shard is written)")
    g.add_argument("--resume-every", type=int, default=100)
    g.add_argument("--resume-stop-after", type=int, default=0, help=argparse.SUPPRESS)
    g.add_argument("--resume-mutant", choices=("none", "drop-first-segment"), default="none", help=argparse.SUPPRESS)
    g.add_argument("--dry-run", action="store_true", help="apply every guard, print the plan, write nothing")
""")
open(GEN, "w", encoding="utf-8", newline="").write(g)
print("patched", GEN)

# 4. driver: --resume-every N passes a per-shard resume dir
d = open(DRV, encoding="utf-8", newline="").read()
if "--resume-every" not in d:
    d = sub(d, """            running[k] = subprocess.Popen(base + ["--shard", str(k)], env=env(a.threads)""",
            """            rs = ["--resume-dir", f"{out}/resume_{k:03d}", "--resume-every", str(a.resume_every)] if a.resume_every > 0 else []      # DEEPBANK AM2: a shed loses at most --resume-every chunks
            running[k] = subprocess.Popen(base + ["--shard", str(k)] + rs, env=env(a.threads)""")
    d = sub(d, """    ap.add_argument("--max-par", type=int, default=2,""", """    ap.add_argument("--resume-every", type=int, default=0, help="DEEPBANK AM2: chunks per banked resume segment inside a shard (0 = off)")
    ap.add_argument("--max-par", type=int, default=2,""")
    open(DRV, "w", encoding="utf-8", newline="").write(d)
    print("patched", DRV)

c = open(CHN, encoding="utf-8", newline="").read()
print("chain bank-step lines:", [ln.strip()[:160] for ln in c.splitlines() if "--max-par" in ln])
