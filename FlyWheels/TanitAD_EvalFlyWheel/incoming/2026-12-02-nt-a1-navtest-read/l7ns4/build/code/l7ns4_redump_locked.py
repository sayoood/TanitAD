#!/usr/bin/env python3
"""l7ns4_redump_locked -- L7-NS-4 W2 driver: the mask + q re-dump of the 5,000-token bank and the 2 x 2,089 sample, on the DEV BOX (the bank's own device),
under the dev-box GPU lock (never pre-empting; modelled on E:/Projects/TanitAD-artifacts/mm/a1x_pinned_locked.py).

    python l7ns4_redump_locked.py run                 # full re-dump; waits (poll 15 s, 600 s rounds, up to 48 h) for the lock; releases in ``finally``
    python l7ns4_redump_locked.py smoke-cpu [N=5]     # N bank tokens on CPU (CUDA_VISIBLE_DEVICES=-1, no lock): plumbing + I5 + approximate fan agreement
    python l7ns4_redump_locked.py verify              # CPU only: merge-check + C-FAN + C-MASK on whatever is already dumped

Output root ``C:/Users/Admin/l7ns4_work/redump`` (HANDOFF.md names it):  bank/ sample_s0/ sample_s1/ each with fan_<arm>.npz, q_<arm>.npz, fan_dump_mask_record
(per chunk), markers/ and the controls ``C_FAN.json`` / ``C_MASK.json``.  Chunk dirs (own temp data) are deleted by literal path after the verified merge.
Resumable: every chunk has a marker; a restart redoes only unfinished chunks.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

W2 = "C:/Users/Admin/l7ns2_work"
W4 = "C:/Users/Admin/l7ns4_work"
OUT = W4 + "/redump"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
G = W2 + "/gpu"
CK, CFG = G + "/ckpt_ema_12478.pt", G + "/config.json"
CK_MD5, CFG_MD5 = "0dcb5056cde01233cb43185d52cb0118", "4ce2c77230dc4e802e78b39ce05af916"
R7CODE = G + "/lgs_tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code"
X2P = "E:/Projects/TanitAD-artifacts/mm/x2pod"
L7B = X2P + "/l7ns2_build"
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ROAD = "E:/Projects/TanitAD/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json"
MIN_FREE_GB = 8.0
DEADLINE_S = 48 * 3600
ENV = dict(os.environ, TANITAD_REPO=G + "/lgs_tree", R8_LAUNCH_TREE=G + "/lgs_tree", R8_BATTERY_CODE=L7B + "/code/r8batt_ef",
           FANHEAD_CODE=X2P + "/fanhead_build/code", L7NS1_CODE=X2P + "/l7ns1_build/code", PYTHONDONTWRITEBYTECODE="1")
ORIG_KEYS = ("token", "seed", "anchor_logits", "anchor_traj", "reach_keep", "refined_logits", "sel_idx", "sel_score", "traj")
Q_KEYS = ("token", "seed", "q", "refined_logits", "conf_pre")
MASK_KEYS = ("ceil_keep", "r8_emit_keep", "sel_score_v3")


def say(m):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), m, flush=True)


def free_gb():
    return shutil.disk_usage("C:/").free / 2 ** 30


def datasets():
    tb = json.load(open(L7B + "/trainbank/TRAINBANK_TOKENS.json", encoding="utf-8"))
    smp = json.load(open(W2 + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json", encoding="utf-8"))
    bank = dict(name="bank", arm="R8_LEGAL", tokens=sorted(tb["tokens"]), chunk=500, inputs=W2 + "/inputs/bank_inputs.json.gz", bank1=W2 + "/bank",
                logs=W2 + "/openscene/navsim_logs/trainval", banked_fan=W2 + "/fans/bank/fan_R8_LEGAL.npz", banked_q=W2 + "/fans/bank/q_R8_LEGAL.npz")
    sinp = dict(inputs=W2 + "/sample/inputs/navtrain_sample_inputs.json.gz", bank1=W2 + "/sample/frame_bank", logs=W2 + "/sample/openscene/navsim_logs/trainval",
                tokens=sorted(smp["tokens"]), chunk=525)
    s0 = dict(name="sample_s0", arm="R8_LEGAL", banked_fan=W2 + "/fans/sample/fan_R8_LEGAL.npz", banked_q=W2 + "/fans/sample/q_R8_LEGAL.npz", **sinp)
    s1 = dict(name="sample_s1", arm="R8_LEGAL_s1", banked_fan=W2 + "/fans/sample_s1/fan_R8_LEGAL_s1.npz", banked_q=W2 + "/fans/sample_s1/q_R8_LEGAL_s1.npz", **sinp)
    return [bank, s0, s1]


def marker(ds, step, text=""):
    d = f"{OUT}/{ds['name']}/markers"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/{step}.done", "w").write(text or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def has(ds, step):
    return os.path.exists(f"{OUT}/{ds['name']}/markers/{step}.done")


def dump_chunk(ds, toks, out, device, lock_tok):
    os.makedirs(out, exist_ok=True)
    tf = f"{out}/tokens.json"
    json.dump({"tokens": list(toks)}, open(tf, "w"))
    cmd = [PY, HERE + "/fan_dump_mask.py", G + "/pkg/code", "--fan-dump", "on", "--expect-n", "149", "--q-expect-passes", "2", "--q-expect-parts", "117,32",
           "--i5-abort-first", "20", "--",
           "--split", "navtrain", "--arms", ds["arm"], "--inputs", ds["inputs"], "--bank1", ds["bank1"], "--bank1-kind", "navtest", "--logs-root", ds["logs"],
           "--road-plane", ROAD, "--ckpt", CK, "--config", CFG, "--ckpt-md5", CK_MD5,
           "--label", f"L7-NS-4 mask re-dump {ds['name']} (train/sample tokens; never a result)", "--device", device, "--precision", "auto", "--threads", "6",
           "--out", out, "--tokens-file", tf]
    env = dict(ENV)
    if device == "cuda":
        cmd += ["--gpu-lock-token", lock_tok]
    else:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    t0 = time.time()
    with open(f"{out}/bridge.log", "ab") as lf:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=8 * 3600).returncode
    wall = time.time() - t0
    ok = rc == 0 and os.path.exists(f"{out}/fan_{ds['arm']}.npz") and os.path.exists(f"{out}/q_{ds['arm']}.npz")
    if ok:
        z = np.load(f"{out}/fan_{ds['arm']}.npz")
        ok = set(map(str, z["token"])) == set(toks) and all(k in z.files for k in MASK_KEYS + ("i5_agree",))
    json.dump({"arm": ds["arm"], "n_tokens": len(toks), "rc": rc, "wall_s": round(wall, 1), "device": device, "ok": bool(ok)}, open(f"{out}/RUN.json", "w"))
    say(f"dump {out}: n={len(toks)} rc={rc} wall {wall:.0f} s ok={ok}")
    if not ok:
        raise RuntimeError(f"dump {out} failed rc={rc}; see {out}/bridge.log")
    return wall


def merge(ds, chunks_root, final_dir):
    arm = ds["arm"]
    os.makedirs(final_dir, exist_ok=True)
    dirs = sorted(os.listdir(chunks_root))
    fz = [np.load(f"{chunks_root}/{d}/fan_{arm}.npz") for d in dirs]
    qz = [np.load(f"{chunks_root}/{d}/q_{arm}.npz") for d in dirs]
    keys = [k for k in fz[0].files if k not in ("arm", "n_candidates")]
    fan = {k: np.concatenate([z[k] for z in fz]) for k in keys}
    q = {k: np.concatenate([z[k] for z in qz]) for k in Q_KEYS}
    order = np.argsort(fan["token"])
    fan = {k: v[order] for k, v in fan.items()}
    q = {k: v[order] for k, v in q.items()}
    assert list(fan["token"]) == list(q["token"]), "q token order != fan order"
    fan["arm"], fan["n_candidates"] = fz[0]["arm"], fz[0]["n_candidates"]
    np.savez(f"{final_dir}/fan_{arm}.npz", **fan)
    np.savez(f"{final_dir}/q_{arm}.npz", **q)
    f2, q2 = np.load(f"{final_dir}/fan_{arm}.npz"), np.load(f"{final_dir}/q_{arm}.npz")
    ok = all(np.array_equal(f2[k], fan[k]) for k in keys) and all(np.array_equal(q2[k], q[k]) for k in Q_KEYS)
    if not ok:
        raise RuntimeError("merged re-read mismatch")
    return {"n_tokens": int(len(fan["token"])), "chunks": dirs, "reread_equal": True}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def compare_to_bank(fan_path, q_path, banked_fan, banked_q, only_tokens=None):
    """C-FAN: the re-dump's ORIGINAL keys vs the banked dump, by token.  bit_exact = byte equality of every key (same device class required)."""
    a, b = np.load(fan_path), np.load(banked_fan)
    qa, qb = np.load(q_path), np.load(banked_q)
    tb = {str(t): i for i, t in enumerate(b["token"])}
    tqb = {str(t): i for i, t in enumerate(qb["token"])}
    ta = [str(t) for t in a["token"]]
    ia = [i for i, t in enumerate(ta) if t in tb and (only_tokens is None or t in only_tokens)]
    ib = [tb[ta[i]] for i in ia]
    qia = [i for i, t in enumerate([str(t) for t in qa["token"]]) if t in tqb and (only_tokens is None or t in only_tokens)]
    qib = [tqb[str(qa["token"][i])] for i in qia]
    res = {"n_tokens_compared": len(ia), "keys": {}}
    for k in ORIG_KEYS[1:]:
        x, y = a[k][ia], b[k][ib]
        exact = bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes())
        rec = {"bit_exact": exact}
        if not exact and x.shape == y.shape and x.dtype.kind == "f":
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            rec["max_abs_diff"], rec["median_abs_diff"] = float(d.max()), float(np.median(d))
        res["keys"][k] = rec
    for k in ("q", "conf_pre"):
        x, y = qa[k][qia], qb[k][qib]
        exact = bool(x.shape == y.shape and x.tobytes() == y.tobytes())
        rec = {"bit_exact": exact}
        if not exact and x.shape == y.shape:
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            rec["max_abs_diff"], rec["median_abs_diff"] = float(d.max()), float(np.median(d))
        res["keys"][k] = rec
    per_tok = np.ones(len(ia), bool)
    for k in ORIG_KEYS[1:]:
        x, y = a[k][ia], b[k][ib]
        per_tok &= (x.reshape(len(ia), -1) == y.reshape(len(ia), -1)).all(axis=1)
    res["frac_tokens_all_fan_keys_bit_exact"] = float(per_tok.mean()) if len(ia) else None
    res["sel_idx_agreement"] = float(np.mean(a["sel_idx"][ia] == b["sel_idx"][ib])) if len(ia) else None
    if len(ia):
        ea, eb = a["anchor_traj"][ia][:, :, -1, :].astype(np.float64), b["anchor_traj"][ib][:, :, -1, :].astype(np.float64)
        res["max_candidate_endpoint_diff_m"] = float(np.linalg.norm(ea - eb, axis=-1).max())
    res["pass_bit_exact"] = bool(len(ia) > 0 and all(v["bit_exact"] for v in res["keys"].values()))
    return res


def c_mask(fan_path):
    """C-MASK (corrected 2026-12-04, see README): A1's emitted sel_idx is argmax of the e9 ranking over ``sel_score_v3`` (refc_v3.py:2631-2638), NOT of ``sel_score``.
    masked_agreement = argmax(e9_rank_np(sel_score_v3, reach, ceil, emit)) vs sel_idx (must be 100 %).  Reported beside it: the card's literal reading
    (argmax of the BASE ``sel_score`` over the survivors) and the unmasked variants; the MUTATION arm drops the masks."""
    sys.path.insert(0, HERE)
    from fan_dump_mask import e9_rank_np
    z = np.load(fan_path)
    ss, v3, si = z["sel_score"], z["sel_score_v3"], z["sel_idx"]
    rk = np.stack([e9_rank_np(v3[i], z["reach_keep"][i], z["ceil_keep"][i], z["r8_emit_keep"][i]) for i in range(len(si))])
    keep = np.isfinite(rk)
    e9 = rk.argmax(1)
    base_masked = np.where(keep, ss, -np.inf).argmax(1)
    return {"n_tokens": int(len(si)), "masked_agreement": float((e9 == si).mean()), "n_disagree_masked": int((e9 != si).sum()),
            "mutation_v3_unmasked_agreement": float((v3.argmax(1) == si).mean()),
            "card_literal_base_sel_score_masked_agreement": float((base_masked == si).mean()),
            "base_sel_score_unmasked_agreement": float((ss.argmax(1) == si).mean()),
            "n_empty_survivor_rows": int((~(z["reach_keep"].astype(bool) & z["ceil_keep"].astype(bool) & z["r8_emit_keep"].astype(bool)).any(1)).sum()),
            "survivors_mean": float(keep.sum(1).mean()), "survivors_min": int(keep.sum(1).min()),
            "i5_agree_stored_rate": float(z["i5_agree"].mean()) if "i5_agree" in z.files else None,
            "pass": bool((e9 == si).all()), "mutation_goes_red": bool((v3.argmax(1) == si).mean() <= 0.90)}


def acquire_lock():
    sys.path.insert(0, R7CODE)
    import gpu_lock
    t0, n = time.time(), 0
    while True:
        if time.time() - t0 > DEADLINE_S:
            say("L7NS4LOCK-REFUSED no GPU lock in 48 h")
            sys.exit(7)
        if free_gb() < MIN_FREE_GB + 2:
            say(f"waiting: C: free {free_gb():.1f} GB < {MIN_FREE_GB + 2}")
            time.sleep(120)
            continue
        tok = gpu_lock.acquire("l7ns4-mask-redump", 600, poll_s=15, log=lambda m: None)
        n += 1
        if tok:
            return gpu_lock, tok
        if n % 3 == 1:
            say(f"waiting for the dev-box GPU lock (holder {gpu_lock.read()})")


def check_ckpt():
    for p, m in ((CK, CK_MD5), (CFG, CFG_MD5)):
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h != m:
            say(f"REFUSED md5 {p}")
            sys.exit(72)


def finalize(ds):
    """merge chunks (verified) -> final files; delete the chunk dirs (own temp) by literal path; C-FAN + C-MASK for this dataset."""
    fin = f"{OUT}/{ds['name']}"
    cr = f"{fin}/chunks"
    if not has(ds, "merged"):
        rec = merge(ds, cr, fin)
        json.dump(rec, open(f"{fin}/MERGE.json", "w"))
        sz = 0
        for r, _, fs in os.walk(cr):
            sz += sum(os.path.getsize(os.path.join(r, f)) for f in fs if f.endswith(".npz"))
        assert os.path.isdir(cr) and cr.startswith(OUT + "/")
        shutil.rmtree(cr)
        with open(f"{OUT}/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{cr}\t{sz}\tchunk npz after verified merge\n")
        marker(ds, "merged")
    cf = compare_to_bank(f"{fin}/fan_{ds['arm']}.npz", f"{fin}/q_{ds['arm']}.npz", ds["banked_fan"], ds["banked_q"])
    cf["control"], cf["dataset"], cf["device"] = "C-FAN", ds["name"], "dev box RTX 4060 (the bank's own device)"
    cm = c_mask(f"{fin}/fan_{ds['arm']}.npz")
    cm["control"], cm["dataset"] = "C-MASK", ds["name"]
    json.dump(cf, open(f"{fin}/C_FAN.json", "w"), indent=1)
    json.dump(cm, open(f"{fin}/C_MASK.json", "w"), indent=1)
    say(f"{ds['name']}: C-FAN bit_exact={cf['pass_bit_exact']} sel_agree={cf['sel_idx_agreement']} | C-MASK agreement={cm['masked_agreement']} mutation={cm['mutation_unmasked_agreement']}")
    return cf, cm


def cmd_run():
    check_ckpt()
    dss = datasets()
    todo = [(d, i) for d in dss for i in range(0, (len(d["tokens"]) + d["chunk"] - 1) // d["chunk"]) if not has(d, f"c{i:02d}")]
    if todo:
        gpu_lock, tok = acquire_lock()
        say(f"L7NS4LOCK-HELD {tok}")
        try:
            for d, i in todo:
                if free_gb() < MIN_FREE_GB:
                    say("STOPPED: C: below floor")
                    sys.exit(40)
                if not gpu_lock.held_by(tok):
                    say("lock lost; stopping (never continue without the lock)")
                    sys.exit(41)
                toks = d["tokens"][i * d["chunk"]:(i + 1) * d["chunk"]]
                dump_chunk(d, toks, f"{OUT}/{d['name']}/chunks/c{i:02d}", "cuda", tok)
                marker(d, f"c{i:02d}")
        finally:
            say(f"L7NS4LOCK-RELEASED {gpu_lock.release(tok)}")
    allrec = {}
    for d in dss:
        cf, cm = finalize(d)
        allrec[d["name"]] = {"C_FAN_bit_exact": cf["pass_bit_exact"], "C_MASK_pass": cm["pass"], "masked_agreement": cm["masked_agreement"]}
    json.dump(allrec, open(f"{OUT}/REDUMP_DONE.json", "w"), indent=1)
    say("REDUMP DONE " + json.dumps(allrec))


def cmd_verify():
    allrec = {}
    for d in datasets():
        if has(d, "merged") or os.path.isdir(f"{OUT}/{d['name']}/chunks"):
            cf, cm = finalize(d)
            allrec[d["name"]] = {"C_FAN_bit_exact": cf["pass_bit_exact"], "C_MASK_pass": cm["pass"]}
    print(json.dumps(allrec))


def cmd_smoke(n):
    check_ckpt()
    d = datasets()[0]
    toks = d["tokens"][:: max(1, len(d["tokens"]) // n)][:n]
    out = f"{W4}/smoke_cpu"
    if os.path.isdir(out):
        shutil.rmtree(out)
    dump_chunk(d, toks, out, "cpu", "")
    cf = compare_to_bank(f"{out}/fan_{d['arm']}.npz", f"{out}/q_{d['arm']}.npz", d["banked_fan"], d["banked_q"])
    cm = c_mask(f"{out}/fan_{d['arm']}.npz")
    rec = {"tokens": toks, "device": "CPU (the bank was dumped on the 4060: cross-device fans differ, K5; bit-exactness is the GPU C-FAN, not this)", "cfan_vs_bank": cf,
           "cmask": cm, "mask_record": json.load(open(f"{out}/fan_dump_mask_record.json"))}
    json.dump(rec, open(f"{W4}/smoke_cpu_result.json", "w"), indent=1)
    print(json.dumps({"sel_idx_agreement": cf["sel_idx_agreement"], "max_endpoint_diff_m": cf.get("max_candidate_endpoint_diff_m"), "cmask": cm}, indent=1))


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "run":
        cmd_run()
    elif c == "verify":
        cmd_verify()
    elif c == "smoke-cpu":
        cmd_smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        sys.exit(__doc__)
