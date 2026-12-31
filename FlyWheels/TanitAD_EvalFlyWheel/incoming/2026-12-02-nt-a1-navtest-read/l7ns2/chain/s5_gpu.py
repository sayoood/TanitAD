"""S5 GPU stage (armed, waits). Never runs CUDA without the shared lock, never pre-empts another session's job.
 1. wait: wait_idle_l7ns2.py rule (VRAM < 3,500 MiB, no other trainer process; each call polls <= 10 min) re-polled every 5 min for up to 24 h, then gpu_lock.acquire(wait 0).
 2. holding the lock: K3 (50 bank tokens dumped twice), bank dump (5,000 tokens, s0, 10 chunks of 500), K5 sample dump (2,089 tokens, s0, 4 chunks); record the 4060 s/token. Release (finally).
 3. no lock needed (CPU only): K3 compare, K4 (q_identity.py pre-graft + its mutation arm on 200 bank tokens), K5 compare vs the banked pod fans.
Each step has a marker (S5.<step>.done) so a restart resumes. The fan_dump_q.py / bridge call is devbox_qdump_smoke.sh's, with the bank / sample paths."""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

G = W + "/gpu"
CK, CFG = G + "/ckpt_ema_12478.pt", G + "/config.json"
CK_MD5, CFG_MD5 = "0dcb5056cde01233cb43185d52cb0118", "4ce2c77230dc4e802e78b39ce05af916"
R7CODE = G + "/lgs_tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code"
ROAD = "E:/Projects/TanitAD/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json"
FANS = W + "/fans"
BANKED_FAN = X2 + "/fanhead_out/workspace/r8ns/nt/x2x3/fanhead/roll_fh12478/bridge/fan_R8_LEGAL.npz"
ENV = dict(os.environ, TANITAD_REPO=G + "/lgs_tree", R8_LAUNCH_TREE=G + "/lgs_tree", R8_BATTERY_CODE=BUILD + "/code/r8batt_ef",
           FANHEAD_CODE=X2 + "/fanhead_build/code", PYTHONDONTWRITEBYTECODE="1")
ARRAYS_FAN = ("token", "seed", "anchor_logits", "anchor_traj", "reach_keep", "refined_logits", "sel_idx", "sel_score", "traj")
DATASETS = {
    "bank": dict(inputs=W + "/inputs/bank_inputs.json.gz", bank1=BANK, logs=W + "/openscene/navsim_logs/trainval",
                 tokens=sorted(load_tokens()["tokens"]), chunk=500),
}


def sample_ds():
    s = json.load(open(W + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json", encoding="utf-8"))
    return dict(inputs=W + "/sample/inputs/navtrain_sample_inputs.json.gz", bank1=W + "/sample/frame_bank",
                logs=W + "/sample/openscene/navsim_logs/trainval", tokens=sorted(s["tokens"]), chunk=525)


def done(step):
    return has(f"S5.{step}.done")


def acquire_lock():
    sys.path.insert(0, R7CODE)
    import gpu_lock
    t0f = f"{MARK}/S5.t0"
    if not os.path.exists(t0f):
        open(t0f, "w").write(str(time.time()))
    t0 = float(open(t0f).read())
    n = 0
    while True:
        if time.time() - t0 > 24 * 3600:
            marker("S5.TIMEOUT", "24 h without an idle GPU / lock")
            status("S5 TIMEOUT: GPU never idle in 24 h")
            sys.exit(71)
        need_free("S5-wait", 1.0)
        rc, txt = sh([PY, BUILD + "/code/wait_idle_l7ns2.py"], "s5_wait", timeout=1500)
        last = [ln for ln in txt.splitlines() if ln.startswith("[wait_idle]")][-1:]
        n += 1
        status(f"S5 waiting for the GPU (poll {n}, {(time.time() - t0) / 3600:.1f} h): wait_idle rc={rc} {last[0] if last else ''}")
        if rc == 0 and mem_gb()[1] < 5.0:
            log(f"S5 GPU idle but free commit {mem_gb()[1]:.1f} GB < 5: not taking the lock yet", "s5_gpu")
        elif rc == 0:
            tok = gpu_lock.acquire("l7ns2-trainbank-dump", 0, log=lambda m: None)
            if tok:
                log(f"S5 lock acquired {tok}", "s5_gpu")
                return gpu_lock, tok
            log("S5 wait_idle ok but lock refused (held / python on the card); re-poll", "s5_gpu")
        time.sleep(300)


def dump(tag, ds, toks, out, tok):
    """One fan_dump_q.py run for the token list; returns wall seconds. Resumable at the caller (marker)."""
    os.makedirs(out, exist_ok=True)
    tf = f"{out}/tokens.json"
    json.dump({"tokens": list(toks)}, open(tf, "w"))
    cmd = [PY, BUILD + "/../l7ns1_build/code/fan_dump_q.py", G + "/pkg/code", "--fan-dump", "on", "--expect-n", "149", "--q-expect-passes", "2", "--q-expect-parts", "117,32", "--",
           "--split", "navtrain", "--arms", "R8_LEGAL", "--inputs", ds["inputs"], "--bank1", ds["bank1"], "--bank1-kind", "navtest", "--logs-root", ds["logs"],
           "--road-plane", ROAD, "--ckpt", CK, "--config", CFG, "--ckpt-md5", CK_MD5, "--label", f"L7-NS-2 {tag} (train/sample tokens; never a result)",
           "--device", "cuda", "--precision", "auto", "--threads", "6", "--out", out, "--tokens-file", tf, "--gpu-lock-token", tok]
    t0 = time.time()
    with open(f"{out}/bridge.log", "ab") as lf:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=ENV, timeout=8 * 3600).returncode
    wall = time.time() - t0
    ok = rc == 0 and os.path.exists(f"{out}/fan_R8_LEGAL.npz") and os.path.exists(f"{out}/q_R8_LEGAL.npz")
    if ok:
        z = np.load(f"{out}/fan_R8_LEGAL.npz")
        ok = len(z["token"]) == len(toks) and set(map(str, z["token"])) == set(toks)
    json.dump({"tag": tag, "n_tokens": len(toks), "rc": rc, "wall_s": round(wall, 1), "s_per_token_incl_startup": round(wall / len(toks), 3), "ok": bool(ok)},
              open(f"{out}/RUN.json", "w"))
    log(f"S5 dump {tag}: n={len(toks)} rc={rc} wall {wall:.0f} s = {wall / len(toks):.2f} s/token incl. startup, ok={ok}", "s5_gpu")
    if not ok:
        raise RuntimeError(f"dump {tag} failed rc={rc}; see {out}/bridge.log")
    return wall


def run_chunks(name, ds, tok):
    toks, n = ds["tokens"], ds["chunk"]
    chunks = [toks[i:i + n] for i in range(0, len(toks), n)]
    for i, ch in enumerate(chunks):
        step = f"{name}_c{i:02d}"
        if done(step):
            continue
        if free_gb() < MIN_FREE_GB:
            marker("STOPPED_C_LOW", "S5 chunk loop")
            raise SystemExit(40)
        dump(step, ds, ch, f"{FANS}/{name}_chunks/c{i:02d}", tok)
        marker(f"S5.{step}.done")
        status(f"S5 dump {name}: chunk {i + 1}/{len(chunks)} done")


def merge(name, ds):
    """Merge the chunk fan/q files in sorted-token order into FANS/<name>/{fan,q}_R8_LEGAL.npz; verify by re-reading; keep the chunk dirs until verified."""
    out = f"{FANS}/{name}"
    os.makedirs(out, exist_ok=True)
    toks = ds["tokens"]
    dirs = sorted(d for d in os.listdir(f"{FANS}/{name}_chunks"))
    fz = [np.load(f"{FANS}/{name}_chunks/{d}/fan_R8_LEGAL.npz") for d in dirs]
    qz = [np.load(f"{FANS}/{name}_chunks/{d}/q_R8_LEGAL.npz") for d in dirs]
    fan = {k: np.concatenate([z[k] for z in fz]) for k in ARRAYS_FAN}
    q = {k: np.concatenate([z[k] for z in qz]) for k in ("token", "seed", "q", "refined_logits", "conf_pre")}
    order = np.argsort(fan["token"])
    assert list(fan["token"][order]) == list(toks), "merged token set != expected"
    assert list(q["token"]) == list(fan["token"]), "q token order != fan order"
    fan = {k: v[order] for k, v in fan.items()}
    q = {k: v[order] for k, v in q.items()}
    fan["arm"], fan["n_candidates"] = fz[0]["arm"], fz[0]["n_candidates"]
    np.savez(f"{out}/fan_R8_LEGAL.npz", **fan)
    np.savez(f"{out}/q_R8_LEGAL.npz", **q)
    f2, q2 = np.load(f"{out}/fan_R8_LEGAL.npz"), np.load(f"{out}/q_R8_LEGAL.npz")
    ok = all(np.array_equal(f2[k], fan[k]) for k in ARRAYS_FAN) and all(np.array_equal(q2[k], q[k]) for k in q)
    ok = ok and len(f2["token"]) == len(toks)
    json.dump({"name": name, "n_tokens": len(toks), "chunks": dirs, "merged_reread_equal": bool(ok), "q_shape": list(q["q"].shape)}, open(f"{out}/MERGE.json", "w"))
    if not ok:
        raise RuntimeError(f"merge {name} re-read mismatch")
    return out


def cmp_runs(a, b):
    za, zb = np.load(a), np.load(b)
    keys = sorted(set(za.files) | set(zb.files))
    res = {}
    for k in keys:
        if k not in za.files or k not in zb.files:
            res[k] = "missing in one"
            continue
        x, y = za[k], zb[k]
        res[k] = bool(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes())
    return res


def k3():
    toks = DATASETS["bank"]["tokens"][::100]
    assert len(toks) == 50
    ra = cmp_runs(f"{FANS}/k3_a/fan_R8_LEGAL.npz", f"{FANS}/k3_b/fan_R8_LEGAL.npz")
    rb = cmp_runs(f"{FANS}/k3_a/q_R8_LEGAL.npz", f"{FANS}/k3_b/q_R8_LEGAL.npz")
    ja, jb = json.load(open(f"{FANS}/k3_a/RUN.json")), json.load(open(f"{FANS}/k3_b/RUN.json"))
    rec = {"control": "K3 determinism: 50 bank tokens dumped twice (s0, R8_LEGAL, same lock hold)", "tokens": toks[:3] + ["..."], "n": 50, "fan_bit_identical_by_key": ra,
           "q_bit_identical_by_key": rb, "run_a": ja, "run_b": jb, "pass": bool(all(v is True for v in ra.values()) and all(v is True for v in rb.values()))}
    json.dump(rec, open(f"{CONTROLS}/K3.json", "w", encoding="utf-8"), indent=1)
    return rec


def k5():
    a = np.load(f"{FANS}/sample/fan_R8_LEGAL.npz")
    b = np.load(BANKED_FAN)
    ta, tb = [str(t) for t in a["token"]], {str(t): i for i, t in enumerate(b["token"])}
    ia = [i for i, t in enumerate(ta) if t in tb]
    ib = [tb[ta[i]] for i in ia]
    sel_agree = float(np.mean(a["sel_idx"][ia] == b["sel_idx"][ib]))
    ea, eb = a["anchor_traj"][ia][:, :, -1, :], b["anchor_traj"][ib][:, :, -1, :]
    endpoint = np.linalg.norm(ea.astype(np.float64) - eb.astype(np.float64), axis=-1)
    allk = np.abs(a["anchor_traj"][ia].astype(np.float64) - b["anchor_traj"][ib].astype(np.float64)).max()
    rl = np.abs(a["refined_logits"][ia].astype(np.float64) - b["refined_logits"][ib].astype(np.float64)).max()
    rec = {"control": "K5 cross-device fan identity on the sample (dev box 4060 s0 vs banked pod fans, R8_LEGAL s0)", "n_common_tokens": len(ia), "n_expected": 2089,
           "sel_idx_agreement": sel_agree, "max_candidate_endpoint_diff_m": float(endpoint.max()), "max_any_knot_abs_diff_m": float(allk), "max_refined_logits_abs_diff": float(rl),
           "n_tokens_sel_idx_differs": int((a["sel_idx"][ia] != b["sel_idx"][ib]).sum()), "rule": "sel_idx agreement >= 0.995 AND max endpoint diff <= 0.01 m",
           "banked_fan": BANKED_FAN, "banked_fan_md5": hashlib.md5(open(BANKED_FAN, "rb").read()).hexdigest()}
    rec["pass"] = bool(len(ia) == 2089 and sel_agree >= 0.995 and rec["max_candidate_endpoint_diff_m"] <= 0.01)
    rec["evaluation_set"] = "pod_banked" if rec["pass"] else "devbox"
    rec["consequence"] = ("PASS: the banked pod fans and scores are the evaluation set" if rec["pass"] else
                          "FAIL: re-score the dev-box sample fans with the sample metric cache; BOTH evaluations are reported, the dev-box one deciding")
    json.dump(rec, open(f"{CONTROLS}/K5.json", "w", encoding="utf-8"), indent=1)
    return rec


def k4():
    z = np.load(f"{FANS}/bank_chunks/c00/q_R8_LEGAL.npz")
    idx = np.arange(0, len(z["token"]), 2)[:200]
    sub = f"{FANS}/k4_q_sub200.npz"
    np.savez(sub, **{k: z[k][idx] for k in ("token", "seed", "q", "refined_logits", "conf_pre")})
    out = f"{CONTROLS}/../q_identity_K4_detail.json"
    rc, txt = sh([PY, BUILD + "/../l7ns1_build/code/q_identity.py", "--ckpt", CK, "--q-s0", sub, "--out", out, "--form", "pre_graft", "--expect-n", "200"], "s5_k4",
                 env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    r = json.load(open(out, encoding="utf-8"))
    rec = {"control": "K4 q identity: L7-NS-1 Q1 (pre-graft form) on 200 bank tokens + Q1-MUT", "n_tokens": 200, "q_identity_rc": rc, "Q1_pass": r.get("Q1_pass"),
           "Q1_MUT_pass": r.get("Q1_MUT_pass"), "pre_graft_pass": r.get("Q1_pre_graft_pass_all_seeds"), "strict_pass_(reported_only)": r.get("Q1_strict_pass_all_seeds"),
           "detail_json": out, "line": txt.strip().splitlines()[-1] if txt.strip() else "", "pass": bool(r.get("pass"))}
    json.dump(rec, open(f"{CONTROLS}/K4.json", "w", encoding="utf-8"), indent=1)
    return rec


def main():
    if has("S5.DONE"):
        return
    for need in ("S2.DONE", "S3.DONE", "S1b.DONE"):
        if not has(need):
            raise SystemExit(f"S5 needs {need}")
    for p, m in ((CK, CK_MD5), (CFG, CFG_MD5)):
        if md5(p) != m:
            marker("S5.REFUSED", f"md5 {p}")
            sys.exit(72)
    ds_b, ds_s = DATASETS["bank"], sample_ds()
    todo = [s for s in (["k3_a", "k3_b"] + [f"bank_c{i:02d}" for i in range(10)] + [f"sample_c{i:02d}" for i in range(4)]) if not done(s)]
    if todo:
        gpu_lock, tok = acquire_lock()
        try:
            status("S5 holding the GPU lock: K3 dumps")
            k3t = ds_b["tokens"][::100]
            for s in ("k3_a", "k3_b"):
                if not done(s):
                    dump(s, ds_b, k3t, f"{FANS}/{s}", tok)
                    marker(f"S5.{s}.done")
            status("S5 holding the GPU lock: bank dump")
            run_chunks("bank", ds_b, tok)
            status("S5 holding the GPU lock: sample dump (K5)")
            ds_s["chunk"] = 525
            run_chunks("sample", ds_s, tok)
        finally:
            log(f"S5 lock release: {gpu_lock.release(tok)}", "s5_gpu")
    # ---- no GPU from here
    k3r = k3()
    k4r = k4()
    merge("bank", ds_b)
    merge("sample", ds_s)
    k5r = k5()
    runs = [json.load(open(f"{FANS}/bank_chunks/c{i:02d}/RUN.json")) for i in range(10)]
    wall = sum(r["wall_s"] for r in runs)
    rate = {"bank_5000_wall_s": round(wall, 1), "bank_s_per_token_incl_chunk_startup": round(wall / 5000, 3),
            "k3_run_a_s_per_token": json.load(open(f"{FANS}/k3_a/RUN.json"))["s_per_token_incl_startup"],
            "sample_2089_wall_s": round(sum(json.load(open(f"{FANS}/sample_chunks/c{i:02d}/RUN.json"))["wall_s"] for i in range(4)), 1), "device": "RTX 4060 8 GB",
            "class": "MEASURED (this run)"}
    json.dump(rate, open(f"{CONTROLS}/GPU_RATE_4060.json", "w"), indent=1)
    marker("S5.DONE", f"K3 {k3r['pass']} K4 {k4r['pass']} K5 {k5r['pass']}; 4060 {rate['bank_s_per_token_incl_chunk_startup']} s/token")
    status(f"S5 DONE K3 {k3r['pass']} K4 {k4r['pass']} K5 {k5r['pass']}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        import traceback
        log("S5 FAILED: " + traceback.format_exc()[-1500:], "s5_gpu")
        marker("S5.FAILED", f"{type(e).__name__}: {str(e)[:200]}")
        status(f"S5 FAILED: {type(e).__name__}: {str(e)[:150]}")
        sys.exit(73)
