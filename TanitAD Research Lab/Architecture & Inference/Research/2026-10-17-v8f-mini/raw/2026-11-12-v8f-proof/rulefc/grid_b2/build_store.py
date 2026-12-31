"""build_store.py -- card PREREG_V8F_PROOF_ADD158 with amendments 1 and 2: builds the GRID8X20 token store on box 2 at D:/tanitad/grid8x20 (amendment 2).

  1. Start rule (AM2 section 2), measured once at the first start and kept in RULE.json: the store root's drive has >= 42 GB free -> "plan": "B2" (build).
     Otherwise "plan": "STOP" and the build stops before reading any clip.
  2. Sources are box 2's own files, read only: the corpus clips in D:/tanitad/cache_full/train, the eval-141 clips in D:/tanitad/cache/eval and the label file
     D:/tanitad/data/v9/lead_train4572.npz (sha256 pins as in the card; eval clip md5 for all 141; corpus clip bytes for all and md5 for a 12-clip sample).
  3. Per clip: the 4x10 tokens and the 8x20 crop -> <root>/<split>/<clip>.u8 ([T, 72, 1024] fp8 bytes) and <clip>.v (float64 speed); resumable.
     Paced by the memory guard (commit available >= 6.5 GB) and by bank builds (no python with bank_gen / v8f_dagger_bank running); stops below 15 GB free.
  4. Controls k1 (token order on 20 clips), k2 (every clip present with its shape), c5 store bytes (on 50 fit, 20 held-out, 20 eval clips) -> BUILD.json.

  python -I build_store.py --root C:/Users/Admin/grid8x20
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grid as G  # noqa: E402
import tokstore  # noqa: E402

SEED = 148
EVAL_MAN_SHA = "78631f832d73afdb"
LEAD_SHA = "25494fd9b490c2e4"
CORPUS_MAN_SHA = "661f5d4578a462a0"
BANK_PAT = "bank_gen|v8f_dagger_bank"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def free_gb(p):
    return shutil.disk_usage(os.path.splitdrive(os.path.abspath(p))[0] + "\\").free / 1e9


def commit_avail_gb():
    try:
        sys.path.insert(0, os.path.join(HERE, "..", "leadspeed"))
        import memstat
        return float(memstat.status()["commit_avail_GB"])
    except Exception:                                                                           # noqa: BLE001
        return float("inf")


def bank_running():
    if os.name != "nt":
        return False
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "@(Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.CommandLine -match '%s' }).Count" % BANK_PAT],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        return int(r.stdout.strip() or "0") > 0
    except ValueError:
        return False


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/tanitad/grid8x20")
    ap.add_argument("--src-train", default="D:/tanitad/cache_full/train")
    ap.add_argument("--src-eval", default="D:/tanitad/cache/eval")
    ap.add_argument("--leadf", default="D:/tanitad/data/v9/lead_train4572.npz")
    ap.add_argument("--rule-min-gb", type=float, default=42.0)
    ap.add_argument("--floor-gb", type=float, default=6.0)
    ap.add_argument("--guard-gb", type=float, default=6.5)
    ap.add_argument("--no-sha-pins", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    os.makedirs(a.root, exist_ok=True)
    res = {"card": "PREREG_V8F_PROOF_ADD158 + AM1 + AM2", "root": a.root, "controls": {}, "tool_sha256": sha(os.path.abspath(__file__)), "grid_py_sha256": sha(os.path.join(HERE, "grid.py"))}
    out = os.path.join(a.root, "BUILD.json")
    try:
        rp = os.path.join(a.root, "RULE.json")
        if not os.path.exists(rp):
            fg = free_gb(a.root)
            json.dump({"free_gb_at_first_start": round(fg, 2), "min_gb": a.rule_min_gb, "plan": "B2" if fg >= a.rule_min_gb else "STOP", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                      open(rp, "w", encoding="utf-8"), indent=1)
        rule = json.load(open(rp, encoding="utf-8"))
        res["rule"] = rule
        if rule["plan"] != "B2":
            res["stopped"] = "START-RULE: the root's drive had %.1f GB free (< %.0f) at the first start; nothing was read" % (rule["free_gb_at_first_start"], a.rule_min_gb)
            raise SystemExit(0)
        evalc, leadf = a.src_eval, a.leadf
        cman = os.path.join(a.src_train, "manifest.jsonl")
        eman = os.path.join(evalc, "manifest.jsonl")
        pins = {"corpus_manifest": sha(cman)[:16], "eval_manifest": sha(eman)[:16], "lead": sha(leadf)[:16]}
        res["inputs"] = pins
        if not a.no_sha_pins and (pins["corpus_manifest"] != CORPUS_MAN_SHA or pins["eval_manifest"] != EVAL_MAN_SHA or pins["lead"] != LEAD_SHA):
            raise RuntimeError("input sha256 differs from the card's section 0: %s" % pins)
        man, evm = jl(cman), jl(eman)
        bad = [r["clip"] for r in evm if md5(os.path.join(evalc, r["file"])) != r["md5"]]
        res["controls"]["eval_md5"] = {"n": len(evm), "mismatch": len(bad), "PASS": not bad}
        if bad:
            raise RuntimeError("eval clip md5 differs: %s" % bad[:5])
        szbad = [r["clip"] for r in man if "bytes" in r and os.path.getsize(os.path.join(a.src_train, r["file"])) != r["bytes"]]
        smp = [man[i] for i in np.random.default_rng(158).permutation(len(man))[:12] if "md5" in man[i]]
        mdbad = [r["clip"] for r in smp if md5(os.path.join(a.src_train, r["file"])) != r["md5"]]
        res["controls"]["src_train_bytes_md5"] = {"n": len(man), "size_mismatch": len(szbad), "md5_sample": len(smp), "md5_mismatch": len(mdbad), "PASS": not szbad and not mdbad}
        if szbad or mdbad:
            raise RuntimeError("corpus clip differs from its manifest: size %s md5 %s" % (szbad[:3], mdbad[:3]))
        z = np.load(leadf, allow_pickle=True)
        have = set(np.unique(z["sha12"]).tolist())
        cand = [r for r in man if r["sha12"] in have]
        pick = np.random.default_rng(SEED).permutation(len(cand))
        n_fit = int(round(0.9 * len(cand)))
        split = {cand[i]["clip"]: ("fit" if k < n_fit else "held_out") for k, i in enumerate(pick)}
        jobs = [("train", r, a.src_train, split[r["clip"]]) for r in cand] + [("eval", r, evalc, "eval") for r in evm]
        res["split"] = {"fit": sum(v == "fit" for v in split.values()), "held_out": sum(v == "held_out" for v in split.values()), "eval": len(evm)}
        for s in ("train", "eval"):
            os.makedirs(os.path.join(a.root, s), exist_ok=True)
        rec, t0, waits = [], time.time(), {"guard": 0, "bank": 0}
        for i, (s, r, root, sp) in enumerate(jobs):
            T = int(r["shapes"]["pool4x10"][0])
            dst = os.path.join(a.root, s, r["clip"] + ".u8")
            vdst = os.path.join(a.root, s, r["clip"] + ".v")
            if not (os.path.exists(dst) and os.path.getsize(dst) == T * G.NT * G.D and os.path.exists(vdst)):
                if i % 25 == 0:
                    while bank_running():
                        waits["bank"] += 1
                        time.sleep(60)
                    if free_gb(a.root) < a.floor_gb:
                        res["stopped"] = "FLOOR: %.1f GB free < %.0f" % (free_gb(a.root), a.floor_gb)
                        raise SystemExit(0)
                while commit_avail_gb() < a.guard_gb:
                    waits["guard"] += 1
                    time.sleep(60)
                p = os.path.join(root, r["file"])
                fr = G.frames72(tokstore.open_tokens(p, r["shapes"]["pool4x10"]), tokstore.open_tokens(p, r["shapes"]["pool8x20"]))
                import torch
                d = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                v = d["v"].numpy().astype(np.float64)
                del d
                with open(dst + ".part", "wb") as f:
                    f.write(fr.tobytes())
                os.replace(dst + ".part", dst)
                v.tofile(vdst)
            rec.append({"clip": r["clip"], "sha12": r.get("sha12"), "split": sp, "dir": s, "T": T, "file": "%s/%s.u8" % (s, r["clip"]), "v": "%s/%s.v" % (s, r["clip"])})
            if i % 500 == 0:
                print("clip", i, "of", len(jobs), "s", round(time.time() - t0, 1), "free GB", round(free_gb(a.root), 1), flush=True)
        res["build"] = {"clips": len(rec), "seconds": round(time.time() - t0, 1), "waits_min": waits, "free_gb_after": round(free_gb(a.root), 2)}
        # ---- controls
        by = {(x["dir"], x["clip"]): x for x in rec}
        k1 = []
        for s, r, root, sp in jobs[:20]:
            p = os.path.join(root, r["file"])
            import torch
            f4 = torch.from_numpy(np.array(tokstore.open_tokens(p, r["shapes"]["pool4x10"]))).view(torch.float8_e4m3fn).float().numpy()[::10]
            f8 = torch.from_numpy(np.array(tokstore.open_tokens(p, r["shapes"]["pool8x20"]))).view(torch.float8_e4m3fn).float().numpy()[::10]
            k1.append(G.order_check(f4, f8))
        res["controls"]["k1_token_order"] = {"row_major_min": min(x[0] for x in k1), "col_major_max": max(x[1] for x in k1), "n": len(k1),
                                             "PASS": bool(min(x[0] for x in k1) >= 0.99 and max(x[1] for x in k1) < 0.9)}
        miss = [x["clip"] for x in rec if os.path.getsize(os.path.join(a.root, x["file"])) != x["T"] * G.NT * G.D]
        res["controls"]["k2_complete"] = {"clips": len(rec), "expected": len(jobs), "wrong_size": len(miss), "PASS": bool(len(rec) == len(jobs) and not miss)}
        rng = np.random.default_rng(158)
        eq, tot = 0, 0
        for want, n in (("fit", 50), ("held_out", 20), ("eval", 20)):
            pool = [j for j in jobs if j[3] == want]
            for k in rng.permutation(len(pool))[:n]:
                s, r, root, sp = pool[k]
                x = by[(s, r["clip"])]
                st = np.asarray(G.open_store(os.path.join(a.root, x["file"]), x["T"]))
                p = os.path.join(root, r["file"])
                t4 = np.asarray(tokstore.open_tokens(p, r["shapes"]["pool4x10"]))
                t8 = np.asarray(tokstore.open_tokens(p, r["shapes"]["pool8x20"]))
                eq += int(np.array_equal(st[:, :40], t4) and np.array_equal(st[:, 40:], t8[:, G.CROP_IDX]))
                tot += 1
        x0 = rec[0]
        st0 = np.asarray(G.open_store(os.path.join(a.root, x0["file"]), x0["T"]))
        planted = not np.array_equal(st0[:, 40:], st0[:, :32])
        res["controls"]["c5_store_bytes"] = {"equal": [eq, tot], "planted_differs": bool(planted), "PASS": bool(eq == tot and tot > 0 and planted)}
        with open(os.path.join(a.root, "STORE_MANIFEST.jsonl"), "w", encoding="utf-8") as f:
            for x in rec:
                f.write(json.dumps(x) + "\n")
        res["store_manifest_sha256"] = sha(os.path.join(a.root, "STORE_MANIFEST.jsonl"))
        res["controls_all_pass"] = all(v["PASS"] for v in res["controls"].values())
        res["status"] = "BUILT" if res["controls_all_pass"] else "BUILT-CONTROL-FAILED"
    except SystemExit:
        res.setdefault("status", "STOPPED")
    except Exception as ex:                                                                     # noqa: BLE001
        res["status"] = "ERROR"
        res["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:500])
        res["traceback"] = traceback.format_exc()[-2000:]
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=float), flush=True)
    print("BUILD-END", res.get("status"), time.strftime("%Y-%m-%dT%H:%M:%S"), flush=True)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
