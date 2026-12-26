#!/usr/bin/env python3
"""add176_build.py -- card ADD176: pod-side v2ep BUILD of one staged block with the production frame builder (pod_build_b1_epcache.build_one, UNEDITED, as ds_build.py did
for the datascale pilot). CPU only (CUDA hidden), one thread per worker. Writes <out>/<clip>.v2ep.pt; per-clip rows to --ledger; ends the log line with 'ZZ BUILD DONE ZZ'.
  python add176_build.py --root <stage root> --clips <file> --out <v2ep dir> --ledger <jsonl> --workers 2
TANITAD_STACK points at the pinned tree's stack (default /workspace/v8proof/tree_b2/stack). No address, port or pod id here."""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "V2_TORCH_THREADS", "PAI_DECODE_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TANITAD_STACK", "/workspace/v8proof/tree_b2/stack")
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.dont_write_bytecode = True
STACK = os.environ["TANITAD_STACK"]
sys.path.insert(0, STACK); sys.path.insert(0, os.path.join(STACK, "scripts"))


def one(item):
    cid, root, out_dir = item
    t0 = time.time()
    try:
        import pod_build_b1_epcache as B
        _, nb, secs, err = B.build_one((cid, root, out_dir))
        return {"clip": cid, "status": "FAIL" if err else "OK", "err": err, "bytes": nb, "secs": round(secs or (time.time() - t0), 2)}
    except Exception as e:                                          # noqa: BLE001
        return {"clip": cid, "status": "FAIL", "err": f"{type(e).__name__}: {str(e)[:200]}", "secs": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", required=True); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    clips = [x.strip() for x in open(a.clips) if x.strip()]
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex, open(a.ledger, "a", encoding="utf-8") as lf:
        futs = [ex.submit(one, (c, a.root, a.out)) for c in clips]
        for fu in as_completed(futs):
            r = fu.result(); r["t"] = time.strftime("%F %T")
            lf.write(json.dumps(r) + "\n"); lf.flush()
            n_ok += r["status"] == "OK"; n_fail += r["status"] != "OK"
    print(f"[build] {n_ok} ok {n_fail} fail wall {time.time() - t0:.0f}s ({len(clips) / max(time.time() - t0, 1e-9) * 3600:.0f} clips/h)", flush=True)
    print("ZZ BUILD DONE ZZ", flush=True)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
