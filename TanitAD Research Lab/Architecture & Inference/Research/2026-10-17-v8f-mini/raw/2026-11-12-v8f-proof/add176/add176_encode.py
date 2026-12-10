#!/usr/bin/env python3
"""add176_encode.py -- card ADD176: re-encode one built block at 4 x 10 with a given encoder and (mode int) write the INT cache clips.

Route (the card's, ADD175_N2's, reused unedited from encdist/): v2ep frames -> encoder (E0 = B 0 identity, or E1_s0 = LoRA + head file, adapters UNMERGED) -> builder-shaped
batches of 8 with the episode's final partial batch at its TRUE size (FIX-I0, ``encode_clip_rows``) -> the builder's ``pool_field(f, 4, 10)`` -> fp8 e4m3fn.
Every clip's tokens are compared with cache_union's ``pool4x10`` (c1): max abs, fraction of unequal values, per source (corpus / 10k).
  --mode c1   : compare only, nothing written.
  --mode int  : also write <int-cache>/train/clips/<clip>.pt = the cache_union clip file with ONLY pool4x10 replaced.
GPU use: run under the flock by the caller (add176_run.py). Per clip, if --prio exists this exits 75 after the clip in hand (the PRIORITY_refcv9 protocol).
Needs PYTHONPATH with encdist/ code (encdist_core etc.) and HF_HOME/HF_HUB_OFFLINE set (the DINOv3 weights are in the pod's HF cache). No address, port or pod id here.
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (_H, os.environ.get("ADD176_ENCDIST", _H + "/encdist")):
    if p not in sys.path:
        sys.path.insert(0, p)
import add176_core as K
import torch


class LenFn:
    """The cache_fn stand-in encode_clip_rows needs only for ``.length(clip)`` (the episode length T that sets the final partial batch)."""

    def __init__(self, n):
        self.n = int(n)

    def length(self, clip):
        return self.n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--v2ep", required=True); ap.add_argument("--cache-union", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--encoder", required=True); ap.add_argument("--lora", default=None)
    ap.add_argument("--mode", choices=["c1", "int"], required=True); ap.add_argument("--int-cache", default=None)
    ap.add_argument("--ledger", required=True); ap.add_argument("--result", required=True); ap.add_argument("--prio", default="/workspace/locks/PRIORITY_refcv9")
    ap.add_argument("--stop", default=None); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    E = C.E
    rows = {r["clip"]: r for r in K.read_manifest(a.manifest)}
    clips = [x.strip() for x in open(a.clips) if x.strip()]
    done = set()
    if os.path.exists(a.ledger):
        done = {json.loads(x)["clip"] for x in open(a.ledger) if x.strip() and json.loads(x).get("status") == "OK"}
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        RE.load_lora(enc, a.lora)
    enc.eval()
    pool = R4.make_pool(False)
    aggs = {"corpus": K.Agg(), "10k": K.Agg()}
    per_clip = []
    t_enc, n_frames = 0.0, 0
    rc = 0
    with open(a.ledger, "a", encoding="utf-8") as lf:
        for c in clips:
            if os.path.exists(a.prio) or (a.stop and os.path.exists(a.stop)):
                rc = 75; break
            if c in done:
                continue
            r = rows[c]
            rec = {"clip": c, "part": K.part_of(r)}
            try:
                o = torch.load(f"{a.v2ep}/{c}.v2ep.pt", map_location="cpu", weights_only=False)
                n = E.n_cache_frames(o)
                if n != int(r["n_frames"]):
                    raise RuntimeError(f"v2ep has {n} cache frames, manifest {r['n_frames']}")
                steps = list(range(n))
                fr = E.decode_cache_frames(o, steps)
                del o
                lenfn = LenFn(n)
                torch.cuda.synchronize() if a.device == "cuda" else None
                t0 = time.time()
                tok = RE.encode_clip_rows(enc, lambda clip, st, fr=fr: fr[st], c, steps, pool, lenfn)
                torch.cuda.synchronize() if a.device == "cuda" else None
                dt = time.time() - t0
                t_enc += dt; n_frames += n
                ref = K.load_clip(f"{a.cache_union}/{c}.pt")["pool4x10"]
                one = K.Agg(); one.add(tok, ref); aggs[rec["part"]].add(tok, ref)
                rec.update(status="OK", frames=n, enc_s=round(dt, 3), fps=round(n / dt, 2), cmp=one.stats())
                if a.mode == "int":
                    w = K.write_int_clip(f"{a.cache_union}/{c}.pt", f"{a.int_cache}/train/clips/{c}.pt", tok)
                    rec["int_file"] = {"md5": w["md5"], "bytes": w["bytes"]}
            except Exception as e:                                          # noqa: BLE001
                rec.update(status="FAIL", err=f"{type(e).__name__}: {str(e)[:300]}")
                rc = rc or 2
            rec["t"] = time.strftime("%F %T")
            lf.write(json.dumps(rec) + "\n"); lf.flush()
            per_clip.append(rec)
    res = {"encoder": a.encoder, "mode": a.mode, "lora": a.lora, "route": "pool_field(f,4,10) -> fp8 -> encode_clip_rows (true-size final batch)", "finished": K.stamp(),
           "frames": n_frames, "encode_s": round(t_enc, 2), "fps": round(n_frames / t_enc, 2) if t_enc else None, "n_clips_this_run": len(per_clip),
           "c1_by_part": {p: g.stats() for p, g in aggs.items() if g.clips}, "rc": rc}
    json.dump(res, open(a.result, "w"), indent=1)
    print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
