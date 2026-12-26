"""encdist_reencode4.py -- note ADD175_N2 (sha256 7503bca7...): the ADD175 re-encode route with ONE change, the pool size: the builder's pool_field(f, 4, 10) instead of (f, 8, 20),
then fp8, through encode_clip_rows (true-size final batch, FIX-I0). Output: <out>/DEP4_MID.f16 and DEP4_FAR.f16 ([N, 40, D] float16 holding the fp8 values widened); the 8 x 20
files (DEP2_*) are never touched. i0-4x10 compares every row with the cache's stored pool4x10 field; i1-4x10 is the note's mutation (the stored 8 x 20 fp8 tokens averaged 2 x 2 on
the host instead of the builder's pool) and must make i0 FAIL.

  python -I encdist_reencode4.py --arm E1_s0 --lora .../lora_head_E1_s0.pt --sel S2_SEL.npz --frames-dir D:/.../frames/read --out D:/.../tokens4/E1_s0 [--cache-root ...] [--same-device] [--i1]
  E0: no --lora. With --i1 (needs --cache-root): <out>/i1_4x10.json, written BEFORE any bin is re-encoded when --i1-first is given.
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np
import torch
import encdist_core as C
import encdist_controls as K
import encdist_reencode as RE

E = C.E
GH, GW, N_TOK4, PREFIX = 4, 10, 40, "DEP4"


def host_avg_2x2(tok8):
    """The mutation of i1-4x10: fp8 [n, 160, D] (8 x 20 cells, row-major) averaged 2 x 2 on the host -> fp8 [n, 40, D]."""
    n, _, D = tok8.shape
    x = tok8.float().reshape(n, 4, 2, 10, 2, D).mean(dim=(2, 4)).reshape(n, 40, D)
    return x.to(torch.float8_e4m3fn)


def make_pool(mutant=False):
    """pool_field-compatible callable used by encode_fp8: it is called as pool(f, 8, 20) by the ADD175 route, so the 4 x 10 route passes through a shim that ignores the
    requested size and pools at 4 x 10 (the only change from the 8 x 20 route); the mutant pools 8 x 20, widens through fp8 and averages 2 x 2 on the host."""
    base = E.builder_pool_field()

    def pool(f, gh, gw):
        if mutant:
            return host_avg_2x2(base(f, 8, 20).to(torch.float8_e4m3fn)).float()
        return base(f, GH, GW)
    return pool


def cache_reader4(cache_root):
    """cache_fn(clip, steps) -> the cache's pool4x10 rows (one clip file at a time); .length(clip) = the episode length T."""
    state = {}

    def fn(clip, steps):
        if state.get("c") != clip:
            state["c"], state["p"] = clip, torch.load(f"{cache_root}/clips/{clip}.pt", map_location="cpu", weights_only=True)["pool4x10"]
        return state["p"][steps]

    def length(clip):
        fn(clip, [0])
        return int(state["p"].shape[0])
    fn.length = length
    return fn


def reencode_bin4(enc, name, clips, clip_idx, t, frames, out_dir, cache_fn=None, max_rows=0, mutant=False):
    pool = make_pool(mutant)
    N = len(t) if not max_rows else min(max_rows, len(t))
    mm, agg = None, (RE.Agg() if cache_fn is not None else None)
    done = np.zeros(len(t), bool)
    for j in np.unique(clip_idx[:N] if max_rows else clip_idx):
        ix = np.where(clip_idx == j)[0]
        if max_rows:
            ix = ix[ix < N]
        steps = [int(x) for x in t[ix]]
        tok = RE.encode_clip_rows(enc, frames, str(clips[j]), steps, pool, cache_fn)
        if mm is None:
            mm = np.lib.format.open_memmap(f"{out_dir}/{PREFIX}_{name}.f16", mode="w+", dtype=np.float16, shape=(len(t), N_TOK4, tok.shape[-1]))
        mm[ix] = tok.float().numpy().astype(np.float16); done[ix] = True
        if agg is not None:
            agg.add(tok, cache_fn(str(clips[j]), steps))
    mm.flush(); del mm
    return (agg.stats() if agg else None), int(done.sum())


def run4(enc, sel, frames, out_dir, arm, cache_fn=None, same_device=False, max_rows=0):
    os.makedirs(out_dir, exist_ok=True)
    enc.eval()
    res = {"arm": arm, "tool": "encdist_reencode4", "grid": "4x10", "started": C.stamp(), "unmerged_adapters": True, "bins": {}}
    stats = {}
    for name in ("MID", "FAR"):
        t0 = time.time()
        st, n = reencode_bin4(enc, name, sel[f"{name}_clips"], np.asarray(sel[f"{name}_clip_idx"]), np.asarray(sel[f"{name}_t"]).astype(int), frames, out_dir, cache_fn, max_rows)
        stats[name] = st
        res["bins"][name] = {"rows": int(len(sel[f"{name}_t"])), "rows_encoded": n, "seconds": round(time.time() - t0, 1), "f16_sha256": C.sha256_file(f"{out_dir}/{PREFIX}_{name}.f16")}
        print(f"{C.stamp()} {arm} {name} 4x10 {n} rows {time.time() - t0:.0f}s vs_cache {st}", flush=True)
    if cache_fn is not None:
        res["vs_cache"] = stats
        res["i0"] = K.i0_check(stats["MID"], stats["FAR"], same_device)
    res["finished"] = C.stamp()
    json.dump(res, open(f"{out_dir}/reencode4.json", "w"), indent=1)
    return res


def i1_real4(enc, sel, frames, cache_fn, same_device, n=200):
    """i1-4x10 on real frames: the first ``n`` rows of each bin re-encoded clean (i0-4x10 must PASS) and with the host 2 x 2 average of the 8 x 20 tokens (i0 must FAIL)."""
    ref, ix = {}, {}
    for name in ("MID", "FAR"):
        ci = np.asarray(sel[f"{name}_clip_idx"]); t = np.asarray(sel[f"{name}_t"]).astype(int)
        ix[name] = np.arange(min(n, len(t)))
        ref[name] = torch.cat([cache_fn(str(sel[f"{name}_clips"][j]), [int(x) for x in t[ix[name]][ci[ix[name]] == j]]) for j in dict.fromkeys(ci[ix[name]])]).float().numpy()

    def encode_with(pool):
        out = []
        for name in ("MID", "FAR"):
            ci = np.asarray(sel[f"{name}_clip_idx"]); t = np.asarray(sel[f"{name}_t"]).astype(int)
            out.append(torch.cat([RE.encode_clip_rows(enc, frames, str(sel[f"{name}_clips"][j]), [int(x) for x in t[ix[name]][ci[ix[name]] == j]], pool, cache_fn)
                                  for j in dict.fromkeys(ci[ix[name]])]).float().numpy())
        return out
    return i1_from_encoders(lambda: encode_with(make_pool(False)), lambda: encode_with(make_pool(True)), ref["MID"], ref["FAR"], same_device)


def i1_from_encoders(clean_fn, mutant_fn, ref_mid, ref_far, same_device, min_rows=K.MIN_ROWS_PER_BIN):
    """PASS when i0 on the clean route PASSES and i0 on the mutated route does not."""
    chk = lambda fn: (lambda m_f: K.i0_check(K.compare_fp8(m_f[0], ref_mid), K.compare_fp8(m_f[1], ref_far), same_device, min_rows=min_rows))(fn())
    clean, mut = chk(clean_fn), chk(mutant_fn)
    return {"i0_clean": clean, "i0_mutant": mut, "mutant": "8x20 fp8 tokens averaged 2x2 on the host instead of pool_field(f, 4, 10)", "PASS": bool(clean["PASS"] and not mut["PASS"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--lora", default=None); ap.add_argument("--sel", required=True); ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--cache-root", default=None); ap.add_argument("--same-device", action="store_true"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--i1", action="store_true", help="run i1-4x10 (needs --cache-root) -> <out>/i1_4x10.json BEFORE the re-encode; STOP (rc 9) when it fails")
    ap.add_argument("--i1-only", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args(argv)
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        RE.load_lora(enc, a.lora)
    sel = np.load(a.sel, allow_pickle=True)
    fr = C.SlimFrames(a.frames_dir)
    os.makedirs(a.out, exist_ok=True)
    enc.eval()
    if a.i1:
        r = i1_real4(enc, sel, fr, cache_reader4(a.cache_root), a.same_device)
        json.dump(r, open(f"{a.out}/i1_4x10.json", "w"), indent=1); print("i1-4x10 PASS", r["PASS"], flush=True)
        if not r["PASS"]:
            return 9
    if a.i1_only:
        return 0
    res = run4(enc, sel, fr, a.out, a.arm, cache_reader4(a.cache_root) if a.cache_root else None, a.same_device, a.max_rows)
    if a.cache_root and a.arm == "E0" and not res["i0"]["PASS"]:
        print("i0-4x10 FAIL", flush=True); return 9
    return 0


if __name__ == "__main__":
    sys.exit(main())
