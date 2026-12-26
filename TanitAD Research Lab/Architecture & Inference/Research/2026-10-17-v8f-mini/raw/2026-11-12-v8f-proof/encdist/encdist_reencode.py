"""encdist_reencode.py -- card ADD175 section 4: re-encode the read rows' deployed frames with an arm's encoder and store the 8 x 20 pooled tokens as fp8 e4m3fn.

  python -I encdist_reencode.py --arm E1_s0 --lora out_dir/lora_head_E1_s0.pt --sel S2_SEL.npz --frames-dir D:/.../read_frames --out D:/.../tokens/E1_s0
        [--cache-root D:/tanitad/cache_full/train] [--same-device] [--device cuda]
  E0: no --lora (B = 0, the AR-2 identity encoder).

Rows = ADD173 stage 2's MID (292 clips, 5,625 rows) and FAR (50 clips, 736 rows), in S2_SEL.npz's order, which is the row order of ADD173's ROWS2_MID / ROWS2_FAR.
Output layout = what ADD173's read consumes: <out>/DEP2_MID.f16 and DEP2_FAR.f16, .npy-format float16 [N, 160, 1024] holding the fp8 e4m3fn values widened (the widening is
exact), so wua/add173/train173.py (unedited) reads them by a path switch only (encdist_read.py). The adapters are applied UNMERGED (the trained function); the route is
the builder's: batches of 8, the fp32 field moved to the CPU, the builder's pool_field (8 x 20), THEN fp8 (v8f_lora_identity_dev.encode_pooled, 8 x 20 grid).
With --cache-root every row's tokens are also compared with the cache's stored pool8x20 (box 2's cache_full/train): i0 for E0, an informational distance for the others.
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

E = C.E


def encode_fp8(enc, frames_u8, pool_field, bsz=None):
    """uint8 [n, 3, H, W] -> fp8 e4m3fn [n, 160, 1024]: builder-shaped batches of ``bsz`` (default 8; the last padded by repeating its final frame; the pad rows
    are dropped). FIX-I0 (2026-12-05): the GPU result of a frame depends on the batch SIZE (MEASURED: 23 of 6,361 rows differed, all in their episode's final
    partial batch of T mod 8 frames), so rows of that final batch are encoded at its true size (``bsz`` = T mod 8)."""
    B = int(bsz or E.BUILDER_BATCH)
    out = []
    with torch.inference_mode():
        for s in range(0, frames_u8.shape[0], B):
            g = frames_u8[s:s + B]; n = g.shape[0]
            if n < B:
                g = torch.cat([g, g[-1:].expand(B - n, *g.shape[1:])])
            f = enc.field(g.to(next(enc.backbone.parameters()).device))[:n].cpu()
            if not bool(torch.isfinite(f).all()):
                raise FloatingPointError("non-finite field")
            out.append(pool_field(f, 8, 20).to(torch.float8_e4m3fn))
    return torch.cat(out)


def encode_clip_rows(enc, frames, clip, steps, pool_field, cache_fn=None):
    """FIX-I0: one clip's rows, with rows in the episode's final partial batch encoded at its true size (T mod 8, T from the cache file). Used by every re-encode
    AND by control i1, so both see the same route."""
    T = cache_fn.length(clip) if cache_fn is not None and hasattr(cache_fn, "length") else None
    tail0 = (T // 8) * 8 if (T and T % 8) else None
    if tail0 is None:
        return encode_fp8(enc, frames(clip, steps), pool_field)
    k_main = [k for k, s_ in enumerate(steps) if s_ < tail0]; k_tail = [k for k, s_ in enumerate(steps) if s_ >= tail0]
    parts = {}
    if k_main:
        parts.update(zip(k_main, encode_fp8(enc, frames(clip, [steps[k] for k in k_main]), pool_field)))
    if k_tail:
        parts.update(zip(k_tail, encode_fp8(enc, frames(clip, [steps[k] for k in k_tail]), pool_field, bsz=T - tail0)))
    return torch.stack([parts[k] for k in range(len(steps))])


class Agg:
    """Streaming compare_fp8: n rows, max abs, rel-L2 (float64), fraction equal."""

    def __init__(self):
        self.n = 0; self.mx = 0.0; self.sd = 0.0; self.sr = 0.0; self.eq = 0; self.tot = 0

    def add(self, mine, ref):
        a = mine.float().numpy(); b = ref.float().numpy()
        d = a.astype(np.float64) - b.astype(np.float64)
        self.n += a.shape[0]; self.mx = max(self.mx, float(np.abs(d).max())); self.sd += float((d ** 2).sum()); self.sr += float((b.astype(np.float64) ** 2).sum())
        self.eq += int((a == b).sum()); self.tot += a.size

    def stats(self):
        return {"n": self.n, "max_abs": self.mx, "rel_l2": (self.sd ** 0.5) / (self.sr ** 0.5) if self.sr > 0 else float("inf"), "frac_equal": self.eq / max(self.tot, 1)}


def reencode_bin(enc, name, clips, clip_idx, t, frames, out_dir, cache_fn=None, max_rows=0):
    """One bin (MID / FAR). frames(clip, steps) -> uint8; cache_fn(clip, steps) -> fp8 [n, 160, 1024] or None. Returns (vs_cache stats or None, n_rows)."""
    pool_field = E.builder_pool_field()
    N = len(t) if not max_rows else min(max_rows, len(t))
    mm = None
    agg = Agg() if cache_fn is not None else None
    done = np.zeros(len(t), bool)
    for j in np.unique(clip_idx[:N] if max_rows else clip_idx):
        ix = np.where(clip_idx == j)[0]
        if max_rows:
            ix = ix[ix < N]
        steps = [int(x) for x in t[ix]]
        tok = encode_clip_rows(enc, frames, str(clips[j]), steps, pool_field, cache_fn)
        if mm is None:      # D is the encoder's width (1,024 for DINOv3-L; the tests' tiny encoder differs)
            mm = np.lib.format.open_memmap(f"{out_dir}/DEP2_{name}.f16", mode="w+", dtype=np.float16, shape=(len(t), C.N_TOK, tok.shape[-1]))
        mm[ix] = tok.float().numpy().astype(np.float16); done[ix] = True
        if agg is not None:
            agg.add(tok, cache_fn(str(clips[j]), steps))
    mm.flush(); del mm
    return (agg.stats() if agg else None), int(done.sum())


def run(enc, sel, frames, out_dir, arm, cache_fn=None, same_device=False, max_rows=0):
    os.makedirs(out_dir, exist_ok=True)
    enc.eval()
    res = {"arm": arm, "tool": "encdist_reencode", "started": C.stamp(), "unmerged_adapters": True, "bins": {}}
    stats = {}
    for name in ("MID", "FAR"):
        t0 = time.time()
        st, n = reencode_bin(enc, name, sel[f"{name}_clips"], np.asarray(sel[f"{name}_clip_idx"]), np.asarray(sel[f"{name}_t"]).astype(int), frames, out_dir, cache_fn, max_rows)
        stats[name] = st
        res["bins"][name] = {"rows": int(len(sel[f"{name}_t"])), "rows_encoded": n, "seconds": round(time.time() - t0, 1),
                             "f16_sha256": C.sha256_file(f"{out_dir}/DEP2_{name}.f16")}
        print(f"{C.stamp()} {arm} {name} {n} rows {time.time() - t0:.0f}s vs_cache {st}", flush=True)
    if cache_fn is not None:
        res["vs_cache"] = stats
        res["i0"] = K.i0_check(stats["MID"], stats["FAR"], same_device)
    res["finished"] = C.stamp()
    json.dump(res, open(f"{out_dir}/reencode.json", "w"), indent=1)
    return res


def i1_real(enc, sel, frames, cache_fn, same_device, n=200):
    """Control i1 on real frames: the first ``n`` rows of each bin re-encoded clean (i0 must PASS) and with ONE normalisation constant changed (PIXEL_SCALE 255 -> 256:
    i0 must FAIL). -> encdist_controls.i1_check dict."""
    pool_field = E.builder_pool_field()
    ref, ix = {}, {}
    for name in ("MID", "FAR"):
        ci = np.asarray(sel[f"{name}_clip_idx"]); t = np.asarray(sel[f"{name}_t"]).astype(int)
        ix[name] = np.arange(min(n, len(t)))
        ref[name] = torch.cat([cache_fn(str(sel[f"{name}_clips"][j]), [int(x) for x in t[ix[name]][ci[ix[name]] == j]]) for j in dict.fromkeys(ci[ix[name]])]).float().numpy()

    def encode_fn():
        out = []
        for name in ("MID", "FAR"):
            ci = np.asarray(sel[f"{name}_clip_idx"]); t = np.asarray(sel[f"{name}_t"]).astype(int)
            out.append(torch.cat([encode_clip_rows(enc, frames, str(sel[f"{name}_clips"][j]), [int(x) for x in t[ix[name]][ci[ix[name]] == j]], pool_field, cache_fn)
                                  for j in dict.fromkeys(ci[ix[name]])]).float().numpy())
        return out[0], out[1]
    return K.i1_check(encode_fn, ref["MID"], ref["FAR"], same_device)


def cache_reader(cache_root):
    """cache_fn(clip, steps) from box 2's cache_full/train (one clip file at a time)."""
    state = {}

    def fn(clip, steps):
        if state.get("c") != clip:
            state["c"], state["p"] = clip, torch.load(f"{cache_root}/clips/{clip}.pt", map_location="cpu", weights_only=True)["pool8x20"]
        return state["p"][steps]

    def length(clip):      # FIX-I0: the episode length T the builder batched over
        fn(clip, [0])
        return int(state["p"].shape[0])
    fn.length = length
    return fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--sel", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-root", default=None)
    ap.add_argument("--same-device", action="store_true", help="the cache was built on THIS device (box 2): i0 needs max abs exactly 0.0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--i1", action="store_true", help="also run control i1 (needs --cache-root) -> <out>/i1.json")
    ap.add_argument("--max-rows", type=int, default=0, help="a labelled subset (debug); the read needs all rows")
    a = ap.parse_args(argv)
    enc = C.build_encoder(0, a.device, quantize=True)
    if a.lora:
        load_lora(enc, a.lora)
    sel = np.load(a.sel, allow_pickle=True)
    fr = C.SlimFrames(a.frames_dir)
    run(enc, sel, fr, a.out, a.arm, cache_reader(a.cache_root) if a.cache_root else None, a.same_device, a.max_rows)
    if a.i1:
        r = i1_real(enc, sel, fr, cache_reader(a.cache_root), a.same_device)
        json.dump(r, open(f"{a.out}/i1.json", "w"), indent=1); print("i1 PASS", r["PASS"], flush=True)
    return 0


def load_lora(enc, path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    enc.load_lora_state_dict({"meta": {k: blob["meta"][k] for k in ("r", "alpha", "targets", "blocks")}, "tensors": blob["lora"]})


if __name__ == "__main__":
    sys.exit(main())
