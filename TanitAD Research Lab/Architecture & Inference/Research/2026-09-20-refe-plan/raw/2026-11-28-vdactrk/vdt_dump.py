#!/usr/bin/env python3
"""vdt_dump.py -- PREREG_VDAC_TRK build item B2. ONE pass of C1 per token emitting (a) C1's logits, pick and proposals, and (b) each drivable head's field.

Modelled on raw/2026-11-27-safehead-data/navtest/sh_dump_nt.py (the SAFE-HEAD navtest dump: same planner drive, same per-log GPU lock) and on
eval/refe_navtest_seam.py. The planner is NEVER changed: C1's weights are loaded by REFePlanner exactly as the banked seams load them, the head runs AFTER
`planner.infer` on a DETACHED copy of the tap, under no_grad, and the dump REFUSES (CTRL-PLAN) when the planner's logits / pick / proposals differ from the
banked TRK dump.

WHAT IT TAPS.  `visual_ctx` = `model.scene_proj(visual)` [1, 7680, 256] (model.py:759). `scene_proj` is called twice in the forward (scene tokens, then visual
tokens); a forward hook on it keeps the LAST output, which is `visual_ctx`. The head (refe/aux_drivable_head.py, DrivableAuxHead, depth 2, 2 m cells over
x [-8, 72), y [-32, 32)) reads that tensor and returns (mask logit, signed distance in metres) [1, 40, 32] each. 1-3 heads share ONE C1 forward.

OUTPUT per log `<out-dir>/<log>.npz` (fixed zip timestamps: two runs on equal arrays give identical BYTES):
  token [n], props [n,64,20,3], props8 [n,64,8,3] (the seam's --dump-proposals conversion), logits [n,64,6], pick [n], ego [n,7], cmd [n,4],
  and per head <name>: sdf__<name> [n,40,32] float32 metres, logit__<name> [n,40,32] float32, meta (json: ckpt sha256, head sha256s, tap shape, tool).
  `<log>.report.json`: asked / records / misses / seconds / CTRL-PLAN result for that log.

d_k (the veto distance of PREREG_VDAC_TRK sec.3): `min_sdf_tracked(sdf, trk_xyh_ego)` = the minimum over the 41 tracked states (t = 0, 0.1, ..., 4.0 s) x the 4
footprint corners of the head's signed distance read bilinearly -- exactly `aux_drivable_head.feed_scalars`' "min" (same `FL.footprint_corners`, same
`sample_pred_sdf`, out-of-extent corner = +6 m), with the TRACKED states of the G0-TRK-C1 dump (vdac/trk/trk_dump.py: [64, 41, 3] global x, y, heading plus the
token's rear-axle origin; `to_ego_frame` rotates them into the t0 rear-axle frame) instead of the interpolated planned poses, and with t = 0 INCLUDED.

CTRL-PLAN (`ctrl_plan`): the dump's logits, pick and props8 against the banked references -- `stage2_p5c_c1.proposals.npz` (logits, pick, proposals) and
`trk_c1.npz` (`s_plan`, `k_ship`). Bit-for-bit is the bar of the card; on a DIFFERENT device than the banked run the arithmetic may differ in the last bits, so the
result reports n_bit_equal AND max_abs_diff, and `--require-bit-identical` makes any difference a hard failure (rc 4).

    vdt_dump.py --job job.json --ckpt <C1 model_final.pt> --expect-sha256 <hex> --head s0=<head.pt> [--head s1=<head.pt> ...] --out-dir DIR
                [--head-depth 2] [--ref-props <stage2_p5c_c1.proposals.npz>] [--ref-trk <trk_c1.npz>] [--require-bit-identical] [--no-lock] [--device cuda]
    vdt_dump.py --verify-dir DIR --ref-props ... --ref-trk ...            (CTRL-PLAN over finished dumps, CPU only, no model)
    vdt_dump.py --assemble DIR --trk-glob "<trk parts>" --assemble-out nt.npz [--hc40]   (per-log dumps + tracked states -> the reader's npz: token, s_plan, k_ship, dk_HT_*[, _flip, props8, log])
job.json is sh_dump_nt's: {"frames": root, "yaw": yaw table, "commands": json {"<log>/<token>": [4]}, "logs": [{"log","db","tokens","split"}]}.
Head checkpoint formats accepted: a bare state_dict, or a dict holding it under "head" / "aux_head" / "state_dict" / "model" (a "head." prefix is stripped).
The GPU lock (devbox_gpu.lock, stage2_sft.take_lock's protocol) is taken PER LOG and held only around that log's forwards; the model sits on the CPU between logs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import socket
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PK_DEFAULT = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
MAPS = "E:/Projects/TanitAD/data/nuplan-maps/nuplan-maps-v1.0"
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
N_PROP, S_DIM, N_HEAD = 64, 256, 6
N_TRK = 41                                           # tracked states t = 0, 0.1, ..., 4.0 s
TAP_MIN_TOKENS = 1000                                # visual_ctx has 7680 tokens; scene_ctx has R (64): the hook keeps the last call and asserts it is the big one
TOOL = "vdt_dump/1"


# ======================================================================================================================
# geometry: d_k from tracked states (pure torch; imports the REFe head module lazily so `--verify-dir` needs no torch model stack)
# ======================================================================================================================
def _refe_modules():
    pk = os.environ.get("TANITAD_REFE_PKG", PK_DEFAULT)
    for p in (os.path.join(pk, "refe"), os.path.join(pk, "eval")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import aux_drivable_head as ADH  # noqa: PLC0415
    import field_loss as FL  # noqa: PLC0415
    return ADH, FL


def to_ego_frame(xyh_global, origin):
    """Global (x, y, heading) states [..., T, 3] + the token's rear-axle origin (x0, y0, h0) -> the t0 rear-axle frame (x forward, y left), float64 numpy.
    Heading is h - h0 (only its cos / sin are ever read downstream, so no wrap is needed)."""
    s = np.asarray(xyh_global, dtype=np.float64)
    x0, y0, h0 = (float(v) for v in origin)
    d = s[..., :2] - np.array([x0, y0])
    c, sn = np.cos(h0), np.sin(h0)
    x = d[..., 0] * c + d[..., 1] * sn
    y = -d[..., 0] * sn + d[..., 1] * c
    return np.stack([x, y, s[..., 2] - h0], axis=-1)


def min_sdf_tracked(sdf, trk_xyh_ego):
    """d_k [B, K] (metres): the minimum over the T tracked states x 4 footprint corners of the bilinearly read signed distance.
    sdf [B, nx, ny] torch (metres, the head's field, rear-axle t0 frame, + = drivable); trk_xyh_ego [B, K, T, 3] torch (x, y, heading in that frame; T = 41 for the card).
    Also returns oob_share [B, K] (share of the sampled corners outside the head's extent, telemetry). Exactly `feed_scalars`' "min": a corner outside
    x [-8, 72) x y [-32, 32) is UNKNOWN and reads +6 m."""
    import torch
    ADH, FL = _refe_modules()
    sdf = sdf.detach().float()
    poses = trk_xyh_ego.detach().to(torch.float64)
    B, K, T = poses.shape[0], poses.shape[1], poses.shape[2]
    corners = FL.footprint_corners(poses)                                # [B, K, T, 4, 2]  (float64 arithmetic, as navsim's own)
    pts = corners.reshape(B, K * T * 4, 2).to(torch.float32)
    s, inb = ADH.sample_pred_sdf(sdf, pts, ADH.CELL_M, ADH.SDF_SCALE_M)
    s, inb = s.reshape(B, K, T * 4), inb.reshape(B, K, T * 4)
    return s.min(-1).values, 1.0 - inb.float().mean(-1)


def veto_pick(agg, d, margin, c1_pick):
    """REFERENCE form of the VT rule (B5's `vdt_read.py` is authoritative): veto k iff d_k < margin; pick = argmax agg over the survivors; all vetoed => C1's pick.
    agg [K] (agg32 of C1's logits), d [K], c1_pick int. Ties in agg resolve to the lowest index (np.argmax), as `select` does."""
    keep = ~(np.asarray(d) < margin)
    if not keep.any():
        return int(c1_pick)
    a = np.where(keep, np.asarray(agg, dtype=np.float64), -np.inf)
    return int(np.argmax(a))


# ======================================================================================================================
# heads
# ======================================================================================================================
def load_head(path, depth=2, device="cpu"):
    """-> (DrivableAuxHead in eval mode, sha256 of the file). Strict load: a wrong depth / cell / width raises."""
    import torch
    ADH, _ = _refe_modules()
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("head", "aux_head", "state_dict", "model"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
            break
    sd = {(kk[len("head."):] if kk.startswith("head.") else kk): v for kk, v in sd.items()}
    head = ADH.DrivableAuxHead(depth=int(depth))
    head.load_state_dict(sd, strict=True)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head.to(device), sha256_file(path)


def run_heads(heads, ctx):
    """ctx [1, P, 256] -> {name: (logit [40,32] float32 numpy, sdf [40,32] float32 numpy)}. Detached, no_grad, float32."""
    import torch
    out = {}
    with torch.no_grad():
        for name, h in heads.items():
            p0 = next(h.parameters())
            lg, sd = h(ctx.detach().to(device=p0.device, dtype=p0.dtype))
            out[name] = (lg[0].float().cpu().numpy().astype(np.float32), sd[0].float().cpu().numpy().astype(np.float32))
    return out


# ======================================================================================================================
# CTRL-PLAN
# ======================================================================================================================
def _bits(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return bool(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes())


def ctrl_plan(tokens, logits, pick, props8, ref_props=None, ref_trk=None):
    """The dump's planner outputs against the banked references. tokens [n] str; logits [n,64,6]; pick [n]; props8 [n,64,8,3].
    ref_props: npz with token / logits / pick / proposals (stage2_p5c_c1.proposals.npz); ref_trk: npz with token / s_plan / k_ship (trk_c1.npz).
    Returns {ref: {n, n_missing, n_bit_equal_*, max_abs_diff_*}, "pass_bit_identical": bool}. A token absent from a reference is counted, never skipped silently."""
    res = {"n_tokens": int(len(tokens))}
    ok = True
    for name, ref, fields in (("props", ref_props, (("logits", "logits", logits), ("pick", "pick", pick), ("proposals", "props8", props8))),
                              ("trk", ref_trk, (("s_plan", "logits", logits), ("k_ship", "pick", pick)))):
        if ref is None:
            continue
        pos = {str(t): i for i, t in enumerate(ref["token"])}
        rows = [(i, pos[str(t)]) for i, t in enumerate(tokens) if str(t) in pos]
        r = {"n_compared": len(rows), "n_missing_in_ref": int(len(tokens) - len(rows))}
        ok &= r["n_missing_in_ref"] == 0
        for refkey, _what, mine in fields:
            a = np.stack([np.asarray(mine[i]) for i, _ in rows]) if rows else np.zeros((0,))
            b = np.stack([np.asarray(ref[refkey][j]) for _, j in rows]) if rows else np.zeros((0,))
            if a.shape != b.shape:
                r[refkey] = {"shape_mismatch": [list(a.shape), list(b.shape)]}
                ok = False
                continue
            per = (a.reshape(len(rows), -1) == b.reshape(len(rows), -1)).all(-1) if rows else np.zeros(0, bool)
            md = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if rows else 0.0
            r[refkey] = {"n_bit_equal": int(per.sum()), "n": len(rows), "max_abs_diff": md}
            ok &= bool(per.all()) and len(rows) > 0
        res[name] = r
    res["pass_bit_identical"] = bool(ok)
    return res


def _load_npz(p):
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def verify_dir(d, ref_props, ref_trk):
    """CTRL-PLAN over a finished dump directory (every <log>.npz)."""
    tok, lg, pk, p8 = [], [], [], []
    for f in sorted(os.listdir(d)):
        if f.endswith(".npz") and not f.endswith(".tmp"):
            z = np.load(os.path.join(d, f), allow_pickle=False)
            tok += [str(t) for t in z["token"]]
            lg.append(z["logits"]); pk.append(z["pick"]); p8.append(z["props8"])
    if not tok:
        raise SystemExit(f"no dumps in {d}")
    return ctrl_plan(tok, np.concatenate(lg), np.concatenate(pk), np.concatenate(p8),
                     _load_npz(ref_props) if ref_props else None, _load_npz(ref_trk) if ref_trk else None)


# ======================================================================================================================
# small helpers (self-contained: no sh_lib / nt_lib dependency)
# ======================================================================================================================
def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def save_npz_det(path, **arrays):
    """np.savez with FIXED zip timestamps (sh_lib.save_npz_det): two runs on equal arrays give identical BYTES."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            z.writestr(zi, buf.getvalue())
    os.replace(tmp, path)


def take_lock(me):                                   # stage2_sft.take_lock, verbatim protocol
    while True:
        if not os.path.exists(MARK):
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, me.encode())
                os.close(fd)
                return
            except FileExistsError:
                pass
        print(f"waiting for the GPU lock {time.strftime('%T')}", flush=True)
        time.sleep(60)


def release(me):
    try:
        if open(LOCK, encoding="utf-8").read() == me:
            os.remove(LOCK)
            print(f"GPU lock released {time.strftime('%T')}", flush=True)
    except OSError:
        pass


def memgate(tag, need_mb=2000, need_commit_gb=6.0, give_up_s=36 * 3600):
    """Wait until available RAM >= need_mb and commit-free >= need_commit_gb (nt_lib.memgate's arithmetic, floor 6 GB per the build brief)."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32), ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    t0 = time.time()
    while time.time() - t0 < give_up_s:
        s = MS(); s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        if s.ullAvailPhys // (1 << 20) >= need_mb and s.ullAvailPageFile / (1 << 30) >= need_commit_gb:
            return
        print(f"memgate {tag}: waiting (avail {s.ullAvailPhys // (1 << 20)} MB, commit free {s.ullAvailPageFile / (1 << 30):.1f} GB)", flush=True)
        time.sleep(20)
    sys.exit(8)


# ======================================================================================================================
# ASSEMBLE: per-log dumps + tracked states -> the ONE npz vdt_read.py reads (its INPUT CONTRACT)
# ======================================================================================================================
HEAD_KEY = {"s0": "HT_s0", "s1": "HT_s1", "shuf": "HT_SHUF"}          # --head NAME on the dump -> the reader's head key (dk_<key>)


def load_trk(glob_pat):
    """tracker parts (trk_dump_c1.py's `trk_<i>of<n>_part<k>.npz`: token, origin [n,3], trk_xyh [n,64,41,3] GLOBAL) -> {token: (origin [3], trk_xyh [64,41,3])}.  A duplicate token raises."""
    import glob
    out = {}
    files = sorted(glob.glob(glob_pat))
    if not files:
        raise SystemExit(f"no tracker parts match {glob_pat}")
    for f in files:
        z = np.load(f, allow_pickle=False)
        for t, o, x in zip(z["token"], z["origin"], z["trk_xyh"]):
            if str(t) in out:
                raise SystemExit(f"duplicate tracker token {t} ({f})")
            out[str(t)] = (np.asarray(o, np.float64), np.asarray(x, np.float64))
    return out


def assemble(dump_dir, trk, out_path, hc40=False, flip_head="s0", logs=None):
    """Write the reader's npz from `<dump_dir>/<log>.npz` and the tracker states `trk` (load_trk).
    navtest: token [N] str, s_plan [N,64,6] float32 (= the dump's logits), k_ship [N] int64 (= the dump's pick), dk_<HT_s0|HT_s1|HT_SHUF> [N,64] float32 (metres), one per head present.
    hc40=True adds dk_HT_s0_flip [N,64] (the `flip_head` field flipped along y, `torch.flip(sdf, dims=[2])`: sdf'(y) = sdf(-y)), props8 [N,64,8,3] and log [N].
    d_k = min_sdf_tracked(sdf, to_ego_frame(tracked states, the token's rear-axle origin)).  A dumped token with no tracker record is a hard failure (never skipped)."""
    import torch
    fs = sorted(f for f in os.listdir(dump_dir) if f.endswith(".npz") and not f.endswith(".tmp"))
    if logs is not None:
        fs = [f for f in fs if f[:-4] in set(logs)]
    if not fs:
        raise SystemExit(f"no dumps in {dump_dir}")
    cols = {k: [] for k in ("token", "s_plan", "k_ship", "props8", "log")}
    dks: dict = {}
    names = None
    for f in fs:
        z = np.load(os.path.join(dump_dir, f), allow_pickle=False)
        heads = sorted(k[len("sdf__"):] for k in z.files if k.startswith("sdf__"))
        if names is None:
            names = heads
        elif heads != names:
            raise SystemExit(f"{f}: heads {heads} differ from the first log's {names}")
        toks = [str(t) for t in z["token"]]
        miss = [t for t in toks if t not in trk]
        if miss:
            raise SystemExit(f"{f}: {len(miss)} dumped tokens have no tracker record (first {miss[:3]}): d_k cannot be computed, nothing is skipped")
        ego = np.stack([to_ego_frame(trk[t][1], trk[t][0]) for t in toks])                  # [n,64,41,3] float64, t0 rear-axle frame
        for n in heads:
            sdf = torch.from_numpy(z["sdf__" + n].astype(np.float32))
            d, _ = min_sdf_tracked(sdf, torch.from_numpy(ego))
            dks.setdefault("dk_" + HEAD_KEY.get(n, "HT_" + n), []).append(d.numpy().astype(np.float32))
            if hc40 and n == flip_head:
                dflip, _ = min_sdf_tracked(torch.flip(sdf, dims=[2]), torch.from_numpy(ego))
                dks.setdefault("dk_" + HEAD_KEY.get(n, "HT_" + n) + "_flip", []).append(dflip.numpy().astype(np.float32))
        cols["token"] += toks
        cols["s_plan"].append(z["logits"].astype(np.float32))
        cols["k_ship"].append(z["pick"].astype(np.int64))
        cols["props8"].append(z["props8"].astype(np.float32))
        cols["log"] += [str(z["log"])] * len(toks)
    if hc40 and not any(k.endswith("_flip") for k in dks):
        raise SystemExit(f"--hc40 needs the {flip_head!r} head in the dumps (for dk_..._flip)")
    arrs = {"token": np.array(cols["token"]), "s_plan": np.concatenate(cols["s_plan"]), "k_ship": np.concatenate(cols["k_ship"]), **{k: np.concatenate(v) for k, v in dks.items()}}
    if hc40:
        arrs.update(props8=np.concatenate(cols["props8"]), log=np.array(cols["log"]))
    for k, v in arrs.items():
        if v.dtype.kind == "f" and not np.isfinite(v).all():
            raise SystemExit(f"non-finite values in {k}")
    save_npz_det(out_path, **arrs)
    return {k: list(v.shape) for k, v in arrs.items()}


# ======================================================================================================================
# the dump
# ======================================================================================================================
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job")
    ap.add_argument("--ckpt")
    ap.add_argument("--expect-sha256")
    ap.add_argument("--head", action="append", default=[], help="name=path/to/head.pt (1-3 times)")
    ap.add_argument("--head-depth", type=int, default=2)
    ap.add_argument("--out-dir")
    ap.add_argument("--ref-props", default="E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz")
    ap.add_argument("--ref-trk", default="E:/Projects/TanitAD-artifacts/trkscore/work/trk_c1/trk_c1.npz")
    ap.add_argument("--require-bit-identical", action="store_true")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobname", default="refe-vdt-dump")
    ap.add_argument("--verify-dir", default=None)
    ap.add_argument("--assemble", default=None, help="DIR of finished per-log dumps -> the reader's npz at --assemble-out (needs --trk-glob; CPU, no model)")
    ap.add_argument("--assemble-out", default=None)
    ap.add_argument("--trk-glob", default=None, help="tracker parts, e.g. F:/vdactrk_trk_c1/full/trk_*of2_part*.npz")
    ap.add_argument("--hc40", action="store_true", help="--assemble: also write dk_HT_s0_flip, props8 and log (the HC40 dump)")
    a = ap.parse_args()
    if a.assemble:
        if not (a.assemble_out and a.trk_glob):
            ap.error("--assemble needs --assemble-out and --trk-glob")
        print(json.dumps(assemble(a.assemble, load_trk(a.trk_glob), a.assemble_out, hc40=a.hc40)))
        return 0
    if a.verify_dir:
        r = verify_dir(a.verify_dir, a.ref_props, a.ref_trk)
        print(json.dumps(r, indent=1))
        return 0 if r["pass_bit_identical"] else 4
    for k in ("job", "ckpt", "expect_sha256", "out_dir"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    if not 1 <= len(a.head) <= 3:
        ap.error("1 to 3 --head name=path")
    hspec = []
    for h in a.head:
        n, _, p = h.partition("=")
        if not n or not p or n in [x[0] for x in hspec]:
            ap.error(f"bad/duplicate --head {h!r}")
        hspec.append((n, p))
    got = sha256_file(a.ckpt)
    if got != a.expect_sha256:
        print(f"CTRL-SHA FAIL {got} != {a.expect_sha256}")
        return 3
    job = json.load(open(a.job, encoding="utf-8"))
    cmds = json.load(open(job["commands"], encoding="utf-8"))
    ref_props = _load_npz(a.ref_props) if a.ref_props and os.path.exists(a.ref_props) else None
    ref_trk = _load_npz(a.ref_trk) if a.ref_trk and os.path.exists(a.ref_trk) else None
    os.makedirs(a.out_dir, exist_ok=True)
    pk = os.environ.get("TANITAD_REFE_PKG", PK_DEFAULT)
    sys.path.insert(0, os.path.join(pk, "refe"))
    sys.path.insert(0, os.path.join(pk, "eval"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("refe_navtest_seam_vdt", os.path.join(pk, "eval", "refe_navtest_seam.py"))
    SEAM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SEAM)                     # definitions only (main is __main__-guarded)
    import torch
    import ego_yaw as EY
    import navtrain_scenarios as NS
    from planner import REFePlanner
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization

    heads, head_sha = {}, {}
    for n, p in hspec:
        heads[n], head_sha[n] = load_head(p, a.head_depth, "cpu")
    cap: dict = {}
    state: dict = {}

    def init_planner():
        planner = REFePlanner(checkpoint=a.ckpt, images_root=job["frames"], db_dir=os.path.dirname(job["logs"][0]["db"]), backbone="vitl16", device="cpu", select="best")
        shim = EY.attach_to_planner(planner, a.ckpt, job["yaw"])
        if shim is None:
            print("REFUSING: C1 declares ego_yaw but no shim was attached")
            return 2
        # scene_proj runs twice per forward (scene tokens, then visual tokens): the LAST output is visual_ctx (model.py:758-759)
        planner.model.scene_proj.register_forward_hook(lambda mod, args, out: cap.__setitem__("ctx", out.detach()))
        meta = {"ckpt": a.ckpt, "ckpt_sha256": got, "rule": planner.rule, "repair_last_heading": bool(planner.repair_last_heading), "goal_fix": planner.goal_fix,
                "nav_mode": getattr(planner.model.cfg, "nav_mode", "goal"), "per_sample_calib": bool(planner.per_sample_calib), "yaw_table": job["yaw"],
                "head_sha256": head_sha, "head_depth": a.head_depth, "tool": TOOL, "device": a.device}
        print("PLANNER " + json.dumps(meta), flush=True)
        if meta["nav_mode"] != "command":
            print("REFUSING: C1 must build in nav_mode=command")
            return 2
        state["planner"], state["meta"] = planner, meta
        return 0

    rc = 0
    for ent in job["logs"]:
        log, db, toks = ent["log"], ent["db"], ent["tokens"]
        outp = os.path.join(a.out_dir, f"{log}.npz")
        if os.path.exists(outp):
            print(f"skip {log} (exists)", flush=True)
            continue
        me = json.dumps({"job": a.jobname, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        memgate(f"vdt {log}")
        if not a.no_lock:
            take_lock(me)
        print(f"{log}: lock taken {time.strftime('%T')}, {len(toks)} tokens", flush=True)
        if "planner" not in state:
            try:
                r0 = init_planner()
            except Exception as e:                    # noqa: BLE001
                print(f"FAIL planner build: {type(e).__name__}: {e}", flush=True)
                r0 = 1
            if r0:
                if not a.no_lock:
                    release(me)
                return r0
        planner, meta = state["planner"], state["meta"]
        planner.frames.db_dir = os.path.dirname(db)
        rec = {k: [] for k in ("token", "props", "props8", "logits", "pick", "ego", "cmd")}
        hrec = {n: {"sdf": [], "logit": []} for n in heads}
        misses, t0, tap_shape = [], time.time(), None
        try:
            planner.model.to(a.device)
            planner.device = a.device
            for h in heads.values():
                h.to(a.device)
            built = {sc._initial_lidar_token: sc for sc in NS.build_scenarios_for_log(db, toks, map_root=MAPS, history_rows=1, future_rows=80)}
            for tok in toks:
                sc = built.get(tok)
                if sc is None:
                    misses.append((tok, "scenario builder skipped the token (margin guard)"))
                    continue
                planner._scenario = sc
                planner.initialize(PlannerInitialization(route_roadblock_ids=sc.get_route_roadblock_ids(), mission_goal=sc.get_mission_goal(), map_api=sc.map_api))
                ego = sc.get_ego_state_at_iteration(0)
                img = planner._image_for(ego)
                if img is None:
                    misses.append((tok, f"no frames: {planner.frames.miss_reason}"))
                    continue
                cmd = cmds[f"{log}/{tok}"]
                planner.driving_command = cmd
                planner.goal_diag = None
                cap.pop("ctx", None)
                traj, score, k = planner.infer(ego, img)
                ctx = cap["ctx"]
                if ctx.dim() != 3 or ctx.shape[0] != 1 or ctx.shape[2] != S_DIM or ctx.shape[1] < TAP_MIN_TOKENS:
                    raise RuntimeError(f"{tok}: the tap is not visual_ctx [1, P>={TAP_MIN_TOKENS}, {S_DIM}]: {tuple(ctx.shape)}")
                tap_shape = list(ctx.shape)
                if tuple(score.shape) != (N_PROP, N_HEAD):
                    raise RuntimeError(f"unexpected logits shape {tuple(score.shape)}")
                fields = run_heads(heads, ctx)
                p8 = np.stack([SEAM.to_navsim(planner.executed(traj, j).float().cpu().numpy()) for j in range(traj.shape[0])]).astype(np.float32)
                if not np.isfinite(p8).all() or not all(np.isfinite(v[1]).all() for v in fields.values()):
                    misses.append((tok, "non-finite proposals or field"))
                    continue
                rec["token"].append(tok)
                rec["props"].append(traj.float().cpu().numpy().astype(np.float32))
                rec["props8"].append(p8)
                rec["logits"].append(score.float().cpu().numpy().astype(np.float32))
                rec["pick"].append(int(k))
                rec["ego"].append(planner.last_inputs[0].reshape(-1).float().cpu().numpy())
                rec["cmd"].append(np.asarray(cmd, np.float32).reshape(-1))
                for n, (lg, sd) in fields.items():
                    hrec[n]["logit"].append(lg)
                    hrec[n]["sdf"].append(sd)
                if len(rec["token"]) % 25 == 0:
                    print(f"  {log}: {len(rec['token'])}/{len(toks)} {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                        # noqa: BLE001 -- loud, then the chain stops on rc
            print(f"FAIL {log}: {type(e).__name__}: {e}", flush=True)
            rc = 1
        finally:
            planner.model.to("cpu")
            planner.device = "cpu"
            for h in heads.values():
                h.to("cpu")
            if a.device == "cuda":
                torch.cuda.empty_cache()
            if not a.no_lock:
                release(me)
        if rc:
            return rc
        if not rec["token"]:
            print(f"FAIL {log}: no token produced a record; misses {misses[:3]}", flush=True)
            return 1
        cp = ctrl_plan(rec["token"], np.stack(rec["logits"]), np.array(rec["pick"], np.int64), np.stack(rec["props8"]), ref_props, ref_trk)
        arrs = {"log": np.array(log), "split": np.array(ent.get("split", "")), "token": np.array(rec["token"]), "props": np.stack(rec["props"]),
                "props8": np.stack(rec["props8"]), "logits": np.stack(rec["logits"]), "pick": np.array(rec["pick"], np.int64),
                "ego": np.stack(rec["ego"]), "cmd": np.stack(rec["cmd"]),
                "meta": np.array(json.dumps({**meta, "tap_shape": tap_shape, "log": log, "split": ent.get("split")}, sort_keys=True))}
        for n in heads:
            arrs[f"sdf__{n}"] = np.stack(hrec[n]["sdf"])
            arrs[f"logit__{n}"] = np.stack(hrec[n]["logit"])
        save_npz_det(outp, **arrs)
        json.dump({"log": log, "asked": len(toks), "records": len(rec["token"]), "misses": misses, "seconds": round(time.time() - t0, 1), "ctrl_plan": cp},
                  open(os.path.join(a.out_dir, f"{log}.report.json"), "w"), indent=0)
        print(f"ZZDUMP {log} records {len(rec['token'])}/{len(toks)} misses {len(misses)} ctrl_plan_bit_identical={cp['pass_bit_identical']} {time.time() - t0:.0f} s", flush=True)
        if a.require_bit_identical and not cp["pass_bit_identical"]:
            print(f"CTRL-PLAN FAIL on {log}: {json.dumps(cp)}", flush=True)
            return 4
    print("ZZDUMP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
