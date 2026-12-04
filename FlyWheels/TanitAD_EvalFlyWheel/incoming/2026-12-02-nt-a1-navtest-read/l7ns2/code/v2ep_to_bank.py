#!/usr/bin/env python3
"""v2ep_to_bank.py -- build a ``frame_bank`` (the format ``build_navtrain_frames.py`` writes) from A1's own ``navtrain-<token>.v2ep.pt`` files.

Why: the navtrain sensor shards are gone, but each A1 training file carries its t0 stitch as a lossless PNG (``nt-e1/1.2``; ``codec "png"``), and
INTERFACE.md E1-K1a showed that stitch equals the frame-bank row bit for bit (20/20, 200/200).  This tool decodes that PNG and lays it out in
exactly the bank format the bridge reads UNCHANGED (``fan_dump.py --bank1 <dir> --bank1-kind navtest`` -> ``refcv6_bridge.BankNavtest416``):

    frames_sNN.npy   u8 ``[n_frames, 416, 1024, 3]``, written shard by shard through a memmap (RAM = one frame + one v2ep file)
    index.json       ``{frame, tokens: {t: {shard, file, rows, log_name, rig_key, observed_frac, mean_px, sha256[:16]}}, shards, rigs}``
    rigs/            optional ``<rig_key>.src.npy`` (``--rigs-dir``); the bridge does not read them for navtrain (it rebuilds rigs from the log pickles)
    BUILD_REPORT.json, DONE.json (written last, only on success)

DECLARED DIFFERENCE (the only one).  The original bank stores 4 distinct history frames per token (``rows`` = 4 rows).  A v2ep file carries only t0, so
``rows = [r, r, r, r]`` -- the t0 frame four times, and ``sha256`` is the sha of that ``[4,416,1024,3]`` stack.  This is exact for every arm whose frame
construction is ``ST`` (every 10 Hz slot <- the t0 frame: ``slot_sources`` returns ``[len(times_s) - 1] * n_raw``, i.e. only index 3), which includes
``R8_LEGAL``.  It is WRONG for an ``NT`` (nearest-in-time history) arm; ``index.json`` therefore carries ``"history": "t0_x4_ST_only"`` and the BUILD_REPORT says so.
``mean_px`` is the t0 frame's mean (the original is the 4-frame mean); the bridge uses it only for the BLIND grey level.

REFUSES (exit 3, ``REFUSED.json``, no ``index.json``, no ``DONE.json``) on ANY of: sample not FIXED / sha not re-derived; a v2ep file absent; ``clip_id`` /
``nt.token`` / ``nt.log_name`` not the token's; ``frame`` not FRAME_416x1024; codec not png; decoded shape not ``[416,1024,3]`` u8; **the decoded frame's sha16 not
equal to the file's own ``nt.t0_frame_sha16``** (the writer's record of the stitch); all-black frame (KB2, mean < 1.0); ``--manifest`` disagreeing on
file sha256 / t0_frame_sha16 / rig_key; a bank that does not round-trip when re-read the way ``BankNavtest416.load`` reads it.

    python v2ep_to_bank.py --tokens TRAINBANK_TOKENS.json --v2ep-dir <nt/v2ep_a1 copy> --out <dir>/frame_bank [--manifest MANIFEST_A1.jsonl]
           [--frames-per-shard 1500] [--rigs-dir <nt/rigs>]

Markers: ``ZZV2BANK_DONE tokens=<n> frames=<k> shards=<s>`` / ``ZZV2BANK_REFUSED_<why>``.  ``V2BANK_MUTATION`` (tests only) reintroduces a defect; the CLI refuses while it is set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "vendor_r8ns_navtrain"))
import navtrain_common as N  # noqa: E402  (vendored, byte-identical to Thor's)

MUTATION = os.environ.get("V2BANK_MUTATION", "")
MUTATIONS = ("flip_pixel", "no_sha_check", "rows_shifted", "wrong_rig", "skip_black_check")
H, W = 416, 1024
F_REF = 488.92398517830253             # trunk_shapes.FRAME_416x1024.f_ref (the bank / bridge compare it to 9 decimals)
FRAME_BYTES = H * W * 3


class Refused(Exception):
    def __init__(self, why: str, detail: dict | None = None):
        super().__init__(why)
        self.why, self.detail = why, detail or {}


def v2ep_path(v2ep_dir: str, token: str) -> str:
    return os.path.join(v2ep_dir, f"navtrain-{token}.v2ep.pt")


def load_v2ep(path: str) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def decode_t0(d: dict) -> np.ndarray:
    """The t0 stitch: PNG index 0 of ``jpeg_buf`` -> HWC u8 (what ``encode_png`` of the CHW stitch inverts, lossless)."""
    import torch
    from torchvision.io import decode_png
    if d.get("codec") != "png":
        raise Refused("codec_not_png", {"codec": d.get("codec")})
    n0 = int(d["jpeg_len"][0])
    img = decode_png(d["jpeg_buf"][:n0].contiguous())                 # CHW u8
    a = np.ascontiguousarray(img.permute(1, 2, 0).numpy())
    if MUTATION == "flip_pixel":
        a = a.copy()
        a[200, 500, 1] ^= 1
    return a


def sha16(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def stack4_sha16(a: np.ndarray) -> str:
    """sha256[:16] of ``np.ascontiguousarray(bank[[r, r, r, r]]).tobytes()`` without building the 5 MB stack."""
    h = hashlib.sha256()
    b = a.tobytes()
    for _ in range(4):
        h.update(b)
    return h.hexdigest()[:16]


def check_meta(token: str, d: dict, want_log: str) -> dict:
    nt = d.get("nt") or {}
    if d.get("clip_id") != f"navtrain-{token}":
        raise Refused("clip_id_mismatch", {"token": token, "clip_id": d.get("clip_id")})
    if nt.get("token") != token:
        raise Refused("nt_token_mismatch", {"token": token, "nt_token": nt.get("token")})
    if nt.get("log_name") != want_log:
        raise Refused("log_name_mismatch", {"token": token, "nt_log": nt.get("log_name"), "sample_log": want_log})
    fr = d.get("frame") or {}
    if (fr.get("height"), fr.get("width"), round(float(fr.get("f_ref", 0)), 9), fr.get("projection")) != (H, W, round(F_REF, 9), "cylindrical"):
        raise Refused("frame_not_416x1024", {"token": token, "frame": fr})
    if (d.get("image_h"), d.get("image_w")) != (H, W):
        raise Refused("image_size_mismatch", {"token": token})
    return nt


def build_bank(sample: dict, v2ep_dir: str, bank_dir: str, *, manifest: dict | None = None, frames_per_shard: int = 1500,
               rigs_dir: str = "", progress=print) -> dict:
    t_start = time.time()
    if sample.get("status") != "FIXED":
        raise Refused("sample_not_fixed", {"status": sample.get("status")})
    toks = sorted(sample["tokens"])
    if N.sha256_tokens(toks) != sample.get("sha256_sorted_tokens") or len(toks) != sample.get("count"):
        raise Refused("sample_sha256_does_not_rederive", {"count": sample.get("count"), "len": len(toks)})
    if any(t not in sample["token_log"] for t in toks):
        raise Refused("token_log_incomplete")
    os.makedirs(bank_dir, exist_ok=True)
    if os.path.exists(os.path.join(bank_dir, "DONE.json")):
        raise Refused("bank_already_done", {"bank": bank_dir})
    missing = [t for t in toks if not os.path.isfile(v2ep_path(v2ep_dir, t))]
    if missing:
        raise Refused("v2ep_missing", {"n_missing": len(missing), "first": missing[:20]})
    index = {"frame": {"h": H, "w": W, "f_ref": F_REF, "projection": "cylindrical"}, "tokens": {}, "shards": {}, "rigs": {},
             "history": "t0_x4_ST_only", "source": "A1 navtrain-<token>.v2ep.pt t0 PNG (INTERFACE.md E1-K1a)"}
    shard_of = [toks[i:i + frames_per_shard] for i in range(0, len(toks), frames_per_shard)]
    t_dec = t_io = 0.0
    t_first = None
    n_black = 0
    for si, group in enumerate(shard_of):
        name = f"frames_s{si:02d}.npy"
        arr = np.lib.format.open_memmap(os.path.join(bank_dir, name), mode="w+", dtype=np.uint8, shape=(len(group), H, W, 3))
        for k, t in enumerate(group):
            t0 = time.time()
            d = load_v2ep(v2ep_path(v2ep_dir, t))
            nt = check_meta(t, d, sample["token_log"][t])
            t1 = time.time()
            a = decode_t0(d)
            t_dec += time.time() - t1
            t_io += t1 - t0
            if a.shape != (H, W, 3) or a.dtype != np.uint8:
                raise Refused("decoded_shape", {"token": t, "shape": list(a.shape), "dtype": str(a.dtype)})
            got = sha16(a)
            if MUTATION != "no_sha_check" and got != nt.get("t0_frame_sha16"):
                raise Refused("t0_sha_mismatch", {"token": t, "decoded": got, "v2ep_nt_t0_frame_sha16": nt.get("t0_frame_sha16")})
            mpx = float(a.mean())
            if mpx < 1.0 and MUTATION != "skip_black_check":
                raise Refused("all_black_frame_kb2", {"token": t, "mean_px": mpx})
            rk = nt.get("rig_key")
            if MUTATION == "wrong_rig":
                rk = "0" * 16
            if manifest is not None:
                m = manifest.get(t)
                if m is None:
                    raise Refused("token_not_in_manifest", {"token": t})
                if m["t0_frame_sha16"] != got or m["rig_key"] != rk or m["log_name"] != sample["token_log"][t]:
                    raise Refused("manifest_disagrees", {"token": t, "manifest": {k2: m[k2] for k2 in ("t0_frame_sha16", "rig_key", "log_name")},
                                                         "decoded_sha16": got, "v2ep_rig_key": rk})
                fsha = N.sha256_file(v2ep_path(v2ep_dir, t))
                if fsha != m["file_sha256"]:
                    raise Refused("v2ep_file_sha256_differs_from_manifest", {"token": t, "file": fsha, "manifest": m["file_sha256"]})
            arr[k] = a
            if t_first is None:
                t_first = time.time() - t_start          # includes the one-off torch / torchvision import
            row = k + 1 if MUTATION == "rows_shifted" else k
            index["tokens"][t] = {"shard": si, "file": name, "rows": [row] * 4, "log_name": sample["token_log"][t], "rig_key": rk,
                                  "observed_frac": round(float(nt["observed_frac"]), 6), "mean_px": round(mpx, 2), "sha256": stack4_sha16(a)}
            if rk not in index["rigs"]:
                index["rigs"][rk] = {"observed_frac": round(float(nt["observed_frac"]), 6)}
            if (si * frames_per_shard + k + 1) % 500 == 0:
                progress(f"[v2bank] {si * frames_per_shard + k + 1}/{len(toks)} tokens, {(time.time() - t_start) / (si * frames_per_shard + k + 1):.3f} s/token")
        arr.flush()
        del arr
        index["shards"][str(si)] = {"n_tokens_built": len(group), "n_frames": len(group), "bank_file": name}
    if rigs_dir:
        os.makedirs(os.path.join(bank_dir, "rigs"), exist_ok=True)
        for rk in index["rigs"]:
            src = os.path.join(rigs_dir, f"{rk}.src.npy")
            if not os.path.isfile(src):
                raise Refused("rig_src_missing", {"rig_key": rk, "path": src})
            with open(src, "rb") as fi, open(os.path.join(bank_dir, "rigs", f"{rk}.src.npy"), "wb") as fo:
                fo.write(fi.read())
    with open(os.path.join(bank_dir, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh)
    problems = verify_bank(bank_dir, toks)
    if problems:
        for p in ("index.json",):
            try:
                os.remove(os.path.join(bank_dir, p))
            except OSError:
                pass
        raise Refused("bank_does_not_round_trip", {"problems": problems[:20], "n_problems": len(problems)})
    rep = {"tool": "v2ep_to_bank.py", "sample_sha256_sorted_tokens": sample["sha256_sorted_tokens"], "n_sample_tokens": len(toks),
           "n_tokens_built": len(index["tokens"]), "n_frames": len(toks), "n_shards": len(shard_of), "frames_per_shard": frames_per_shard,
           "bank_bytes": sum(os.path.getsize(os.path.join(bank_dir, f"frames_s{i:02d}.npy")) for i in range(len(shard_of))),
           "frame": index["frame"], "history": index["history"], "manifest_cross_checked": manifest is not None,
           "read_s": round(t_io, 2), "decode_s": round(t_dec, 2), "wall_s": round(time.time() - t_start, 2),
           "s_per_token": round((time.time() - t_start) / max(1, len(toks)), 4),
           "first_token_s": round(t_first or 0.0, 3),
           "s_per_token_steady": round((time.time() - t_start - (t_first or 0.0)) / max(1, len(toks) - 1), 4),
           "note": "rows=[r]*4 (t0 x4): exact for ST-construction arms (R8_LEGAL); not valid for NT arms"}
    with open(os.path.join(bank_dir, "BUILD_REPORT.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(bank_dir, "DONE.json"), "w", encoding="utf-8") as fh:
        json.dump({"done": True, "n_tokens": len(index["tokens"]), "n_frames": len(toks), "index_sha256": N.sha256_file(os.path.join(bank_dir, "index.json"))}, fh)
    return rep


def verify_bank(bank_dir: str, tokens: list) -> list:
    """Re-read the bank the way ``BankNavtest416.load`` does (``np.load(mmap)`` of the token's file -> ``[rows]`` -> sha256[:16]); plus index consistency."""
    problems = []
    index = json.load(open(os.path.join(bank_dir, "index.json"), encoding="utf-8"))
    prov = index["tokens"]
    if set(prov) != set(tokens):
        problems.append(f"token set: {len(set(prov) ^ set(tokens))} differ")
    mms: dict = {}
    for t in tokens:
        r = prov.get(t)
        if r is None:
            continue
        if r["file"] not in mms:
            mms = {r["file"]: np.load(os.path.join(bank_dir, r["file"]), mmap_mode="r")}
        mm = mms[r["file"]]
        if max(r["rows"]) >= mm.shape[0] or min(r["rows"]) < 0:
            problems.append(f"{t}: rows {r['rows']} outside {mm.shape[0]}")
            continue
        a = np.ascontiguousarray(mm[r["rows"]])
        if hashlib.sha256(a.tobytes()).hexdigest()[:16] != r["sha256"]:
            problems.append(f"{t}: sha256 does not re-derive")
        elif a.dtype != np.uint8 or a.shape != (4, H, W, 3) or float(a.mean()) < 1.0:
            problems.append(f"{t}: {a.dtype}{a.shape} mean {a.mean():.3f}")
        if r["rig_key"] not in index["rigs"]:
            problems.append(f"{t}: rig {r['rig_key']} not in index rigs")
    return problems


def main(argv=None) -> int:
    if MUTATION:
        sys.exit("[v2ep_to_bank] V2BANK_MUTATION is set -- a mutation-test environment never builds a bank")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--v2ep-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="", help="MANIFEST_A1.jsonl (cross-check file sha256 / t0 sha16 / rig_key)")
    ap.add_argument("--frames-per-shard", type=int, default=1500)
    ap.add_argument("--rigs-dir", default="")
    a = ap.parse_args(argv)
    sample = json.load(open(a.tokens, encoding="utf-8"))
    man = None
    if a.manifest:
        want = set(sample["tokens"])
        man = {}
        for line in open(a.manifest, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["token"] in want:
                    man[r["token"]] = r
    try:
        rep = build_bank(sample, a.v2ep_dir, a.out, manifest=man, frames_per_shard=a.frames_per_shard, rigs_dir=a.rigs_dir)
    except Refused as r:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "REFUSED.json"), "w", encoding="utf-8") as fh:
            json.dump({"refused": r.why, "detail": r.detail}, fh, indent=1)
        print(f"ZZV2BANK_REFUSED_{r.why}", flush=True)
        return 3
    print(f"ZZV2BANK_DONE tokens={rep['n_tokens_built']} frames={rep['n_frames']} shards={rep['n_shards']} s_per_token={rep['s_per_token']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
