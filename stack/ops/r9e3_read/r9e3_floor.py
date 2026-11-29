#!/usr/bin/env python3
"""r9e3_floor.py -- the PRODUCER of the EGO-ONLY FLOOR dump the E3 judge's W5 reader (``r9e3_readers.py egofloor``) pairs refcv9 against.  CPU only, no model, no GPU.  NEW file (E3-READ2, 2026-11-29).

    # 1. dev box, ONCE (the floor is model-free and independent of E3 and of the inference seed): the floor's plans on the eval139 S2 windows
    python r9e3_floor.py table --anticheat-dir <.../2026-10-27-refcv9-anticheat/code> --ref-dump <refcv8 battery dump_s0> --out FLOOR_S2_eval139.npz
    # 2. anywhere (numpy only): the battery-format dump, one per inference seed, windows and GT taken from --like-dump and CROSS-CHECKED against the table
    python r9e3_floor.py dump --table FLOOR_S2_eval139.npz --like-dump <any eval139 battery dump> --out-root floor_dump        # -> floor_dump/s0, floor_dump/s1

THE INSTRUMENT IS NOT RE-IMPLEMENTED.  W5 is "separated BETTER than the EGO-ONLY FLOOR (same instrument as H-R9-ANTICHEAT-REF-1)".  That instrument is
``FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-27-refcv9-anticheat/code/anticheat_score.py`` (sealed prereg PREREG_ANTICHEAT_REFCV8.md 16a6ed68): a ridge on the 10 ego
features ``progress_scalar.feats`` ([1, v0, a0, omega0, v0*omega0, v0^2, a0*v0, min(lim,40), min(lim,40)-v0, lim_valid]), fitted on the A6 train139 windows only,
parametrisation {DIRECT, RESIDUAL over ha0_ext_pose} x lambda {1e-3..1e3} chosen by 5-fold episode-grouped CV.  ``table`` IMPORTS its ``build_data`` / ``fit_floor`` /
``floor_predict`` / ``floor_known_value_controls`` (so the floor here is byte-for-byte what REF-1 scored) and writes the floor's positions on the 4,754 eval139 S2 windows
(instants 0.5 / 1.0 / 1.5 / 2.0 s = slots 0-3, the dump grid of every battery roll).  The floor needs the pose window and the fed speed ceiling ``lim`` of each window: they are
NOT in a battery dump (it carries ``g``, ``v0``, ``ws`` and the arms), which is why the table is built where the anticheat caches live (the dev box) and shipped as data.

WHY A DUMP (and why it needs no GPU).  The paired reader takes two battery-format dumps and pairs them by ``(clip_id, ws)`` (REFUSES a window in one and not the other, and a
GT disagreement).  ``dump`` writes the floor as the ``os`` arm of such a dump.  Its windows, ``g`` and ``v0`` are taken from ``--like-dump`` and CROSS-CHECKED against the
table's own (clip_id, ws, g, v0): a table built on other windows, or on another label clock, is REFUSED here, and again by the reader against the refcv9 dump.
The floor is identical across inference seeds (no sampler): ``s0`` and ``s1`` hold the same positions, each stamped with its seed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCHEMA = "r9e3-floor-v1"
SLOTS_S2 = (0, 1, 2, 3)                      # instants 0.5 / 1.0 / 1.5 / 2.0 s of the battery grid (anticheat_score.SLOTS["S2"])
EXPECT_N_WINDOWS = 4754                      # eval139 S2 windows (2397 DEV + 2357 HOLD)
PUBLISHED_N_TRAIN_S2 = 4211                  # H-R9-ANTICHEAT-REF-1: floor fitted on 4,211 train139 S2 windows
PUBLISHED_D = 10
G_ATOL = 1e-4                                # m: float32 labels from two readers of the same tree agree to ~1e-6; a different clock / window is metres off
V0_ATOL = 1e-3                               # m/s


def _fail(msg: str):
    raise SystemExit(f"[r9e3-floor] REFUSED: {msg}")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------------------------- table (numpy only part)
def make_table(pos, clip, ws, g, v0, ref_manifest: dict, meta: dict) -> dict:
    """Pure numpy: floor positions [N,4,2] + the window keys, with the anticheat integer ``clip`` mapped to ``clip_id`` through the reference dump's manifest
    (``clip`` = the battery's file / episode index: ``ep###.npz`` ``clip_index`` == manifest ``file_index`` == ``episode_index``, MEASURED on refcv8's dump_s0)."""
    pos, g = np.asarray(pos, np.float32), np.asarray(g, np.float32)
    clip, ws, v0 = np.asarray(clip, np.int64).reshape(-1), np.asarray(ws, np.int64).reshape(-1), np.asarray(v0, np.float32).reshape(-1)
    n = len(ws)
    if not (pos.shape == g.shape == (n, len(SLOTS_S2), 2) and len(clip) == n and len(v0) == n):
        _fail(f"shape mismatch: pos {pos.shape} g {g.shape} clip {clip.shape} ws {ws.shape} v0 {v0.shape} (want [N, {len(SLOTS_S2)}, 2])")
    if not np.isfinite(pos).all():
        _fail("the floor produced a non-finite position")
    idx_to_id = {}
    for e in ref_manifest.get("episodes") or []:
        for k in ("file_index", "episode_index"):
            if k in e:
                if idx_to_id.setdefault(int(e[k]), str(e["clip_id"])) != str(e["clip_id"]):
                    _fail(f"the reference manifest maps {k} {e[k]} to two clip ids")
    miss = sorted(set(int(c) for c in clip) - set(idx_to_id))
    if miss:
        _fail(f"{len(miss)} anticheat clip index(es) are not in the reference manifest (first {miss[:5]}): the table and the reference dump are not the same eval139")
    cid = np.asarray([idx_to_id[int(c)] for c in clip])
    keys = list(zip(cid.tolist(), ws.tolist()))
    if len(set(keys)) != n:
        _fail("duplicate (clip_id, ws) window keys")
    order = sorted(range(n), key=lambda i: keys[i])
    o = np.asarray(order)
    return {"clip_id": cid[o], "ws": ws[o], "pos": pos[o], "g": g[o], "v0": v0[o], "meta_json": json.dumps({**meta, "schema": SCHEMA, "n_windows": n}, sort_keys=True)}


def save_table(path, tab: dict) -> str:
    np.savez_compressed(path, clip_id=tab["clip_id"], ws=tab["ws"], pos=tab["pos"], g=tab["g"], v0=tab["v0"], meta_json=np.asarray(tab["meta_json"]))
    return sha256_file(path)


def load_table(path) -> dict:
    try:
        z = np.load(path, allow_pickle=False)
        tab = {k: z[k] for k in ("clip_id", "ws", "pos", "g", "v0")}
        tab["meta_json"] = str(z["meta_json"])
    except Exception as e:                                                  # noqa: BLE001
        _fail(f"{path}: not a floor table ({type(e).__name__}: {e})")
    if json.loads(tab["meta_json"]).get("schema") != SCHEMA:
        _fail(f"{path}: schema is not {SCHEMA}")
    return tab


# ----------------------------------------------------------------------------------------------------------------------------------- dump (numpy only)
def write_dump(table_path, like_dump, out_dir, seed: int, expect_n: int | None = EXPECT_N_WINDOWS) -> dict:
    """The battery-format floor dump for ONE inference seed.  Windows / g / v0 / grid come from ``like_dump``; the table must hold EXACTLY those windows with the same
    GT (and v0): anything else REFUSES (a floor scored on other windows would pair nothing, or the wrong thing)."""
    tab = load_table(table_path)
    like = Path(like_dump)
    try:
        man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _fail(f"{like}: no readable manifest.json ({e})")
    dt = float(((man.get("grid") or {}).get("dt_s", 0.0)) or 0.0)
    if abs(dt - 0.5) > 1e-9 or int((man.get("grid") or {}).get("k", 4)) != len(SLOTS_S2):
        _fail(f"{like}: grid {man.get('grid')!r} is not the 0.5 s x 4 S2 grid the floor's slots 0-3 sit on")
    row = {(str(c), int(w)): i for i, (c, w) in enumerate(zip(tab["clip_id"].tolist(), tab["ws"].tolist()))}
    out = Path(out_dir)
    n_like = 0
    used = set()
    eps_out = []
    out.mkdir(parents=True, exist_ok=True)
    for e in man["episodes"]:
        fi = int(e["file_index"])
        z = np.load(like / f"ep{fi:03d}.npz")
        for k in ("g", "ws"):
            if k not in z.files:
                _fail(f"{like}/ep{fi:03d}.npz has no key {k!r}")
        ws = np.asarray(z["ws"]).reshape(-1)
        n_like += len(ws)
        ix = []
        for w in ws:
            key = (str(e["clip_id"]), int(w))
            if key not in row:
                _fail(f"the floor table has no window {key[0][:8]}.../{key[1]} that the like-dump holds: the table is on other windows")
            ix.append(row[key])
            used.add(key)
        ix = np.asarray(ix)
        g_like = np.asarray(z["g"], np.float32)[..., :2]
        if g_like.shape != tab["g"][ix].shape or float(np.abs(g_like.astype(np.float64) - tab["g"][ix].astype(np.float64)).max(initial=0.0)) > G_ATOL:
            _fail(f"GT disagreement on episode {str(e['clip_id'])[:8]}...: the table's labels are not the like-dump's (another label clock or another window set)")
        if "v0" in z.files and np.asarray(z["v0"]).size == len(ws):
            if float(np.abs(np.asarray(z["v0"], np.float64).reshape(-1) - tab["v0"][ix].astype(np.float64)).max(initial=0.0)) > V0_ATOL:
                _fail(f"v0 disagreement on episode {str(e['clip_id'])[:8]}...")
        np.savez_compressed(out / f"ep{fi:03d}.npz", g=g_like.astype(np.float32), os=tab["pos"][ix].astype(np.float32), ws=ws.astype(np.int64),
                            v0=(np.asarray(z["v0"], np.float32).reshape(-1) if "v0" in z.files else tab["v0"][ix]),
                            eid=(np.asarray(z["eid"]) if "eid" in z.files else np.array([fi])), clip_index=(np.asarray(z["clip_index"]) if "clip_index" in z.files else np.array([fi])))
        eps_out.append(e)
    if len(used) != len(row):
        _fail(f"the floor table holds {len(row)} windows, the like-dump {len(used)} of them: the table is on other windows (REFUSED, nothing is narrowed)")
    if expect_n is not None and n_like != expect_n:
        _fail(f"the like-dump holds {n_like} windows, eval139 S2 has {expect_n}")
    meta = json.loads(tab["meta_json"])
    doc = {"tool": "r9e3_floor.py", "schema": SCHEMA, "inference_seed": int(seed), "grid": man["grid"], "episodes": eps_out,
           "arms": {"os": "EGO-ONLY FLOOR (ridge on the 10 fed ego features, fitted on train139; H-R9-ANTICHEAT-REF-1 instrument); model-free, identical across inference seeds"},
           "arm_meaning": "the floor's plan sits in the `os` slot so the battery-dump readers pair it as the second arm; no model ran",
           "floor_table_sha256": sha256_file(table_path), "floor_meta": meta, "like_dump": str(like), "n_windows": n_like}
    (out / "manifest.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def write_root(table_path, like_dump, out_root, seeds=(0, 1)) -> list:
    return [write_dump(table_path, like_dump, Path(out_root) / f"s{s}", s) for s in seeds]


# ----------------------------------------------------------------------------------------------------------------------------------- table (dev box, imports the sealed instrument)
def _load_anticheat(anticheat_dir):
    d = Path(anticheat_dir)
    p = d / "anticheat_score.py"
    if not p.is_file():
        _fail(f"{p} is not a file (--anticheat-dir)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("anticheat_score", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)             # dev-box only: imports ship_r8_sub_common from the absolute C: path and sets CUDA_VISIBLE_DEVICES=-1
    return mod, p


def cmd_table(a) -> int:
    A, ap = _load_anticheat(a.anticheat_dir)
    ref = json.loads((Path(a.ref_dump) / "manifest.json").read_text(encoding="utf-8"))
    A.SURFS = ("S2",)                         # build_data's surface loop reads this module global: S2 only (the dump grid is 0.5-2.0 s)
    D = A.build_data((0,), Path(a.out).parent)
    tr = D["train"]["S2"]
    fl = A.fit_floor(tr)
    kv = A.floor_known_value_controls(tr)
    if not (kv["K_FL1_PASS"] and kv["K_FL2_PASS"]):
        _fail(f"the floor's known-value controls FAILED: {kv}")
    if fl["n"] != PUBLISHED_N_TRAIN_S2 or fl["d"] != PUBLISHED_D:
        _fail(f"the floor was fitted on n={fl['n']} d={fl['d']}, REF-1 published n={PUBLISHED_N_TRAIN_S2} d={PUBLISHED_D}: not the same instrument")
    d = D["eval"][(0, "S2")]
    pos = A.floor_predict(fl, d["X"], d["HP"])
    if [int(s) for s in A.SLOTS["S2"]] != list(SLOTS_S2):
        _fail(f"anticheat's S2 slots {A.SLOTS['S2']} are not {SLOTS_S2}")
    g = np.asarray(d["G"], np.float32)
    pos = pos[:, list(SLOTS_S2)] if pos.shape[1] != len(SLOTS_S2) else pos
    meta = {"instrument": "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-27-refcv9-anticheat/code/anticheat_score.py", "anticheat_script_sha256": sha256_file(ap),
            "param": fl["param"], "lambda": fl["lambda"], "n_train": fl["n"], "d": fl["d"], "n_train_episodes": fl["n_episodes"], "train_R2_positions": fl["train_R2_positions"],
            "cv_best_sse_m2_per_window": fl["cv_sse_per_window_m2"], "known_value_controls": kv, "surface": "S2", "slots": list(SLOTS_S2), "windows": "all eval139 S2 windows (compliant + non-compliant)",
            "ref_dump": str(a.ref_dump), "ref_manifest_sha256": sha256_file(Path(a.ref_dump) / "manifest.json")}
    tab = make_table(pos, d["clip"], d["ws"], g, d["v0"], ref, meta)
    if len(tab["ws"]) != EXPECT_N_WINDOWS:
        _fail(f"{len(tab['ws'])} windows, eval139 S2 has {EXPECT_N_WINDOWS}")
    sha = save_table(a.out, tab)
    print(f"[r9e3-floor] table: {len(tab['ws'])} windows, {fl['param']} lambda {fl['lambda']}, n_train {fl['n']} -> {a.out} sha256 {sha}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--anticheat-dir", required=True)
    t.add_argument("--ref-dump", required=True, help="the refcv8 battery dump the anticheat windows were keyed on (manifest.json maps clip index -> clip_id)")
    t.add_argument("--out", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--table", required=True)
    d.add_argument("--like-dump", required=True)
    d.add_argument("--out-root", required=True, help="writes <out-root>/s0 and <out-root>/s1")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "table":
            return cmd_table(a)
        docs = write_root(a.table, a.like_dump, a.out_root)
        print(f"[r9e3-floor] dump: {docs[0]['n_windows']} windows x seeds 0,1 -> {a.out_root}  (table sha256 {docs[0]['floor_table_sha256']})")
        return 0
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
