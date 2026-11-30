#!/usr/bin/env python3
"""r9e3_h2cn9.py -- H2cn9: refcv8's frozen post-hoc PROGRESS stage (H2cn), refit on refcv9's own outputs.  CPU only, no GPU, no model.  NEW file (hold_r9_h2cn9, 2026-11-30).

Pre-registered lever: PREREG_W5_PROGRESS_STAGE_2026-11-30.md (register row H-R9-W5-LEVER-1).  Trace of refcv8's stage: hold_r9_h2cn9/agent/H2CN_TRACE.md.

THE INSTRUMENT IS NOT RE-IMPLEMENTED.  Every numeric step is refcv8's own function, imported from
``FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored`` (override: env H2CN9_R8_DIR) and the code it imports through ``setup_paths()``:
    l1_fit_score.h2n_fit            the fit: MLP(521 -> 128 GELU -> k, float64), wd in (1e-4, 1e-2, 1e-1) x epochs <= 200 by 5-fold EPISODE CV (L1), seed 0, refit on all rows
    ship_r8_sub_common              net_and_stats_of / stage_payload / load_stage (the frozen-file format, sha256-gated load) / fresh_disjointness
    ship_r8_sub_forward             h2cn_progress (slots 0-3 = arc(prior8[:4]) + f_S2 ; slots 4-7 = arc(prior8[S6])[2:] + f_S6[2:] ; max(.,0) ; running max)
    retime (F.RT)                   eval_polyline(polyline_geometry(plan8), s)   -- the re-timer: the plan's PATH is kept, only its PROGRESS along the arc changes

SUBCOMMANDS
  rows    (needs Thor-rolled trees; refcv8's own loader l1c_fit_score.load_fresh)   fresh-clip tree + z_tac bank -> fit_rows.npz          [NOT run on real data here]
  fit     fit_rows.npz -> candidate stage (h2n_fit once per surface, seed 0) + controls                                                  [tested on synthetic rows]
  freeze  candidate -> H2CN9_STAGE_FROZEN.pt + .sha256 + REGISTERED_H2CN9_STAGE.sha256 + info; WRITTEN ONCE (refuses an existing file); K-RELOAD, K-DETERM
  gather  (needs the E3 eval139 tree + z_tac bank) per-window X, Z, prior8, plan8 + keys -> apply_inputs.npz                              [NOT run on real data here]
  apply   frozen stage (REFUSES unless its sha256 == the registered one) + apply_inputs.npz -> battery-format STAGED dump (os := staged S2 slots 0-3)

    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 python -X utf8 r9e3_h2cn9.py fit --rows fit_rows.npz --out-dir D
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                                   # <root>/stack/ops/r9e3_read -> <root>
R8_DIR_DEFAULT = REPO / "FlyWheels" / "TanitAD_EvalFlyWheel" / "incoming" / "2026-10-26-refcv8-ship-r8-h2cn-factored"
R8_STAGE_SHA256 = "f293b7bdc06aaeec19a10fd8cac9af993c4116401034a9d4ff9c28649e256f32"        # REG-R8-H2CN-STAGE-1
SCHEMA_ROWS = "r9e3-h2cn9-rows-v1"
SCHEMA_APPLY = "r9e3-h2cn9-apply-v1"
SURFS = ("S2", "S6")
D_X, D_Z = 10, 512                                       # progress_scalar.feats columns (col 0 = 1), z_tac width
N_SLOTS_S2 = 4
STAGE_NAME, SHA_NAME, REG_NAME, INFO_NAME = "H2CN9_STAGE_FROZEN.pt", "H2CN9_STAGE_FROZEN.sha256", "REGISTERED_H2CN9_STAGE.sha256", "H2CN9_FREEZE_INFO.json"
CAND_NAME, CAND_INFO = "H2CN9_STAGE_CANDIDATE.pt", "H2CN9_FIT_INFO.json"


def _fail(msg: str, rc: int = 4):
    print(f"[h2cn9] REFUSING: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------------- refcv8's code
class R8:
    """Lazy handle on refcv8's own modules (imported, never copied)."""
    _loaded = None

    @classmethod
    def get(cls):
        if cls._loaded is None:
            d = Path(os.environ.get("H2CN9_R8_DIR", str(R8_DIR_DEFAULT)))
            if not (d / "ship_r8_sub_common.py").is_file():
                _fail(f"refcv8's stage code is not at {d} (ship_r8_sub_common.py missing); set H2CN9_R8_DIR")
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
            import ship_r8_sub_common as C
            C.setup_paths()
            import l1_fit_score as F
            import ship_r8_sub_forward as FW
            cls._loaded = type("R8NS", (), {"C": C, "F": F, "FW": FW, "dir": d})
        return cls._loaded


# ----------------------------------------------------------------------------------------------------------------------- recipe
def recipe_of(r8=None) -> dict:
    """The recipe constants as refcv8's code holds them NOW; fit() refuses when they are not refcv8's."""
    r8 = r8 or R8.get()
    return {"mlp_wd_grid": [float(x) for x in r8.F.MLP_WD], "mlp_max_epochs": int(r8.F.MLP_MAX_EP), "n_folds": int(r8.F.NFOLD), "hidden": int(r8.C.HIDDEN),
            "fit_seed": 0, "slots": {k: list(v) for k, v in r8.C.SLOTS.items()}}


RECIPE_REFCV8 = {"mlp_wd_grid": [1e-4, 1e-2, 1e-1], "mlp_max_epochs": 200, "n_folds": 5, "hidden": 128, "fit_seed": 0, "slots": {"S2": [0, 1, 2, 3], "S6": [1, 3, 4, 5, 6, 7]}}


def serialise(obj) -> bytes:
    """In-memory torch.save (the zip root is the fixed 'archive'): byte-deterministic, exactly h2cn_freeze.py's ser()."""
    import torch
    f = io.BytesIO()
    torch.save(obj, f)
    return f.getvalue()


# ----------------------------------------------------------------------------------------------------------------------- fit
def load_rows(path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    if meta.get("schema") != SCHEMA_ROWS:
        _fail(f"{path}: schema {meta.get('schema')!r} != {SCHEMA_ROWS}")
    out = {"meta": meta, "surf": {}}
    for s in SURFS:
        d = {k: z[f"{s}_{k}"] for k in ("X", "Z", "H", "eid", "sha12")}
        d["X"], d["Z"], d["H"] = (np.ascontiguousarray(d[k], np.float64) for k in ("X", "Z", "H"))
        d["eid"] = np.asarray([str(e) for e in d["eid"]])
        n = len(d["H"])
        if d["X"].shape != (n, D_X) or d["Z"].shape != (n, D_Z) or d["H"].shape[1] != len(RECIPE_REFCV8["slots"][s]) or len(d["eid"]) != n:
            _fail(f"{path}: surface {s} shapes X{d['X'].shape} Z{d['Z'].shape} H{d['H'].shape} eid{d['eid'].shape} do not match (n,{D_X}) (n,{D_Z}) (n,{len(RECIPE_REFCV8['slots'][s])})")
        if not (np.isfinite(d["X"]).all() and np.isfinite(d["Z"]).all() and np.isfinite(d["H"]).all()):
            _fail(f"{path}: surface {s} has non-finite rows")
        out["surf"][s] = d
    return out


def fit_surfaces(rows: dict, r8=None) -> dict:
    """refcv8's h2n_fit once per surface, seed 0; the net and standardisation stats are taken out of its closure exactly as h2cn_freeze.py does."""
    r8 = r8 or R8.get()
    rec = recipe_of(r8)
    if rec != RECIPE_REFCV8:
        _fail(f"the recipe constants in refcv8's code are not refcv8's: {rec} != {RECIPE_REFCV8}")
    fits = {}
    for s in SURFS:
        d = rows["surf"][s]
        t0 = time.time()
        pn, info = r8.F.h2n_fit(d["X"], d["Z"], d["H"], d["eid"], 0)
        net, st = r8.C.net_and_stats_of(pn)
        pred = pn(d["X"], d["Z"])
        fits[s] = {"net": net, "st": st, "info": info, "n_fresh": int(len(d["H"])), "n_fresh_episodes": int(len(np.unique(d["eid"]))),
                   "n_fresh_clips": int(len(np.unique(d["sha12"]))), "_pred": pred, "wall_s": round(time.time() - t0, 1)}
        fits[s]["train_R2"] = [float(x) for x in np.atleast_1d(r8.F.r2(pred, d["H"]))]
    return fits


def payload_of(fits: dict, provenance: dict, r8=None) -> dict:
    r8 = r8 or R8.get()
    return r8.C.stage_payload({s: {k: v for k, v in d.items() if not k.startswith("_")} for s, d in fits.items()}, provenance)


def code_sha(r8=None) -> dict:
    r8 = r8 or R8.get()
    return {"l1_fit_score.py": sha256_file(r8.F.__file__), "ship_r8_sub_common.py": sha256_file(r8.C.__file__), "ship_r8_sub_forward.py": sha256_file(r8.FW.__file__),
            "r9e3_h2cn9.py": sha256_file(__file__)}


def stage_from_blob(blob: dict) -> tuple:
    """(fits, provenance) rebuilt from a loaded stage file, in the shape stage_payload() takes: used by the byte-parity check on refcv8's own frozen stage."""
    r8 = R8.get()
    fits = {}
    for s, d in blob["surfaces"].items():
        net = r8.C.make_net(d["d_in"], d["d_out"])
        net.load_state_dict(d["state_dict"], strict=True)
        fits[s] = {"net": net, "st": {k: d["st"][k].numpy().astype(np.float64) for k in ("xmu", "xsd", "zmu", "zsd")},
                   "info": {"wd": d["wd"], "epochs": d["epochs"], "cv_l1_sum": d["cv_l1_sum"], "n_params": d["n_params"]},
                   "n_fresh": d["n_fresh_rows"], "n_fresh_episodes": d["n_fresh_episodes"], "n_fresh_clips": d["n_fresh_clips"]}
    return fits, blob["provenance"]


def cmd_fit(a) -> int:
    r8 = R8.get()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(a.rows)
    meta = rows["meta"]
    dj = meta.get("disjointness")
    if not a.allow_no_disjointness and not (isinstance(dj, dict) and dj.get("PASS") is True and dj.get("mutation_red") is True):
        _fail("fit_rows.npz carries no PASSING fresh-clip disjointness record (with its mutation arm RED); the rows step writes it (--allow-no-disjointness is for synthetic tests only)")
    if meta.get("clock") not in ("corrected", "unshifted", "synthetic"):
        _fail(f"fit_rows.npz meta.clock {meta.get('clock')!r}: the pose clock of the rows must be recorded (corrected | unshifted)")
    if meta.get("clock") == "unshifted" and not a.allow_unshifted:
        _fail("the rows are on the UNSHIFTED pose clock; E3 reads the CORRECTED one (H-R9-W5-FLOORCLOCK-1). A stage fitted on one clock and applied on the other is not H2cn9")
    fits = fit_surfaces(rows, r8)
    prov = {"recipe": "H2cn9 = refcv8 h2cn_freeze recipe (l1_fit_score.h2n_fit, seed 0)", "recipe_constants": recipe_of(r8), "code_sha256": code_sha(r8),
            "parent_stage_sha256": R8_STAGE_SHA256, "rows_sha256": sha256_file(a.rows), "rows_meta": meta, "fit_seed": 0, "torch": str(__import__("torch").__version__)}
    payload = payload_of(fits, prov, r8)
    b1 = serialise(payload)
    k_det = bool(b1 == serialise(payload) == serialise(payload_of(fits, prov, r8)))
    (out / CAND_NAME).write_bytes(b1)
    info = {s: {**{k: v for k, v in fits[s]["info"].items()}, "wall_s": fits[s]["wall_s"], "n_fresh_rows": fits[s]["n_fresh"], "n_fresh_episodes": fits[s]["n_fresh_episodes"],
                "n_fresh_clips": fits[s]["n_fresh_clips"], "train_R2": fits[s]["train_R2"]} for s in SURFS}
    doc = {"tool": "r9e3_h2cn9.py fit", "candidate": str(out / CAND_NAME), "candidate_sha256": sha256_bytes(b1), "K-DETERM": k_det, "fits": info, "provenance": prov}
    (out / CAND_INFO).write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"[h2cn9] fit done: candidate sha256 {sha256_bytes(b1)} K-DETERM={k_det}  " + " ".join(f"{s}: wd={info[s]['wd']} ep={info[s]['epochs']} cv={info[s]['cv_l1_sum']!r}" for s in SURFS), flush=True)
    return 0 if k_det else 4


def cmd_freeze(a) -> int:
    """Promote the candidate: reload-from-file bit-equality on the fit rows, determinism, WRITTEN ONCE, then the registration file (sha256 + epoch)."""
    r8 = R8.get()
    out = Path(a.out_dir)
    cand = out / CAND_NAME
    stage, shaf, regf = out / STAGE_NAME, out / SHA_NAME, out / REG_NAME
    for p in (stage, shaf, regf):
        if p.exists():
            _fail(f"{p} already exists (a frozen stage is written ONCE; move it aside deliberately to re-freeze)")
    if not cand.is_file():
        _fail(f"no candidate at {cand}; run `fit` first")
    ci = json.loads((out / CAND_INFO).read_text(encoding="utf-8"))
    if sha256_file(cand) != ci["candidate_sha256"] or not ci.get("K-DETERM"):
        _fail("the candidate does not match its fit record (or the fit's determinism control failed)")
    rows = load_rows(a.rows)
    if sha256_file(a.rows) != ci["provenance"]["rows_sha256"]:
        _fail("--rows is not the file the candidate was fitted on (sha256 differs)")
    preds, blob, _sha = r8.C.load_stage(cand)
    k_reload = {}
    for s in SURFS:
        d = rows["surf"][s]
        p_file = preds[s](d["X"], d["Z"])
        # the closure's own predictions: rebuild the fit's net from the file and compare to a SECOND independent reload (bit-for-bit across two loads)
        preds2, _b2, _s2 = r8.C.load_stage(cand)
        p2 = preds2[s](d["X"], d["Z"])
        k_reload[s] = {"bit_equal_two_loads": bool(p_file.tobytes() == p2.tobytes()), "finite": bool(np.isfinite(p_file).all()), "rows": int(len(p_file)), "d_out": int(p_file.shape[1])}
    # the fit rows' predictions must also equal the fit's closure predictions recorded as train_R2 within the file's own numbers: R2 is recomputed from the file
    for s in SURFS:
        d = rows["surf"][s]
        r2 = [float(x) for x in np.atleast_1d(r8.F.r2(preds[s](d["X"], d["Z"]), d["H"]))]
        k_reload[s]["train_R2_from_file"] = r2
        k_reload[s]["train_R2_equals_fit"] = bool(r2 == ci["fits"][s]["train_R2"])
    ok = all(v["bit_equal_two_loads"] and v["finite"] and v["train_R2_equals_fit"] for v in k_reload.values())
    if not ok:
        info = {"controls": {"K-RELOAD": k_reload, "ALL_PASS": False}}
        (out / "H2CN9_FREEZE_WITHHELD.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        _fail("a freeze control failed -> H2CN9_FREEZE_WITHHELD.json (no stage was written)")
    data = cand.read_bytes()
    stage.write_bytes(data)
    sha = sha256_file(stage)
    if sha != ci["candidate_sha256"] or len(sha) != 64:
        stage.unlink()
        _fail("the frozen file does not hash to the candidate")
    shaf.write_text(f"{sha}  {STAGE_NAME}\n", encoding="utf-8")
    regf.write_text(f"{sha}  {STAGE_NAME}  REGISTERED {time.strftime('%FT%T%z')} epoch {time.time():.3f}\n", encoding="utf-8")
    info = {"tool": "r9e3_h2cn9.py freeze", "stage_file": {"path": str(stage), "sha256": sha, "bytes": stage.stat().st_size}, "registration_file": str(regf),
            "controls": {"K-RELOAD": k_reload, "K-DETERM": ci["K-DETERM"], "ALL_PASS": True}, "fit": ci["fits"], "provenance": ci["provenance"],
            "rule": "the sha256 is REGISTERED (and committed by the MM) BEFORE any eval139 output of the staged arm exists: `apply` refuses without the registration file"}
    (out / INFO_NAME).write_text(json.dumps(info, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"[h2cn9] FROZEN {stage} sha256 {sha}  registration {regf}", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- apply
def read_registered_sha(path) -> str:
    p = Path(path)
    if not p.is_file():
        _fail(f"no registration file at {p}: the frozen stage's sha256 must be REGISTERED before any eval139 output of the staged arm")
    toks = p.read_text(encoding="utf-8").split()
    s = toks[0].lower() if toks else ""
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        _fail(f"{p}: no 64-hex sha256 in the registration file")
    return s


def apply_stage(preds: dict, X, Z, prior8, plan8, r8=None) -> dict:
    """The deployed H2CN_DEPLOY8 position rule on arrays: s8 = refcv8's h2cn_progress(AL, prior8, f_S2, f_S6) (running max included);
    positions = RT.eval_polyline(RT.polyline_geometry(plan8), s8) -- the plan's own path, re-timed."""
    r8 = r8 or R8.get()
    prior8, plan8 = np.asarray(prior8), np.asarray(plan8)
    f2, f6 = preds["S2"](X, Z), preds["S6"](X, Z)
    s8, changed = r8.FW.h2cn_progress(r8.F.AL, prior8, f2, f6)
    geo = r8.F.RT.polyline_geometry(plan8)
    p64 = r8.F.RT.eval_polyline(geo, s8)
    return {"s8": s8, "pos64": p64, "pos": p64.astype(plan8.dtype), "running_max_changed": changed}


def load_apply_inputs(path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    if meta.get("schema") != SCHEMA_APPLY:
        _fail(f"{path}: schema {meta.get('schema')!r} != {SCHEMA_APPLY}")
    d = {k: z[k] for k in ("clip_id", "ws", "X", "Z", "prior8", "plan8")}
    n = len(d["ws"])
    if d["X"].shape != (n, D_X) or d["Z"].shape != (n, D_Z) or d["prior8"].shape != (n, 8, 2) or d["plan8"].shape != (n, 8, 2):
        _fail(f"{path}: shapes X{d['X'].shape} Z{d['Z'].shape} prior8{d['prior8'].shape} plan8{d['plan8'].shape} for n={n}")
    d["X"], d["Z"] = np.ascontiguousarray(d["X"], np.float64), np.ascontiguousarray(d["Z"], np.float64)
    d["meta"] = meta
    return d


def write_staged_dump(res: dict, inp: dict, like_dump, out_dir, seed: int, expect_n: int | None = None) -> dict:
    """A battery-format dump (r9e3_floor.write_dump's layout): windows / g / v0 from ``like_dump`` (the arm's own corrected-clock E3 dump), os := the staged S2 slots 0-3.
    Every like-dump window must have a staged row and vice versa (REFUSED, nothing narrowed)."""
    like = Path(like_dump)
    man = json.loads((like / "manifest.json").read_text(encoding="utf-8"))
    row = {(str(c), int(w)): i for i, (c, w) in enumerate(zip(inp["clip_id"].tolist(), inp["ws"].tolist()))}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    used, n_like, eps = set(), 0, []
    for e in man["episodes"]:
        fi = int(e["file_index"])
        z = np.load(like / f"ep{fi:03d}.npz")
        ws = np.asarray(z["ws"]).reshape(-1)
        ix = []
        for w in ws:
            k = (str(e["clip_id"]), int(w))
            if k not in row:
                _fail(f"the staged rows have no window {k[0][:8]}.../{k[1]} that the like-dump holds")
            ix.append(row[k])
            used.add(k)
        n_like += len(ws)
        ix = np.asarray(ix, np.int64)
        pos = res["pos"][ix][:, :N_SLOTS_S2, :2].astype(np.float32)
        g = np.asarray(z["g"], np.float32)[..., :2]
        if pos.shape != g.shape:
            _fail(f"episode {str(e['clip_id'])[:8]}...: staged positions {pos.shape} vs the dump's g {g.shape}")
        np.savez_compressed(out / f"ep{fi:03d}.npz", g=g, os=pos, ws=ws.astype(np.int64),
                            v0=(np.asarray(z["v0"], np.float32).reshape(-1) if "v0" in z.files else np.zeros(len(ws), np.float32)),
                            eid=(np.asarray(z["eid"]) if "eid" in z.files else np.array([fi])), clip_index=(np.asarray(z["clip_index"]) if "clip_index" in z.files else np.array([fi])))
        eps.append(e)
    if len(used) != len(row):
        _fail(f"the staged rows hold {len(row)} windows, the like-dump {len(used)} of them (REFUSED, nothing is narrowed)")
    if expect_n is not None and n_like != expect_n:
        _fail(f"the like-dump holds {n_like} windows, expected {expect_n}")
    doc = {"tool": "r9e3_h2cn9.py apply", "schema": "r9e3-h2cn9-dump-v1", "inference_seed": int(seed), "grid": man["grid"], "episodes": eps,
           "arms": {"os": "refcv9 + H2cn9 (frozen post-hoc progress stage re-timing the arm's own plan path); S2 slots 0-3 of the 8-slot staged plan"},
           "like_dump": str(like), "n_windows": n_like}
    (out / "manifest.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def cmd_apply(a) -> int:
    r8 = R8.get()
    reg = read_registered_sha(a.registered)
    stage = Path(a.stage)
    preds, _blob, got = r8.C.load_stage(stage, reg)                    # REFUSES unless sha256(file) == registered
    if os.path.getmtime(a.registered) > time.time():
        _fail("registration file is dated in the future")
    inp = load_apply_inputs(a.inputs)
    res = apply_stage(preds, inp["X"], inp["Z"], inp["prior8"], inp["plan8"], r8)
    out_root = Path(a.out_root)
    gate = {"registered_sha256": reg, "registration_file": str(a.registered), "registration_mtime_epoch": os.path.getmtime(a.registered), "stage_file": str(stage),
            "stage_sha256": got, "inputs_sha256": sha256_file(a.inputs), "passed_epoch": time.time()}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "REGISTRATION_GATE_H2CN9.json").write_text(json.dumps(gate, indent=1) + "\n", encoding="utf-8")
    docs = [write_staged_dump(res, inp, a.like_dump_s0 if s == 0 else a.like_dump_s1, out_root / f"s{s}", s, a.expect_n) for s in a.seeds if (a.like_dump_s0 if s == 0 else a.like_dump_s1)]
    print(f"[h2cn9] staged dumps written for seeds {[d['inference_seed'] for d in docs]} under {out_root} (stage sha256 {got}); running-max changed {int(res['running_max_changed'].sum())}/{len(res['s8'])} windows", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------------------------------- data loaders (refcv8's loaders; need Thor-rolled trees)
def cmd_rows(a) -> int:
    """fit rows from a FRESH-clip tree + z_tac bank: exactly h2cn_freeze.py's lines (load_fresh -> join on (clip, ws) -> H = arc(G) - arc(HP)).  NOT run on real data in this hold."""
    r8 = R8.get()
    C, F = r8.C, r8.F
    import l1c_fit_score as L
    import retime_trainfit_r8 as TF
    RT = L.RT
    tools = RT.tools_load()
    TF.TRAIN_ROOT, TF.TRAIN_TREE = a.tree_root, a.tree
    _cp, CR2 = TF._patch_archive(TF.TRAIN_ROOT)
    ftr = {}
    trs = {s: L.load_fresh(tools, CR2, TF, s, ftr) for s in SURFS}
    bank = F.load_bank(Path(a.bank))
    disj = C.fresh_disjointness({s: np.unique(trs[s]["sha12"]) for s in trs})
    disj_mut = C.fresh_disjointness(None, inject_eval_clip=True)
    dj = {"PASS": bool(disj["PASS"]), "mutation_red": bool(not disj_mut["PASS"]), "record": disj}
    if not (dj["PASS"] and dj["mutation_red"]):
        _fail("fresh-clip disjointness failed (or its mutation arm did not read RED): no rows written")
    arrs = {}
    for s in SURFS:
        tr = trs[s]
        Z, _j = F.join(bank, tr["clip"], tr["ws"])
        arrs.update({f"{s}_X": tr["X"], f"{s}_Z": Z, f"{s}_H": F.AL.arc(tr["G"]) - F.AL.arc(tr["HP"]), f"{s}_eid": tr["eid"], f"{s}_sha12": tr["sha12"]})
    meta = {"schema": SCHEMA_ROWS, "clock": a.clock, "tree": f"{a.tree_root}/{a.tree}", "bank": str(a.bank), "bank_sha256": sha256_file(a.bank), "disjointness": dj}
    np.savez_compressed(a.out, meta_json=np.asarray(json.dumps(meta, default=str)), **arrs)
    print(f"[h2cn9] rows written {a.out} ({ {s: len(arrs[f'{s}_H']) for s in SURFS} })", flush=True)
    return 0


def cmd_gather(a) -> int:
    """apply inputs from the E3 eval139 tree + the identity-camera z_tac bank: forward.py's own lines (prepare_seed -> surface_inputs -> feats / join).  NOT run on real data here."""
    _fail("gather is specified in H2CN_TRACE.md section 6 and is built against the real E3 tree at read time (it needs the Thor-rolled E3_R9_pf tree); not implemented in this hold", rc=5)
    return 5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("rows")
    p.add_argument("--tree-root", required=True), p.add_argument("--tree", required=True), p.add_argument("--bank", required=True), p.add_argument("--out", required=True)
    p.add_argument("--clock", choices=("corrected", "unshifted"), required=True)
    p = sp.add_parser("fit")
    p.add_argument("--rows", required=True), p.add_argument("--out-dir", required=True)
    p.add_argument("--allow-no-disjointness", action="store_true"), p.add_argument("--allow-unshifted", action="store_true")
    p = sp.add_parser("freeze")
    p.add_argument("--rows", required=True), p.add_argument("--out-dir", required=True)
    p = sp.add_parser("gather")
    p.add_argument("--out", required=True)
    p = sp.add_parser("apply")
    p.add_argument("--stage", required=True), p.add_argument("--registered", required=True), p.add_argument("--inputs", required=True)
    p.add_argument("--like-dump-s0"), p.add_argument("--like-dump-s1"), p.add_argument("--out-root", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1]), p.add_argument("--expect-n", type=int, default=None)
    a = ap.parse_args(argv)
    return {"rows": cmd_rows, "fit": cmd_fit, "freeze": cmd_freeze, "gather": cmd_gather, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
