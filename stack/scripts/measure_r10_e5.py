#!/usr/bin/env python3
"""measure_r10_e5.py -- E-5 / PI Q8 on a TRAINED checkpoint: how much do the tactical decoder's five SITUATION queries move its
LAT/LON ACTION queries?  (SPEC_REFCV10_S3 sec. 5 Q8; WP17.)  A MEASUREMENT for the PI, never a gate.

    python measure_r10_e5.py --config <run config.json> --ckpt <EMA ckpt> --out <json> [--n-windows 64] [--batch 8] [--seed 0]
                             [--device cuda|cpu] [--split val] [--allow-raw]

It builds the model EXACTLY as the eval harness does (`refcv7_loader.build_model` = `_build_model`: the trainer's own pin, strict load,
G-DVB), draws the SAME fixed windows the trainer's in-run eval scores (`refcv7_loader.inrun_eval_perm`: randperm, Generator seed 12345,
over the eval dataset `build_eval_dataset` builds), runs ONE deterministic forward per batch mirroring the trainer's
(`compute_losses_v3`, stopped at the model output as `launch_gate._forward_out` does), and calls
`refc_v3.measure_tac_situation_mixing` (NOT modified).  That function reports the MAX |delta| only; the MEAN |delta| is computed here
from the outputs of the very forwards it ran (captured by the run_forward wrapper) and the max is cross-checked against the one it
reports (a tripwire: if the two disagree the capture order is wrong and the run REFUSES).

WEIGHTS: the checkpoint file is used as given and its `kind` is recorded.  Use the EMA file (`ckpt_ema_<step>.pt`, or a run's
`model_ema.pt` for a `ckpt.pt` + `model_ema.pt` pair; both are `kind: ema_model_only`).  A raw `ckpt.pt` is REFUSED unless `--allow-raw`.

Refusals (non-zero exit, a `ZZE5-REFUSE_<why>` line): NO_SITUATION_QUERIES, WINDOW_COUNT, BATCH_TOO_SMALL (a swap needs >= 2 rows),
NONFINITE, HOOKS_INERT (the self-attention hooks did not fire on the forward the runner uses), CAPTURE_MISMATCH, NOT_EMA, BAD_ARG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

SCHEMA = "r10-e5-v1"
HERE = Path(__file__).resolve().parent
STACK = HERE.parent
if str(STACK) not in sys.path:
    sys.path.insert(0, str(STACK))

KEYS = ("tacv6_lat_logits", "tacv6_lon_logits", "r8_logp_lat3", "r8_logp_lon6", "traj")


class E5Refuse(Exception):
    """A loud refusal; `why` is the `ZZE5-REFUSE_<why>` suffix."""

    def __init__(self, why: str, detail: str = ""):
        super().__init__(f"ZZE5-REFUSE_{why} {detail}".strip())
        self.why, self.detail = why, detail


# ====================================================================================================== the measurement core
def _finite(t) -> bool:
    import torch
    return bool(torch.isfinite(t.float()).all())


def measure_e5(model, forwards, kinds=("swap", "zero")) -> dict:
    """`forwards`: a list of zero-arg callables, each ONE deterministic forward of `model` returning the output dict (one per batch).
    -> the aggregated report (max and mean over every batch).  Pure measurement: no parameter changes, hooks removed by the callee."""
    import torch
    from tanitad.refs import refc_v3 as v3
    dec = getattr(model, "tac_decoder_v6", None)
    if dec is None or not list(v3.tac_situation_query_index(dec)):
        raise E5Refuse("NO_SITUATION_QUERIES", "the model has no behaviour decoder with situation queries")
    kinds = tuple(kinds)
    acc: dict = {"attn": None, "iv": {k: {"keys": {}, "flips": 0, "rows": 0} for k in kinds}, "rows": 0}
    meta = None
    for bi, fwd in enumerate(forwards):
        calls: list[dict] = []

        def run(fwd=fwd, calls=calls):
            out = fwd()
            calls.append({k: out[k].detach().cpu().clone() for k in KEYS + ("sel_idx",) if k in out})
            return out
        rep = v3.measure_tac_situation_mixing(model, run, kinds=kinds)
        if len(rep["attn_mass"]) != int(rep["n_layers"]):
            raise E5Refuse("HOOKS_INERT", f"batch {bi}: {len(rep['attn_mass'])} attention reads for {rep['n_layers']} layers -- "
                           "the self-attention hooks did not fire on this forward")
        if len(calls) != 2 + len(kinds):
            raise E5Refuse("CAPTURE_MISMATCH", f"batch {bi}: {len(calls)} forwards captured, expected {2 + len(kinds)}")
        base = calls[1]
        for c in calls:
            for k in KEYS:
                if k in c and not _finite(c[k]):
                    raise E5Refuse("NONFINITE", f"batch {bi}: non-finite {k}")
        n_rows = int(base["sel_idx"].shape[0])
        if n_rows < 2:
            raise E5Refuse("BATCH_TOO_SMALL", f"batch {bi} has {n_rows} row(s): a swap needs another window")
        if meta is None:
            meta = {x: rep[x] for x in ("situation_queries", "action_queries", "tokens", "n_layers", "_reads")}
            acc["attn"] = [{"sum": 0.0, "max": 0.0, "uniform_share": a["uniform_share"]} for a in rep["attn_mass"]]
        acc["rows"] += n_rows
        for li, a in enumerate(rep["attn_mass"]):
            acc["attn"][li]["sum"] += a["mean"] * n_rows
            acc["attn"][li]["max"] = max(acc["attn"][li]["max"], a["max"])
        for ki, kind in enumerate(kinds):
            pert, d, slot = calls[2 + ki], rep["interventions"][kind], acc["iv"][kind]
            slot["flips"] += int(d["sel_idx_rows_changed"])
            slot["rows"] += int(d["n_rows"])
            for k in KEYS:
                if k not in base or k not in pert:
                    slot["keys"].setdefault(k, {"absent": f"not in the model output ({'base' if k not in base else 'perturbed'} forward)"})
                    continue
                diff = (pert[k].float() - base[k].float()).abs()
                mx = float(diff.max())
                if mx != d[k]:     # tripwire: the capture order is the measure function's call order
                    raise E5Refuse("CAPTURE_MISMATCH", f"batch {bi} {kind} {k}: recomputed max {mx!r} != reported {d[k]!r}")
                s = slot["keys"].setdefault(k, {"max": 0.0, "sum": 0.0, "n": 0})
                s["max"] = max(s["max"], mx)
                s["sum"] += float(diff.double().sum())
                s["n"] += int(diff.numel())
    if meta is None:
        raise E5Refuse("WINDOW_COUNT", "no batches")
    out = dict(meta)
    out["n_rows"] = acc["rows"]
    out["attn_mass"] = [{"mean": a["sum"] / acc["rows"], "max": a["max"], "uniform_share": a["uniform_share"]} for a in acc["attn"]]
    out["interventions"] = {}
    for kind, slot in acc["iv"].items():
        d = {}
        for k in KEYS:
            s = slot["keys"].get(k)
            d[k] = {"absent": "never produced"} if s is None else (s if "absent" in s else {"max": s["max"], "mean": s["sum"] / s["n"]})
        d["sel_idx_rows_changed"] = slot["flips"]
        d["n_rows"] = slot["rows"]
        d["sel_idx_flip_frac"] = slot["flips"] / float(slot["rows"])
        out["interventions"][kind] = d
    for kind, d in out["interventions"].items():
        for k in KEYS:
            if "max" in d[k] and not (math.isfinite(d[k]["max"]) and math.isfinite(d[k]["mean"])):
                raise E5Refuse("NONFINITE", f"{kind} {k}")
    return out


def zero_control_ok(rep: dict) -> bool:
    """The cut's check: every attention mass and every delta EXACTLY 0.0, no sel flip."""
    if any(a["mean"] != 0.0 or a["max"] != 0.0 for a in rep["attn_mass"]):
        return False
    for d in rep["interventions"].values():
        if d["sel_idx_rows_changed"] != 0:
            return False
        for k in KEYS:
            if "max" in d[k] and (d[k]["max"] != 0.0 or d[k]["mean"] != 0.0):
                return False
    return True


# ====================================================================================================== the real-data side
def _md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def _tree_commit() -> str:
    for d in (STACK.parent, STACK.parent.parent):
        p = d / "TREE_COMMIT.txt"
        if p.is_file():
            return p.read_text(encoding="utf-8").split()[0]
    return "UNKNOWN"


class _Captured(Exception):
    def __init__(self, out):
        self.out = out


def make_forward(T, model, batch, args, seed: int, device: str):
    """ONE deterministic forward as the trainer prepares it (`compute_losses_v3`), stopped at the model's output by a hook
    (`launch_gate._forward_out`, same construction), under a forked RNG so every call draws the same numbers."""
    import torch

    def hook(_m, _i, out):
        raise _Captured(out)

    def run():
        devs = [torch.cuda.current_device()] if str(device).startswith("cuda") and torch.cuda.is_available() else []
        h = model.register_forward_hook(hook)
        try:
            with torch.random.fork_rng(devices=devs), torch.no_grad():
                torch.manual_seed(seed)
                try:
                    T.compute_losses_v3(model, batch, device, mode=getattr(args, "mode", "diffusion"))
                except _Captured as fc:
                    return fc.out
        finally:
            h.remove()
        raise E5Refuse("HOOKS_INERT", "the model forward never fired")
    return run


def run_real(a) -> dict:
    import torch
    from tanitad.eval import refcv7_loader as L
    t0 = time.time()
    L.bootstrap()
    T = L.trainer()
    config = L.load_config(a.config)
    ck_head = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ck_kind = str(ck_head.get("kind", "full_checkpoint (raw weights)")) if isinstance(ck_head, dict) else "unknown"
    del ck_head
    is_ema = "ema_model_only" in ck_kind
    if not is_ema and not a.allow_raw:
        raise E5Refuse("NOT_EMA", f"{a.ckpt} is {ck_kind!r}; pass the EMA file (ckpt_ema_<step>.pt / model_ema.pt) or --allow-raw")
    model, cfg, args, mrec = L.build_model(config, a.ckpt, a.device)
    model.eval()
    if getattr(model, "tac_decoder_v6", None) is None:
        raise E5Refuse("NO_SITUATION_QUERIES", "this build has no tac_decoder_v6")
    e_ds, e_eps, drec = L.build_eval_dataset(model, cfg, args, config, with_perception_targets=False)
    if bool(getattr(args, "r9_hist_supervise_geom", False)) and (drec or {}).get("hist_geom") is None:
        T._bw.attach_dataset(e_ds, model, args)          # launch_gate.full_eval_hist_geom_attach, same call
    perm = L.inrun_eval_perm(e_ds, 1, a.n_windows)
    if len(perm) != a.n_windows:
        raise E5Refuse("WINDOW_COUNT", f"drew {len(perm)} windows, wanted {a.n_windows} (eval set has {len(e_ds)})")
    chunks = [perm[i:i + a.batch] for i in range(0, len(perm), a.batch)]
    forwards, ep_ids = [], []
    for ch in chunks:
        if len(ch) < 2:
            raise E5Refuse("BATCH_TOO_SMALL", f"n-windows {a.n_windows} with batch {a.batch} leaves a 1-row batch")
        batch = torch.utils.data.default_collate([e_ds[i] for i in ch])
        eps = [int(e_eps[e_ds.index[i][0]].episode_id) for i in ch]
        ep_ids += eps
        if getattr(model, "_perception", None) is not None:
            batch["map_ep"] = torch.tensor(eps, dtype=torch.long)
        forwards.append(make_forward(T, model, batch, args, a.seed, a.device))
    rep = measure_e5(model, forwards)
    if rep["n_rows"] != a.n_windows:
        raise E5Refuse("WINDOW_COUNT", f"measured {rep['n_rows']} rows, wanted {a.n_windows}")
    pairs = [[int(e_ds.index[i][0]), int(e_ds.index[i][1])] for i in perm]
    return {"schema": SCHEMA, "measurement": rep,
            "windows": {"n": len(perm), "split": a.split, "dataset_indices": [int(i) for i in perm],
                        "episode_ids": ep_ids, "index_sha256": hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
                        "rule": "refcv7_loader.inrun_eval_perm (randperm, Generator seed 12345) first n; the trainer's in-run eval window rule"},
            "provenance": {"config_md5": _md5(a.config), "ckpt_md5": _md5(a.ckpt), "ckpt_path_basename": Path(a.ckpt).name,
                           "weights": {"kind": ck_kind, "ema": is_ema, "step": (mrec.get("state_dict") or {}).get("step")},
                           "tools_tree_commit": _tree_commit(), "argv": sys.argv[1:], "device": a.device, "seed": a.seed,
                           "batch": a.batch, "n_windows": a.n_windows, "wall_s": round(time.time() - t0, 1),
                           "model_build": {"mode": mrec.get("mode"), "n_episodes": drec.get("n_episodes"), "n_windows_eval_set": drec.get("n_windows")}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-windows", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-raw", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.split != "val":
            raise E5Refuse("BAD_ARG", f"--split {a.split!r}: only the trainer's val windows are defined")
        if a.n_windows < 2 or a.batch < 2:
            raise E5Refuse("BAD_ARG", "n-windows and batch must be >= 2")
        res = run_real(a)
    except E5Refuse as e:
        print(str(e), flush=True)
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
    print(f"[e5] wrote {a.out} ({res['measurement']['n_rows']} windows, {res['provenance']['wall_s']} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
