#!/usr/bin/env python3
"""R10-RL stage 0: the TRAINING-FREE probe (WP1).  Does reinforcement learning on the plan generator have anything to learn from?

    python r10rl_probe.py --bridge-code <refcv8-navsim code dir> --ckpt C --config J --inputs I --bank1 B --bank1-kind navtest \
        --logs-root L --road-plane R --metric-cache M --tokens-file T --arm R8_LEGAL --mode sample --chains on --out OUT \
        --go-file <MM go file> [--human-knots H] [--hold-file RL_HOLD_LOGS.txt] [--device cuda --gpu-lock-token TOK]

WHAT IT MEASURES (card sec. 3; the numbers are computed by `r10rl_probe_read.py`, this script only DUMPS the raw material):
  P0  parity   zero exploration reproduces the model's own 149-candidate fan bit for bit on the first `--parity-n` tokens
               (`ddv2_refcv10.parity_report`; any non-ok row aborts the run: a build defect is not a reading);
  R1/R2        per token, for each of the three doses: 20 candidates (top 16 by the rank key + 4 random) x G=4 exploration chains
               plus 16 chains of the PICKED candidate, every chain's plan scored by the NAVSIM v1.1 labeller (`refcv10_labeller`);
  L1           the pick's frozen features (the emitting-pass query at the pick, the plan, 4 rank-key gaps) and the labels of the pick
               plus its 8 small moves -- the raw material of the direction probe.  Pool mode (`--mode pool --chains off`) dumps only this.

WHICH LOADER (design sec. 9 / the A1X-C navtrain-sample roll): the model and the scene input path are the BRIDGE'S, called unchanged --
  `refcv8_bridge.load_refcv8`   FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/refcv8_bridge.py:245
  `refcv8_bridge.run_model8`    same file :335 (the forward; the probe taps `model.forward` and captures the sampler inputs around it)
  the per-scene input recipe    run_bridge8.py:154-239 (banks, `declare8`, `nav_input8`, `speed_input8`, `ego_history_poses`,
                                `slot_sources8`, `pack_rows`, `hires_lift_for_rig`, `scene_seed`) -- mirrored in `BridgeSource.scene`;
  the roll that uses them on Thor   incoming/2026-12-13-thor-sample-reads/thor/roll_scr.sh -> scrrw/fan_dump_scr.py (same imports).
Nothing here is verified on Thor (no GPU, no NAVSIM on the dev box): see RUNBOOK_STAGE0.md "UNVERIFIED".

WRITES INCREMENTALLY AND RESUMES: `<out>/part_<arm>_NNNN.npz` every `--part-every` tokens (atomic), `parity.jsonl`, `meta.json`; a restart skips
every token already in a part.  Needs only numpy + torch (Thor has no scipy / pytest).
THE GO FILE: a live run refuses (exit 10) unless `--go-file` exists and is non-empty.  NO script of this kit writes it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), ):                      # <repo>/stack
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from tanitad.rl import ddv2_refcv10 as V  # noqa: E402

G_SAMPLES = 4
N_PICK_CHAINS = 16
N_CAND = 20
N_MOVES = len(V.MOVES)
N_MOVE_BLOCK = 1 + N_MOVES                                  # the pick + its 8 moves
N_PER_DOSE = N_CAND * G_SAMPLES + N_PICK_CHAINS             # 96
SCHEMA = "r10rl-probe/1"


# ------------------------------------------------------------------------------------------------ pure helpers
def tok_hash(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def plan_layout(chains: bool, n_doses: int) -> dict:
    """Index map of the plans scored for ONE token (all in one labeller call so `n_cand` is constant).
    [0]=pick, [1..8]=its moves, then 20 deployed candidate plans, 1 human plan, then per dose 80 + 16 chain plans."""
    lay = {"moves": (0, N_MOVE_BLOCK), "cand": (N_MOVE_BLOCK, N_MOVE_BLOCK + N_CAND)}
    n = N_MOVE_BLOCK
    if chains:
        lay["cand"] = (n, n + N_CAND)
        n += N_CAND
        lay["human"] = (n, n + 1)
        n += 1
        for d in range(n_doses):
            lay[f"dose{d}"] = (n, n + N_PER_DOSE)
            n += N_PER_DOSE
    lay["n"] = n
    return lay


def chain_cols(cand: np.ndarray, pick: int) -> np.ndarray:
    """[96] column indices into the full candidate set: each of the 20 candidates G times (candidate-major), then the pick 16 times."""
    return np.concatenate([np.repeat(cand, G_SAMPLES), np.full(N_PICK_CHAINS, pick)]).astype(np.int64)


def pick_from(out_row: dict, masked: np.ndarray) -> tuple[int, bool]:
    sel = int(out_row["sel_idx"])
    return sel, int(np.argmax(masked)) == sel


def read_go(path: str) -> bool:
    return bool(path) and os.path.isfile(path) and os.path.getsize(path) > 0


def ask_tokens(have, keep, limit: int = 0) -> list:
    """The asked tokens, sorted.  One that the inputs file does not hold is a refusal, never a silently shorter sample."""
    miss = sorted(t for t in keep if t not in have)
    if miss:
        raise SystemExit(f"ZZREFUSE_tokens_not_in_inputs: {len(miss)} of {len(keep)} asked tokens are not in --inputs")
    toks = sorted(keep)
    return toks[:limit] if limit else toks


def resume_conflict(path: str, rec: dict) -> list:
    """The settings in which an existing meta file differs from this run: parts of two checkpoints (or doses, seeds, modes) must never mix."""
    if not os.path.isfile(path):
        return []
    old = json.load(open(path, encoding="utf-8"))
    return [k for k in ("schema", "arm", "mode", "chains", "doses", "ckpt", "ckpt_bytes", "config", "plans_per_token", "human_knots", "hold_sha256", "full_fan", "family_inputs") if old.get(k) != rec.get(k)]


def index_metric_cache(root: str, want: set | None = None) -> dict:
    """token -> (log_name, path of metric_cache.pkl) from `<root>/<log>/<scenario_type>/<token>/metric_cache.pkl` (the layout
    `refc_v3_train._r10_attach_resolver` globs).  Walks three levels with scandir (the pool root holds ~100k folders)."""
    out = {}
    for lg in os.scandir(root):
        if not lg.is_dir():
            continue
        for st in os.scandir(lg.path):
            if not st.is_dir():
                continue
            for tk in os.scandir(st.path):
                if want is not None and tk.name not in want:
                    continue
                p = os.path.join(tk.path, "metric_cache.pkl")
                if os.path.isfile(p):
                    out[tk.name] = (lg.name, p)
    return out


class PartStore:
    """Resumable npz parts: tokens already on disk are skipped on restart; every write is atomic."""

    def __init__(self, out: str, arm: str, part_every: int = 50):
        self.out, self.arm, self.part_every = out, arm, int(part_every)
        os.makedirs(out, exist_ok=True)
        self.buf: list = []
        self.done = set()
        for p in sorted(glob.glob(os.path.join(out, f"part_{arm}_*.npz"))):
            z = np.load(p, allow_pickle=False)
            self.done.update(str(t) for t in z["token"])
            z.close()

    def add(self, row: dict) -> None:
        self.buf.append(row)
        self.done.add(str(row["token"]))
        if len(self.buf) >= self.part_every:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        k = len(glob.glob(os.path.join(self.out, f"part_{self.arm}_*.npz")))
        path = os.path.join(self.out, f"part_{self.arm}_{k:04d}.npz")
        keys = sorted(self.buf[0])
        for r in self.buf:
            if sorted(r) != keys:
                raise RuntimeError("rows of one part carry different key sets")
        cols = {k2: np.stack([np.asarray(r[k2]) for r in self.buf]) for k2 in keys}
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **cols)
        os.replace(tmp, path)
        self.buf = []


# ------------------------------------------------------------------------------------------------ the model / scene source
class BridgeSource:
    """The real source: the refcv8 NavSim bridge, called unchanged (see the module docstring for file:line)."""

    def __init__(self, a):
        sys.path.insert(0, a.bridge_code)
        import gzip
        import refcv8_bridge as B
        import run_bridge8 as RB8
        self.B, self.RB8, self.a = B, RB8, a
        opener = gzip.open if a.inputs.endswith(".gz") else open
        self.doc = json.load(opener(a.inputs, "rt", encoding="utf-8"))["tokens"]
        self.road_z = float(json.load(open(a.road_plane, encoding="utf-8"))["summary"]["median"])
        if a.arm not in B.ARMS8:
            raise SystemExit(f"unknown arm {a.arm!r}")
        self.spec = B.ARMS8[a.arm]
        keep = set(json.load(open(a.tokens_file, encoding="utf-8"))["tokens"]) if a.tokens_file else set(self.doc)
        self.tokens = ask_tokens(self.doc, keep, a.limit)
        if a.bank1 and a.bank1_kind == "v2ep":                  # A1's own v2ep t0 PNGs read in place (r10rl_inputs.V2epBank); exact for ST arms only
            if self.spec["frames"] != "ST":
                raise SystemExit(f"[r10rl] --bank1-kind v2ep holds the t0 stitch only: arm {a.arm} needs frames={self.spec['frames']!r}, not ST")
            import r10rl_inputs as RI
            self.bank1 = RI.V2epBank(a.bank1, a.v2ep_manifest, a.v2ep_rigs, tokens=self.tokens)
            self.bank1.set_order(self.tokens)
        else:
            self.bank1 = (B.BankNavtest416(a.bank1) if a.bank1_kind == "navtest" else B.Bank416(a.bank1)) if a.bank1 else None
        if a.device.startswith("cuda") and not self._lock_ok():
            raise SystemExit("[r10rl] --device cuda without holding the GPU lock (gpu_lock.held_by)")
        self.model, self.cfg, self.targs, self.rec, self.meta = B.load_refcv8(a.ckpt, a.config, a.device, a.precision)   # refcv8_bridge.py:245
        if a.exact_dedup:
            B.exact_dedup(self.model.core.encoder)
        self.steps = int(self.rec["decoder_steps"])
        self.decoder = self.model.core.decoder
        self.lift_bank = self.model._lift_bank_hires
        self.lift_cache: dict = {}
        self.nav_row = B.r8_nav_row()
        self.blind_grey = int(round(self.bank1.mean_px)) if self.bank1 else 128
        self.s1_rigs = {}
        need = [t for t in self.tokens if self.bank1 is None or t not in self.bank1.prov or not hasattr(self.bank1, "rigs")]
        if need:
            self.s1_rigs = RB8.stage1_rigs(need, self.doc, a.logs_root)
        self.tap = {"out": None}
        orig = self.model.forward

        def tapped(*aa, **kk):
            o = orig(*aa, **kk)
            self.tap["out"] = o
            return o
        self.model.forward = tapped

    def _lock_ok(self) -> bool:
        sys.path.insert(0, self.a.bridge_code)
        import gpu_lock
        return bool(self.a.gpu_lock_token and gpu_lock.held_by(self.a.gpu_lock_token))

    def scene(self, tok: str):
        """run_bridge8.py:222-239 for one stage-1 token."""
        B, a = self.B, self.a
        r = self.doc[tok]
        from run_bridge7 import times_rel_t0
        times = times_rel_t0(r)
        decl = B.declare8(r["ego_statuses"], a.arm)
        nav = B.nav_input8(decl, a.arm)
        vmax = B.speed_input8(None, a.arm)
        hist = B.ego_history_poses(decl, times)
        src = B.slot_sources8(times, self.spec["frames"])
        if self.bank1 is None or tok not in self.bank1.prov:
            raise SystemExit(f"[r10rl] token {tok} has no ORIGINAL frames in --bank1: a stand-in is not a reading")
        fr, rk, _sha = self.bank1.load(tok)
        rig = self.bank1.rigs[rk] if hasattr(self.bank1, "rigs") else self.s1_rigs[tok]
        if rig["rig_key"] not in self.lift_cache:
            self.lift_cache[rig["rig_key"]] = B.hires_lift_for_rig(rig, self.road_z, self.lift_bank)
        g, v, _ = self.lift_cache[rig["rig_key"]]
        rows_u8 = B.pack_rows(fr, src, self.blind_grey if self.spec["frames"] == "BLIND" else None)
        seed = B.scene_seed(self.spec["seed"], tok)
        return rows_u8.numpy(), decl, nav, vmax, hist, g, v, seed

    def forward(self, tok: str):
        """-> (model output dict, SamplerInputsV10, run_model8 result).  The deployed forward, unchanged, with the sampler inputs captured."""
        rows_u8, decl, nav, vmax, hist, g, v, seed = self.scene(tok)
        with V.capture_sampler_inputs(self.decoder) as recs:
            res = self.B.run_model8(self.model, rows_u8, decl, nav, vmax, hist, g, v, self.steps, seed, self.a.device, r8_nav=self.nav_row)
        if len(recs) != 1 or self.tap["out"] is None:
            raise SystemExit(f"[r10rl] {tok}: {len(recs)} sampler captures (must be exactly 1): the binding is unreachable from this caller")
        out, self.tap["out"] = self.tap["out"], None
        return out, recs[0], res


def load_source(a):
    if a.source_factory:                                     # test seam: "module:function" returning an object like BridgeSource
        mod, fn = a.source_factory.split(":")
        return getattr(importlib.import_module(mod), fn)(a)
    return BridgeSource(a)


# ------------------------------------------------------------------------------------------------ one token
def out_row(out: dict) -> dict:
    row = {}
    for k in ("anchor_traj", "sel_idx", "traj", "sel_score_v3", "reach_keep", "ceil_keep", "r8_emit_keep"):
        v = out.get(k)
        if v is None:
            continue
        a = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        row[k] = a[0]
    return row


def propose_token(tok, seed, source, meta, lay, doses, chains, human, parity, full_fan=False) -> tuple:
    """The model half of one (token, inference seed): (row without labels, the plans to score [N, 8, 2]).  Calls the binding: capture happened in
    `source.forward`; the chains here.  Everything the row keeps is copied to numpy, so the next forward cannot change it."""
    dec = source.decoder
    out, rec, res = source.forward(tok)
    row_o = out_row(out)
    if "sel_score_v3" not in row_o:
        raise SystemExit(f"[r10rl] {tok}: the model emitted no sel_score_v3 (TANITAD_R10_EVAL_RANK=blended?)")
    fan0 = row_o["anchor_traj"].astype(np.float32)                           # [149, 8, 2]
    if "traj_f32" in res and not np.array_equal(row_o["traj"], res["traj_f32"]):
        raise SystemExit(f"[r10rl] {tok}: the tapped traj is not the bridge's emitted traj (I3)")
    keep = [row_o.get("reach_keep"), row_o.get("ceil_keep"), row_o.get("r8_emit_keep")]
    masked = V.rank_key_masked(row_o["sel_score_v3"], keep)
    pick, pick_ok = pick_from(row_o, masked)
    if not np.array_equal(fan0[pick], row_o["traj"]):
        raise SystemExit(f"[r10rl] {tok}: anchor_traj[sel_idx] != traj (I4)")
    pr = None
    if parity:
        pr = V.parity_report(dec, rec)                                       # P0: zero exploration, full 149 layout
        if not pr["ok"]:
            raise SystemExit(f"[r10rl] ZZR10RL_PARITY_FAIL {tok}: {pr}")
    rng = np.random.default_rng(tok_hash(tok, "r10rl-cand"))
    cand = V.select_candidates(masked, rng)
    plans = [fan0[pick].astype(np.float64)] + [V.apply_move(fan0[pick], mv) for mv in V.MOVES]
    n_extra = {"subset_zero_max_abs": np.float32(-1.0)}
    if chains:
        plans += [fan0[c].astype(np.float64) for c in cand]
        hp = human.get(tok) if human else None
        plans.append(np.asarray(hp, np.float64) if hp is not None else fan0[pick].astype(np.float64))
        cols = torch.as_tensor(chain_cols(cand, pick))[None].to(rec.bank.device)
        lay_s = V.Layout.subset(cols)
        if parity:
            z0 = V.run_chain(dec, rec, lay_s, None)
            ref = np.stack([fan0[c] for c in chain_cols(cand, pick)])
            n_extra["subset_zero_max_abs"] = np.float32(np.abs(z0.fan[0].float().cpu().numpy() - ref).max())
        gen = torch.Generator().manual_seed(tok_hash(tok, seed, "r10rl-explore"))
        z = V.draw_std_normals(1, N_PER_DOSE, len(V.dd_pairs(dec, rec.steps)), gen).to(rec.bank.device)
        shift = []
        for d, dose in enumerate(doses):
            e = V.offsets_from_std(z, dose, dec.cfg.control_norm)
            ch = V.run_chain(dec, rec, lay_s, e)                              # THE CALL THE REACHABILITY TEST DELETES
            f = ch.fan[0].float().cpu().numpy()
            plans += [f[i].astype(np.float64) for i in range(N_PER_DOSE)]
            shift.append(float(np.abs(f[:, -1] - fan0[chain_cols(cand, pick)][:, -1]).mean()))
        n_extra["chain_end_shift_m"] = np.asarray(shift, np.float32)
    if len(plans) != lay["n"]:
        raise SystemExit(f"[r10rl] {tok}: {len(plans)} plans, layout says {lay['n']}")
    if full_fan:                                                              # --full-fan: EVERY plan of the arm's fan, appended AFTER the layout, in fan order
        plans += [fan0[i].astype(np.float64) for i in range(fan0.shape[0])]
    knots = np.stack(plans)
    q = rec.last_q[0, pick].float().cpu().numpy() if rec.last_q is not None else np.zeros(1, np.float32)
    row = {"token": tok, "seed": np.int64(seed), "pick": np.int64(pick), "pick_matches_masked_argmax": np.bool_(pick_ok),
           "feat_q": q.astype(np.float32), "feat_plan": fan0[pick].reshape(-1).astype(np.float32),
           "feat_gaps": V.rank_key_gaps(masked, pick).astype(np.float32), "log_name": meta["log_name"],
           "lab_moves": None, "cand_idx": cand.astype(np.int64),                                       # filled by `label_row`
           "parity_ok": np.bool_(True if pr is None else pr["ok"]), "parity_checked": np.bool_(pr is not None)}
    if chains:
        row["human_present"] = np.bool_(human is not None and tok in human)
        row.update({k: np.asarray(v) for k, v in n_extra.items()})
    if full_fan:                                                              # the stage-2 reader's columns (r10rl_read.py docstring); fan_terms is filled by `label_row`
        row["fan_terms"] = np.zeros((fan0.shape[0], 5), np.float32)           # placeholder: its shape carries K so `label_row` can refuse a fan that lost a plan
        hp = human.get(tok) if human else None
        row["gt_plan"] = (np.asarray(hp, np.float32).reshape(-1) if hp is not None else np.zeros(2 * fan0.shape[1], np.float32))
        row["human_present"] = np.bool_(hp is not None)
        row["fan_end_xy"] = fan0[:, -1, :].astype(np.float32)               # [K, 2] the fan's end points: the in-run probe's K6 endpoint spread (B3)
        row["sel_idx"] = cand.astype(np.int64)                              # [20] the candidates its rank key selected (16 + 4): `r10rl_inrun_probe.selection_overlap` reads it
    return row, knots


def label_row(row: dict, lab: np.ndarray, ok: float, lay: dict, chains: bool, n_doses: int, full_fan: bool = False) -> dict:
    """The label half: cuts the scores [N, 5] of this token's plans into the row."""
    if ok != 1.0:
        raise SystemExit(f"[r10rl] {row['token']}: the labeller returned no labels (missing metric cache / worker error): refused, not skipped")
    if full_fan:                                                             # the last K rows are the fan, in stage-0 plan order; a lost plan is a refusal
        k = row["fan_terms"].shape[0]
        if lab.shape[0] != lay["n"] + k or not np.isfinite(lab).all():
            raise SystemExit(f"[r10rl] {row['token']}: the labeller returned {lab.shape[0]} score rows for {lay['n']} + {k} plans, or non-finite scores: refused, not skipped")
        row["fan_terms"] = lab[lay["n"]:].astype(np.float32)
    row["lab_moves"] = lab[slice(*lay["moves"])].astype(np.float32)
    if chains:
        row["lab_cand"] = lab[slice(*lay["cand"])].astype(np.float32)
        row["lab_human"] = lab[slice(*lay["human"])][0].astype(np.float32)
        row["lab_chain"] = np.stack([lab[slice(*lay[f"dose{d}"])] for d in range(n_doses)]).astype(np.float32)   # [doses, 96, 5]
    return row


class LabelPipe:
    """Scores `batch` tokens at a time, in ONE background thread, while the main thread proposes the next ones.  The labeller gives one token to one
    worker, so token by token only one of the workers is ever busy (measured 2026-12-13: 3 to 5 s per token of 318 plans).  Rows come back in the
    order they went in; at most one batch is in flight; a label error is raised in the main thread at the next `put` or `drain`."""

    def __init__(self, labeller, batch: int):
        self.labeller, self.batch = labeller, max(int(batch), 1)
        self.open, self.flight = [], None                    # [(row, knots, meta)], (rows, future)
        self.ex = cf.ThreadPoolExecutor(1)

    def _collect(self) -> list:
        if self.flight is None:
            return []
        rows, fut = self.flight
        self.flight = None
        labels, mask, _info = fut.result()
        return list(zip(rows, labels, mask))

    def _send(self) -> None:
        rows, knots, metas = zip(*self.open)
        self.open = []
        self.flight = (rows, self.ex.submit(self.labeller.label, list(metas), np.stack(knots)))

    def put(self, row, knots, meta) -> list:
        self.open.append((row, knots, meta))
        if len(self.open) < self.batch:
            return []
        done = self._collect()
        self._send()
        return done

    def drain(self) -> list:
        done = self._collect()
        if self.open:
            self._send()
            done += self._collect()
        return done

    def close(self) -> None:
        self.ex.shutdown(wait=False, cancel_futures=True)


# ------------------------------------------------------------------------------------------------ driver
def make_labeller(a):
    from tanitad.refs import refcv10_labeller as L
    return L.OnlineLabeller(backend=a.label_backend, workers=a.label_workers, code_dir=a.pdm_code_dir or "", timeout_s=a.label_timeout,
                            python=a.label_python or None, n_cand=0, max_fail_frac=0.0, min_sets_for_fail_check=1)


def parse(argv):
    ap = argparse.ArgumentParser(description="R10-RL stage 0 probe (no training)")
    ap.add_argument("--bridge-code", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--inputs", default="")
    ap.add_argument("--bank1", default="")
    ap.add_argument("--bank1-kind", choices=("v2", "navtest", "v2ep"), default="navtest", help="v2ep: --bank1 is the dir of navtrain-<token>.v2ep.pt (needs --v2ep-manifest)")
    ap.add_argument("--v2ep-manifest", default="", help="MANIFEST_A1.jsonl (token, log_name, rig_key, mean_px, t0_frame_sha16)")
    ap.add_argument("--v2ep-rigs", default="", help="RIGS_A1.json {rig_key: rig record}; without it the rigs are rebuilt from the log pickles (--logs-root)")
    ap.add_argument("--logs-root", default="")
    ap.add_argument("--road-plane", default="")
    ap.add_argument("--tokens-file", default="")
    ap.add_argument("--metric-cache", default="", help="root of <log>/<scenario_type>/<token>/metric_cache.pkl")
    ap.add_argument("--arm", default="R8_LEGAL")
    ap.add_argument("--mode", choices=("sample", "pool"), default="sample")
    ap.add_argument("--chains", choices=("on", "off"), default="on")
    ap.add_argument("--doses", default="D1,D2,D3")
    ap.add_argument("--human-knots", default="", help="json {token: [[x, y] x 8]}: the human plan at the 8 knot times (source UNVERIFIED)")
    ap.add_argument("--hold-file", default="", help="RL_HOLD_LOGS.txt: pool tokens of these logs are skipped (pool mode)")
    ap.add_argument("--parity-n", type=int, default=64)
    ap.add_argument("--part-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--exact-dedup", action="store_true")
    ap.add_argument("--gpu-lock-token", default=os.environ.get("R10RL_GPU_LOCK_TOKEN", ""), help="default: env R10RL_GPU_LOCK_TOKEN (the in-run probe passes it by env, never argv)")
    ap.add_argument("--label-backend", choices=("pdm", "synthetic"), default="pdm")
    ap.add_argument("--label-workers", type=int, default=10)
    ap.add_argument("--label-batch", type=int, default=0, help="tokens scored at the same time; 0 = --label-workers. Changes the speed, never a number")
    ap.add_argument("--label-timeout", type=float, default=900.0)
    ap.add_argument("--label-python", default="")
    ap.add_argument("--pdm-code-dir", default="")
    ap.add_argument("--go-file", default="")
    ap.add_argument("--full-fan", action="store_true", help="also score EVERY plan of the arm's fan (stage 2 reader): writes fan_terms [K,5], gt_plan, human_present; default off = stage 0 rows unchanged")
    ap.add_argument("--family-inputs", action="store_true", help="with --full-fan: also dump the inputs of the reader's STRATEGIC and distance-keeping cells (driving command, logged future, "
                    "ego speed, lead-agent tracks from the metric cache); default off = the --full-fan rows unchanged")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--source-factory", default="", help="test seam 'module:function'; never used on Thor")
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    doses = [d for d in V.DOSES if d.name in a.doses.split(",")]
    chains = a.chains == "on"
    if a.mode == "pool" and chains:
        print("ZZREFUSE_pool_chains: pool mode dumps features and move labels only (--chains off)")
        return 9
    if a.label_backend == "synthetic" and not a.source_factory:
        print("ZZREFUSE_synthetic_labels: the synthetic labeller is a CPU-test control; it never produces a reading")
        return 9
    if a.family_inputs and not a.full_fan:
        print("ZZREFUSE_family_inputs: --family-inputs extends the --full-fan rows; pass --full-fan")
        return 15
    lay = plan_layout(chains, len(doses))
    if a.dry:
        print(f"ZZR10RL_DRY mode={a.mode} chains={chains} doses={[d.name for d in doses]} plans_per_token={lay['n']} arm={a.arm}")
        return 0
    if not read_go(a.go_file) and not a.source_factory:
        print("ZZREFUSE_no_go: --go-file missing or empty (the MM writes it with the PI's words; no script of this kit does)")
        return 10
    human = json.load(open(a.human_knots, encoding="utf-8")) if a.human_knots else None
    hold = set(x.strip() for x in open(a.hold_file, encoding="utf-8") if x.strip()) if a.hold_file else set()
    if a.mode == "pool" and not hold:
        print("ZZREFUSE_no_hold: pool mode needs --hold-file (the sealed RL-HOLD list); without it the held-out logs would be dumped for the fit")
        return 12
    if a.bank1_kind == "v2ep" and not a.v2ep_manifest and not a.source_factory:
        print("ZZREFUSE_v2ep_manifest: --bank1-kind v2ep needs --v2ep-manifest")
        return 14
    source = load_source(a)
    toks = list(source.tokens)
    idx = index_metric_cache(a.metric_cache, set(toks)) if a.metric_cache else {}
    if a.label_backend == "pdm":
        miss = [t for t in toks if t not in idx]
        if miss:
            print(f"ZZREFUSE_metric_cache_missing: {len(miss)} of {len(toks)} tokens have no metric_cache.pkl under {a.metric_cache} (first {miss[:3]})")
            return 11
    if a.mode == "pool" and hold:
        toks = [t for t in toks if idx.get(t, ("", ""))[0] not in hold]
    store = PartStore(a.out, a.arm, a.part_every)
    if hasattr(getattr(source, "bank1", None), "set_order"):          # decode ahead only what is still to do: 5k -> 10k -> 20k resumes in one folder
        source.bank1.set_order([t for t in toks if t not in store.done])
    labeller = make_labeller(a)
    seed_arm = tok_hash(a.arm)
    meta_rec = {"schema": SCHEMA, "arm": a.arm, "mode": a.mode, "chains": chains, "doses": [d.__dict__ for d in doses], "ckpt": a.ckpt,
                "config": a.config, "g": G_SAMPLES, "n_cand": N_CAND, "n_pick_chains": N_PICK_CHAINS, "plans_per_token": lay["n"],
                "layout": {k: v for k, v in lay.items()}, "human_knots": a.human_knots or None, "n_tokens": len(toks),
                "hold_excluded": a.mode == "pool" and bool(hold), "ckpt_bytes": os.path.getsize(a.ckpt) if os.path.isfile(a.ckpt) else None,
                "hold_sha256": hashlib.sha256(open(a.hold_file, "rb").read()).hexdigest() if a.hold_file else None}
    if a.full_fan:
        meta_rec["full_fan"] = True                                          # absent when off: a stage-0 meta file stays byte-identical
    if a.family_inputs:
        meta_rec["family_inputs"] = True                                     # absent when off, for the same reason
    bad = resume_conflict(os.path.join(a.out, f"meta_{a.arm}.json"), meta_rec)
    if bad:
        print(f"ZZREFUSE_resume_other_run: {a.out} holds parts of a run with other {bad}; use a new --out")
        labeller.close()
        return 13
    os.makedirs(a.out, exist_ok=True)
    json.dump(meta_rec, open(os.path.join(a.out, f"meta_{a.arm}.json"), "w", encoding="utf-8"), indent=1)
    t0, n_new, n_prop = time.time(), 0, len(store.done)
    pipe = LabelPipe(labeller, a.label_batch or a.label_workers)
    try:
        with open(os.path.join(a.out, f"parity_{a.arm}.jsonl"), "a", encoding="utf-8") as pf:
            def keep(scored):
                nonlocal n_new
                for row, lab, ok in scored:
                    store.add(label_row(row, lab, ok, lay, chains, len(doses), a.full_fan))
                    if bool(row["parity_checked"]):
                        pf.write(json.dumps({"token": row["token"], "ok": bool(row["parity_ok"])}) + "\n")
                        pf.flush()
                    n_new += 1
                    if n_new % 25 == 0:
                        print(f"ZZR10RL_PROGRESS {len(store.done)}/{len(toks)} {(time.time() - t0) / n_new:.2f} s/token", flush=True)

            for tok in [t for t in toks if t not in store.done]:
                log, path = idx.get(tok, ("synthetic", None))
                meta = {"log_name": log, "token": tok, "path": path}
                row, knots = propose_token(tok, seed_arm, source, meta, lay, doses, chains, human, parity=(n_prop < a.parity_n), full_fan=a.full_fan)
                if a.family_inputs:                                          # the reader's STRATEGIC / distance-keeping inputs: the metric cache is read HERE, where it exists
                    from tanitad.eval import r10rl_families as RF
                    row.update(RF.dump_inputs(tok, getattr(source, "doc", None), path))
                n_prop += 1
                keep(pipe.put(row, knots, meta))
            keep(pipe.drain())
    finally:
        pipe.close()
    store.flush()
    labeller.close()
    print(f"ZZR10RL_DONE arm={a.arm} mode={a.mode} n={len(store.done)} wall_s={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
