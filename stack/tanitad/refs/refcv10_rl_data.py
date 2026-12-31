"""R10-RL WP-B2 part 2b -- the REAL pool data source of ``refcv10_rl_train.run``, the warm start from A1X-C, and checkpoint / resume.  Nothing here trains anything by itself.

What the trainer hands over at its dispatch point is its own ``V3Dataset`` (A1's v2ep cache, ``--window-starts first``: one window per token) and a per-row meta table; this module
turns that into what ``run`` needs (WPB_TRAINER_PLAN sec. 1 option (a) and sec. 3 rows P0, B3, B4, C, M):

* **data (P0)** -- :class:`PoolBatches`: a deterministic iterator of ``(batch, metas)``, 16 clips each, over the POOL rows only (= the trainer's tokens minus RL-HOLD, read by sha256 through
  ``refcv10_rl_train.read_pool`` / ``read_hold``), in a seeded order, ONE epoch, ``drop_last``.  Every batch is checked a second time against the pool and the hold
  (``check_batch_tokens``); a hold token in a batch is refused.  :func:`make_forward` is the eval forward (LEGAL row stamped, ``no_grad`` is the caller's ``capture_forward``).
* **init (B3)** -- :func:`load_init`: ``--r10-rl-init`` (A1X-C's EMA, an UNSPLIT ``{"model": sd}``) is read ONLY after its md5 equals ``--r10-rl-init-md5`` (a mismatch is refused), and goes into the
  split model through ``refcv10_rl_resume.warm_start`` (rank copy := gen copy, a tensor copy), verified.
* **reference (B4)** -- the KL's reference is ``GenReference`` of the model AS INITIALISED (A1X-C), built in :func:`launch` BEFORE any checkpoint is loaded; its sha256
  (:func:`reference_sha256`) goes into ``ckpt.pt``; a resume re-derives it from the INIT FILE (never from the live, trained model) and refuses if it differs from the checkpoint's.
* **checkpoint / resume (C)** -- :func:`save_ckpt` (atomic: temp file + ``os.replace``), :func:`launch` resumes from ``<out>/ckpt.pt``: model, EMA, optimiser, update count, history, ``micro_step_s``; the data
  position is ``update * accum`` batches of the same seeded permutation (no state beyond the update count).
* **done-marker (M)** -- :func:`write_done_marker`: ``summary.json`` ``{"done": true, "step": <updates>}`` -- the name and shape ``sup_refcv7.sh`` reads (the supervisor adds its zero-gradient record).
  Written only when ALL ``--steps`` updates ran and nothing halted.

Evidence class: MEASURED by ``stack/tests/test_refcv10_rl_data_ckpt.py`` on the tiny refcv8-type CPU rig with a tiny synthetic dataset and a synthetic labeller; NOT measured on the real
V3Dataset, A1X-C or Thor.  Tier: T0 machinery.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from tanitad.refs import refcv10_rl as RL
from tanitad.refs import refcv10_rl_loss as LS
from tanitad.refs import refcv10_rl_resume as RR
from tanitad.refs import refcv10_rl_train as TR

__all__ = ["CKPT_NAME", "DONE_NAME", "CKPT_KEYS", "md5_file", "tensors_sha256", "reference_sha256", "load_init", "PoolBatches", "build_row_meta", "make_meta_resolver",
           "assert_pool_clear_of_hold", "tap_output", "make_forward", "save_ckpt", "load_ckpt", "write_done_marker", "launch"]

CKPT_NAME = "ckpt.pt"
DONE_NAME = "summary.json"                        # sup_refcv7.sh DONE_MARKER: the trainer writes {"done": true, "step": N}; the supervisor then gates and adds `zerograd_gate`
CKPT_KEYS = ("model", "ema", "opt", "update", "step", "history", "micro_step_s", "reference_sha256", "config")


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# identities                                                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tensors_sha256(named: dict) -> str:
    """sha256 over ``name, dtype, shape, raw bytes`` of every tensor, in sorted-name order: the identity of a set of tensors (float32 bytes are exact, no tolerance)."""
    h = hashlib.sha256()
    for n in sorted(named):
        t = named[n].detach().cpu().contiguous()
        h.update(n.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def reference_sha256(reference: LS.GenReference) -> str:
    """sha256 of the KL reference: its gen tensors, names included."""
    return tensors_sha256(reference.snap)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# init (B3)                                                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def load_init(model, path, md5: str) -> dict:
    """The warm start.  Refuses before reading a byte of weights unless the file's md5 equals ``md5``; then ``warm_start`` (unsplit A1X-C state -> split model; rank := gen) and
    ``verify_warm_start`` (every tensor equal to its source EXACTLY).  Returns the record ``config.json`` can carry."""
    if not path or not md5:
        raise TR.RlInputError("[r10-rl-data] --r10-rl-init and --r10-rl-init-md5 are both required: the pilot starts from A1X-C, never from random weights")
    if not os.path.isfile(path):
        raise TR.RlInputError(f"[r10-rl-data] --r10-rl-init {path!r} is not a file")
    got = md5_file(path)
    if got != str(md5).lower():
        raise TR.RlInputError(f"[r10-rl-data] --r10-rl-init md5 {got} != --r10-rl-init-md5 {str(md5).lower()}: refused")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
        raise TR.RlInputError("[r10-rl-data] --r10-rl-init is not a checkpoint dict with a 'model' state_dict")
    sd = ck["model"]
    rec = RR.warm_start(model, sd)
    bad = RR.verify_warm_start(model, sd)
    if bad:
        raise TR.RlTrainError(f"[r10-rl-data] the warm start did not reproduce the A1X-C tensors exactly ({len(bad)} differ, first: {bad[0]})")
    # the emission switch AS THE DEPLOYED LOADER SETS IT (refcv7_loader: `apply_emit_schedule(model, checkpoint_r8_step(keys, step))`): the supervised loop sets it per
    # step and the RL launch never runs that loop, so the build default (live iff emit_start <= 0) would otherwise decide whether the extra candidates are emitted
    # (D-R10RL-KTRL-DVB-1).  Here, not in the trainer: every RL start passes through this call, a resume included
    from tanitad.train import refcv8_train as R8T
    r8_step = R8T.checkpoint_r8_step(sd.keys(), ck.get("step"))
    emit_live = bool(R8T.apply_emit_schedule(model, r8_step))
    return {"path": str(path), "md5": got, "n_loaded": rec["n_loaded"], "n_rank": rec["n_rank"], "source_step": ck.get("step"), "verified": True,
            "r8_emit": {"r8_step": int(r8_step), "live": emit_live}}


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# data (P0)                                                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def build_row_meta(dataset, resolver) -> list:
    """One meta dict ``{token, log_name, path}`` per dataset row, from the dataset's own ``index`` (``(episode index, t)``) and ``episodes[e].episode_id``.
    ``resolver(sid) -> meta`` is the trainer's (R10-SCR's) clip -> token resolver: an unresolvable row raises there."""
    out = []
    for e_i, _t in dataset.index:
        m = resolver(int(dataset.episodes[e_i].episode_id))
        if not m.get("token") or m.get("log_name") is None:
            raise TR.RlInputError(f"[r10-rl-data] episode {dataset.episodes[e_i].episode_id}: the resolver gave no token / log")
        out.append({"token": str(m["token"]), "log_name": str(m["log_name"]), "path": m.get("path")})
    return out


def make_meta_resolver(sid2clip: dict, table: dict, metric_index: dict | None = None):
    """The episode id -> ``{log_name, token, path}`` resolver (the logic of the trainer's ``_r10_attach_resolver``, as a plain function).  ``metric_index`` maps token -> metric-cache path
    (``None`` for a synthetic labeller); an unknown episode is refused."""
    cache: dict = {}

    def resolver(sid: int) -> dict:
        m = cache.get(sid)
        if m is None:
            cid = sid2clip.get(int(sid))
            if cid is None or cid not in table:
                raise TR.RlInputError(f"[r10-rl-data] episode {sid}: no clip / token in the v2 manifest + the token table (unknown provenance)")
            row = table[cid]
            tok = str(row["token"])
            m = cache[sid] = {"log_name": str(row["log_name"]), "token": tok, "path": None if metric_index is None else metric_index.get(tok)}
        return m

    return resolver


def assert_pool_clear_of_hold(row_meta: list, rows, hold_logs) -> None:
    """Launch-time scan: no pool row belongs to an RL-HOLD log (the per-batch check in :class:`PoolBatches` is the second, independent guard)."""
    bad = [int(i) for i in rows if row_meta[int(i)]["log_name"] in hold_logs]
    if bad:
        raise TR.RlInputError(f"[r10-rl-data] {len(bad)} pool rows belong to an RL-HOLD log (first row {bad[0]}): refused")


class _ListSampler:
    """A ``batch_sampler``: the precomputed list of index lists."""

    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


class PoolBatches:
    """``next()`` -> ``(batch, metas)``: ``batch`` is the dataset's collated batch of ``batch`` pool rows, ``metas`` their ``{token, log_name, path}``.

    * the ORDER is a pure function of ``(seed, epoch)`` (``torch.randperm`` of a generator seeded ``seed * 1_000_003 + epoch``, the trainer's own ``ResumableEpochSampler`` scheme) over the
      pool rows in ascending order: one epoch, ``drop_last`` (91,042 clips -> 5,690 batches, 5,688 consumed by 1,422 updates);
    * ``start_batch`` resumes at that position of the same permutation (a resume at update ``u`` starts at ``u * accum``);
    * every batch is checked against the pool and the hold (``check_batch_tokens``) BEFORE it is returned; ``StopIteration`` at the end of the epoch.
    """

    def __init__(self, dataset, row_meta: list, pool_rows, pool: TR.PoolSpec, hold_logs, *, batch: int, seed: int, epoch: int = 0, start_batch: int = 0,
                 loader_kw: dict | None = None, collate_fn=None):
        rows = sorted(int(i) for i in pool_rows)
        if len(set(rows)) != len(rows):
            raise TR.RlInputError("[r10-rl-data] duplicate pool rows")
        if rows and (rows[0] < 0 or rows[-1] >= len(row_meta)):
            raise TR.RlInputError("[r10-rl-data] a pool row outside the dataset's meta table")
        self.dataset, self.row_meta, self.pool, self.hold_logs = dataset, row_meta, pool, frozenset(hold_logs)
        self.batch, self.seed, self.epoch = int(batch), int(seed), int(epoch)
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        order = [rows[j] for j in torch.randperm(len(rows), generator=g).tolist()]
        self.n_batches = len(order) // self.batch
        self.n_dropped = len(order) - self.n_batches * self.batch
        self.index_batches = [order[k * self.batch:(k + 1) * self.batch] for k in range(self.n_batches)]
        self.pos = int(start_batch)
        if not 0 <= self.pos <= self.n_batches:
            raise TR.RlTrainError(f"[r10-rl-data] start_batch {start_batch} outside 0..{self.n_batches}")
        self.token_to_log = {}
        for m in row_meta:
            if self.token_to_log.setdefault(m["token"], m["log_name"]) != m["log_name"]:
                raise TR.RlInputError(f"[r10-rl-data] token {m['token'][:8]} maps to two logs")
        self._loader_kw = dict(loader_kw or {})
        self._collate = collate_fn
        self._it = None

    def __iter__(self):
        return self

    def __len__(self) -> int:
        return self.n_batches - self.pos

    def __next__(self):
        if self.pos >= self.n_batches:
            raise StopIteration
        if self._it is None:
            kw = dict(self._loader_kw)
            if self._collate is not None:
                kw["collate_fn"] = self._collate
            self._it = iter(torch.utils.data.DataLoader(self.dataset, batch_sampler=_ListSampler(self.index_batches[self.pos:]), **kw))
        batch = next(self._it)
        idx = self.index_batches[self.pos]
        metas = [dict(self.row_meta[i]) for i in idx]
        TR.check_batch_tokens([m["token"] for m in metas], self.pool, self.token_to_log, self.hold_logs)       # the second RL-HOLD guard
        self.pos += 1
        return batch, metas


def tap_output(model, call):
    """Run ``call()`` and return what ``model.forward`` returned INSIDE it (the planner's output dict).  The instance attribute is removed again, whatever happens."""
    holder = {}
    had = "forward" in model.__dict__
    orig = model.forward

    def tapped(*a, **k):
        o = orig(*a, **k)
        holder["out"] = o
        return o

    model.forward = tapped
    try:
        call()
    finally:
        if had:
            model.forward = orig
        else:
            del model.forward
    if "out" not in holder:
        raise TR.RlTrainError("[r10-rl-data] the eval forward never called model.forward")
    return holder["out"]


def make_forward(call):
    """``forward(model, batch) -> out``: the trainer's own eval forward ``call(model, batch)`` (``compute_losses_v3`` under ``eval``), its model output tapped.  Refuses a model in train mode
    or without the LEGAL stamp (the policy would train on nav arguments that never exist at deployment)."""

    def forward(model, batch):
        if model.training:
            raise TR.RlTrainError("[r10-rl-data] the model is in train mode: the LEGAL rows exist only in eval mode")
        if getattr(model, "_r8_legal_row", False) is not True:
            raise TR.RlTrainError("[r10-rl-data] model._r8_legal_row is not True: refusing an eval forward without the LEGAL stamp")
        return tap_output(model, lambda: call(model, batch))

    return forward


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# checkpoint (C), done-marker (M)                                                                                                            #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def save_ckpt(path, *, model, ema, opt, update: int, history: list, micro_step_s: list, reference_sha256: str, argv: list, rhash: str, init_md5: str | None = None) -> str:
    """ATOMIC: written to ``<path>.tmp``, flushed, then ``os.replace``d: a crash mid-write leaves the previous ``ckpt.pt``, never a torn one.  ``model`` is the split model's whole
    state_dict (what the probe loader strict-loads); ``config.argv`` carries ``--r10-rl-split``."""
    path = os.fspath(path)
    state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "update": int(update), "step": int(update), "history": list(history),
             "micro_step_s": [float(x) for x in micro_step_s], "reference_sha256": str(reference_sha256),
             "config": {"argv": list(argv), "run_hash": str(rhash), "init_md5": init_md5}}
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as fh:
            torch.save(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def load_ckpt(path) -> dict:
    ck = torch.load(os.fspath(path), map_location="cpu", weights_only=False)
    miss = [k for k in CKPT_KEYS if not isinstance(ck, dict) or k not in ck]
    if miss:
        raise TR.RlInputError(f"[r10-rl-data] {path}: not an R10-RL checkpoint (missing {miss})")
    if "--r10-rl-split" not in ck["config"].get("argv", []):
        raise TR.RlInputError(f"[r10-rl-data] {path}: the config argv does not carry --r10-rl-split (the probe loader could not rebuild the model)")
    return ck


def write_done_marker(out_dir, *, step: int, args, wallclock_s: float, extra: dict | None = None) -> str:
    """``<out>/summary.json`` ``{"done": true, "step": N, ...}``: the done-marker ``sup_refcv7.sh`` greps for (``"done": true``) and reads ``step`` from."""
    path = os.path.join(os.fspath(out_dir), DONE_NAME)
    rec = {"done": True, "step": int(step), "arm": getattr(args, "arm", None), "seed": getattr(args, "seed", None), "wallclock_s": round(float(wallclock_s), 1), "r10_rl": dict(extra or {})}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# launch: what the trainer's dispatch calls                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _need(args, *names):
    miss = [n for n in names if getattr(args, n, None) is None]
    if miss:
        raise TR.RlInputError(f"[r10-rl-data] the argv does not name {miss}: the RL pilot reads no file unpinned and starts from no unnamed state")


def launch(model, args, *, dataset, row_meta: list, out_dir, opt, lr_mult=None, argv=None, forward=None, forward_call=None, labeller=None, reader_kw: dict | None = None,
           loader_kw: dict | None = None, probe=None, clock=time.perf_counter, halt_window: int | None = None, loss_kw: dict | None = None) -> dict:
    """Pool -> init -> reference -> (resume) -> batches -> ``refcv10_rl_train.run`` -> done-marker.  ``model`` is ATTACHED (``_rlt.attach``: frozen to the gen list, LEGAL stamp, config).

    ``forward`` (injected, tests) or ``forward_call(model, batch)`` (the trainer's eval forward; its model output is tapped).  ``reader_kw`` carries the pinned counts of the readers
    (``{"pool": {...}, "hold": {...}, "row9": {...}}``; production leaves it empty: 91,042 / 108 / 410 and the row-9 list sha256 constant)."""
    t_start = time.time()
    cfg = getattr(model, "_r10rl_cfg", None)
    if cfg is None:
        raise TR.RlTrainError("[r10-rl-data] launch() before attach(): the model is not an RL build")
    _need(args, "r10_rl_init", "r10_rl_init_md5", "r10_rl_pool", "r10_rl_pool_sha256", "r10_rl_hold", "r10_rl_hold_sha256", "r10_rl_human", "r10_rl_human_sha256", "r10_rl_row9",
          "r10_rl_row9_sha256", "r10_rl_row9_knots", "r10_rl_row9_knots_sha256")
    if (forward is None) == (forward_call is None):
        raise TR.RlTrainError("[r10-rl-data] give exactly one of `forward` and `forward_call`")
    out_dir = os.fspath(out_dir)
    if probe is None:                                       # B3: an RL launch is never unguarded -- no probe flags, no launch (K4-K6 would not exist)
        import r10rl_inrun_probe as _ip                     # stack/scripts, on the path as for ``refcv10_rl_train._tok_hash``
        probe = _ip.make_probe(args)
    os.makedirs(out_dir, exist_ok=True)
    rk = reader_kw or {}
    pool = TR.read_pool(args.r10_rl_pool, args.r10_rl_pool_sha256, **rk.get("pool", {}))
    hold = TR.read_hold(args.r10_rl_hold, args.r10_rl_hold_sha256, **rk.get("hold", {}))
    human = TR.read_human(args.r10_rl_human, args.r10_rl_human_sha256, pool)
    r9kw = dict(rk.get("row9", {}))
    r9kw.setdefault("list_sha256", TR.ROW9_LIST_SHA256)
    if str(args.r10_rl_row9_sha256).lower() != str(r9kw["list_sha256"]).lower():
        raise TR.RlInputError("[r10-rl-data] --r10-rl-row9-sha256 is not the pinned row-9 list sha256: refused")
    row9 = TR.read_row9(args.r10_rl_row9, args.r10_rl_row9_knots, args.r10_rl_row9_knots_sha256, pool, **r9kw)
    rows = TR.pool_dataset_indices([m["token"] for m in row_meta], pool)
    if len(row_meta) != len(dataset):
        raise TR.RlInputError(f"[r10-rl-data] the meta table has {len(row_meta)} rows, the dataset {len(dataset)}")
    assert_pool_clear_of_hold(row_meta, rows, hold)

    # ---- init (B3) and the reference (B4): BEFORE any checkpoint is loaded ---------------------------------------------------------------- #
    init_rec = load_init(model, args.r10_rl_init, args.r10_rl_init_md5)
    reference = LS.GenReference(model)                      # ANCHOR_REF: the INIT's gen, frozen; never rebuilt from a trained model
    ref_sha = reference_sha256(reference)
    rhash = TR.run_hash(args)
    argv = list(sys.argv[1:] if argv is None else argv)

    gen_set = set(RL.gen_tensor_names(model))
    decay = float(getattr(args, "ema_decay", 0.0) or 0.0)
    if not 0.0 < decay < 1.0:
        raise TR.RlTrainError(f"[r10-rl-data] --ema-decay {getattr(args, 'ema_decay', None)!r}: the pilot's EMA is 0.998; the argv must name it")
    from tanitad.train import weight_ema as _wema
    ema = _wema.WeightEMA(model, decay, exclude=lambda n: n not in gen_set)
    start, hist, micro = 0, [], []
    ck_path = os.path.join(out_dir, CKPT_NAME)
    resumed = None
    if os.path.exists(ck_path):
        st = load_ckpt(ck_path)
        if st["config"].get("run_hash") != rhash:
            raise TR.RlInputError("[r10-rl-data] resume REFUSED: the checkpoint was written by a run with a different RL argv (run_hash differs)")
        if str(st["reference_sha256"]) != ref_sha:
            raise TR.RlInputError(f"[r10-rl-data] resume REFUSED: the reference re-derived from the INIT ({ref_sha[:16]}) differs from the checkpoint's ({str(st['reference_sha256'])[:16]}): "
                                  "the KL would be anchored somewhere else")
        model.load_state_dict(st["model"], strict=True)
        RL.freeze_all_but_gen(model)
        opt.load_state_dict(st["opt"])
        ema.load_state_dict(st["ema"], model)
        start, hist, micro = int(st["update"]), list(st["history"]), list(st["micro_step_s"])
        resumed = {"update": start, "reference_sha256": ref_sha}
    for g in opt.param_groups:                              # the loop sets lr = initial_lr * schedule(u) every update; a resumed group must start from the recipe's lr, not the last scaled one
        g["lr"] = g["initial_lr"] = float(args.lr)
    n_updates = int(args.steps)
    if start >= n_updates:                                  # every update ran, the marker was not written (a crash between the last checkpoint and the marker)
        if os.path.exists(os.path.join(out_dir, "HALT.json")):
            raise TR.RlTrainError(f"[r10-rl-data] {out_dir}/HALT.json exists: a tripped kill-switch is final")
        done = write_done_marker(out_dir, step=start, args=args, wallclock_s=0.0, extra={"reference_sha256": ref_sha, "init_md5": init_rec["md5"], "note": "completed on resume"})
        return {"updates_done": start, "halted": None, "halt": None, "history": hist, "micro_step_s": micro, "ema": ema, "state": None, "opt": opt, "done_marker": done,
                "reference_sha256": ref_sha, "resumed": resumed, "init": init_rec}

    batches = PoolBatches(dataset, row_meta, rows, pool, hold, batch=int(args.batch), seed=int(args.seed), epoch=0, start_batch=start * int(cfg.accum), loader_kw=loader_kw)
    if batches.n_batches < n_updates * int(cfg.accum):
        raise TR.RlInputError(f"[r10-rl-data] the pool epoch holds {batches.n_batches} batches, {n_updates} updates x {cfg.accum} need {n_updates * int(cfg.accum)}: refused")
    fwd = forward if forward is not None else make_forward(forward_call)
    if labeller is None:
        labeller = TR.make_labeller(cfg, backend=str(args.r10_label_backend), workers=int(args.r10_label_workers), code_dir=str(getattr(args, "r10_pdm_code_dir", "") or ""),
                                    timeout_s=float(getattr(args, "r10_label_timeout", 900.0)), python=getattr(args, "r10_label_python", None))
    if hasattr(probe, "bind_labeller"):                     # the probe closes the labeller (no NAVSIM worker resident beside its own) and the next label() reopens it
        probe.bind_labeller(labeller)
    if hasattr(probe, "restore"):                           # K4's two-consecutive rule survives a resume: rebuilt from ckpt.pt's history rows
        probe.restore(hist, start, out_dir)
    save_every = int(getattr(args, "save_every", 0) or 0)
    if save_every < 1:
        raise TR.RlInputError(f"[r10-rl-data] --save-every {getattr(args, 'save_every', None)!r}: the pilot checkpoints at update boundaries; the argv must name a positive cadence")

    def on_update(*, update, model, opt, ema, history, micro_step_s):
        if update % save_every == 0 or update == n_updates:
            save_ckpt(ck_path, model=model, ema=ema, opt=opt, update=update, history=history, micro_step_s=micro_step_s, reference_sha256=ref_sha, argv=argv, rhash=rhash,
                      init_md5=init_rec["md5"])

    kw = {} if halt_window is None else {"halt_window": int(halt_window)}
    try:
        res = TR.run(model, args, batches=batches, forward=fwd, out_dir=out_dir, labeller=labeller, human=human, row9=row9, reference=reference, pool=pool, hold_logs=hold,
                     token_to_log=batches.token_to_log, opt=opt, lr_mult=lr_mult, ema=ema, probe=probe, clock=clock, start_update=start, history=hist, micro_step_s=micro,
                     loss_kw=loss_kw, on_update=on_update, **kw)
    except StopIteration as e:
        raise TR.RlTrainError("[r10-rl-data] the pool epoch ended before --steps updates ran") from e
    res.update({"reference_sha256": ref_sha, "resumed": resumed, "init": init_rec, "pool_batches": batches.n_batches, "done_marker": None})
    if res["halted"] is None and res["updates_done"] == n_updates:
        res["done_marker"] = write_done_marker(out_dir, step=n_updates, args=args, wallclock_s=time.time() - t_start,
                                               extra={"reference_sha256": ref_sha, "init_md5": init_rec["md5"], "run_hash": rhash, "resumed_from_update": start,
                                                      "pool_batches": batches.n_batches, "dropped_clips": batches.n_dropped})
    return res
