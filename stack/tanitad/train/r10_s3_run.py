"""refcv10 S3 (WP5) -- run mechanics: ``--r10-reseed N`` and ``--stop-at-step K`` (SPEC_REFCV10_S3.md sec. 2.6, sec. 8 Q2 / Q3).

Pure functions and one small class; nothing here imports the trainer. WP8 wires them into ``refc_v3_train.py`` at the cited
lines. Both flags are OFF by default and an OFF run is byte-identical to today's (every function returns None / False / the
input).

``--r10-reseed N`` (the seed-1 pair of the S3 arms is a reseeded WARM RESTART from A1's step-12,478 checkpoint, MM Q2)
  MEASURED blockers at tip 4606da47: ``resume_data_position`` REFUSES a changed seed (``refc_v3_train.py:9464-9468``: the
  checkpoint's ``data_pos`` seed must equal ``sampler.seed``), and the RNG streams come back from the checkpoint
  (``:12100-12112``, ``rng_state_restore``). This module supplies the declared, recorded exception:

  * ``reseed_data_position`` validates the checkpoint's batch size, corpus size and scheme exactly like
    ``resume_data_position`` (only the seed check is replaced), then sets ``sampler.seed = N``, keeps the epoch counter and
    starts the new permutation at its beginning (``skip_batches = 0``: a position counted in batches of the OLD permutation has
    no meaning in the new one). Returns the stamp for ``config.json["data_order"]["r10_reseed"]``;
  * ``reseed_rng_state`` turns the checkpoint's ``ckpt["rng"]`` into one of the SAME schema whose torch-CPU / numpy / python /
    dedicated-generator / CUDA streams are derived from N, so the trainer's own ``rng_state_restore`` consumes it unchanged
    (``_rng_resume = reseed_rng_state(_rng_resume, N)``). A checkpoint with no ``rng`` falls back to ``seed_global_streams(N)``;
  * ``data_pos_extra`` is merged into every ``data_pos`` the run WRITES: ``seed`` must be the sampler's seed (N) so the next
    ordinary resume of the reseeded run passes ``resume_data_position``, and ``r10_reseed`` records why. The ordinary resume
    builds its sampler with ``resume_sampler_seed``.
  * REFUSES: N equal to the checkpoint's seed (the order would not change); a run that is not a warm restart (fresh start, or
    the arm's own later resume: "refuses on a plain resume of an S3 run"); a checkpoint whose ``data_pos`` already records a
    reseed.
  * DISCLOSED SCOPE (MM Q2): the reseed covers data order and noise draws. It does NOT cover initialisation: the warm restart
    inherits A1's weights, and the new heads' init is a function of the build seed, which this flag does not touch.

``--stop-at-step K`` (stop at the read step 21,837 instead of ``--steps``, MM Q3)
  ``StopPlan`` leaves ``args.steps`` alone, so the LR schedule (``lr_schedule.make_sched(args)`` reads ``args.steps``) and the
  EMA are exactly a full run's up to K. The loop runs while ``step < plan.stop_step``; every ``step == args.steps`` test of the
  save / EMA / eval blocks becomes ``plan.is_final(step)`` so the checkpoint, ``ckpt_ema_<K>.pt`` / ``model_ema.pt`` and the last
  eval are written at K; ``plan.stopped_marker`` is the record the trainer writes after them. REFUSES a K that is not in
  ``(0, --steps]``, and a K at or below the step a resume starts from.

MM questions (not decided here)
-------------------------------
Q-C. The reseeded permutation starts at ITS epoch ``e`` batch 0 (epoch kept from the checkpoint). Starting at epoch 0 is the
     alternative; both give a data order disjoint in time from the checkpoint's. Kept-epoch is chosen only because it leaves
     ``sampler.epoch`` monotone in the logs.
Q-D. ``reseed_rng_state`` reseeds CUDA / dedicated-generator states only when their state is the 16-byte (seed, offset) layout
     (checked, else REFUSES by name). That layout is from torch's CUDA generator source, UNVERIFIED here (CPU-only box); the Thor
     smoke of WP8 must show ``rng_state_restore`` reporting no ``skipped`` entries.
Q-E. WP8 must write ``data_pos`` with ``**data_pos_extra(sampler)`` and build the sampler with ``resume_sampler_seed(state,
     args.seed)``; without the second, an ordinary resume of a reseeded run is refused by ``resume_data_position`` (loudly).
"""
from __future__ import annotations

import hashlib
import random as _random

import numpy as _np
import torch

SCHEMA = "tanitad.r10_s3_run/1"
_TAG = "[r10-s3]"
_PERM_HEAD = 64


# --------------------------------------------------------------------------- #
# argv                                                                        #
# --------------------------------------------------------------------------- #
def add_arguments(parser) -> None:
    parser.add_argument("--r10-reseed", type=int, default=None,
                        help="refcv10 S3: on a WARM RESTART only, draw the sampler permutation and every RNG stream from this seed "
                             "instead of the checkpoint's (covers data order + noise, NOT initialisation). Recorded in "
                             "config.json data_order. Default: off.")
    parser.add_argument("--stop-at-step", type=int, default=None,
                        help="refcv10 S3: stop cleanly after the checkpoint and EMA at this step (<= --steps; the LR schedule "
                             "still reads --steps). Default: off.")


def reseed_of(args):
    v = getattr(args, "r10_reseed", None)
    return None if v is None else int(v)


def stop_of(args):
    v = getattr(args, "stop_at_step", None)
    return None if v is None else int(v)


def check_args(args) -> None:
    """Pure argv refusals (fire before any data or GPU work)."""
    n, k = reseed_of(args), stop_of(args)
    if n is not None and n < 0:
        raise SystemExit(f"{_TAG} --r10-reseed {n}: must be >= 0")
    if k is not None and not (0 < k <= int(args.steps)):
        raise SystemExit(f"{_TAG} --stop-at-step {k}: must lie in (0, --steps {int(args.steps)}] -- a step past --steps is never reached")


def check_context(args, *, warm_restart: bool, state: dict | None):
    """``--r10-reseed`` needs a WARM restart (A1's checkpoint into a new S3 run). Refuses a fresh start, a plain resume of a run that
    was NOT reseeded with the same N, and a warm restart from a checkpoint that already records a reseed. OFF (``None``): returns None
    without looking at anything. Returns "warm" (apply the reseed) or "resume" (MM 4a3d05 2026-12-11: the SUPERVISOR's relaunch of
    a reseeded run carries the same gated argv, `--r10-reseed N` included; the checkpoint records the same N, so the reseed is already
    in effect and is NOT applied again -- the run resumes exactly. Without this a seed-1 run could not survive one crash)."""
    n = reseed_of(args)
    if n is None:
        return None
    if state is None:
        raise SystemExit(f"{_TAG} --r10-reseed {n} REFUSED: there is no checkpoint to restart from (a fresh start has no order to replace)")
    if not warm_restart:
        rec = (state.get("data_pos") or {}).get("r10_reseed")
        if rec is not None and int(rec) == int(n):
            return "resume"
        raise SystemExit(f"{_TAG} --r10-reseed {n} REFUSED: this launch is a plain resume, not a warm restart. A reseed is declared "
                         "once, at the warm restart, and recorded; resume the S3 run without the flag")
    dp = state.get("data_pos") or {}
    if "r10_reseed" in dp:
        raise SystemExit(f"{_TAG} --r10-reseed {n} REFUSED: the checkpoint already records reseed {dp['r10_reseed']}")
    return "warm"


# --------------------------------------------------------------------------- #
# the data order                                                              #
# --------------------------------------------------------------------------- #
def _perm_sha(sampler, epoch: int, seed: int) -> str:
    saved = sampler.seed
    try:
        sampler.seed = int(seed)
        head = sampler.permutation(int(epoch))[:_PERM_HEAD].tolist()
    finally:
        sampler.seed = saved
    return hashlib.sha256(",".join(map(str, head)).encode()).hexdigest()[:16]


def reseed_data_position(state: dict, sampler, n: int, batch: int, reseed: int) -> dict:
    """The reseeded counterpart of ``resume_data_position`` -> the stamp. Mutates ``sampler`` (seed, epoch, skip_batches)."""
    reseed = int(reseed)
    dp = state.get("data_pos")
    if dp is None:
        raise SystemExit(f"{_TAG} --r10-reseed REFUSED: the checkpoint has no data_pos (a legacy checkpoint has no order to replace)")
    bad = [f"{k} {dp.get(k)!r} -> {v!r}" for k, v in (("batch_size", int(batch)), ("n", int(n)),
                                                       ("scheme", type(sampler).SCHEME)) if dp.get(k) != v]
    if bad:
        raise SystemExit(f"{_TAG} --r10-reseed REFUSED: the checkpoint's data position was written for a different run -- " + "; ".join(bad))
    if reseed == int(dp["seed"]):
        raise SystemExit(f"{_TAG} --r10-reseed {reseed} REFUSED: equals the checkpoint's seed -- the data order would not change")
    from_seed, from_epoch, from_batch = int(dp["seed"]), int(dp["epoch"]), int(dp["batch"])
    old_sha = _perm_sha(sampler, from_epoch, from_seed)
    sampler.seed, sampler.epoch, sampler.skip_batches = reseed, from_epoch, 0
    new_sha = _perm_sha(sampler, from_epoch, reseed)
    if new_sha == old_sha:
        raise SystemExit(f"{_TAG} --r10-reseed {reseed} REFUSED: the reseeded permutation equals the checkpoint's (head sha {new_sha})")
    print(f"{_TAG} reseeded data order: seed {from_seed} -> {reseed}, epoch {from_epoch}, batch {from_batch} -> 0", flush=True)
    return {"schema": SCHEMA, "scheme": type(sampler).SCHEME, "r10_reseed": reseed, "from_seed": from_seed,
            "from_epoch": from_epoch, "from_batch": from_batch, "epoch": from_epoch, "skip_batches": 0,
            "perm_head_sha256_16": {"checkpoint": old_sha, "reseeded": new_sha},
            "covers": "data order + noise draws; NOT initialisation (A1's weights are inherited)"}


def data_pos_extra(sampler, reseed=None) -> dict:
    """Merged LAST into every ``data_pos`` a run writes (it overrides ``seed`` with the sampler's). ``{}`` for a run that never
    reseeded: the tip's checkpoint, key for key."""
    return {} if reseed is None else {"seed": int(sampler.seed), "r10_reseed": int(reseed)}


def resume_sampler_seed(state: dict, args_seed: int) -> int:
    """The seed the sampler must be BUILT with for an ordinary resume: the recorded reseed if the checkpoint has one, else ``--seed``."""
    dp = state.get("data_pos") or {}
    return int(dp["r10_reseed"]) if "r10_reseed" in dp else int(args_seed)


# --------------------------------------------------------------------------- #
# the RNG streams                                                             #
# --------------------------------------------------------------------------- #
def _sub_seed(n: int, tag: str) -> int:
    return int.from_bytes(hashlib.sha256(f"r10-reseed:{int(n)}:{tag}".encode()).digest()[:8], "little") % (2 ** 63)


def _gen_state(old: torch.Tensor, seed: int, tag: str) -> torch.Tensor:
    """A generator state of the SAME layout as ``old`` seeded from ``seed``: CPU-sized -> a CPU generator; 16 bytes -> (seed, offset 0)."""
    cpu_len = torch.Generator().get_state().numel()
    if old.numel() == cpu_len:
        return torch.Generator().manual_seed(seed).get_state()
    if old.numel() == 16:
        out = torch.zeros(16, dtype=torch.uint8)
        out[:8] = torch.tensor(list(int(seed).to_bytes(8, "little")), dtype=torch.uint8)
        return out
    raise SystemExit(f"{_TAG} --r10-reseed REFUSED: the {tag!r} generator state has {old.numel()} bytes (known layouts: {cpu_len} CPU, 16 CUDA)")


def reseed_rng_state(rng_state: dict, n: int) -> dict:
    """``ckpt["rng"]`` with every stream replaced by one derived from ``n`` (same schema, so ``rng_state_restore`` takes it as is)."""
    if not isinstance(rng_state, dict) or "torch_cpu" not in rng_state:
        raise SystemExit(f"{_TAG} --r10-reseed REFUSED: not a trainer RNG state ({type(rng_state).__name__})")
    n = int(n)
    out = dict(rng_state)
    out["torch_cpu"] = torch.Generator().manual_seed(_sub_seed(n, "torch_cpu")).get_state()
    npk = _np.random.RandomState(_sub_seed(n, "numpy") % (2 ** 32)).get_state()
    out["numpy"] = {"alg": str(npk[0]), "keys": [int(x) for x in npk[1]], "pos": int(npk[2]),
                    "has_gauss": int(npk[3]), "cached_gaussian": float(npk[4])}
    py = _random.Random(_sub_seed(n, "python")).getstate()
    out["python"] = {"version": int(py[0]), "internal": [int(x) for x in py[1]], "gauss_next": None if py[2] is None else float(py[2])}
    if rng_state.get("torch_cuda") is not None:
        out["torch_cuda"] = [_gen_state(s.detach().cpu().to(torch.uint8), _sub_seed(n, f"cuda{i}"), f"cuda{i}")
                             for i, s in enumerate(rng_state["torch_cuda"])]
    out["dedicated"] = {k: {dk: _gen_state(st.detach().cpu().to(torch.uint8), _sub_seed(n, f"{k}/{dk}"), f"{k}/{dk}")
                            for dk, st in sorted(d.items())} for k, d in (rng_state.get("dedicated") or {}).items()}
    out["r10_reseed"] = n
    return out


def reseed_dedicated_owners(owners: dict, n: int) -> dict:
    """MM 4a3d05 2026-12-11 (MEASURED by the real-ckpt rehearsal): A1's ckpt.pt has NO ``rng``, so no dedicated generator is restored
    and every model-owned R8Generator-type owner (the decoder's ``r8_gen``: the TGP teacher, man-TF and r8 coins) restarts at its BUILD
    seed -- the SAME draws in the seed-0 and the seed-1 pair. ``owners`` = the trainer's ``_dedicated_generator_owners(model)``; each
    owner gets the seed derived from (N, its key) and drops its per-device generators so they re-seed lazily. Returns {key: seed}."""
    out = {}
    for k, o in sorted(owners.items()):
        if not hasattr(o, "seed") or not isinstance(getattr(o, "_g", None), dict):
            raise SystemExit(f"{_TAG} --r10-reseed REFUSED: dedicated generator owner {k!r} has no (seed, _g) to reseed")
        s = _sub_seed(int(n), "dedicated/" + k)
        o.seed = s
        o._g.clear()
        out[k] = s
    return out


def seed_global_streams(n: int) -> None:
    """Fallback for a checkpoint with NO ``rng``: seed torch / numpy / python (and CUDA if initialised) from ``n`` directly."""
    torch.manual_seed(_sub_seed(n, "torch_cpu"))
    _np.random.seed(_sub_seed(n, "numpy") % (2 ** 32))
    _random.seed(_sub_seed(n, "python"))


def rng_digest(rng_state: dict) -> str:
    """A short digest of the streams a state would restore (the record for config.json, so a reseed is visible in the stamp)."""
    h = hashlib.sha256()
    h.update(bytes(rng_state["torch_cpu"].to(torch.uint8).tolist()))
    h.update(repr(rng_state["numpy"]).encode())
    h.update(repr(rng_state["python"]).encode())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# --stop-at-step                                                              #
# --------------------------------------------------------------------------- #
class StopPlan:
    """The loop bound and the "final" test. ``stop is None`` => ``stop_step == steps`` and ``is_final(s) == (s == steps)``: today's loop."""

    def __init__(self, steps: int, stop_at=None, start_step: int = 0):
        self.steps = int(steps)
        self.stop_at = None if stop_at is None else int(stop_at)
        if self.stop_at is not None and not (0 < self.stop_at <= self.steps):
            raise SystemExit(f"{_TAG} --stop-at-step {self.stop_at}: must lie in (0, --steps {self.steps}]")
        self.stop_step = self.steps if self.stop_at is None else self.stop_at
        if int(start_step) >= self.stop_step and self.stop_at is not None:
            raise SystemExit(f"{_TAG} --stop-at-step {self.stop_at} REFUSED: the run starts at step {int(start_step)}, nothing to do")

    @property
    def active(self) -> bool:
        return self.stop_at is not None and self.stop_at < self.steps

    def is_final(self, step: int) -> bool:
        """Replaces ``step == args.steps`` in the save / EMA / eval blocks."""
        return int(step) == self.stop_step

    def should_stop(self, step: int) -> bool:
        """After the step's checkpoint / EMA / eval: leave the loop."""
        return self.active and int(step) >= self.stop_step

    def snapshot_steps(self, snaps) -> frozenset:
        """``--snapshot-steps`` plus K, so ``ckpt_<K>.pt`` and ``ckpt_ema_<K>.pt`` are written."""
        s = frozenset(int(x) for x in snaps)
        return s | {self.stop_step} if self.active else s

    def stopped_marker(self, step: int) -> dict:
        return {"schema": SCHEMA, "stopped_at_step": int(step), "steps": self.steps,
                "lr_schedule_reads": "--steps (unchanged)", "complete": False}
