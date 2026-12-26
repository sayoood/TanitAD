"""R10-RL WP-B1 -- the MICRO-STEP of the pilot's trainer mode and its data readers.  Nothing here trains anything by itself: the trainer (WP-B2) calls it.

What one micro-step is (WPB_TRAINER_PLAN sec. 1-3; LITERALS_DECIDED_MM rows 1-16):

    captured eval forward (B clips)  ->  :func:`propose`   pick 16 + 4 candidates per clip, roll the 20 x G=4 exploration chains (dose D1) and the
                                                          reference chain over ALL candidates, lay out the 102 plans of each clip, ONE labeller call
                                     ->  :class:`RlLabelPipe`  the labeller, asynchronous, at most ONE micro-step in flight
                                     ->  :func:`finish`    mask the clips the labeller could not score, the bar, the LANDED loss (``refcv10_rl_loss.r10rl_loss``), backward / accum

``micro_step`` composes the three synchronously (CPU tests, the zero-lr smoke).  The pipelined loop of B2 calls them in this order, so that the labels of micro-step k
are computed while micro-step k+1 rolls out, and the 4th micro-step is drained before ``opt.step()``::

    prop_k = propose(...)            # GPU
    done = pipe.collect()            # labels of k-1 (None on the first)      <- the previous micro-step's labels
    finish(prop_{k-1}, *done)        # loss + backward of k-1
    pipe.submit(prop_k)              # at most one in flight (refused otherwise)

THE 102 PLANS OF A CLIP (:func:`plan_layout`; ONE labeller call, so ``n_cand`` is a constant and pinned explicitly -- a wrong layout is loud at the first call):

    [0, 80)    the 80 exploration chains, candidate-major (``refcv10_rl_loss.chain_cols``: chain ``k*G + j`` = sample j of candidate k)
    [80, 100)  A1X-C's OWN plan of each of the 20 candidates (``ref_rec.fan[:, cand]``: the per-term rule's reference, free)
    [100]      the HUMAN plan (pool human file)
    [101]      the BAR plan: A1X-C's deployed PICK knots on the 410 row-9 clips (LITERALS row 9 / 15, scored in the SAME call), else the human plan a second time
               (a free determinism control: the two scores must be equal)

THE SILENT-DEFECT HOP THIS MODULE CLOSES (plan sec. 2.3 item 4): a clip the labeller could not score comes back as ZEROS with ``mask`` 0.  Zero terms mean NC = 0, the veto fires and every
chain of that clip gets advantage -1: a missing label would silently become a push away from everything.  :func:`finish` therefore removes those clips from the loss BEFORE it is called.

Evidence class: MEASURED by ``stack/tests/test_refcv10_rl_train.py`` on the tiny refcv8-type CPU rig with a synthetic labeller; NOT measured on the real A1X-C.  Tier: T0 machinery.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from tanitad.refs import refcv10_rl as RL
from tanitad.refs import refcv10_rl_loss as LS
from tanitad.rl import ddv2_refcv10 as V

__all__ = ["POOL_N", "HOLD_N_LOGS", "ROW9_N", "ROW9_LIST_SHA256", "MIN_SETS_FOR_FAIL_CHECK", "MAX_MISSING_FRAC", "PLAN_NAMES", "RlInputError", "RlTrainError",
           "RlHalt", "RlTrainConfig", "PlanLayout", "plan_layout", "sha256_file", "sorted_tokens_sha256", "PoolSpec", "read_pool", "read_hold", "read_human",
           "Row9", "read_row9", "pool_dataset_indices", "check_batch_tokens", "RlLabelPipe", "make_labeller", "RlTrainState", "Proposal", "capture_forward",
           "propose", "finish", "micro_step", "FLAG_DEFAULTS", "CFG_LITERAL_DESTS", "PINNED_FILES", "is_on", "flags_set", "check_flags", "attach",
           "build_optimizer", "optimizer_problems", "PROBE_FRACTIONS", "probe_updates", "run_hash", "write_halt", "run"]

# ----------------------------------------------------------------------------------------------------------------------------------------- #
# literals (LITERALS_DECIDED_MM)                                                                                                             #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
POOL_N = 91_042                                   # row 2: pool clips (1,046 logs)
HOLD_N_LOGS = 108                                 # row 2 / RL-HOLD: the hold is 108 logs
ROW9_N = 410                                      # row 9: pool clips whose human plan fails NC or DAC
ROW9_LIST_SHA256 = "750b01b42e7a339a22d24cf615539b00e0fffea1071880b2559fbd5598bbd0a8"      # row 9: the list, read by sha256, a mismatch is refused
MIN_SETS_FOR_FAIL_CHECK = 200                     # plan sec. 2.3 item 5: the missing-label stop is judged after at least 200 sets
MAX_MISSING_FRAC = 0.02                           # PREREG sec. 8 control 9: labels missing on more than 2 % of clips stop the run
PLAN_NAMES = ("chains", "a1xc", "human", "bar")   # the ORDER of the plan blocks of one clip
DET_TOL = 1e-6                                    # the two scores of a human plan scored twice must agree to this


class RlInputError(ValueError):
    """A data file that is not the pinned one, or not what the pilot reads: refused, never repaired."""


class RlTrainError(RuntimeError):
    """A micro-step precondition that does not hold (frozen set, LEGAL stamp, layout, labels): a build defect, not a reading."""


class RlHalt(RuntimeError):
    """A condition the trainer LATCHES (HALT.json) rather than crashes on (a crash would be relaunched by the supervisor and loop).  ``rule`` is the HALT rule name:
    ``LABELS`` (labels missing on more than 2 % of sets, or the labeller unavailable) or ``FAIL-BUILD`` (a stale / misrouted label, a non-deterministic labeller)."""

    def __init__(self, rule: str, reason: str):
        super().__init__(f"[r10-rl-train] HALT {rule}: {reason}")
        self.rule, self.reason = rule, reason


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the config (a frozen dataclass: refuses undeclared attributes, for G-HYG)                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
_ARGS = {                                         # config field -> argparse dest (WPB_TRAINER_PLAN sec. 3 row F)
    "w_rl": "w_r10_rl", "kl_beta": "r10_rl_kl_beta", "gamma": "r10_rl_gamma", "dose": "r10_rl_dose", "groups": "r10_rl_groups", "k_top": "r10_rl_k_top",
    "k_rand": "r10_rl_k_rand", "accum": "r10_rl_accum", "grad_clip": "r10_rl_grad_clip", "halt_k1": "halt_k1", "halt_k2": "halt_k2", "seed": "seed",
    "batch": "batch", "veto_only": "r10_rl_veto_only"}


@dataclass(frozen=True, slots=True)
class RlTrainConfig:
    """The pilot's micro-step literals.  No field has a default that switches anything off: the argv names every one (``from_args`` refuses an absent dest)."""
    w_rl: float
    kl_beta: float
    gamma: float
    dose: str
    groups: int
    k_top: int
    k_rand: int
    accum: int
    grad_clip: float
    seed: int
    batch: int
    halt_k1: float | None = None
    halt_k2: float | None = None
    veto_only: bool = False                      # --r10-rl-veto-only (H-RL-VETO-1): the advantage has no positive part

    def __post_init__(self):
        if not isinstance(self.veto_only, bool):
            raise RlInputError(f"[r10-rl-train] config veto_only={self.veto_only!r} is not a bool")
        for n in ("w_rl", "kl_beta", "gamma", "grad_clip"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise RlInputError(f"[r10-rl-train] config {n}={v!r} is not a finite number")
        if self.w_rl < 0.0 or self.kl_beta < 0.0 or not 0.0 < self.gamma <= 1.0:
            raise RlInputError(f"[r10-rl-train] config w_rl={self.w_rl} kl_beta={self.kl_beta} gamma={self.gamma}: need w_rl, kl_beta >= 0 and 0 < gamma <= 1")
        if self.veto_only and not self.w_rl > 0.0:
            raise RlInputError("[r10-rl-train] veto_only with w_rl 0: the veto would be declared and reach no gradient")
        if self.groups < 2:
            raise RlInputError(f"[r10-rl-train] groups={self.groups}: a group of one has no relative signal")
        if self.k_top < 1 or self.k_rand < 0 or self.accum < 1 or self.batch < 1:
            raise RlInputError("[r10-rl-train] k_top >= 1, k_rand >= 0, accum >= 1, batch >= 1 required")
        if not self.grad_clip > 0.0:
            raise RlInputError(f"[r10-rl-train] grad_clip={self.grad_clip}: a clip of 0 or less is no clip")
        _dose(self.dose)                                                             # an unknown dose name is refused here

    @property
    def n_cand(self) -> int:
        return int(self.k_top) + int(self.k_rand)

    @property
    def layout(self) -> "PlanLayout":
        return plan_layout(self.n_cand, int(self.groups))

    @property
    def dose_obj(self) -> V.Dose:
        return _dose(self.dose)

    @classmethod
    def from_args(cls, args) -> "RlTrainConfig":
        """Every dest must be present on ``args`` (no ``getattr`` default: an argv that does not name a lever did not test it)."""
        kw, miss = {}, []
        for f, dest in _ARGS.items():
            if not hasattr(args, dest):
                miss.append(dest)
                continue
            kw[f] = getattr(args, dest)
        if miss:
            raise RlInputError(f"[r10-rl-train] the argv does not carry {miss}: a flag whose default disables it must be named")
        return cls(**kw)

    def validate_for_launch(self, *, pilot: bool = True) -> "RlTrainConfig":
        """The pilot arm: ``w_rl > 0`` and BOTH halt literals > 0 (LITERALS row 5d).  ``pilot=False`` is the A1X-C control (``w_rl == 0``)."""
        if pilot and not self.w_rl > 0.0:
            raise RlInputError("[r10-rl-train] the pilot needs --w-r10-rl > 0")
        if (not pilot) and self.w_rl != 0.0:
            raise RlInputError("[r10-rl-train] the control arm needs --w-r10-rl == 0")
        for n in ("halt_k1", "halt_k2"):
            v = getattr(self, n)
            if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(float(v)) and float(v) > 0.0):
                raise RlInputError(f"[r10-rl-train] {n}={v!r}: a halt whose literal is missing or 0 is OFF, refused")
        return self


def _dose(name: str) -> V.Dose:
    for d in V.DOSES:
        if d.name == name:
            return d
    raise RlInputError(f"[r10-rl-train] unknown dose {name!r} (known: {[d.name for d in V.DOSES]})")


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the 102-plan layout                                                                                                                       #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlanLayout:
    """Index map of the plans of ONE clip in the single labeller call.  ``blocks`` is ordered as :data:`PLAN_NAMES`."""
    k: int
    g: int
    blocks: tuple

    @property
    def n(self) -> int:
        return self.blocks[-1][1][1]

    def sl(self, name: str) -> slice:
        for nm, (a, b) in self.blocks:
            if nm == name:
                return slice(a, b)
        raise KeyError(name)

    def as_dict(self) -> dict:
        d = {nm: (a, b) for nm, (a, b) in self.blocks}
        d["n"] = self.n
        return d


def plan_layout(k: int, g: int) -> PlanLayout:
    """``k`` candidates x ``g`` samples + ``k`` of A1X-C's own plans + 1 human + 1 bar: 102 at k = 20, g = 4."""
    k, g = int(k), int(g)
    a = 0
    blocks = []
    for nm, w in zip(PLAN_NAMES, (k * g, k, 1, 1)):
        blocks.append((nm, (a, a + w)))
        a += w
    return PlanLayout(k=k, g=g, blocks=tuple(blocks))


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# readers (every one refuses a sha256 mismatch)                                                                                              #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sorted_tokens_sha256(tokens) -> str:
    """sha256 of the SORTED token list joined by newlines (== ``r10rl_inputs.token_doc``'s ``sha256_sorted_tokens``): order-free identity."""
    return hashlib.sha256("\n".join(sorted(str(t) for t in tokens)).encode()).hexdigest()


def _check_file_sha(path, want: str, what: str) -> None:
    if not want or not isinstance(want, str) or len(want) != 64:
        raise RlInputError(f"[r10-rl-train] {what}: no pinned sha256 ({want!r}); a file is never read unpinned")
    if not os.path.isfile(path):
        raise RlInputError(f"[r10-rl-train] {what}: {path!r} is not a file")
    got = sha256_file(path)
    if got != want.lower():
        raise RlInputError(f"[r10-rl-train] {what}: sha256 {got[:16]} != pinned {want[:16]}: refused")


def _load_json(path):
    with open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass(frozen=True)
class PoolSpec:
    tokens: tuple                                  # in file order
    sorted_sha256: str

    def __post_init__(self):
        object.__setattr__(self, "_set", frozenset(self.tokens))

    def __contains__(self, tok) -> bool:
        return tok in self._set                    # type: ignore[attr-defined]

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def token_set(self) -> frozenset:
        return self._set                           # type: ignore[attr-defined]


def read_pool(path, sha256: str, *, n_expected: int = POOL_N, sorted_sha256: str | None = None) -> PoolSpec:
    """The pool token list ``{"tokens": [...]}`` (or a bare list).  Refuses: file sha256, a count other than ``n_expected`` (91,042), duplicates, a doc ``count`` or
    ``sha256_sorted_tokens`` that disagrees with the tokens it carries, and a ``sorted_sha256`` pin (the identity of the token SET) that differs."""
    _check_file_sha(path, sha256, "pool list")
    doc = _load_json(path)
    toks = doc["tokens"] if isinstance(doc, dict) else doc
    if not isinstance(toks, list) or not all(isinstance(t, str) and t for t in toks):
        raise RlInputError("[r10-rl-train] pool list: not a list of token strings")
    if len(set(toks)) != len(toks):
        raise RlInputError(f"[r10-rl-train] pool list: {len(toks) - len(set(toks))} duplicate tokens")
    if len(toks) != int(n_expected):
        raise RlInputError(f"[r10-rl-train] pool list holds {len(toks)} tokens, the pilot's pool is {n_expected}: refused")
    got = sorted_tokens_sha256(toks)
    if isinstance(doc, dict):
        if "count" in doc and int(doc["count"]) != len(toks):
            raise RlInputError(f"[r10-rl-train] pool list: its count {doc['count']} != {len(toks)} tokens")
        if "sha256_sorted_tokens" in doc and doc["sha256_sorted_tokens"] != got:
            raise RlInputError("[r10-rl-train] pool list: its sha256_sorted_tokens is not the sha256 of the tokens it carries")
    if sorted_sha256 is not None and got != sorted_sha256.lower():
        raise RlInputError(f"[r10-rl-train] pool list: sorted-token sha256 {got[:16]} != pinned {sorted_sha256[:16]}: refused")
    return PoolSpec(tokens=tuple(toks), sorted_sha256=got)


def read_hold(path, sha256: str, *, n_expected: int | None = HOLD_N_LOGS) -> frozenset:
    """``RL_HOLD_LOGS.txt`` (one log name per line, or a JSON list) -> the set of held log names."""
    _check_file_sha(path, sha256, "hold list")
    txt = open(path, "rt", encoding="utf-8").read()
    names = json.loads(txt) if txt.lstrip().startswith("[") else txt.splitlines()
    names = [str(x).strip() for x in names if str(x).strip()]
    if len(set(names)) != len(names):
        raise RlInputError("[r10-rl-train] hold list: duplicate log names")
    if n_expected is not None and len(names) != int(n_expected):
        raise RlInputError(f"[r10-rl-train] hold list holds {len(names)} logs, the hold is {n_expected}: refused")
    return frozenset(names)


def _knots(tok: str, v, what: str) -> np.ndarray:
    a = np.asarray(v, np.float64)
    if a.shape != (8, 2) or not np.isfinite(a).all():
        raise RlInputError(f"[r10-rl-train] {what}: the plan of one token is {a.shape} or non-finite (need finite [8, 2])")
    return a


def _read_plans(path, sha256: str, what: str) -> dict:
    _check_file_sha(path, sha256, what)
    doc = _load_json(path)
    if not isinstance(doc, dict):
        raise RlInputError(f"[r10-rl-train] {what}: not a {{token: [[x, y] x 8]}} mapping")
    return {str(t): _knots(t, v, what) for t, v in doc.items()}


def read_human(path, sha256: str, pool: PoolSpec) -> dict:
    """The pool human plans ``{token: [8, 2]}``.  Must cover EVERY pool token (a clip without a bar plan could not be scored), refused otherwise."""
    plans = _read_plans(path, sha256, "human plans")
    miss = [t for t in pool.tokens if t not in plans]
    if miss:
        raise RlInputError(f"[r10-rl-train] human plans: {len(miss)} of {len(pool)} pool tokens have no human plan: refused")
    return {t: plans[t] for t in pool.tokens}


@dataclass(frozen=True)
class Row9:
    tokens: frozenset
    knots: dict                                    # token -> A1X-C's deployed pick knots [8, 2]


def read_row9(list_path, knots_path, knots_sha256: str, pool: PoolSpec, *, list_sha256: str = ROW9_LIST_SHA256, n_expected: int = ROW9_N) -> Row9:
    """The 410 row-9 clips (list read by sha256, row 9) and A1X-C's pick knots for them (row 15).  Refuses a list that is not in the pool, a count other than
    ``n_expected``, and a knots file whose keys are not exactly the list."""
    _check_file_sha(list_path, list_sha256, "row-9 list")
    doc = _load_json(list_path)
    toks = doc["tokens"] if isinstance(doc, dict) else doc
    if not isinstance(toks, list) or not all(isinstance(t, str) for t in toks) or len(set(toks)) != len(toks):
        raise RlInputError("[r10-rl-train] row-9 list: not a list of distinct token strings")
    if len(toks) != int(n_expected):
        raise RlInputError(f"[r10-rl-train] row-9 list holds {len(toks)} tokens, row 9 names {n_expected}: refused")
    out = [t for t in toks if t not in pool]
    if out:
        raise RlInputError(f"[r10-rl-train] row-9 list: {len(out)} tokens are not in the pool: refused")
    knots = _read_plans(knots_path, knots_sha256, "row-9 pick knots")
    if set(knots) != set(toks):
        raise RlInputError(f"[r10-rl-train] row-9 pick knots: keys differ from the list ({len(set(knots) ^ set(toks))} tokens): refused")
    return Row9(tokens=frozenset(toks), knots=knots)


def pool_dataset_indices(ds_tokens, pool: PoolSpec) -> list:
    """Indices of the dataset rows whose token is in the pool, in dataset order.  Refuses unless EXACTLY the pool is found (the trainer's set minus RL-HOLD IS the pool)."""
    idx = [i for i, t in enumerate(ds_tokens) if t in pool]
    found = {ds_tokens[i] for i in idx}
    if len(idx) != len(pool) or len(found) != len(pool) or found != pool.token_set:
        raise RlInputError(f"[r10-rl-train] the dataset holds {len(idx)} pool rows ({len(found)} distinct) for a pool of {len(pool)}: refused")
    return idx


def check_batch_tokens(tokens, pool: PoolSpec, token_to_log, hold_logs: frozenset) -> None:
    """The second, independent RL-HOLD guard: every token of a micro-batch is in the pool, and none belongs to a hold log."""
    for t in tokens:
        if t not in pool:
            raise RlTrainError(f"[r10-rl-train] a batch token is not in the pool: refused")
        lg = token_to_log(t) if callable(token_to_log) else token_to_log[t]
        if lg in hold_logs:
            raise RlTrainError("[r10-rl-train] a batch token belongs to an RL-HOLD log: refused")


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the labeller, asynchronous                                                                                                                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def make_labeller(cfg: RlTrainConfig, *, backend: str = "pdm", workers: int = 10, code_dir: str = "", timeout_s: float = 900.0, python: str | None = None):
    """The ``OnlineLabeller`` for this run with ``n_cand`` pinned to the layout (102): never 0, so a wrong layout is loud at the first call."""
    from tanitad.refs import refcv10_labeller as L
    return L.OnlineLabeller(backend=backend, workers=workers, code_dir=code_dir, timeout_s=timeout_s, python=python, n_cand=cfg.layout.n)


class RlLabelPipe:
    """ONE background thread around ``labeller.label``: ``submit`` a micro-step's plans, ``collect`` its labels (in order).  At most one micro-step in flight
    (a second ``submit`` is refused).  The missing-label stop (``n_no_parts + n_failed`` over sets, after >= 200 sets, > 2 %) is judged HERE, because the labeller's own
    guard counts exceptions only (a missing parts file is not rate-guarded there).  Failures surface as :class:`RlHalt` so the trainer latches them."""

    def __init__(self, labeller, layout: PlanLayout, *, min_sets: int = MIN_SETS_FOR_FAIL_CHECK, max_missing_frac: float = MAX_MISSING_FRAC):
        n = int(getattr(labeller, "n_cand", 0))
        if n != layout.n:
            raise RlTrainError(f"[r10-rl-train] the labeller pins n_cand={n}, the layout has {layout.n} plans per clip (0 would pin on the first fan: refused)")
        self.labeller, self.layout = labeller, layout
        self.min_sets, self.max_frac = int(min_sets), float(max_missing_frac)
        self.tot_sets = self.tot_missing = 0
        self._ex = cf.ThreadPoolExecutor(1)
        self._fut = None
        self._sub_t = 0.0

    @property
    def in_flight(self) -> bool:
        return self._fut is not None

    def submit(self, prop: "Proposal") -> None:
        if self._fut is not None:
            raise RlTrainError("[r10-rl-train] a micro-step is already in flight (at most one): collect it first")
        if prop.knots.shape[1] != self.layout.n:
            raise RlTrainError(f"[r10-rl-train] {prop.knots.shape[1]} plans per clip, the layout says {self.layout.n}")
        self._sub_t = time.perf_counter()
        self._fut = self._ex.submit(self.labeller.label, list(prop.metas), prop.knots)

    def collect(self):
        """-> ``(labels [B, n, 5] f32, mask [B] f32, info)`` of the micro-step in flight, or ``None`` if none is."""
        if self._fut is None:
            return None
        fut, self._fut = self._fut, None
        t0 = time.perf_counter()
        try:
            labels, mask, info = fut.result()
        except RuntimeError as e:
            msg = str(e)
            raise RlHalt("FAIL-BUILD" if "IDENTITY" in msg else "LABELS", msg[:300]) from e
        info = dict(info)
        info["collect_wait_s"] = time.perf_counter() - t0
        info["label_total_s"] = time.perf_counter() - self._sub_t
        self.tot_sets += int(mask.shape[0])
        self.tot_missing += int((np.asarray(mask) < 0.5).sum())
        if self.tot_sets >= self.min_sets and self.tot_missing / self.tot_sets > self.max_frac:
            raise RlHalt("LABELS", f"labels missing on {self.tot_missing} of {self.tot_sets} sets (> {100 * self.max_frac:.1f} %)")
        return labels, mask, info

    def close(self) -> None:
        self._ex.shutdown(wait=False, cancel_futures=True)
        self._fut = None


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# state, proposal, finish                                                                                                                   #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@dataclass
class RlTrainState:
    """Everything a micro-step needs besides the model and the batch.  ``reference`` is a :class:`GenReference` built from the INIT SOURCE's gen tensors (B4), never
    from the live model after a resume."""
    cfg: RlTrainConfig
    reference: LS.GenReference
    pipe: RlLabelPipe
    human: dict
    row9: Row9
    pool: PoolSpec | None = None
    hold_logs: frozenset = frozenset()
    token_to_log: object = None
    require_legal_row: bool = True
    counters: dict = field(default_factory=lambda: {"n_clips": 0, "n_labelled": 0, "n_unlabelled": 0, "n_microsteps": 0})

    def __post_init__(self):
        if not isinstance(self.reference, LS.GenReference):
            raise RlTrainError("[r10-rl-train] reference must be a GenReference (built from the init source's gen tensors)")
        if self.pipe.layout != self.cfg.layout:
            raise RlTrainError("[r10-rl-train] the label pipe's layout is not the config's")


@dataclass
class Proposal:
    micro_idx: int
    metas: list
    tokens: list
    inputs: V.SamplerInputsV10
    layout: V.Layout
    rec: V.ChainRecord
    ref_rec: V.ChainRecord
    cand: np.ndarray                              # [B, K] candidate indices
    knots: np.ndarray                             # [B, n, 8, 2] float64: the plans the labeller scores
    row9: np.ndarray                              # [B] bool
    propose_s: float = 0.0


def _tok_hash(*parts) -> int:
    import r10rl_probe                           # stage 0's own helper (stack/scripts), so the candidate draw is the one stage 0 made
    return r10rl_probe.tok_hash(*parts)


def capture_forward(model, forward_call):
    """Run ``forward_call()`` (the eval forward of one micro-batch) under ``capture_sampler_inputs`` and ``no_grad``.  -> ``(out, SamplerInputsV10)``.
    Exactly one capture, in eval mode, or it raises (the binding is unreachable from this caller)."""
    if model.training:
        raise RlTrainError("[r10-rl-train] the model is in train mode: the LEGAL rows and the deployed ladder exist only in eval mode")
    dec = model.core.decoder
    with V.capture_sampler_inputs(dec) as recs, torch.no_grad():
        out = forward_call()
    if len(recs) != 1:
        raise RlTrainError(f"[r10-rl-train] {len(recs)} sampler captures (must be exactly 1)")
    return out, recs[0]


def _rank_inputs(out: dict):
    if out is None or out.get("sel_score_v3") is None:
        raise RlTrainError("[r10-rl-train] the forward emitted no sel_score_v3 (the rank key); is the model the split A1X-C build?")
    sc = out["sel_score_v3"].detach().float().cpu().numpy().astype(np.float64)
    keeps = [None if out.get(k) is None else out[k].detach().cpu().numpy().astype(bool) for k in ("reach_keep", "ceil_keep", "r8_emit_keep")]
    return sc, keeps


def _precheck(model, state: RlTrainState) -> None:
    if state.require_legal_row and getattr(model, "_r8_legal_row", False) is not True:
        raise RlTrainError("[r10-rl-train] model._r8_legal_row is not True: the policy would train on nav arguments that never exist at deployment")
    bad = RL.check_trainable(RL.trainable_names(model), model)
    if bad:
        raise RlTrainError(f"[r10-rl-train] the trainable set is not the gen list ({len(bad)} differences, first: {bad[0]})")


def propose(model, state: RlTrainState, out: dict, inputs: V.SamplerInputsV10, metas: list, micro_idx: int) -> Proposal:
    """The model half of a micro-step (no grad): candidates, exploration chains, reference chain, the 102 plans of every clip."""
    t0 = time.perf_counter()
    cfg, lay = state.cfg, state.cfg.layout
    b = int(inputs.bank.shape[0])
    if len(metas) != b:
        raise RlTrainError(f"[r10-rl-train] {len(metas)} metas for a captured batch of {b}")
    _precheck(model, state)
    tokens = [str(m["token"]) for m in metas]
    if state.pool is not None:
        check_batch_tokens(tokens, state.pool, state.token_to_log if state.token_to_log is not None else (lambda t: ""), state.hold_logs)
    missing = [t for t in tokens if t not in state.human]
    if missing:
        raise RlTrainError(f"[r10-rl-train] {len(missing)} batch tokens have no human plan")
    dec = model.core.decoder
    score, keeps = _rank_inputs(out)
    n = int(inputs.bank.shape[1])
    if score.shape != (b, n):
        raise RlTrainError(f"[r10-rl-train] sel_score_v3 {score.shape} != [B={b}, N={n}]")
    cand = np.zeros((b, cfg.n_cand), np.int64)
    for i, tok in enumerate(tokens):
        masked = V.rank_key_masked(score[i], [None if k is None else k[i] for k in keeps])
        cand[i] = V.select_candidates(masked, np.random.default_rng(_tok_hash(tok, "r10rl-cand", cfg.seed)), cfg.k_top, cfg.k_rand)
    dev = inputs.bank.device
    cand_t = torch.as_tensor(cand, device=dev)
    cols = LS.chain_cols(cand_t, cfg.groups)
    layout = V.Layout.subset(cols)
    gen = torch.Generator().manual_seed(_tok_hash("r10rl-explore", cfg.seed, int(micro_idx)))            # (seed, micro-step): a resume re-derives it, no state to save
    z = V.draw_std_normals(b, cfg.n_cand * cfg.groups, len(V.dd_pairs(dec, inputs.steps)), gen).to(dev)
    e = V.offsets_from_std(z, cfg.dose_obj, dec.cfg.control_norm)
    rec = V.run_chain(dec, inputs, layout, e)
    ref_rec = LS.reference_chain(dec, inputs, model, state.reference)
    chains = rec.fan.float().cpu().numpy().astype(np.float64)                                              # [B, K*G, 8, 2]
    fan_ref = ref_rec.fan.float().cpu().numpy().astype(np.float64)                                         # [B, N, 8, 2]
    a1xc = np.stack([fan_ref[i, cand[i]] for i in range(b)])                                               # [B, K, 8, 2]
    human = np.stack([state.human[t] for t in tokens])[:, None]                                            # [B, 1, 8, 2]
    is9 = np.array([t in state.row9.tokens for t in tokens], bool)
    bar = np.stack([state.row9.knots[t] if r else state.human[t] for t, r in zip(tokens, is9)])[:, None]   # [B, 1, 8, 2]
    knots = np.concatenate([chains, a1xc, human, bar], axis=1)
    if knots.shape[1] != lay.n:
        raise RlTrainError(f"[r10-rl-train] {knots.shape[1]} plans per clip, the layout says {lay.n}")
    return Proposal(micro_idx=int(micro_idx), metas=list(metas), tokens=tokens, inputs=inputs, layout=layout, rec=rec, ref_rec=ref_rec, cand=cand, knots=knots,
                    row9=is9, propose_s=time.perf_counter() - t0)


def _backward(total: Tensor, accum: int) -> None:
    if total.requires_grad:
        (total / float(accum)).backward()


def finish(model, state: RlTrainState, prop: Proposal, labels, mask, info: dict | None = None, *, backward: bool = True, loss_kw: dict | None = None) -> dict:
    """The loss half: mask the clips the labeller could not score, take the bar from the labelled slots, call the LANDED loss, backward ``total / accum``.

    * A clip with ``mask == 0`` is removed from the loss: its terms become all-ones (equal rewards, nothing vetoed: advantage exactly 0, so it adds exactly 0 to the RL term and
      its gradient), the RL mean is taken over the LABELLED clips (``B / n_labelled``) and its KL is left out.  No clip labelled -> no loss is built, ``out["live"]`` is False, the
      gradient is untouched (exactly 0.0).
    * ``loss_kw`` carries the ablation switches of the landed loss (``use_bar`` / ``use_terms`` / ``veto``): the controls of PREREG sec. 8 and nothing else; a launch never passes it."""
    cfg, lay = state.cfg, state.cfg.layout
    b = len(prop.tokens)
    lab_np = np.asarray(labels, np.float32)
    msk_np = np.asarray(mask, np.float32)
    if lab_np.shape != (b, lay.n, 5) or msk_np.shape != (b,):
        raise RlTrainError(f"[r10-rl-train] labels {lab_np.shape} / mask {msk_np.shape} for B={b}, layout {lay.n}")
    lab_ok = msk_np > 0.5
    if not np.isfinite(lab_np[lab_ok]).all():
        raise RlTrainError("[r10-rl-train] non-finite labels on a labelled clip")
    n_lab = int(lab_ok.sum())
    st = state.counters
    st["n_clips"] += b
    st["n_labelled"] += n_lab
    st["n_unlabelled"] += b - n_lab
    st["n_microsteps"] += 1
    dev = prop.inputs.bank.device
    k, g = lay.k, lay.g
    stats = {"n_clips": b, "n_labelled": n_lab, "n_unlabelled": b - n_lab, "n_row9": int(prop.row9.sum()), "propose_s": prop.propose_s, "w_rl": cfg.w_rl}
    for kk in ("latency_s", "collect_wait_s", "label_total_s"):
        if info and kk in info:
            stats[kk] = float(info[kk])
    if n_lab == 0:
        z = torch.zeros((), device=dev)
        return {"total": z, "rl": z, "kl": z, "live": False, "veto_only": False, "reward_labelled": None, **stats}
    lab = torch.as_tensor(lab_np, device=dev)
    ok = torch.as_tensor(lab_ok, device=dev)
    terms = lab[:, lay.sl("chains")].reshape(b, k, g, 5).clone()
    base = lab[:, lay.sl("a1xc")].clone()
    pdms_h = V.pdms_from_terms(lab[:, lay.sl("human")][:, 0])                    # [B] human plan, slot 100
    pdms_b = V.pdms_from_terms(lab[:, lay.sl("bar")][:, 0])                      # [B] the bar plan, slot 101 (the pick on row-9 clips, else the human plan again)
    plain = torch.as_tensor(~prop.row9, device=dev) & ok
    if bool(plain.any()):
        dev_h = float((pdms_h[plain] - pdms_b[plain]).abs().max())              # a human plan scored twice must score twice the same
        stats["bar_det_dev"] = dev_h
        if dev_h > DET_TOL:
            raise RlHalt("FAIL-BUILD", f"the human plan scored twice differs by {dev_h:.3g} (> {DET_TOL:g}): the labeller is not deterministic")
    bar = pdms_b.clone()
    nh = ok & (lab[:, lay.sl("human")][:, 0, 0] >= 1.0 - 1e-6) & (lab[:, lay.sl("human")][:, 0, 1] >= 1.0 - 1e-6)
    stats["human_nc_dac_pass"] = float(nh[ok].float().mean())                      # PREREG sec. 8 control 10: >= 0.95 pooled
    # the unlabelled clips leave the loss: neutral terms (all ones -> equal rewards, no veto -> advantage exactly 0)
    neutral = ~ok
    terms[neutral] = 1.0
    base[neutral] = 1.0
    bar[neutral] = -1.0
    kw = dict(loss_kw or {})
    kw.setdefault("positive", not cfg.veto_only)                                   # --r10-rl-veto-only: no positive advantage
    o = LS.r10rl_loss(model.core.decoder, prop.inputs, prop.layout, prop.rec, cfg.dose_obj, terms=terms, terms_base=base, reward_bar=bar, ref_rec=prop.ref_rec,
                      w_rl=cfg.w_rl, beta=cfg.kl_beta, gamma=cfg.gamma, **kw)
    if cfg.veto_only and o["frac_positive"] != 0.0:                                # the lever RUNS, not only exists: a declared veto-only arm that rewards anything stops
        raise RlTrainError(f"[r10-rl-train] --r10-rl-veto-only, but {o['frac_positive']:.4f} of the advantages are positive: the loss is not veto-only")
    frac_keys = ("frac_admitted", "frac_admitted_bar", "frac_admitted_terms")
    if n_lab == b:
        total, rl, kl = o["total"], o["rl"], o["kl"]
        fr = {kk: o[kk] for kk in frac_keys}
    else:
        scale = b / n_lab
        rl = o["rl"] * scale                                                       # neutral clips contribute exactly 0: the mean over the labelled clips
        kl = o["kl_b"][ok].mean()                                                  # their KL left out
        total = cfg.w_rl * rl + cfg.kl_beta * kl
        fr = {kk: (None if o[kk] is None else (o[kk] * b - (b - n_lab)) / n_lab) for kk in frac_keys}    # neutral rows were admitted by construction: take them out
    res = {"total": total, "rl": rl, "kl": kl, "rl_term": cfg.w_rl * rl, "kl_term": cfg.kl_beta * kl, "live": True, "advantage": o["advantage"],
           "reward": o["reward"], "reward_mean": o["reward_mean"], "reward_bar": bar.detach(), "veto_only": bool(o["veto_only"]),
           "k2": float(V.k2_out_of_box_share(prop.rec.u_final[ok])), "n_cand": o["n_cand"], **stats, **fr,
           # LITERALS row 18: the mean chain reward (PDMS, 0..1) over the LABELLED clips ONLY -- an unlabelled clip carries neutral all-ones terms, i.e. PDMS 1.0
           "reward_labelled": float(o["reward"][ok].detach().to(torch.float64).mean())}
    for kk in ("frac_veto", "frac_nonzero", "frac_positive"):
        res[kk] = o[kk] * b / n_lab                                                 # an indicator mean: neutral rows are 0
    if backward:
        _backward(total, cfg.accum)
    return res


def micro_step(model, state: RlTrainState, out: dict, inputs: V.SamplerInputsV10, metas: list, micro_idx: int, *, backward: bool = True,
               loss_kw: dict | None = None) -> dict:
    """propose -> label (one call, blocking) -> finish.  The pipelined loop of the trainer calls the three parts itself."""
    prop = propose(model, state, out, inputs, metas, micro_idx)
    state.pipe.submit(prop)
    labels, mask, info = state.pipe.collect()
    return finish(model, state, prop, labels, mask, info, backward=backward, loss_kw=loss_kw)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# WP-B2 part 1: the flags, the build hook, the optimiser (WPB_TRAINER_PLAN sec. 3 rows F, B1, O).  Thin hooks: the trainer calls these only.     #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
#: every ``--r10-rl*`` argparse dest of the mode -> its argparse DEFAULT (the zero-default invariant: OFF leaves every existing arm byte-identical).  ``None`` = the literal
#: has NO default: the argv must name it (``attach`` refuses an absent one); ``w_r10_rl`` 0.0 = off, named in the argv of every RL arm.
FLAG_DEFAULTS = {
    "w_r10_rl": 0.0, "r10_rl_kl_beta": None, "r10_rl_gamma": None, "r10_rl_dose": None, "r10_rl_groups": None, "r10_rl_k_top": None, "r10_rl_k_rand": None,
    "r10_rl_accum": None, "r10_rl_grad_clip": None, "halt_k1": None, "halt_k2": None, "r10_rl_init": None, "r10_rl_init_md5": None, "r10_rl_pool": None,
    "r10_rl_pool_sha256": None, "r10_rl_hold": None, "r10_rl_hold_sha256": None, "r10_rl_human": None, "r10_rl_human_sha256": None, "r10_rl_row9": None,
    "r10_rl_row9_sha256": None, "r10_rl_row9_knots": None, "r10_rl_row9_knots_sha256": None, "r10_rl_probe_tokens": None, "r10_rl_probe_tokens_sha256": None,
    "r10_rl_probe_base": None, "r10_rl_probe_base_sha256": None, "r10_rl_probe_code": None, "r10_rl_veto_only": False}
#: the literals that feed ``RlTrainConfig`` (a ``None`` here is an argv that did not name the lever)
CFG_LITERAL_DESTS = ("r10_rl_kl_beta", "r10_rl_gamma", "r10_rl_dose", "r10_rl_groups", "r10_rl_k_top", "r10_rl_k_rand", "r10_rl_accum", "r10_rl_grad_clip", "halt_k1", "halt_k2")
#: file flag -> the flag that pins it (sha256, or md5 for the init checkpoint): a path without its hash (or the hash without the path) is refused
PINNED_FILES = {"r10_rl_init": "r10_rl_init_md5", "r10_rl_pool": "r10_rl_pool_sha256", "r10_rl_hold": "r10_rl_hold_sha256", "r10_rl_human": "r10_rl_human_sha256",
                "r10_rl_row9": "r10_rl_row9_sha256", "r10_rl_row9_knots": "r10_rl_row9_knots_sha256", "r10_rl_probe_tokens": "r10_rl_probe_tokens_sha256",
                "r10_rl_probe_base": "r10_rl_probe_base_sha256"}
LR_GROUP = "gen"


def is_on(args) -> bool:
    return bool(getattr(args, "r10_rl", False))


def flags_set(args) -> list:
    """The ``--r10-rl*`` / ``--w-r10-rl`` / ``--halt-k*`` dests whose value differs from the argparse default (what the argv named)."""
    return sorted(d for d, dflt in FLAG_DEFAULTS.items() if getattr(args, d, dflt) != dflt)


def check_flags(args) -> None:
    """Both directions.  OFF: any RL flag set is refused (a lever of a mode that is off would be stamped and do nothing).  ON: ``--r10-rl-split``, every config literal named,
    each file flag and its hash named together.  Raises :class:`RlInputError`."""
    named = flags_set(args)
    if not is_on(args):
        if named:
            raise RlInputError(f"[r10-rl-train] {named} are set without --r10-rl: a lever of a mode that is off is refused, never ignored")
        return
    if not bool(getattr(args, "r10_rl_split", False)):
        raise RlInputError("[r10-rl-train] --r10-rl needs --r10-rl-split (the gen / rank split of the last decoder layer): without it there is no gen list to train")
    miss = [d for d in CFG_LITERAL_DESTS if getattr(args, d, None) is None]
    if miss:
        raise RlInputError(f"[r10-rl-train] the argv does not name {miss}: a literal with no default must be in the argv, or the arm did not test it")
    for f, h in PINNED_FILES.items():
        if (getattr(args, f, None) is None) != (getattr(args, h, None) is None):
            raise RlInputError(f"[r10-rl-train] --{f.replace('_', '-')} and --{h.replace('_', '-')} must be given together: a file is read by its hash or not at all")


def _check_wd(args) -> None:
    wd = getattr(args, "weight_decay", None)
    if wd is None or isinstance(wd, bool) or float(wd) != 0.0:
        raise RlInputError(f"[r10-rl-train] --weight-decay {wd!r}: the RL optimiser has weight decay 0.0 (decay would pull the policy toward zero, not toward the reference); "
                           "the argv must name --weight-decay 0")


#: the ROOT freeze record ``declared_vs_built.check_grad_unreachable`` reads BY NAME (``declared_vs_built._R10RL_ATTR``; the map-only / r9 pattern):
#: its ``modules`` are the ONLY trainable subtrees, so every parameter outside them is frozen BY DECLARATION.  MEASURED on Thor 2026-12-16: without it the
#: real trainer (G-DVB, before the first step) refused the first RL launch with 820 undeclared frozen parameters (D-R10RL-KTRL-DVB-1).
FREEZE_ATTR = "_tanitad_r10rl_freeze"


def freeze_record(model) -> dict:
    """``{flag, modules, n_gen_tensors}``: the gen prefixes of the BUILT split model (dot-free module paths, only those that hold a gen tensor)."""
    gen = RL.gen_tensor_names(model)
    last = RL.last_layer_index(model)
    mods = [t.format(L=last).rstrip(".") for t in RL.GEN_PREFIX_TEMPLATES if any(n.startswith(t.format(L=last)) for n in gen)]
    return {"flag": "--r10-rl", "modules": mods, "n_gen_tensors": len(gen)}


def attach(model, args):
    """The build hook (plan row B1).  OFF: refuses a stray RL flag, touches nothing, returns None.  ON: the checks above, ``--weight-decay 0``, the built model is split, the
    config is built from the argv (``w_rl > 0`` is the pilot, ``w_rl == 0`` the control; both halt literals > 0 either way), ``freeze_all_but_gen`` once, the NavSim LEGAL row
    stamped (``model._r8_legal_row = True``: eval forwards then read the deployed nav arguments), ``model._r10rl_cfg`` set.  Returns the config.  No file is read."""
    check_flags(args)
    if not is_on(args):
        return None
    _check_wd(args)
    if not RL.is_split(model):
        raise RlTrainError("[r10-rl-train] --r10-rl: the built model is not split (no rl_rank): the split flag did not reach the decoder")
    cfg = RlTrainConfig.from_args(args)
    cfg.validate_for_launch(pilot=cfg.w_rl > 0.0)
    RL.freeze_all_but_gen(model)
    model._r8_legal_row = True
    model._r10rl_cfg = cfg
    setattr(model, FREEZE_ATTR, freeze_record(model))    # G-DVB reads it BY NAME: the freeze above is DECLARED (D-R10RL-KTRL-DVB-1)
    # the eval-forward stamp the SUPERVISED loop sets in its per-step body (refc_v3_train: `model._r8_no_rc = ...`), which the RL launch returns before and so never
    # reached.  MEASURED on Thor 2026-12-16 (KT-RL, D-R10RL-KTRL-DVB-1): without it the trainer path fed `r8_rc`, which the deployed --r8-no-rc model never reads
    model._r8_no_rc = bool(getattr(args, "r8_no_rc", False))
    return cfg


def build_optimizer(model, args) -> "torch.optim.Optimizer":
    """Plan row O: ONE AdamW group ``gen`` = exactly the gen tensors, ``weight_decay=0.0``, ``lr=args.lr``.  Refuses unless the model was attached, the argv names weight decay 0
    and the result passes :func:`optimizer_problems`."""
    _check_wd(args)
    if getattr(model, "_r10rl_cfg", None) is None:
        raise RlTrainError("[r10-rl-train] build_optimizer before attach(): the model is not an RL build")
    names = RL.trainable_names(model)
    bad = RL.check_trainable(names, model)
    if bad:
        raise RlTrainError(f"[r10-rl-train] the trainable set is not the gen list ({len(bad)} differences, first: {bad[0]})")
    params = dict(model.named_parameters())
    opt = torch.optim.AdamW([{"params": [params[n] for n in names], "name": LR_GROUP, "lr": float(args.lr), "weight_decay": 0.0}], lr=float(args.lr), weight_decay=0.0)
    probs = optimizer_problems(opt, model, args)
    if probs:
        raise RlTrainError("[r10-rl-train] " + "; ".join(probs))
    return opt


def optimizer_problems(opt, model, args) -> list:
    """The optimiser that WILL RUN against the recipe: AdamW, one group named ``gen``, weight decay 0.0 on the group and the default, lr == ``--lr``, held names == the literal gen list."""
    out = []
    if type(opt).__name__ != "AdamW":
        out.append(f"optimizer is {type(opt).__name__}, the RL recipe is AdamW")
    if len(opt.param_groups) != 1 or opt.param_groups[0].get("name") != LR_GROUP:
        out.append(f"param groups are {[g.get('name') for g in opt.param_groups]}, the recipe is exactly one group {LR_GROUP!r}")
    for g in opt.param_groups:
        if float(g.get("weight_decay", -1.0)) != 0.0:
            out.append(f"group {g.get('name')!r} weight_decay {g.get('weight_decay')} != 0.0")
        if abs(float(g["lr"]) - float(args.lr)) > 1e-12:
            out.append(f"group {g.get('name')!r} lr {g['lr']} != --lr {args.lr}")
    if float(opt.defaults.get("weight_decay", -1.0)) != 0.0:
        out.append(f"optimizer default weight_decay {opt.defaults.get('weight_decay')} != 0.0")
    out += RL.check_trainable(RL.optimizer_names(model, opt), model)
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# WP-B2 part 2a: the update loop (WPB_TRAINER_PLAN sec. 3 rows L, E, H, T).  The data source, the init warm start, ckpt / resume and the probe     #
# subprocess are part 2b / B3: this loop takes an INJECTED batch iterator and a probe CALLABLE.                                                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
PROBE_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)       # LITERALS row 2: probes after 20 / 40 / 60 / 80 / 100 % of the updates (284, 569, 853, 1,138, 1,422 of 1,422)
HALT_VERDICT = "HALTED (PREREG_R10RL sec. 4 / WPB_TRAINER_PLAN row H)"


def probe_updates(total: int) -> tuple:
    """The 1-based update counts after which the in-run probe runs: ``round(f * total)`` (284, 569, 853, 1,138, 1,422 at 1,422)."""
    return tuple(sorted({max(1, int(math.floor(f * int(total) + 0.5))) for f in PROBE_FRACTIONS}))


def run_hash(args) -> str:
    """A hash of the RL argv (every RL dest + lr / steps / batch / seed / ema-decay): the latch and the checkpoint carry it."""
    keys = list(FLAG_DEFAULTS) + ["lr", "steps", "batch", "seed", "ema_decay", "weight_decay", "warmup"]
    if not getattr(args, "r10_rl_veto_only", False):
        keys.remove("r10_rl_veto_only")                # added after nt-r10rl-s0: an argv without it keeps the hash its checkpoints carry
    d = {k: (None if getattr(args, k, None) is None else str(getattr(args, k))) for k in sorted(keys)}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def write_halt(out_dir, fired: list, update: int, rhash: str) -> dict:
    """Latch a tripped kill-switch: ``HALT.json`` {rule, value, threshold, update, step, reason, verdict, run_hash, utc} + ``STOP``.  ``sup_refcv7.sh`` reads ``rule``, ``value``,
    ``reason`` and ``step`` back from it and exits 8; it never relaunches.  ``fired`` = dicts as :func:`halt_check_r10` returns them (the first is the headline)."""
    out_dir = os.fspath(out_dir)
    first = dict(fired[0])
    rec = {"halted": True, "rule": str(first["rule"]), "value": first.get("value"), "threshold": first.get("threshold"), "update": int(update), "step": int(update),
           "reason": str(first.get("reason", "")), "verdict": HALT_VERDICT, "run_hash": rhash, "also": [dict(f) for f in fired[1:]],
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "HALT.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=float)
    with open(os.path.join(out_dir, "STOP"), "w", encoding="utf-8") as fh:
        fh.write(f"halt: {rec['reason']}\n")
    return rec


DOSE_FILE = "DOSE.json"
HALT_STATUS_FILE = "halt_status.json"


def _write_json_atomic(path, rec: dict) -> None:
    tmp = os.fspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=float)
    os.replace(tmp, os.fspath(path))


def _mean_or_none(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def write_dose(out_dir) -> dict | None:
    """LITERALS row 18: ``DOSE.json`` = ``{"reward_first_tenth", "reward_last_tenth"}``, the means of the per-update labelled-clip chain reward (PDMS units 0..1, the
    ``reward_labelled`` of each ``update`` row of ``metrics.jsonl``) over the first and the last ``max(1, round(0.1 n))`` updates run (``n`` = updates with a reward;
    a resumed run counts the earlier segments, because the file is appended).  Read from the metrics so a clean finish and a halt use one code path.
    -> the record, or ``None`` (and no file) when no update carries a reward (nothing was labelled: there is no dose to state)."""
    path = os.path.join(os.fspath(out_dir), "metrics.jsonl")
    by_u = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("kind") == "update" and r.get("reward_labelled") is not None:
                    by_u[int(r["update"])] = float(r["reward_labelled"])
    if not by_u:
        return None
    seq = [by_u[u] for u in sorted(by_u)]
    t = max(1, int(round(0.1 * len(seq))))
    rec = {"reward_first_tenth": float(np.mean(seq[:t])), "reward_last_tenth": float(np.mean(seq[-t:])), "n_updates": len(seq), "tenth": t,
           "units": "PDMS 0..1, mean chain reward over labelled clips"}
    _write_json_atomic(os.path.join(os.fspath(out_dir), DOSE_FILE), rec)
    return rec


def write_halt_status(out_dir, halted: dict | None, update: int) -> dict:
    """LITERALS row 22: ``halt_status.json`` on EVERY ending -- ``{"halted": false, "rule": null, "value": null, "update": last}`` at a clean finish, ``{"halted": true,
    "rule", "value", "update"}`` at a halt.  ``HALT.json`` / ``STOP`` stay the supervisor's latch (:func:`write_halt`)."""
    if halted is None:
        rec = {"halted": False, "rule": None, "value": None, "update": int(update)}
    else:
        rec = {"halted": True, "rule": str(halted["rule"]), "value": halted.get("value"), "update": int(halted.get("update", update)),
               "also": [{"rule": str(a["rule"]), "value": a.get("value")} for a in (halted.get("also") or [])]}      # LITERALS row 23: K4 may ride in `also`
    _write_json_atomic(os.path.join(os.fspath(out_dir), HALT_STATUS_FILE), rec)
    return rec


def _assert_gen_trainable(model) -> None:
    names = RL.trainable_names(model)
    bad = RL.check_trainable(names, model)
    if bad:
        raise RlTrainError(f"[r10-rl-train] the trainable set is not the gen list ({len(bad)} differences, first: {bad[0]})")


def _gen_delta_norm(model, reference: LS.GenReference) -> float:
    """L2 distance of the gen tensors to the reference (the K3 statistic)."""
    params = dict(model.named_parameters())
    s = 0.0
    with torch.no_grad():
        for n in reference.names:
            s += float((params[n].detach().double() - reference.snap[n].double()).pow(2).sum())
    return math.sqrt(s)


def _post_clip_norm(params) -> float:
    s = 0.0
    for p in params:
        if p.grad is not None:
            s += float(p.grad.detach().double().pow(2).sum())
    return math.sqrt(s)


def run(model, args, *, batches, forward, out_dir, labeller=None, state: RlTrainState | None = None, human: dict | None = None, row9: Row9 | None = None,
        reference: LS.GenReference | None = None, pool: PoolSpec | None = None, hold_logs=frozenset(), token_to_log=None, opt=None, lr_mult=None, ema=None, probe=None,
        clock=time.perf_counter, start_update: int = 0, history: list | None = None, micro_step_s: list | None = None, halt_window: int = V.HALT_WINDOW,
        loss_kw: dict | None = None, on_update=None) -> dict:
    """The RL update loop.  ``args.steps`` updates of ``cfg.accum`` micro-steps each.

    * ``batches``: an iterator of ``(inputs, metas)`` (``metas[i]["token"]`` per clip); ``forward(model, inputs) -> out`` is the eval forward (it must emit ``sel_score_v3``): both are
      INJECTED (the real pool data source is part 2b).  Per micro-step: ``capture_forward`` -> :func:`propose` (k) -> ``pipe.collect()`` -> :func:`finish` (k-1) -> ``pipe.submit`` (k);
      the last micro-step of an update is drained before ``opt.step()``.
    * ``labeller`` builds the pipe (or pass a built ``state``); ``human`` / ``row9`` feed the state; ``reference`` = the :class:`GenReference` of the INIT SOURCE (``None`` is accepted
      ONLY at ``start_update == 0``, where the live model IS the init).
    * per update: ``clip_grad_norm_`` over the gen tensors (``--r10-rl-grad-clip``), ``opt.step``, EMA (``--ema-decay``, gen tensors only), then K1-K3 / PACE through
      ``halt_check_r10`` (K3 is skipped for the ``w_rl == 0`` control, whose gen must not move) and ``probe(update=, model=, ema=, out_dir=)`` at :func:`probe_updates` (returns ``None`` or
      a list of halt dicts).  A fired rule writes ``HALT.json`` + ``STOP`` (:func:`write_halt`) and the loop returns; ``RlHalt`` (LABELS / FAIL-BUILD) latches the same way.
    * ``on_update(update=, model=, opt=, ema=, history=, micro_step_s=)`` (WP-B2 part 2b: the checkpoint writer) is called after every finished update whose step was TAKEN, before the
      halt rules and the probe are judged (a non-finite step is never checkpointed); it decides its own cadence.
    * ``clock`` is called ONCE at the start and ONCE per finished micro-step: ``micro_step_s`` = the wall time between consecutive completions (data and label waits included).
    * ``metrics.jsonl``: a ``micro`` row per micro-step and an ``update`` row per update, both with the loss key ``r10_rl`` (+ ``r10_kl``, ``n_labelled``, timings).
    -> ``{"updates_done", "halted", "halt", "history", "micro_step_s", "ema", "state", "opt"}``."""
    cfg = getattr(model, "_r10rl_cfg", None)
    if cfg is None:
        raise RlTrainError("[r10-rl-train] run() before attach(): the model is not an RL build")
    if batches is None or forward is None:
        raise RlTrainError("[r10-rl-train] run() has no batch source: the real pool data source is WP-B2 part 2b (inject `batches` and `forward`)")
    out_dir = os.fspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "HALT.json")):
        raise RlTrainError(f"[r10-rl-train] {out_dir}/HALT.json exists: a tripped kill-switch is final (delete it DELIBERATELY to resume)")
    n_updates = int(args.steps)
    if n_updates < 1 or not 0 <= int(start_update) < n_updates:
        raise RlTrainError(f"[r10-rl-train] start_update {start_update} outside 0..{n_updates - 1}")
    gen_names = tuple(RL.gen_tensor_names(model))
    gen_set = set(gen_names)
    _assert_gen_trainable(model)
    if state is None:
        if labeller is None or human is None:
            raise RlTrainError("[r10-rl-train] run() needs a `state`, or a `labeller` and the `human` plans")
        if reference is None:
            if int(start_update) != 0:
                raise RlTrainError("[r10-rl-train] a resumed run needs the reference of the INIT SOURCE: never rebuilt from the live model (B4)")
            reference = LS.GenReference(model)
        state = RlTrainState(cfg=cfg, reference=reference, pipe=RlLabelPipe(labeller, cfg.layout), human=human, row9=row9 or Row9(frozenset(), {}), pool=pool,
                             hold_logs=frozenset(hold_logs), token_to_log=token_to_log)
    pipe, reference = state.pipe, state.reference
    model.eval()                                   # the LEGAL rows and the deployed ladder exist only in eval mode (capture_forward refuses train mode)
    if opt is None:
        opt = build_optimizer(model, args)
    probs = optimizer_problems(opt, model, args)
    if probs:
        raise RlTrainError("[r10-rl-train] " + "; ".join(probs))
    decay = float(getattr(args, "ema_decay", 0.0) or 0.0)
    if ema is None:
        if not 0.0 < decay < 1.0:
            raise RlTrainError(f"[r10-rl-train] --ema-decay {getattr(args, 'ema_decay', None)!r}: the pilot's EMA is 0.998; the argv must name it")
        from tanitad.train import weight_ema as _wema
        ema = _wema.WeightEMA(model, decay, exclude=lambda n: n not in gen_set)         # the shadow holds the gen tensors ONLY
    if set(ema.shadow) != gen_set:
        raise RlTrainError(f"[r10-rl-train] the EMA shadow is not the gen list ({len(set(ema.shadow) ^ gen_set)} differences)")
    params = dict(model.named_parameters())
    gen_params = [params[n] for n in gen_names]
    rhash = run_hash(args)
    probe_at = set(probe_updates(n_updates))
    hist = list(history or [])
    micro_s = list(micro_step_s or [])
    accum = int(cfg.accum)
    mf = open(os.path.join(out_dir, "metrics.jsonl"), "a", encoding="utf-8")
    halted = None
    done_updates = int(start_update)
    t_prev = clock()

    def _row(kind, d):
        mf.write(json.dumps({"kind": kind, **d}, default=float) + "\n")
        mf.flush()

    def _fin(prop, labels, mask, info, u):
        nonlocal t_prev
        res = finish(model, state, prop, labels, mask, info, loss_kw=loss_kw)
        t = clock()
        s = float(t - t_prev)
        t_prev = t
        micro_s.append(s)
        res["micro_step_s"] = s
        _row("micro", {"update": u + 1, "micro": prop.micro_idx, "r10_rl": float(res["rl"].detach()), "r10_kl": float(res["kl"].detach()), "n_labelled": res["n_labelled"],
                       "n_clips": res["n_clips"], "live": bool(res["live"]), "micro_step_s": s, "propose_s": res["propose_s"],
                       "reward_labelled": res["reward_labelled"], "frac_admitted": res.get("frac_admitted"), "frac_veto": res.get("frac_veto"),
                       "veto_only": bool(res["veto_only"]),
                       **{kk: res[kk] for kk in ("label_total_s", "collect_wait_s", "latency_s", "bar_det_dev", "human_nc_dac_pass") if kk in res}})
        return res

    try:
        for u in range(int(start_update), n_updates):
            lr_factor = 1.0
            if lr_mult is not None:
                lr_factor = float(lr_mult(u))
                for g in opt.param_groups:
                    g.setdefault("initial_lr", float(g["lr"]))
                    g["lr"] = g["initial_lr"] * lr_factor
            opt.zero_grad(set_to_none=True)
            results, prev = [], None
            try:
                for k in range(accum):
                    _assert_gen_trainable(model)                                     # EVERY micro-step (a requires_grad toggle moves outputs by ~2e-7: WP_A2 item 3)
                    inputs_b, metas = next(batches)
                    out, cap = capture_forward(model, lambda: forward(model, inputs_b))
                    prop = propose(model, state, out, cap, metas, u * accum + k)
                    done = pipe.collect()                                            # the labels of k-1
                    if done is not None:
                        results.append(_fin(prev, *done, u))
                    pipe.submit(prop)
                    prev = prop
                done = pipe.collect()                                                # drain: the last micro-step is finished BEFORE opt.step()
                results.append(_fin(prev, *done, u))
            except RlHalt as e:
                halted = write_halt(out_dir, [{"rule": e.rule, "value": None, "threshold": None, "reason": e.reason}], u + 1, rhash)
                break
            extra = [n for n, p in params.items() if p.grad is not None and n not in gen_set]
            if extra:
                raise RlTrainError(f"[r10-rl-train] gradient on a tensor outside the gen list: {extra[0]} (+{len(extra) - 1})")
            gn = float(torch.nn.utils.clip_grad_norm_(gen_params, float(cfg.grad_clip)))        # pre-clip norm (the K1 statistic)
            gn_post = _post_clip_norm(gen_params)
            finite = math.isfinite(gn)
            if finite:
                opt.step()
                ema.update(model)
            live = [r for r in results if r["live"]]
            k2 = float(np.mean([r["k2"] for r in live])) if live else 0.0
            pdn = _gen_delta_norm(model, reference)
            hist.append({"grad_norm": gn, "x0_out_of_box_frac_final_a_lon": k2, "param_delta_norm": pdn, "lr_factor": lr_factor})       # row 17: K3's S(t)
            done_updates = u + 1
            n_lab = int(sum(r["n_labelled"] for r in results))
            lab_r = [r for r in results if r["reward_labelled"] is not None]
            rew_u = float(sum(r["reward_labelled"] * r["n_labelled"] for r in lab_r) / sum(r["n_labelled"] for r in lab_r)) if lab_r else None   # row 18: clip-weighted
            fr_u = {kk: _mean_or_none([r.get(kk) for r in lab_r]) for kk in ("frac_admitted", "frac_veto")}
            _row("update", {"update": u + 1, "step": u + 1, "r10_rl": float(np.mean([float(r["rl"].detach()) for r in results])), "r10_kl": float(np.mean([float(r["kl"].detach()) for r in results])),
                            "n_labelled": n_lab, "n_clips": int(sum(r["n_clips"] for r in results)), "grad_norm": gn, "grad_norm_post_clip": gn_post, "grad_clip": float(cfg.grad_clip),
                            "k2": k2, "param_delta_norm": pdn, "lr": float(opt.param_groups[0]["lr"]), "update_s": float(sum(r["micro_step_s"] for r in results)),
                            "micro_step_s_median": float(np.median([r["micro_step_s"] for r in results])), "finite": finite, "w_rl": float(cfg.w_rl),
                            "reward_labelled": rew_u, **fr_u, "veto_only": bool(any(r["veto_only"] for r in results)), "lr_factor": lr_factor})
            if not finite:
                halted = write_halt(out_dir, [{"rule": "K1", "value": gn, "threshold": float(cfg.halt_k1),
                                               "reason": f"K1 non-finite pre-clip grad norm {gn!r} at update {u + 1}: the step was NOT taken"}], u + 1, rhash)
                break
            if on_update is not None:
                on_update(update=u + 1, model=model, opt=opt, ema=ema, history=hist, micro_step_s=micro_s)
            fired = V.halt_check_r10(hist, k1=cfg.halt_k1, k2=cfg.halt_k2, micro_step_s=micro_s, window=halt_window) or []
            if float(cfg.w_rl) == 0.0:                                               # the w_rl == 0 control must not move: K3 (and K3-UNARMED) would fire on that by design
                fired = [f for f in fired if not str(f["rule"]).startswith("K3")]
            if not fired and probe is not None and (u + 1) in probe_at:
                try:
                    fired = list(probe(update=u + 1, model=model, ema=ema, out_dir=out_dir) or [])
                except RlHalt as e:
                    fired = [{"rule": e.rule, "value": None, "threshold": None, "reason": e.reason}]
                prow = getattr(probe, "last_row", None)
                if prow is not None:                                             # B3: K4's history rides in this update's history row, hence in ckpt.pt
                    hist[-1]["probe"] = prow
            if fired:
                halted = write_halt(out_dir, fired, u + 1, rhash)
                break
    finally:
        mf.close()
        try:
            pipe.close()
        except Exception:
            pass
    write_dose(out_dir)                                                              # rows 18 / 22: on EVERY ending (clean or halted); a crash raises past here
    write_halt_status(out_dir, halted, done_updates)
    return {"updates_done": done_updates, "halted": None if halted is None else halted["rule"], "halt": halted, "history": hist, "micro_step_s": micro_s, "ema": ema,
            "state": state, "opt": opt}
