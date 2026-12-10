"""refcv10 S3 / L8-B + L8-D: the hierarchy-to-planner feed switch (`--r10-hier-feed {live, const}`, the R10-F arm) and maneuver-posterior teacher forcing (`--r10-man-tf`).

SPEC_REFCV10_S3.md sec. 2.2 (L8-B), sec. 2.4 (L8-D), sec. 1.4 (why R10-F is a fair OFF arm), sec. 8 Q1 (feeds at const, hierarchy LOSSES KEPT). PURE functions over the
feed dicts, plus the const-table loader and the lever contract (flags with DISABLED defaults, pin_args, attach, stamp, G-DVB checks, `register_dvb_levers`) in the shape of
`refcv10_wps.py`. MODEL-WIRED by WP7 (refc_v3.py: F1-F3t + F7 in `_r10_scene_feeds`, F4 in `_hook`, F5 at E9, F6 = `refcv10_tgp.const_teacher`); the trainer /
loader hops (coin draw, attach, stamp) are WP8's. No new parameter is created by anything here.

The feeds (spec sec. 1.4 table) and the function that owns each. `const` replaces the feed AT ITS CONSUMER by a token-independent constant from the sealed table:
  F1  tac8 anchor prior (lat / lon log-probs [B, 8])        feed_tac8           table: tac8_lat_logp, tac8_lon_logp
  F2  behaviour valid-probabilities [B, 22] (gate INPUT)     feed_behaviour      table: behaviour_valid   (the gate's own mask of the 5 dead columns is untouched)
  F3  r8 feed: logp_lat3 [B,3], logp_lon6 [B,6], cons_lat8 / cons_lon8 [B,8,2]   feed_r8   table: logp_lat3, logp_lon6, cons_lat8, cons_lon8  (floored at LOGP_FLOOR)
  F3t r8 teacher: force_hyp / force_cons / force_tf / force_min / force_pool   feed_r8   NOT applied (the keys are removed); the coin is still drawn by the caller
  F4  `target_latent` (E7 FiLM)                              feed_target_latent  the caller's `tac_latent_proj(0)` (a model-side constant, passed in)
  F5  E9 goal at the 2 s slot [B, 2]                         feed_goal2s         table: goal2s_xy
  F6  tactical goal point (L8-A, owned by WP2)               feed_tgp            the no-goal row: every tensor zero (valid 0)
  F7  maneuver teacher forcing                               man_tf_posterior    inert in const (F3 wins); the coin is still drawn
`live` and OFF (`mode=None`, the default) return the inputs themselves: the very same objects, so the tip's forward is unchanged bit for bit.

Teacher forcing (L8-B). With `--r10-man-tf START,END` a per-window coin (`draw_man_tf_coin`, ONE `gen.rand((b,))` per call, from the decoder's `r8_gen`, drawn in BOTH
feed modes and at EVERY ratio so two arms consume identical random streams) selects rows whose posterior handed to phi / FactorizedSelection / sub-score heads / the tac8 prior
is the GT one-hot (floored at LOGP_FLOOR) instead of the prediction. TRAINING only: `man_tf_posterior(training=False)` raises. No coin and OFF: nothing is drawn.

REACHABILITY (to be proven by WP7 / WP8; the hops this file owns are pinned in tests/test_r10_hier.py)
  argv `--r10-hier-feed` / `--r10-hier-const` / `--r10-hier-const-md5` / `--r10-man-tf` (None / None / None / None; the S3 profiles REQUIRE the first, and `const` requires the next two)
  -> `pin_args` -> `attach(model, args)` (loads the table, md5-bound; sets `model._r10_hier_feed`, `model._r10_hier_table`, `model._r10_man_tf`) -> the WP7 insertions call the
  `feed_*` functions with `mode=model._r10_hier_feed` -> `stamp` -> G-DVB `dvb_check*`.

MM answers (MM 4a3d05, 2026-12-10, at the land review)
  Q-A  KEEP the one extra `r8_gen` draw: R10-H and R10-F both carry man-TF, so their streams stay identical (D-4); S3 arms are compared with each other and
       with A1X-C by paired reads, never by stream identity with A1X-C. (WP2's TGP coin uses the same `r8_gen`, two draws per call, always.)
  Q-B  ACCEPTED: F4's const is `tac_latent_proj(0)` = a learned but scene-independent bias; R10-F keeps the parameter count and the feed carries no scene information.
  Q-C  WP7/WP8 replace the generic no-goal row by `refcv10_tgp.const_teacher` (WP2, landed 043f2b0b), which is the same all-zero / valid-0 row.
  Q-D  NOTED for WP10: the aux extraction (`tanitad.r10_hier_aux/1`) runs Thor-side with the strategic-label build.
  Q-E  OPEN with the PI's Q8 ruling (situation queries in the action queries); man-TF on the tac8 prior stays as the spec writes until then.
MM questions (as asked by WP3)
  Q-A  The man-TF coin is ONE extra `r8_gen.rand((b,))`, drawn after the existing `tf` coin (refcv8_train.py:557). It shifts every LATER r8_gen draw of a man-TF run relative to
       a run without the flag (identically in H and F, so the pair is matched). A private stream (the `_r9_alloc_force` pattern, refcv8_train.py:562-565) would leave A1's draws
       untouched. Spec sec. 2.2 says r8_gen; I followed it. Switching is one argument (`rand`).
  Q-B  F4's constant is `tac_latent_proj(0)` = the projection's BIAS, which still trains in R10-F (token-independent, not frozen). D-1 therefore must not scale `tac_latent_proj`.
       Is a trainable constant what the MM wants, or a frozen detached copy?
  Q-C  F6 is generic here: every tensor of the TGP feed dict becomes zeros / False (the "no-goal row"). WP2's `refcv10_tgp.py` may name keys whose no-goal value is NOT zero;
       then `feed_tgp` takes a `no_goal` override mapping (supported, unused here).
  Q-D  The release -> table path needs an aux file (`tanitad.r10_hier_aux/1`: the GT plan's lat3 / lon6 tags, the 2 s GT goal and the normalised constraint targets, all computed
       on Thor from `traj_tgt` with `refcv8_train.r8_before_forward`'s own tagger). The v9 release alone has neither the plan tags nor the 2 s goal. WP10 must produce it.
  Q-E  Man-TF applies the GT one-hot to the tac8 prior as well (spec sec. 2.2 lists it). The GT hypothesis is a plan tag (a label), not a situation-classifier output, but spec
       sec. 2.5 / MM Q8 (PI) on the existing maneuver path is still open; this file does not decide it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

from tanitad.refs import refcv8_conditioning as r8c

Tensor = torch.Tensor

FEED_FLAG, FEED_DEST = "--r10-hier-feed", "r10_hier_feed"
CONST_FLAG, CONST_DEST = "--r10-hier-const", "r10_hier_const"
MD5_FLAG, MD5_DEST = "--r10-hier-const-md5", "r10_hier_const_md5"
TF_FLAG, TF_DEST = "--r10-man-tf", "r10_man_tf"
LIVE, CONST = "live", "const"
MODES = (LIVE, CONST)
FEED_ATTR, TABLE_ATTR, TF_ATTR = "_r10_hier_feed", "_r10_hier_table", "_r10_man_tf"
SCHEMA = "tanitad.r10_hier_const/1"
AUX_SCHEMA = "tanitad.r10_hier_aux/1"
FEED_NAMES = ("F1", "F2", "F3", "F3t", "F4", "F5", "F6", "F7")
LOGP_FLOOR = float(r8c.LOGP_FLOOR)
N_TAC8 = 8                                   # v7 lat / lon head width (r8c.LAT_V7 / LON_V7)
N_BEHAV = 22                                 # the v9 / tactical goal vocabulary (GOAL22); pinned equal to len(v9_labels.GOAL22) in the tests
N_CONS = 2                                   # constraint dims per query (c_lat: psi_term, t_onset; c_lon: log prog6, v_end)
#: the table's pinned schema: key -> shape. ANY change is a different table (a different experiment) and bumps SCHEMA.
TABLE_SHAPES = {"tac8_lat_logp": (N_TAC8,), "tac8_lon_logp": (N_TAC8,), "behaviour_valid": (N_BEHAV,),
                "logp_lat3": (r8c.N_LAT3,), "logp_lon6": (r8c.N_LON6,),
                "cons_lat8": (N_TAC8, N_CONS), "cons_lon8": (N_TAC8, N_CONS), "goal2s_xy": (2,)}
TABLE_META_KEYS = ("schema", "n_rows", "n_hyp_rows", "n_goal2s_rows", "smoothing", "source", "builder")
TEACHER_KEYS = ("force_hyp", "force_cons", "force_tf", "force_min", "force_pool")
R8_CONST_KEYS = ("logp_lat3", "logp_lon6", "cons_lat8", "cons_lon8")


# ------------------------------------------------------------------------------------------------------------------------------ the table
def table_md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class ConstTable:
    """The sealed train-set marginals. Read-only numpy float64 arrays; `expand` hands a fresh [B, *shape] tensor on the reference tensor's device (float32)."""

    def __init__(self, arrays: Mapping[str, np.ndarray], meta: Mapping, path: str | None = None, md5: str | None = None):
        self.arrays = {k: np.asarray(arrays[k], dtype=np.float64) for k in TABLE_SHAPES}
        for a in self.arrays.values():
            a.setflags(write=False)
        self.meta, self.path, self.md5 = dict(meta), path, md5

    def expand(self, name: str, like: Tensor) -> Tensor:
        a = torch.as_tensor(np.array(self.arrays[name]), dtype=torch.float32, device=like.device)
        return a.unsqueeze(0).expand(int(like.shape[0]), *a.shape).clone()


def validate_arrays(arrays: Mapping) -> None:
    """Refuses a table that is not the pinned schema, not finite, or whose log-probabilities are not floored / normalised. Used by the builder AND the loader."""
    miss = [k for k in TABLE_SHAPES if k not in arrays]
    if miss:
        raise ValueError(f"[r10-hier] the table lacks {miss}")
    extra = [k for k in arrays if k not in TABLE_SHAPES]
    if extra:
        raise ValueError(f"[r10-hier] the table carries undeclared arrays {extra}")
    for k, shp in TABLE_SHAPES.items():
        a = np.asarray(arrays[k], dtype=np.float64)
        if a.shape != shp:
            raise ValueError(f"[r10-hier] table[{k}] has shape {a.shape}, the pinned schema says {shp}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"[r10-hier] table[{k}] is not finite")
    for k in ("tac8_lat_logp", "tac8_lon_logp", "logp_lat3", "logp_lon6"):
        a = np.asarray(arrays[k], dtype=np.float64)
        if a.max() > 1e-9:
            raise ValueError(f"[r10-hier] table[{k}] has a log-probability > 0")
        if abs(float(np.exp(np.maximum(a, LOGP_FLOOR)).sum()) - 1.0) > 1e-3 and k.startswith("tac8"):
            raise ValueError(f"[r10-hier] table[{k}] does not normalise")
    for k in ("logp_lat3", "logp_lon6"):
        if np.asarray(arrays[k]).min() < LOGP_FLOOR - 1e-9:
            raise ValueError(f"[r10-hier] table[{k}] is below LOGP_FLOOR {LOGP_FLOOR:.4f}: F3 is floored exactly as the live posterior is")
    bv = np.asarray(arrays["behaviour_valid"])
    if bv.min() < 0.0 or bv.max() > 1.0:
        raise ValueError("[r10-hier] table[behaviour_valid] is not a probability")


def table_bytes(arrays: Mapping, meta: Mapping) -> bytes:
    """Deterministic serialisation: sorted keys, no timestamp, floats at full repr. The same inputs give the same md5."""
    validate_arrays(arrays)
    doc = {"schema": SCHEMA, "meta": {k: meta[k] for k in sorted(meta)},
           "arrays": {k: np.asarray(arrays[k], dtype=np.float64).tolist() for k in sorted(TABLE_SHAPES)}}
    return (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def load_table(path, expect_md5: str) -> ConstTable:
    """Loads + md5-binds + schema-checks. A different file is a different experiment: a md5 mismatch REFUSES."""
    p = Path(path)
    raw = p.read_bytes()
    got = hashlib.md5(raw).hexdigest()
    if got != str(expect_md5):
        raise SystemExit(f"[r10-hier] {p} has md5 {got}, the launch binds {expect_md5}: refused")
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != SCHEMA:
        raise SystemExit(f"[r10-hier] {p} is schema {doc.get('schema')!r}, expected {SCHEMA!r}")
    try:
        validate_arrays(doc["arrays"])
    except ValueError as e:
        raise SystemExit(str(e)) from None
    return ConstTable(doc["arrays"], doc.get("meta", {}), str(p), got)


# ------------------------------------------------------------------------------------------------------------------------------ the transforms (pure)
def check_mode(mode) -> None:
    if mode is not None and mode not in MODES:
        raise ValueError(f"[r10-hier] feed mode {mode!r} is not one of {MODES} (or None = OFF)")


def _need_table(mode, table) -> None:
    if mode == CONST and table is None:
        raise ValueError("[r10-hier] const feed with no table")


def feed_tac8(lat_logprob: Tensor, lon_logprob: Tensor, mode, table: ConstTable | None) -> tuple[Tensor, Tensor]:
    """F1."""
    check_mode(mode)
    if mode != CONST:
        return lat_logprob, lon_logprob
    _need_table(mode, table)
    return table.expand("tac8_lat_logp", lat_logprob), table.expand("tac8_lon_logp", lon_logprob)


def feed_behaviour(valid_behaviour: Tensor, mode, table: ConstTable | None) -> Tensor:
    """F2: the INPUT of `BehaviourSelectionGate` (so the gate's weights still receive their gradient)."""
    check_mode(mode)
    if mode != CONST:
        return valid_behaviour
    _need_table(mode, table)
    return table.expand("behaviour_valid", valid_behaviour)


def feed_r8(r8: dict | None, mode, table: ConstTable | None) -> dict | None:
    """F3 + F3t. const: a NEW dict (the input is never mutated) with the four posterior / constraint feeds from the table, every teacher key removed, and the pass-through
    keys (`rc`) kept. live / OFF: the input object."""
    check_mode(mode)
    if mode != CONST or r8 is None:
        return r8
    _need_table(mode, table)
    out = {k: v for k, v in r8.items() if k not in TEACHER_KEYS and k not in R8_CONST_KEYS}
    out["logp_lat3"] = torch.clamp(table.expand("logp_lat3", r8["logp_lat3"]), min=LOGP_FLOOR)
    out["logp_lon6"] = torch.clamp(table.expand("logp_lon6", r8["logp_lon6"]), min=LOGP_FLOOR)
    out["cons_lat8"] = table.expand("cons_lat8", r8["cons_lat8"])
    out["cons_lon8"] = table.expand("cons_lon8", r8["cons_lon8"])
    return out


def feed_target_latent(latent: Tensor | None, mode, latent_const: Tensor | None) -> Tensor | None:
    """F4: `latent_const` is the caller's `tac_latent_proj(zeros)` (a model-side constant; spec: `tac_latent_proj(0)`), shaped like `latent`."""
    check_mode(mode)
    if mode != CONST or latent is None:
        return latent
    if latent_const is None:
        raise ValueError("[r10-hier] const target_latent with no tac_latent_proj(0) constant")
    if latent_const.shape[-1] != latent.shape[-1]:
        raise ValueError("[r10-hier] the F4 constant's width differs from the live latent's")
    return latent_const.expand_as(latent).clone()


def feed_goal2s(g2: Tensor, mode, table: ConstTable | None) -> Tensor:
    """F5."""
    check_mode(mode)
    if mode != CONST:
        return g2
    _need_table(mode, table)
    return table.expand("goal2s_xy", g2)


def feed_tgp(tgp: Mapping | None, mode, no_goal: Mapping | None = None) -> Mapping | None:
    """F6: the no-goal row. Every tensor becomes zeros (bool: False); `no_goal` may override named keys (WP2's no-goal values, Q-C)."""
    check_mode(mode)
    if mode != CONST or tgp is None:
        return tgp
    out = {}
    for k, v in tgp.items():
        if no_goal is not None and k in no_goal:
            out[k] = no_goal[k]
        elif torch.is_tensor(v):
            out[k] = torch.zeros_like(v)
        else:
            out[k] = v
    return out


def parse_man_tf(s) -> tuple[float, float] | None:
    if s is None:
        return None
    try:
        a, b = (float(x) for x in str(s).split(","))
    except ValueError:
        raise ValueError(f"[r10-hier] {TF_FLAG} {s!r} is not START,END") from None
    if not (0.0 <= a <= 1.0 and 0.0 <= b <= 1.0):
        raise ValueError(f"[r10-hier] {TF_FLAG} {s!r}: ratios must lie in [0, 1]")
    return a, b


def man_tf_ratio(sched: tuple[float, float] | None, step: int, total: int) -> float:
    """Linear START -> END over `total` steps, clamped."""
    if sched is None:
        return 0.0
    f = 0.0 if total <= 0 else min(max(step / float(total), 0.0), 1.0)
    return float(sched[0] + (sched[1] - sched[0]) * f)


def draw_man_tf_coin(rand: Callable, b: int, device, ratio: float | None) -> Tensor | None:
    """ONE `rand((b,), device)` per call whatever the ratio and whatever the feed mode (common random numbers). `ratio=None` (flag OFF): no draw, returns None.
    `rand` is `decoder.r8_gen.rand` (never the global RNG)."""
    if ratio is None:
        return None
    return rand((b,), device) < float(ratio)


def _one_hot_logp(idx: Tensor, n: int) -> Tensor:
    return torch.full((idx.shape[0], n), LOGP_FLOOR, dtype=torch.float32, device=idx.device).scatter(1, idx[:, None], 0.0)


def _rows(mask: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """a where mask else b, per row. (The single point a 'coin-ignoring' mutation targets, test B-2.)"""
    return torch.where(mask.reshape(-1, *([1] * (a.dim() - 1))), a, b)


def man_tf_posterior(r8: dict, hyp: Tensor, coin: Tensor | None, *, training: bool, mode=None, tac8: tuple[Tensor, Tensor] | None = None):
    """F7 / L8-B. On rows with `coin` True and a GT hypothesis (`hyp` >= 0, the joint id lat3 * 6 + lon6) the posterior in `r8` ('logp_lat3', 'logp_lon6') and the tac8 prior in
    `tac8` = (lat_logprob [B,8], lon_logprob [B,8]) become the GT one-hot floored at LOGP_FLOOR; every other row keeps the prediction. -> (r8', tac8'), NEW containers.
    `coin is None` (flag OFF) -> the inputs. `const` mode -> the inputs (F3 / F1 constants win; the coin is the caller's, already drawn). EVAL: refuses (a teacher in eval is a leak)."""
    check_mode(mode)
    if coin is None:
        return r8, tac8
    if not training:
        raise ValueError("[r10-hier] maneuver teacher forcing is a TRAINING transform; refused in eval")
    if coin.shape != hyp.shape or coin.dtype != torch.bool:
        raise ValueError("[r10-hier] the man-TF coin must be a bool [B] like the hypothesis ids")
    if mode == CONST:
        return r8, tac8
    use = coin & (hyp >= 0)
    gl, go = r8c.split_joint(hyp.clamp_min(0))
    out = dict(r8)
    out["logp_lat3"] = _rows(use, _one_hot_logp(gl, r8c.N_LAT3), r8["logp_lat3"].to(torch.float32))
    out["logp_lon6"] = _rows(use, _one_hot_logp(go, r8c.N_LON6), r8["logp_lon6"].to(torch.float32))
    t8 = tac8
    if tac8 is not None:
        la, lo = tac8
        ids_l = torch.as_tensor(r8c.LAT3_V7_IDS, device=gl.device)[gl]
        ids_o = torch.as_tensor(r8c.LON6_V7_IDS, device=go.device)[go]
        t8 = (_rows(use, _one_hot_logp(ids_l, N_TAC8), la.to(torch.float32)), _rows(use, _one_hot_logp(ids_o, N_TAC8), lo.to(torch.float32)))
    return out, t8


# ------------------------------------------------------------------------------------------------------------------------------ argv contract
def add_arguments(g) -> None:
    g.add_argument(FEED_FLAG, dest=FEED_DEST, choices=MODES, default=None,
                   help="R10-F switch: `live` = the hierarchy feeds reach the plan; `const` = every feed is replaced at its consumer by a sealed token-independent constant "
                        "(needs --r10-hier-const / --r10-hier-const-md5). Default None = the tip's behaviour (OFF). The S3 profiles REQUIRE a value.")
    g.add_argument(CONST_FLAG, dest=CONST_DEST, type=str, default=None, help="R10-F: the sealed const table (`tanitad.r10_hier_const/1` json from scripts/build_r10_hier_const.py)")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None, help="R10-F: the const table's md5 (the launch binds the exact file)")
    g.add_argument(TF_FLAG, dest=TF_DEST, type=str, default=None, help="L8-B: maneuver posterior teacher forcing, per-window ratio START,END (linear over the run); needs --refcv8. Default None = off")


def pin_args(args) -> None:
    """Refusals, BOTH directions. All defaults: a no-op."""
    mode, tab, md5 = getattr(args, FEED_DEST, None), getattr(args, CONST_DEST, None), getattr(args, MD5_DEST, None)
    tf = getattr(args, TF_DEST, None)
    bad = []
    if mode == CONST:
        if not tab:
            bad.append(f"{FEED_FLAG} const without {CONST_FLAG}: there is no constant to feed")
        if not md5:
            bad.append(f"{FEED_FLAG} const without {MD5_FLAG}: the launch must bind the exact table")
    elif tab or md5:
        bad.append(f"{CONST_FLAG} / {MD5_FLAG} with {FEED_FLAG} {mode!r}: they would reach nothing (a dead flag)")
    if tf is not None:
        try:
            parse_man_tf(tf)
        except ValueError as e:
            bad.append(str(e))
        if not bool(getattr(args, "refcv8", False)):
            bad.append(f"{TF_FLAG} needs --refcv8 (the posterior it forces exists only on a refcv8 build)")
    if bad:
        raise SystemExit("[r10-hier] refused:\n  - " + "\n  - ".join(bad))


def attach(model, args) -> dict | None:
    """Sets `model._r10_hier_feed`, `model._r10_hier_table` (loaded, md5-bound; const only) and `model._r10_man_tf`. Builds NO parameter and draws NO random number. All OFF:
    touches nothing and returns None."""
    mode, tf = getattr(args, FEED_DEST, None), parse_man_tf(getattr(args, TF_DEST, None))
    if mode is None and tf is None:
        return None
    setattr(model, FEED_ATTR, mode)
    setattr(model, TABLE_ATTR, load_table(args.r10_hier_const, args.r10_hier_const_md5) if mode == CONST else None)
    setattr(model, TF_ATTR, tf)
    return {"feed": mode, "man_tf": tf}


def stamp(model, args) -> dict | None:
    mode, tf = getattr(model, FEED_ATTR, None), getattr(model, TF_ATTR, None)
    if mode is None and tf is None:
        return None
    t = getattr(model, TABLE_ATTR, None)
    return {"schema": SCHEMA, "feed": mode, "man_tf": None if tf is None else list(tf), "feeds": list(FEED_NAMES), "table_path": None if t is None else t.path,
            "table_md5": None if t is None else t.md5, "table_meta": None if t is None else t.meta,
            "declared": {"feed": getattr(args, FEED_DEST, None), "man_tf": getattr(args, TF_DEST, None), "md5": getattr(args, MD5_DEST, None)}}


# ------------------------------------------------------------------------------------------------------------------------------ G-DVB
def dvb_check(model, args) -> list:
    """`built`: argv feed mode == `model._r10_hier_feed`; in const the loaded table's md5 == argv."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = getattr(args, FEED_DEST, None), getattr(model, FEED_ATTR, None)
    out = []
    if declared != built:
        out.append(Mismatch(FEED_DEST, declared, built, "model." + FEED_ATTR, "argv and the build disagree"))
    t = getattr(model, TABLE_ATTR, None)
    if declared == CONST:
        if t is None or t.md5 != getattr(args, MD5_DEST, None):
            out.append(Mismatch(MD5_DEST, getattr(args, MD5_DEST, None), None if t is None else t.md5, "model." + TABLE_ATTR + ".md5", "the loaded table is not the one bound"))
    elif t is not None:
        out.append(Mismatch(FEED_DEST, declared, "a const table is loaded", "model." + TABLE_ATTR, "a table without const reaches nothing"))
    return out


def dvb_check_tf(model, args) -> list:
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = parse_man_tf(getattr(args, TF_DEST, None)), getattr(model, TF_ATTR, None)
    if declared != built:
        return [Mismatch(TF_DEST, declared, built, "model." + TF_ATTR, "argv and the schedule the coin reads disagree")]
    return []


def register_dvb_levers(register) -> None:
    register(FEED_DEST, "built", dvb_check)
    register(CONST_DEST, "elsewhere", reason="the const table path: `pin_args` refuses it without const; `attach` loads it md5-bound; `dvb_check` compares the loaded md5")
    register(MD5_DEST, "elsewhere", reason="the const table's md5, checked at load (`load_table`) and again by `dvb_check`: a different file is a different experiment")
    register(TF_DEST, "built", dvb_check_tf)
