#!/usr/bin/env python3
"""tac_probe -- X-TACK / X-TACO (SPEC_REFCV10_S3 sec. 3): an INFERENCE-ONLY probe of A1's tactical layer, as a WRAPPER around the unedited banked bridge.

    python tac_probe.py <pkg_code_dir> --xtac-arm {OWN,SELF,K-CUT,K-SHUF,O-SHARP,O-HYP,O-GOAL2,O-ALL} \\
           [--gt <xtac_gt.npz>] [--donor <dir holding tac_OWN_s0.npz, tac_OWN_s1.npz | path with {seed}>] [--hier-const <table.json>] \\
           [--hier-const-md5 <md5>] [--d1-scale F] [--part-every 100] -- <run_bridge8 argv ...>

``--xtac-arm`` has NO default (the ``--x3-knockout`` rule).  Pattern: ``gate_knockout.py`` / ``fan_dump.py`` (2026-12-02-nt-a1-navtest-read).  The banked
bridge and the model source are NEVER edited.  Three MODULE ATTRIBUTES of ``refcv8_bridge`` are replaced (``run_bridge8`` calls them as ``B.<name>``,
``run_bridge8.py:237`` and ``:239``; ``B.load_refcv8`` at ``run_bridge8.py:176``):

  * ``load_refcv8`` -- calls the ORIGINAL (strict load, G-DVB, premises), then shadows two METHODS of the returned model by INSTANCE attributes:
        ``model._hook``       (``refc_v3.py:1628``; called at ``refc_v3.py:2658``) and
        ``model._scene_hook`` (``refc_v3.py:1894``; called at ``refc_v3.py:2608``).
    Each wrapper calls the original factory and returns a closure that calls the original closure, then edits ITS RETURN dict (and, for the v3 hook,
    ``cache["g_tac"]``, which ``refc_v3.py:2678`` reads AFTER the core returns).
  * ``scene_seed`` -- remembers ``(token, arm_seed, seed)``: the only call that sees the token next to the forward.
  * ``run_model8`` -- BEFORE the original: asserts the pairing (the seed handed in == the one ``scene_seed`` returned for this token), then arms the
    force (``set_r8_force``, ``refc_v3.py:2173``) where the arm needs one.  AFTER: asserts the force was CONSUMED (``model._r8_force is None``,
    C3), that each wrapper fired EXACTLY once, that every edit the arm declares fired exactly once, and that the post-edit value reads back (C4).

THE FEEDS (``FEED_NAMES``): the scene-hook return ``lat_prior lon_prior behaviour_term`` (F1, F2), ``r8.logp_lat3 logp_lon6 cons_lat8 cons_lon8`` (F3),
the v3 hook's ``target_latent`` (F4) and ``bank_speed_pred``, and ``cache["g_tac"]`` (F5, read at its 2 s slot by E9).  Every arm DUMPS what the
planner was FED (post-edit) to ``tac_<ARM>_s<seed>.npz``; OWN's dump is the donor for K-SHUF / O-SHARP.

ARMS (SPEC sec. 3.2):  OWN = no edit (dump only) | SELF = ``set_r8_force(cons = NaN x4, min_alloc = alloc_min_each)``, must equal OWN bit for bit |
K-CUT = F1-F5 := the hier-const table (R10-F's step-0 handicap) | K-SHUF = every feed := the DONOR token's, pi a fixed derangement (the information
test) | O-SHARP = force own argmax class (one-hot sharpening alone) | O-HYP = force the GT class (class only; untagged tokens not forced, counted) |
O-GOAL2 = ``g_tac[:, slot2s, :2] := GT pose at 2 s`` | O-ALL = O-HYP + O-GOAL2 (+ GT constraints only if the 6 s GT exists).

A refusal here aborts the roll on the FIRST token.  Zero fires = the edit is unreachable from this caller = REFUSED, never a silent no-op.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

RECORD_NAME = "xtac_record.json"
ARMS = ("OWN", "SELF", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL")
SCENE_KEYS = ("lat_prior", "lon_prior", "behaviour_term")
R8_KEYS = ("logp_lat3", "logp_lon6", "cons_lat8", "cons_lon8")
HOOK_KEYS = ("target_latent", "bank_speed_pred")
CACHE_KEYS = ("g_tac",)
FEED_NAMES = SCENE_KEYS + R8_KEYS + HOOK_KEYS + CACHE_KEYS
#: R10S3-MECH (opt-in, ``--s3-tgp``; PREREG_XTAC_AMENDMENT4_DRAFT.md): F6, the tactical goal point's feed of an S3 checkpoint (R10-H), read off ``out["r8"]["tgp"]["feed"]`` (a frozen
#: ``refcv10_tgp.Feed``: ``goal`` [B, 2] m at t_g, ``b`` [B, 2], ``valid`` [B]).  ``tgp_xy`` is the seam field name (MM Q11).  ``FEED_NAMES`` ITSELF is unchanged: the sealed A1 read
#: is byte-identical; an S3 run uses ``FEED_NAMES_S3``.
TGP_NAMES = ("tgp_xy", "tgp_b", "tgp_valid")
FEED_NAMES_S3 = FEED_NAMES + TGP_NAMES
ARMS_S3_ONLY = ("O-TGP4",)
#: the feeds K-CUT replaces (F1-F5 of SPEC sec. 1.4); ``bank_speed_pred`` is NOT one of them (it reads only under ``anchor_withheld_bank == "pred"`` on a withheld
#: row, ``refc.py:2231-2240``) and is DUMPED and left alone by K-CUT.  F5 is the 2 s slot's (x, y) only.
KCUT_FEEDS = SCENE_KEYS + R8_KEYS + ("target_latent", "g_tac")
FEED_ARMS = ("K-CUT", "K-SHUF")
FORCE_ARMS = ("SELF", "O-SHARP", "O-HYP", "O-ALL")
GOAL_ARMS = ("O-GOAL2", "O-ALL")
NEEDS_GT = ("K-SHUF", "O-HYP", "O-GOAL2", "O-ALL")
NEEDS_DONOR = ("K-SHUF", "O-SHARP")
CONST_SCHEMA = "xtac-hier-const-v1"
#: parameters scaled by ``--d1-scale`` (the D-1 intervention of SPEC sec. 2.4, "every tactical-head parameter"): NOT ``tac_latent_proj`` (it BUILDS F4's
#: constant), NOT ``tac_behaviour_gate_v6`` (it maps F2's constant), NOT ``scorer``.  Aligning this list with WP7's D-1 is an MM question.
# MM 2026-12-11, PREREG_XTAC Amendment 3: WP7's D-1 list, validated on the REAL RefCV3Model (stack/tests/test_r10_l8_wiring.py TAC_PREFIXES;
# a test pins the equality). The draft's extras (gp_head, gp_cond, nav_arg_proj, ego_inj, ego_to_tac, ego_to_str, max_speed_cond) are dropped:
# they condition the planner directly, so scaling them would move the plan for a reason that is not the tactical feeds.
D1_PREFIXES = ("tac_decoder_v6.", "phi_tac.", "lat_head_tac.", "lon_head_tac.", "tac_goal_head.", "tac_goal_tok_head.",
               "r10_tgp.", "str_goal_head.", "gstr_embed.", "gstr_film.", "nav_inj.", "nav_to_tac.", "nav_to_str.",
               "core.strategic.")


class ProbeRefused(RuntimeError):
    """The probe would do nothing, mis-pair a token, or read back a value other than the one the arm declares.  Never caught by the harness."""


# ---------------------------------------------------------------------------------------------------------------------------------------------
# pure helpers (no torch)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def derangement(tokens, logs, seed: int = 0) -> list:
    """A FIXED derangement pi of the tokens with ``log(pi(i)) != log(i)`` (C5).  Seeded shuffle, then a bounded repair of every violating position by a
    swap with a random partner that is valid for BOTH.  Returns ``pi_tokens`` aligned with ``tokens``.  Raises if no valid pairing exists (one log > half)."""
    n = len(tokens)
    logs = [str(x) for x in logs]
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    for _ in range(100 * n + 100):
        bad = [i for i in range(n) if logs[perm[i]] == logs[i]]
        if not bad:
            break
        i = bad[int(rng.integers(len(bad)))]
        for _try in range(10 * n + 10):
            j = int(rng.integers(n))
            if j != i and logs[perm[j]] != logs[i] and logs[perm[i]] != logs[j]:
                perm[i], perm[j] = perm[j], perm[i]
                break
    out = [tokens[int(k)] for k in perm]
    check_derangement(tokens, logs, out)
    return out


def check_derangement(tokens, logs, pi_tokens) -> dict:
    """C5: a permutation, no fixed point, no same-log pair.  Raises ``ProbeRefused`` otherwise; returns the counts."""
    tokens = [str(t) for t in tokens]
    pi_tokens = [str(t) for t in pi_tokens]
    if sorted(pi_tokens) != sorted(tokens):
        raise ProbeRefused("C5: the donor map is not a permutation of the sample tokens")
    lg = {t: str(l) for t, l in zip(tokens, logs)}
    fixed = sum(1 for t, p in zip(tokens, pi_tokens) if t == p)
    same = sum(1 for t, p in zip(tokens, pi_tokens) if lg[t] == lg[p])
    if fixed or same:
        raise ProbeRefused(f"C5: derangement invalid: {fixed} fixed points, {same} same-log pairs")
    return {"n": len(tokens), "fixed_points": 0, "same_log_pairs": 0}


def load_const_table(path: str, expect_md5: str = "") -> dict:
    """``--hier-const``: schema ``xtac-hier-const-v1`` (this kit's own; WP3's builder may differ -- MM question).  Keys: ``lat_prior [8]`` / ``lon_prior [8]``
    (log-probabilities), ``behaviour_term [N]`` (or ``valid_behaviour_freq [22]``, mapped by the model's own gate), ``logp_lat3 [3]``, ``logp_lon6 [6]``,
    ``cons_lat8 [8, 2]``, ``cons_lon8 [8, 2]``, ``goal2_xy [2]``.  ``target_latent`` is NOT in the table: it is ``tac_latent_proj(0)``, built from the model."""
    md5 = md5_file(path)
    if expect_md5 and md5 != expect_md5:
        raise ProbeRefused(f"--hier-const md5 {md5} != --hier-const-md5 {expect_md5}")
    doc = json.load(open(path, encoding="utf-8"))
    if doc.get("schema") != CONST_SCHEMA:
        raise ProbeRefused(f"--hier-const schema {doc.get('schema')!r} != {CONST_SCHEMA!r}")
    shapes = {"lat_prior": (8,), "lon_prior": (8,), "logp_lat3": (3,), "logp_lon6": (6,), "cons_lat8": (8, 2), "cons_lon8": (8, 2), "goal2_xy": (2,)}
    tab = {}
    for k, shp in shapes.items():
        if k not in doc:
            raise ProbeRefused(f"--hier-const lacks {k!r}")
        a = np.asarray(doc[k], np.float64)
        if a.shape != shp or not np.isfinite(a).all():
            raise ProbeRefused(f"--hier-const {k} shape {a.shape} / non-finite (expected {shp})")
        tab[k] = a
    if "behaviour_term" in doc:
        tab["behaviour_term"] = np.asarray(doc["behaviour_term"], np.float64)
    elif "valid_behaviour_freq" in doc:
        tab["valid_behaviour_freq"] = np.asarray(doc["valid_behaviour_freq"], np.float64)
    else:
        raise ProbeRefused("--hier-const lacks behaviour_term / valid_behaviour_freq")
    tab["_md5"] = md5
    tab["_source"] = doc.get("source")
    return tab


def table_from_own_dump(npz_paths, source: str = "own_dump_sample_marginal") -> dict:
    """A FALLBACK const table from OWN's dump(s): the SAMPLE marginals (not train-set marginals; stamped).  Marginal log-probs = log(mean prob); constraints
    = per-query median; ``behaviour_term`` = mean (the gate is linear, so mean of gate(v) == gate(mean v)); goal2 = mean 2 s goal."""
    rows = {k: [] for k in FEED_NAMES}
    slot = None
    for p in npz_paths:
        z = np.load(p, allow_pickle=False)
        slot = int(z["slot2s"])
        for k in FEED_NAMES:
            if k not in z.files:
                raise ProbeRefused(f"{p}: OWN dump lacks {k}")
            rows[k].append(z[k].astype(np.float64))
        z.close()
    cat = {k: np.concatenate(v, 0) for k, v in rows.items()}
    lp = lambda a: np.log(np.exp(a).mean(0).clip(1e-30))  # noqa: E731
    return {"schema": CONST_SCHEMA, "source": source, "n": int(cat["lat_prior"].shape[0]),
            "lat_prior": lp(cat["lat_prior"]).tolist(), "lon_prior": lp(cat["lon_prior"]).tolist(),
            "logp_lat3": lp(cat["logp_lat3"]).tolist(), "logp_lon6": lp(cat["logp_lon6"]).tolist(),
            "behaviour_term": cat["behaviour_term"].mean(0).tolist(),
            "cons_lat8": np.median(cat["cons_lat8"], 0).tolist(), "cons_lon8": np.median(cat["cons_lon8"], 0).tolist(),
            "goal2_xy": cat["g_tac"][:, slot, :2].mean(0).tolist()}


class GT:
    """``xtac_gt.npz`` (``build_xtac_gt.py``) as dicts keyed by token."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.path = path
        self.md5 = md5_file(path)
        self.tokens = [str(t) for t in z["token"]]
        self.logs = [str(t) for t in z["log"]]
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        self.goal2 = z["goal2"].astype(np.float64)
        self.lat3 = z["lat3"].astype(np.int64)
        self.lon6 = z["lon6"].astype(np.int64)
        self.donor = [str(t) for t in z["donor"]]
        self.goal4 = z["goal4"].astype(np.float64) if "goal4" in z.files else None      # S3 only (build_xtac_gt.py --goal4): human_future_poses[7, :2] = 4.0 s
        self.cons4 = z["cons4"].astype(np.float64)
        self.six_s = bool(z["six_s_available"])
        self.definition = str(z["definition"])
        z.close()
        check_derangement(self.tokens, self.logs, self.donor)

    def row(self, tok: str) -> int:
        if tok not in self.idx:
            raise ProbeRefused(f"token {tok} is not in the GT file {self.path}")
        return self.idx[tok]


class DonorSet:
    """OWN's dumps, one per inference seed: ``token -> row``."""

    def __init__(self, spec: str):
        self.spec = spec
        self.rows: dict = {}
        self.md5: dict = {}

    def _path(self, seed: int) -> str:
        if "{seed}" in self.spec:
            return self.spec.replace("{seed}", str(seed))
        return os.path.join(self.spec, f"tac_OWN_s{seed}.npz")

    def get(self, seed: int) -> dict:
        if seed not in self.rows:
            p = self._path(seed)
            if not os.path.exists(p):
                raise ProbeRefused(f"no donor dump for inference seed {seed}: {p}")
            z = np.load(p, allow_pickle=False)
            toks = [str(t) for t in z["token"]]
            arrs = {k: z[k] for k in FEED_NAMES_S3 if k in z.files}
            if int(z["slot2s"]) < 0:
                raise ProbeRefused(f"{p}: bad slot2s")
            z.close()
            self.rows[seed] = {t: {k: a[i] for k, a in arrs.items()} for i, t in enumerate(toks)}
            self.md5[seed] = md5_file(p)
        return self.rows[seed]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# dump store (resumable parts, merged at the end)
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Store:
    def __init__(self, out_dir: str, arm: str, part_every: int = 100):
        self.out_dir, self.arm, self.part_every = out_dir, arm, int(part_every)
        self.buf: dict = {}
        self.n_total: dict = {}
        self.slot2s = -1
        os.makedirs(out_dir, exist_ok=True)

    def add(self, seed: int, tok: str, row: dict) -> None:
        self.buf.setdefault(seed, []).append((tok, row))
        self.n_total[seed] = self.n_total.get(seed, 0) + 1
        if len(self.buf[seed]) >= self.part_every:
            self.flush(seed)

    def _name(self, seed: int) -> str:
        return f"tac_{self.arm}_s{seed}"

    def flush(self, seed: int) -> None:
        items = self.buf.get(seed) or []
        if not items:
            return
        k = len(glob.glob(os.path.join(self.out_dir, self._name(seed) + ".part*.npz")))
        path = os.path.join(self.out_dir, f"{self._name(seed)}.part{k:04d}.npz")
        keys = sorted(items[0][1])
        cols = {"token": np.asarray([t for t, _ in items]), "seed": np.asarray(seed), "arm": np.asarray(self.arm), "slot2s": np.asarray(self.slot2s)}
        for key in keys:
            cols[key] = np.stack([r[key] for _, r in items])
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **cols)
        os.replace(tmp, path)
        self.buf[seed] = []

    def finish(self) -> dict:
        rec = {}
        seeds = set(self.buf) | set(self.n_total)
        for p in glob.glob(os.path.join(self.out_dir, f"tac_{self.arm}_s*.npz")):
            b = os.path.basename(p)
            if ".part" not in b and not b.endswith(".tmp.npz"):
                seeds.add(int(b.split("_s")[-1].split(".")[0]))
        for s in sorted(seeds):
            self.flush(s)
            rec[str(s)] = self._merge(s)
            rec[str(s)]["tokens_dumped_this_launch"] = self.n_total.get(s, 0)
        return rec

    def _merge(self, seed: int) -> dict:
        final = os.path.join(self.out_dir, self._name(seed) + ".npz")
        parts = sorted(glob.glob(os.path.join(self.out_dir, self._name(seed) + ".part*.npz")))
        srcs = ([final] if os.path.exists(final) else []) + parts
        if not srcs:
            return {"n_tokens": 0}
        seen: dict = {}
        slot = -1
        for p in srcs:
            z = np.load(p, allow_pickle=False)
            toks = [str(t) for t in z["token"]]
            slot = int(z["slot2s"])
            arrs = {k: z[k] for k in z.files if k not in ("token", "seed", "arm", "slot2s")}
            z.close()
            for i, t in enumerate(toks):
                row = {k: v[i] for k, v in arrs.items()}
                if t in seen:
                    for k, v in row.items():
                        if not np.array_equal(v, seen[t][k]):
                            raise ProbeRefused(f"token {t} dumped twice with different {k}")
                    continue
                seen[t] = row
        toks = sorted(seen)
        cols = {k: np.stack([seen[t][k] for t in toks]) for k in seen[toks[0]]}
        cols.update(token=np.asarray(toks), seed=np.asarray(seed), arm=np.asarray(self.arm), slot2s=np.asarray(slot))
        tmp = final + ".tmp.npz"
        np.savez_compressed(tmp, **cols)
        chk = np.load(tmp, allow_pickle=False)
        ok = [str(t) for t in chk["token"]] == toks
        chk.close()
        if not ok:
            raise ProbeRefused(f"merged {final} does not re-read equal; parts kept")
        os.replace(tmp, final)
        for p in parts:                                   # this tool's own temp data, deleted after the verified merge
            os.remove(p)
        return {"n_tokens": len(toks), "file": final, "md5": md5_file(final)}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the probe
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _tensor_like(torch, value, ref):
    """``value`` (numpy, no batch dim) -> a tensor shaped ``ref`` (batch kept), same dtype / device as ``ref``."""
    t = torch.as_tensor(np.asarray(value)).to(device=ref.device, dtype=ref.dtype)
    t = t.reshape((1,) + tuple(t.shape)) if t.dim() == ref.dim() - 1 else t
    if tuple(t.shape[1:]) != tuple(ref.shape[1:]):
        raise ProbeRefused(f"replacement shape {tuple(t.shape)} does not fit the fed tensor {tuple(ref.shape)}")
    return t.expand(ref.shape[0], *t.shape[1:]).clone()


class Probe:
    def __init__(self, arm: str, out_dir: str, *, gt: GT | None = None, donors: DonorSet | None = None, table: dict | None = None,
                 d1_scale: float = 0.0, part_every: int = 100, s3: bool = False):
        if arm not in ARMS and not (s3 and arm in ARMS_S3_ONLY):
            raise ProbeRefused(f"--xtac-arm {arm!r} not in {ARMS}" + (" (O-TGP4 needs --s3-tgp)" if arm in ARMS_S3_ONLY else ""))
        if s3 and arm == "K-CUT":
            raise ProbeRefused("--s3-tgp: K-CUT is not defined for an S3 checkpoint (its const table is A1's F1-F5; R10-F's const feed is its own arm, PREREG_R10S3 sec. 2.2)")
        if arm == "O-TGP4" and (gt is None or gt.goal4 is None):
            raise ProbeRefused("arm O-TGP4 needs --gt WITH goal4 (rebuild the GT with build_xtac_gt.py --goal4)")
        if arm in NEEDS_GT and gt is None:
            raise ProbeRefused(f"arm {arm} needs --gt")
        if arm in NEEDS_DONOR and donors is None:
            raise ProbeRefused(f"arm {arm} needs --donor (OWN's dump at the same inference seed)")
        if arm == "K-CUT" and table is None:
            raise ProbeRefused("arm K-CUT needs --hier-const")
        self.arm, self.gt, self.donors, self.table, self.d1_scale = arm, gt, donors, table, float(d1_scale)
        self.s3 = bool(s3)
        self.feeds = FEED_NAMES_S3 if self.s3 else FEED_NAMES
        self.store = Store(out_dir, arm, part_every)
        self.pending = None
        self.cur = None
        self.model = None
        self.n_scene_tokens = 0
        self.fires: dict = {}
        self.tap: dict = {}
        self.counts: dict = {"tokens": 0, "forced_lat3": 0, "forced_lon6": 0, "untagged_lat3": 0, "untagged_lon6": 0, "goal_edits": 0, "goal_untagged": 0,
                             "feed_edits": 0, "self_forces": 0, "pairing_checks": 0, "readbacks_ok": 0}
        if self.s3:
            self.counts.update(tgp4_edits=0, tgp4_untagged=0)
        self.arm_tokens: dict = {}
        self.consts: dict = {}
        self.d1: dict | None = None
        self.torch = None

    # ---- load-time -------------------------------------------------------------------------------------------------------------------
    def attach_model(self, model) -> None:
        import torch
        self.torch, self.model = torch, model
        self.slot2s = int(model._tau_slot_2s())
        self.store.slot2s = self.slot2s
        orig_hook, orig_scene = model._hook, model._scene_hook          # bound methods, captured BEFORE the instance attributes shadow them
        probe = self

        def _hook_w(cache, *a, **k):
            inner = orig_hook(cache, *a, **k)

            def hook(pooled_seq, ctx):
                return probe.on_hook(inner(pooled_seq, ctx), cache)
            return hook

        def _scene_w(cache, *a, **k):
            inner = orig_scene(cache, *a, **k)
            if inner is None:
                raise ProbeRefused("model._scene_hook returned None: no behaviour decoder is built, so there is no tactical feed to probe")

            def hook(*aa, **kk):
                return probe.on_scene(inner(*aa, **kk))
            return hook

        model._hook, model._scene_hook = _hook_w, _scene_w
        if self.arm == "K-CUT":
            self._build_consts()
        if self.d1_scale not in (0.0, 1.0):
            self._scale_d1()

    def _scale_d1(self) -> None:
        by = {}
        with self.torch.no_grad():
            for n, p in self.model.named_parameters():
                for pre in D1_PREFIXES:
                    if n.startswith(pre):
                        p.mul_(self.d1_scale)
                        by[pre] = by.get(pre, 0) + int(p.numel())
                        break
        if not by:
            raise ProbeRefused("--d1-scale matched no parameter: the intervention would silently do nothing")
        self.d1 = {"scale": self.d1_scale, "params_by_prefix": by, "prefixes_unmatched": [p for p in D1_PREFIXES if p not in by]}

    def _build_consts(self) -> None:
        torch, m, tab = self.torch, self.model, self.table
        c = {k: tab[k] for k in ("lat_prior", "lon_prior", "logp_lat3", "logp_lon6", "cons_lat8", "cons_lon8", "goal2_xy")}
        with torch.no_grad():
            if "behaviour_term" in tab:
                c["behaviour_term"] = tab["behaviour_term"]
            else:
                f = torch.as_tensor(tab["valid_behaviour_freq"], dtype=torch.float32).reshape(1, -1)
                c["behaviour_term"] = m.tac_behaviour_gate_v6(f.to(next(m.tac_behaviour_gate_v6.parameters()).device))[0].float().cpu().numpy()
            lin = m.tac_latent_proj
            z0 = torch.zeros(1, lin.in_features, dtype=lin.weight.dtype, device=lin.weight.device)
            c["target_latent"] = lin(z0)[0].float().cpu().numpy()                           # F4 = tac_latent_proj(0)
        self.consts = c

    # ---- the per-token protocol (called by the patched bridge attributes) ---------------------------------------------------------------
    def note_scene(self, arm_seed, tok: str, seed) -> None:
        self.pending = (str(tok), int(arm_seed), int(seed))

    def before_model(self, seed, model) -> tuple:
        if self.pending is None:
            raise ProbeRefused("run_model8 without a preceding scene_seed: the token of this forward is unknown")
        tok, aseed, s = self.pending
        if int(seed) != s:
            raise ProbeRefused(f"run_model8 seed {seed} != the seed scene_seed returned for {tok} ({s}): the (token, forward) pairing is broken")
        self.pending = None
        self.counts["pairing_checks"] += 1
        if getattr(model, "_r8_force", None) is not None:
            raise ProbeRefused("a stale r8 force is pending before this forward")
        self.cur = {"tok": tok, "aseed": aseed}
        self.fires = {"hook": 0, "scene": 0, "force": 0, "goal": 0}
        for k in self.feeds:
            self.fires["feed:" + k] = 0
        if self.s3:
            self.fires["tgp4"] = 0
        self.tap = {}
        self._arm_force(tok, aseed, model)
        return tok, aseed

    def _arm_force(self, tok: str, aseed: int, model) -> None:
        torch = self.torch
        arm = self.arm
        self.cur["want"] = {}
        dev = next(model.parameters()).device                       # ``_r8_apply_force`` casts the dtype, never the device (MM 2026-12-12: the 12-11 smoke died here on CUDA)
        if arm == "SELF":
            model.set_r8_force(cons=torch.full((1, 4), float("nan"), device=dev), min_alloc=int(model.cfg.refcv8.alloc_min_each))
            self.fires["force"] += 1
            self.counts["self_forces"] += 1
            return
        if arm == "O-SHARP":
            own = self.donors.get(aseed).get(tok)
            if own is None:
                raise ProbeRefused(f"O-SHARP: OWN's dump at seed {aseed} has no token {tok}")
            lat, lon = int(np.argmax(own["logp_lat3"])), int(np.argmax(own["logp_lon6"]))
        elif arm in ("O-HYP", "O-ALL"):
            r = self.gt.row(tok)
            lat, lon = int(self.gt.lat3[r]), int(self.gt.lon6[r])
            lat, lon = (lat if lat >= 0 else None), (lon if lon >= 0 else None)
            self.counts["untagged_lat3"] += lat is None
            self.counts["untagged_lon6"] += lon is None
        else:
            return
        kw = {}
        if lat is not None:
            kw["lat3"] = lat
            self.counts["forced_lat3"] += 1
        if lon is not None:
            kw["lon6"] = lon
            self.counts["forced_lon6"] += 1
        if arm == "O-ALL" and self.gt.six_s:
            c = self.gt.cons4[self.gt.row(tok)]
            if np.isfinite(c).any():
                kw["cons"] = torch.as_tensor(c, dtype=torch.float32, device=dev).reshape(1, 4)
                kw["min_alloc"] = int(model.cfg.refcv8.alloc_min_each)
        self.cur["want"] = {"lat3": lat, "lon6": lon}
        if kw:
            model.set_r8_force(**kw)
            self.fires["force"] += 1

    def after_model(self, tok: str, aseed: int, model, res: dict) -> None:
        arm = self.arm
        if getattr(model, "_r8_force", None) is not None:
            raise ProbeRefused(f"C3: the force was NOT consumed by the forward of {tok}")
        if self.fires["hook"] != 1 or self.fires["scene"] != 1:
            raise ProbeRefused(f"the wrappers fired hook={self.fires['hook']} scene={self.fires['scene']} times for {tok} (must be exactly 1 each; "
                               f"0 = the edit is unreachable from this caller)")
        exp = {}
        if arm in FEED_ARMS:
            for k in (KCUT_FEEDS if arm == "K-CUT" else self.feeds):
                exp["feed:" + k] = 1
        if arm in FORCE_ARMS:
            wants = self.cur.get("want") or {}
            exp["force"] = 1 if (arm == "SELF" or any(v is not None for v in wants.values())) else 0
        if arm in GOAL_ARMS:
            exp["goal"] = 1 if self.cur.get("goal_ok", True) else 0
        if arm == "O-TGP4":
            exp["tgp4"] = 1 if self.cur.get("tgp4_ok", True) else 0
        for k, v in self.fires.items():
            if k in ("hook", "scene"):
                continue
            if v != exp.get(k, 0):
                raise ProbeRefused(f"edit '{k}' fired {v} times for {tok}, the arm {arm} declares {exp.get(k, 0)}")
        # C4 readbacks of the forced class (post-force argmax of the feed the planner got)
        want = self.cur.get("want") or {}
        r8 = self.tap.get("r8") or {}
        if want.get("lat3") is not None:
            if int(r8["logp_lat3"].argmax()) != int(want["lat3"]):
                raise ProbeRefused(f"C4: post-force lat3 argmax != the forced class for {tok}")
            self.counts["readbacks_ok"] += 1
        if want.get("lon6") is not None:
            if int(r8["logp_lon6"].argmax()) != int(want["lon6"]):
                raise ProbeRefused(f"C4: post-force lon6 argmax != the forced class for {tok}")
            self.counts["readbacks_ok"] += 1
        row = {k: np.asarray(self.tap[k]) for k in self.feeds if k in self.tap}
        self.store.add(aseed, tok, row)
        self.counts["tokens"] += 1
        self.arm_tokens.setdefault(aseed, 0)
        self.arm_tokens[aseed] += 1
        self.cur = None

    # ---- the instance-hook edits -----------------------------------------------------------------------------------------------------
    def _replace(self, name: str, ref, value):
        self.fires["feed:" + name] += 1
        self.counts["feed_edits"] += 1
        return _tensor_like(self.torch, value, ref)

    def _feed_values(self) -> dict:
        """name -> replacement array for the current token (K-CUT: the table; K-SHUF: the donor token's row)."""
        if self.arm == "K-CUT":
            return self.consts
        tok, aseed = self.cur["tok"], self.cur["aseed"]
        dtok = self.gt.donor[self.gt.row(tok)]
        drow = self.donors.get(aseed).get(dtok)
        if drow is None:
            raise ProbeRefused(f"K-SHUF: OWN's dump at seed {aseed} has no donor token {dtok} (for {tok})")
        self.cur["donor_tok"] = dtok
        return drow

    def on_scene(self, out: dict) -> dict:
        self.fires["scene"] += 1
        out = dict(out)
        r8 = None if out.get("r8") is None else dict(out["r8"])
        for k in SCENE_KEYS:
            if out.get(k) is None:
                raise ProbeRefused(f"the scene hook returned no '{k}': the feed is absent on this build (an edit would silently do nothing)")
        if r8 is None:
            raise ProbeRefused("the scene hook returned no 'r8' feed: this build has no refcv8 seams")
        for k in R8_KEYS:
            if r8.get(k) is None:
                raise ProbeRefused(f"the scene hook's r8 feed has no '{k}'")
        if self.arm in FEED_ARMS:
            vals = self._feed_values()
            for k in SCENE_KEYS:
                if self.arm == "K-SHUF" or k in KCUT_FEEDS:
                    out[k] = self._replace(k, out[k], vals[k])
            for k in R8_KEYS:
                r8[k] = self._replace(k, r8[k], vals[k])
        if self.s3:
            self._on_tgp(r8)
        elif r8.get("tgp") is not None:
            raise ProbeRefused("the scene hook's r8 feed carries a tactical goal point (an S3 checkpoint) but --s3-tgp is off: F6 would be neither dumped nor shuffled; pass --s3-tgp")
        out["r8"] = r8
        for k in SCENE_KEYS:
            self.tap[k] = out[k].detach().float().cpu().numpy()[0]
        self.tap["r8"] = {k: r8[k].detach().float().cpu().numpy()[0] for k in R8_KEYS}
        for k in R8_KEYS:
            self.tap[k] = self.tap["r8"][k]
        return out

    def _on_tgp(self, r8: dict) -> None:
        """S3 (R10S3-MECH): F6.  ``r8['tgp'] = {'feed': Feed(goal [B,2], b [B,2], valid [B]), 'slot': int}`` (refc_v3.py `_r10_scene_feeds`).  Replaces ``r8['tgp']`` by a NEW dict with a NEW
        frozen Feed (never mutates the model's objects).  K-SHUF: the donor token's goal / b / valid.  O-TGP4: goal := the GT 4 s pose, valid 1, b kept (read back exactly).  Always dumps the fed values."""
        import dataclasses
        t = r8.get("tgp")
        if t is None or t.get("feed") is None:
            raise ProbeRefused("--s3-tgp: the scene hook's r8 feed has no 'tgp' (this checkpoint has no tactical goal point: the edit would silently do nothing)")
        feed = t["feed"]
        if self.arm == "K-SHUF":
            vals = self._feed_values()
            miss = [k for k in TGP_NAMES if k not in vals]
            if miss:
                raise ProbeRefused(f"K-SHUF --s3-tgp: the donor dump has no {miss} (OWN must be rolled with --s3-tgp)")
            feed = dataclasses.replace(feed, goal=self._replace("tgp_xy", feed.goal, vals["tgp_xy"]), b=self._replace("tgp_b", feed.b, vals["tgp_b"]),
                                       valid=self._replace("tgp_valid", feed.valid, vals["tgp_valid"]))
        elif self.arm == "O-TGP4":
            g4 = self.gt.goal4[self.gt.row(self.cur["tok"])]
            if not np.isfinite(g4).all():
                self.cur["tgp4_ok"] = False
                self.counts["tgp4_untagged"] += 1
            else:
                torch = self.torch
                goal = torch.as_tensor(g4).to(device=feed.goal.device, dtype=feed.goal.dtype).reshape(1, 2).expand(feed.goal.shape[0], 2).clone()
                feed = dataclasses.replace(feed, goal=goal, valid=torch.ones_like(feed.valid))
                self.fires["tgp4"] += 1
                self.counts["tgp4_edits"] += 1
                back = feed.goal.detach().double().cpu().numpy()[0]
                want = torch.as_tensor(g4).to(dtype=feed.goal.dtype).double().numpy()
                if not np.array_equal(back, want) or float(feed.valid.min()) != 1.0:
                    raise ProbeRefused(f"C4: the fed TGP read back {back} (valid {float(feed.valid.min())}) != the GT 4 s pose {want} with valid 1")
                self.counts["readbacks_ok"] += 1
        r8["tgp"] = {**t, "feed": feed}
        self.tap["tgp_xy"] = feed.goal.detach().float().cpu().numpy()[0]
        self.tap["tgp_b"] = feed.b.detach().float().cpu().numpy()[0]
        self.tap["tgp_valid"] = feed.valid.detach().float().cpu().numpy().reshape(-1)[0]

    def on_hook(self, out: dict, cache: dict) -> dict:
        self.fires["hook"] += 1
        out = dict(out)
        torch = self.torch
        if out.get("target_latent") is None or cache.get("g_tac") is None:
            raise ProbeRefused("the v3 hook returned no target_latent / cache has no g_tac: the feed is absent on this build")
        if self.arm in FEED_ARMS:
            vals = self._feed_values()
            out["target_latent"] = self._replace("target_latent", out["target_latent"], vals["target_latent"])
            if self.arm == "K-SHUF":
                out["bank_speed_pred"] = self._replace("bank_speed_pred", out["bank_speed_pred"], vals["bank_speed_pred"])
                cache["g_tac"] = self._replace("g_tac", cache["g_tac"], vals["g_tac"])
            else:
                g = cache["g_tac"].clone()
                g[:, self.slot2s, :2] = torch.as_tensor(vals["goal2_xy"]).to(device=g.device, dtype=g.dtype)
                cache["g_tac"] = g
                self.fires["feed:g_tac"] += 1
                self.counts["feed_edits"] += 1
        if self.arm in GOAL_ARMS:
            r = self.gt.row(self.cur["tok"])
            g2 = self.gt.goal2[r]
            if not np.isfinite(g2).all():
                self.cur["goal_ok"] = False
                self.counts["goal_untagged"] += 1
            else:
                g = cache["g_tac"].clone()
                g[:, self.slot2s, :2] = torch.as_tensor(g2).to(device=g.device, dtype=g.dtype)
                cache["g_tac"] = g
                self.fires["goal"] += 1
                self.counts["goal_edits"] += 1
                back = cache["g_tac"][:, self.slot2s, :2].detach().double().cpu().numpy()[0]
                want = torch.as_tensor(g2).to(dtype=g.dtype).double().numpy()
                if not np.array_equal(back, want):
                    raise ProbeRefused(f"C4: g_tac[:, slot2s, :2] read back {back} != the GT {want}")
                self.counts["readbacks_ok"] += 1
        self.tap["target_latent"] = out["target_latent"].detach().float().cpu().numpy()[0]
        if out.get("bank_speed_pred") is None:
            raise ProbeRefused("the v3 hook returned no bank_speed_pred")
        self.tap["bank_speed_pred"] = out["bank_speed_pred"].detach().float().cpu().numpy().reshape(-1)[0]
        self.tap["g_tac"] = cache["g_tac"].detach().float().cpu().numpy()[0]
        return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
def install(B, probe: Probe) -> dict:
    """Patch the three module attributes of the (imported) ``refcv8_bridge`` module ``B``.  Returns the originals (for the tests)."""
    orig = {"load_refcv8": B.load_refcv8, "scene_seed": B.scene_seed, "run_model8": B.run_model8}

    def load_refcv8_x(ckpt, config, device="cpu", precision="auto"):
        out = orig["load_refcv8"](ckpt, config, device, precision)
        probe.attach_model(out[0])
        return out

    def scene_seed_x(arm_seed, tok):
        s = orig["scene_seed"](arm_seed, tok)
        probe.note_scene(arm_seed, tok, s)
        return s

    def run_model8_x(model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
        tok, aseed = probe.before_model(seed, model)
        res = orig["run_model8"](model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=r8_nav)
        probe.after_model(tok, aseed, model, res)
        return res

    B.load_refcv8, B.scene_seed, B.run_model8 = load_refcv8_x, scene_seed_x, run_model8_x
    return orig


def _argv_value(argv: list, flag: str, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: tac_probe.py <pkg_code_dir> --xtac-arm ARM [--gt npz] [--donor dir] [--hier-const json] [--d1-scale F] -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    head, bargv = argv[:cut], argv[cut + 1:]
    arm = _argv_value(head, "--xtac-arm")
    s3 = "--s3-tgp" in head
    if not head or not (arm in ARMS or (s3 and arm in ARMS_S3_ONLY)):
        print(f"ZZREFUSE_xtac_flag: --xtac-arm {{{','.join(ARMS)}}} is mandatory (no default); got {arm!r}", file=sys.stderr)
        return 2
    code = head[0]
    out = _argv_value(bargv, "--out")
    if not out:
        print("ZZREFUSE_no_out: the bridge argv has no --out", file=sys.stderr)
        return 2
    gt = GT(_argv_value(head, "--gt")) if _argv_value(head, "--gt") else None
    donors = DonorSet(_argv_value(head, "--donor")) if _argv_value(head, "--donor") else None
    table = load_const_table(_argv_value(head, "--hier-const"), _argv_value(head, "--hier-const-md5", "")) if _argv_value(head, "--hier-const") else None
    probe = Probe(arm, out, gt=gt, donors=donors, table=table, d1_scale=float(_argv_value(head, "--d1-scale", 0.0)),
                  part_every=int(_argv_value(head, "--part-every", 100)), s3=s3)
    sys.path.insert(0, code)
    t0 = time.time()
    import refcv8_bridge as B  # noqa: E402  (the banked bridge, unedited)
    import run_bridge8 as RB8  # noqa: E402  (imports the same module object, so the patched attributes are what it calls)
    install(B, probe)
    rc = RB8.main(bargv)
    dump = probe.store.finish()
    rec = {"xtac_arm": arm, "rc": rc, "wall_s": round(time.time() - t0, 2), "bridge_argv": bargv, "tool": "tac_probe.py", "counts": probe.counts,
           "dump": dump, "d1": probe.d1, "gt_md5": None if gt is None else gt.md5, "gt_definition": None if gt is None else gt.definition,
           "hier_const_md5": None if table is None else table["_md5"], "hier_const_source": None if table is None else table["_source"],
           "donor_md5": None if donors is None else donors.md5, "tokens_per_seed": {str(k): v for k, v in probe.arm_tokens.items()},
           "feeds": list(FEED_NAMES), "kcut_feeds": list(KCUT_FEEDS), "slot2s": getattr(probe, "slot2s", None)}
    if s3:
        rec["s3_tgp"] = True
        rec["feeds"] = list(FEED_NAMES_S3)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, RECORD_NAME), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=str)
    print("ZZXTAC " + json.dumps({"arm": arm, "rc": rc, "tokens": probe.counts["tokens"]}), flush=True)
    if rc == 0 and probe.counts["tokens"] == 0 and not any(v.get("n_tokens") for v in dump.values()):
        print("ZZREFUSE_xtac_no_token_forwarded: the probe saw zero forwards (every row resumed from disk, or the patched attributes are unreachable)", file=sys.stderr)
        return 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
