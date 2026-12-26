#!/usr/bin/env python3
"""r10rl_ktrl.py -- KT-RL: does the TRAINER-PATH forward of the R10-RL pilot reproduce the bridge's DEPLOYED forward?  (WPB_TRAINER_PLAN sec. 1.4; B5 step 2.)

WHAT IT PROVES (the three unproven inputs of sec. 1.4, read as MODEL-INPUT equality, so a mismatch names the input):
  1. the LEGAL rows      -- the `r8_nav` row and `v_max_*` the model is FED; `model._r8_legal_row is True` and eval mode are recorded as provenance;
  2. the nav token       -- the `nav_cmd` the model is fed (the trainer reads the v7 column, the bridge reads driving_command[3]);
  3. the perception grid -- `perception_grid` / `perception_valid` (and the frames, the history and `v0`).
  and what comes OUT: the 149-plan fan (`SamplerInputsV10.bank`), `sel_score_v3`, the three keep masks, `traj`, the pick (`sel_idx`).

THE TOLERANCE (PRE-STATED HERE, from sec. 1.4; nothing is proposed beyond it):
  * batch 1, the scene seed set as the bridge sets it (`torch.manual_seed(scene_seed)` right before the forward): every input AND every output BIT-IDENTICAL
    (`np.array_equal`, max abs deviation exactly 0.0) on all N = 64 pool tokens.  The only barred output tolerance, and it is zero.
  * batch 16 (4 batches of 16 consecutive tokens): the INPUTS (per item) must again be bit-identical -- they do not depend on the batch size, and this is where a nav / grid /
    LEGAL defect that only the batched collate has would show.  The OUTPUTS are RECORDED, NOT BARRED (plan: "the max deviation is recorded, not barred"): the start noise is drawn per
    batch, not per scene seed (declared in the plan), so a b16 fan differs from the bridge's by construction.  No numeric tolerance is invented for them.
  * mutation arms that must go RED (each run in the same process on the first 8 tokens): `no_legal` (the stamp removed), `train_mode`, `nav_swap` (the nav column changed).
    The verdict is PASS only when the unmutated arm is PASS and every mutation arm is FAIL.

WHAT CLOSES R10RL-KTRL: the sha256 of the verdict JSON written by `run` / `dry` (`--out`), banked, then written into `launch_gate._R10RL_KTRL_SHA256` by a reviewed code change.
The record has no clock and no host name: the same inputs give the same bytes.

MODES
  select  --pool-file P --pool-sha256 S --out tokens.json         the 64 pool tokens with the smallest sha256(token) (the LITERALS row 3a rule); never a clip name
  run     --code DIR --trainer-argv A.json --probe-code D --ckpt INIT --config CFG --tokens T.json --out V.json     THOR ONLY, GPU: builds the model and data EXACTLY as the trainer
          does (refc_v3_train.main on the smoke argv, its `refcv10_rl_data.launch` replaced by this check), loads the A1X-C init, runs both paths.  NOT run on Thor yet.
  dry     --out V.json                                            dev box, CPU: the tiny refcv8-type rig, a toy bridge that assembles the same inputs by its own route

Evidence class: MEASURED by stack/tests/test_r10rl_thor_kit.py on the tiny rig (dry); the `run` mode is UNTESTED against the real trainer, BridgeSource and Thor.  Tier: T0 machinery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

SCHEMA = "r10rl-ktrl/1"
N_TOKENS = 64
N_ARM_TOKENS = 8
BIG_BATCH = 16
OUT_KEYS = ("anchor_traj", "sel_idx", "traj", "sel_score_v3", "reach_keep", "ceil_keep", "r8_emit_keep")
ARMS = ("no_legal", "train_mode", "nav_swap")
TOLERANCE = {"batch1": "bit-identical: every input and output, max abs deviation exactly 0.0, on all 64 tokens",
             "batch16_inputs": "bit-identical per item (they do not depend on the batch size)",
             "batch16_outputs": "RECORDED, NOT BARRED (WPB_TRAINER_PLAN 1.4: start noise is drawn per batch, not per scene seed)"}


# ------------------------------------------------------------------------------------------------ pure helpers
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_tokens(pool_tokens, n: int = N_TOKENS) -> list:
    """The `n` pool tokens with the smallest sha256(token) (LITERALS row 3a's rule), returned sorted; a pure function of the pool list."""
    toks = sorted(set(str(t) for t in pool_tokens), key=lambda t: (hashlib.sha256(t.encode()).hexdigest(), t))
    if len(toks) < n:
        raise SystemExit(f"[ktrl] the pool holds {len(toks)} tokens, need {n}")
    return sorted(toks[:n])


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        if hasattr(x, "numpy"):
            return x.numpy()
    return np.asarray(x)


#: the model inputs that are NOT forward arguments: the ego window and its actions, handed over by `core.set_ego_window` and consumed by the next forward.
#: MEASURED on Thor 2026-12-16 (D-R10RL-KTRL-DVB-1): every forward argument read exact while anchor_traj (the ha0_ext_pose prior reads the ego window) and
#: the fan differed by metres -- an input the comparison never saw.  They are recorded as inputs (`in::ego_window`, `in::ego_n_past`, `in::ego_actions`)
HIDDEN_INPUTS = ("ego_window", "ego_n_past", "ego_actions")


def ego_inputs(model) -> dict:
    core = getattr(model, "core", None)
    w = getattr(core, "_ego_window", None)
    out = {}
    if w is not None:
        out["ego_window"], out["ego_n_past"] = w[0], int(w[1])
    act = getattr(core, "_ego_actions", None)
    if act is not None:
        out["ego_actions"] = act
    return out


class ForwardTap:
    """Records every call of `model.forward` made inside the `with` block: (args, kwargs, output).  The instance attribute is removed again, whatever happens."""

    def __init__(self, model):
        self.model, self.calls = model, []

    def __enter__(self):
        self._had = "forward" in self.model.__dict__
        self._orig = self.model.forward
        tap = self

        def tapped(*a, **k):
            hidden = ego_inputs(self.model)                             # read BEFORE the forward: it consumes them
            o = self._orig(*a, **k)
            tap.calls.append((a, {**k, **hidden}, o))
            return o
        self.model.forward = tapped
        return self

    def __exit__(self, *exc):
        if self._had:
            self.model.forward = self._orig
        else:
            del self.model.forward
        return False

    def one(self):
        if len(self.calls) != 1:
            raise RuntimeError(f"[ktrl] {len(self.calls)} model forwards in one forward call (must be exactly 1)")
        return self.calls[0]


#: a sliced array larger than this is KEPT AS A DIGEST, not as an array (MEASURED on Thor 2026-12-16, D-R10RL-KTRL-DVB-1: keeping every token's full input frames on both
#: paths, at batch 1 and 16, grew the KT-RL process to 97 GB and the kernel OOM-killed it).  The digest keeps the comparison's meaning EXACTLY: it hashes the
#: CANONICAL float64 values (equal values in different dtypes are equal, NaN positions compare equal, -0.0 == 0.0, as `dev` reads arrays); a differing digest
#: reads inf (the bar is bit-identity, so the verdict is unchanged; only the size of a deviation is not kept).
BIG_BYTES = 1 << 22


class Digest:
    """The exact identity of one large array: shape + sha256 of its canonical float64 values."""
    __slots__ = ("shape", "sha")

    def __init__(self, a):
        import numpy as np
        c = np.array(a, dtype=np.float64, copy=True, order="C")
        c += 0.0                                                              # -0.0 -> 0.0 (in place: a 0-d array stays an array)
        c[np.isnan(c)] = np.nan                                               # one NaN bit pattern
        self.shape, self.sha = tuple(np.shape(a)), hashlib.sha256(c.tobytes()).hexdigest()

    def __eq__(self, other):
        return isinstance(other, Digest) and self.shape == other.shape and self.sha == other.sha

    def __repr__(self):
        return f"Digest(shape={self.shape}, sha={self.sha[:12]})"


def _slice(v, i: int, b: int):
    a = to_np(v)
    s = a[i] if (a.ndim >= 1 and a.shape[0] == b) else a
    return Digest(s) if getattr(s, "nbytes", 0) > BIG_BYTES else s


#: the sampler's own inputs, recorded as DIAGNOSTICS (`smp::*`): they localise WHERE two paths with equal inputs part (context, prior, candidate set,
#: start noise).  They are NOT in the verdict: the pre-registered bar reads the model's inputs and outputs (TOLERANCE).  D-R10RL-KTRL-DVB-1, 2026-12-16
SAMPLER_FIELDS = ("kv", "cond", "v_ms", "agents", "agent_pad", "agent_pos", "bev", "v", "cand_src", "x0_offset", "x0_n", "eps", "t_noise", "steps")
INTERNAL = "smp::"


def sampler_internals(si) -> dict:
    out = {}
    for k in SAMPLER_FIELDS:
        v = getattr(si, k, None)
        if v is None:
            continue
        out[k] = to_np(v) if hasattr(v, "shape") else v
    for j, v in enumerate(getattr(si, "prior", None) or ()):
        if v is not None:
            out[f"prior{j}"] = to_np(v) if hasattr(v, "shape") else v
    return out


def records_from_call(call, sampler_inputs, b: int) -> list:
    """One flat record per batch item: `in::*` (the model's inputs), `out::*` (OUT_KEYS), `bank` (the fan), `pick`.  Non-tensor inputs (steps) are carried whole."""
    args, kw, out = call
    base = {}
    if args:
        base["in::frames"] = args[0]
    for k, v in kw.items():
        if v is not None:
            base[f"in::{k}"] = v
    # each tensor leaves the device ONCE (a per-item to_np copied the whole batch b times, and every small slice kept its whole copy alive)
    base = {k: (to_np(v) if hasattr(v, "shape") else v) for k, v in base.items()}
    outs = {k: to_np(out[k]) for k in OUT_KEYS if out.get(k) is not None}
    bank = to_np(sampler_inputs.bank)
    smp = sampler_internals(sampler_inputs)
    recs = []
    for i in range(b):
        r = {}
        for k, v in base.items():
            r[k] = _slice(v, i, b) if hasattr(v, "shape") else v
        for k, v in outs.items():
            r[f"out::{k}"] = _slice(v, i, b)
        r["bank"] = _slice(bank, i, b)
        for k, v in smp.items():
            r[f"smp::{k}"] = _slice(v, i, b) if hasattr(v, "shape") else v
        if out.get("sel_idx") is not None:
            sel = to_np(out["sel_idx"]).reshape(-1)
            r["pick"] = int(sel[i] if sel.size == b else sel[0])
        recs.append(r)
    return recs


def dev(a, b) -> float:
    """0.0 iff bit-identical (NaN positions equal); else the max abs deviation (inf for a shape / type mismatch or a non-numeric difference)."""
    if isinstance(a, (int, float, str, bool)) or isinstance(b, (int, float, str, bool)):
        return 0.0 if a == b else float("inf")
    if isinstance(a, Digest) or isinstance(b, Digest):                      # one side large: compare exact identities
        a, b = (x if isinstance(x, Digest) else Digest(np.asarray(x)) for x in (a, b))
        return 0.0 if a == b else float("inf")
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        if np.array_equal(a, b, equal_nan=True):
            return 0.0
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        d = np.where(np.isnan(d), np.inf, d)
        return float(d.max()) if d.size else 0.0
    return 0.0 if np.array_equal(a, b) else float(np.count_nonzero(a != b) or 1)


def compare(ra: dict, rb: dict) -> dict:
    """{key: deviation} over the union of keys; a key present on one side only is inf."""
    out = {}
    for k in sorted(set(ra) | set(rb)):
        out[k] = dev(ra[k], rb[k]) if (k in ra and k in rb) else float("inf")
    return out


def _j(x):
    return "inf" if (isinstance(x, float) and x == float("inf")) else x


def summarise(per_token: list) -> dict:
    """Max deviation per key over the tokens, and whether any key deviates."""
    keys = sorted({k for d in per_token for k in d})
    mx = {k: max(d.get(k, float("inf")) for d in per_token) for k in keys}
    n_off = {k: sum(1 for d in per_token if d.get(k, float("inf")) != 0.0) for k in keys}
    pub = [k for k in keys if not k.startswith(INTERNAL)]
    return {"max_dev": {k: _j(mx[k]) for k in pub}, "n_keys": len(pub),
            "exact": all(mx[k] == 0.0 for k in pub), "bad_keys": [k for k in pub if mx[k] != 0.0],
            "n_tokens_off": {k: n_off[k] for k in pub if n_off[k]},
            "internal_max_dev": {k: _j(mx[k]) for k in keys if k.startswith(INTERNAL)},
            "internal_n_tokens_off": {k: n_off[k] for k in keys if k.startswith(INTERNAL) and n_off[k]}}


def judge_pair(tr: list, br: list, only_inputs: bool = False) -> dict:
    """Trainer-path records against bridge records, token by token."""
    if len(tr) != len(br):
        raise ValueError("[ktrl] unequal record counts")
    per = []
    for a, b in zip(tr, br):
        d = compare(a, b)
        if only_inputs:
            d = {k: v for k, v in d.items() if k.startswith("in::")}
        per.append(d)
    s = summarise(per)
    if not only_inputs:
        s["pick_agree"] = sum(1 for a, b in zip(tr, br) if a.get("pick") == b.get("pick") and "pick" in a) / max(len(tr), 1)
    return s


# ------------------------------------------------------------------------------------------------ the two paths
def _same_output(out, call, side: str) -> None:
    """The forward a path returns must BE the model's own output (the tapped call's), or the records compare a loss dict with a plan (MEASURED on Thor 2026-12-16,
    D-R10RL-KTRL-DVB-1: the seam passed `compute_losses_v3` itself, and every output key read inf).  A path that returns nothing is read from the tap."""
    if out is not None and out is not call[2]:
        raise RuntimeError(f"[ktrl] the {side} forward returned {type(out).__name__} with keys {sorted(out)[:6] if isinstance(out, dict) else '-'}, not the model's own "
                           "output: wrap the trainer's call in refcv10_rl_data.make_forward, as the RL loop does")


def trainer_records(model, forward_call, make_batch, tokens, bsz: int, seed_of, capture, mutate=None) -> list:
    """The trainer's path: `make_batch(tokens_of_one_batch) -> (batch, metas)`, then `capture(model, lambda: forward_call(model, batch))` -> (out, SamplerInputsV10) with the
    forward TAPPED.  `seed_of(token)` seeds the global RNG exactly as the bridge does (only at bsz == 1: one scene, one seed).  `mutate(batch)` may change the batch (nav_swap)."""
    recs = []
    for s in range(0, len(tokens), bsz):
        toks = list(tokens[s:s + bsz])
        batch, metas = make_batch(toks)
        if [m["token"] for m in metas] != toks:
            raise RuntimeError("[ktrl] make_batch returned other tokens than asked")
        if mutate is not None:
            batch = mutate(batch)
        import torch
        with ForwardTap(model) as tap:
            if bsz == 1:
                torch.manual_seed(int(seed_of(toks[0])))
            out, inputs = capture(model, lambda: forward_call(model, batch))
        call = tap.one()
        _same_output(out, call, "trainer")
        recs += records_from_call(call, inputs, len(toks))
    return recs


def bridge_records(adapter, tokens) -> list:
    """The bridge's path: `adapter.forward(token) -> (out, SamplerInputsV10)` with `adapter.model` tapped (the deployed forward, one scene at a time)."""
    recs = []
    for t in tokens:
        with ForwardTap(adapter.model) as tap:
            out, inputs = adapter.forward(t)
        call = tap.one()
        _same_output(out, call, "bridge")
        recs += records_from_call(call, inputs, 1)
    return recs


# ------------------------------------------------------------------------------------------------ the verdict
def swap_nav(batch):
    """nav_swap mutation: every nav token changes ((x + 1) % 4 never equals x)."""
    b = dict(batch)
    nv = b["nav_cmd"]
    b["nav_cmd"] = (nv + 1) % 4
    return b


def run_arm(model, forward_call, make_batch, adapter, tokens, capture, arm=None, seed_of=None) -> dict:
    """One b1 comparison, optionally under a deliberate regression.  An exception inside the mutated path is a RED too (the refusal IS the guard)."""
    st = {"legal_stamp": getattr(model, "_r8_legal_row", False) is True, "eval_mode": not model.training}
    mutate = None
    undo = []
    if arm == "no_legal":
        undo.append(("_r8_legal_row", getattr(model, "_r8_legal_row", False)))
        model._r8_legal_row = False
    elif arm == "train_mode":
        undo.append(("__training__", model.training))
        model.train()
    elif arm == "nav_swap":
        mutate = swap_nav
    elif arm is not None:
        raise ValueError(f"unknown arm {arm!r}")
    st_arm = {"legal_stamp": getattr(model, "_r8_legal_row", False) is True, "eval_mode": not model.training}
    try:
        tr = trainer_records(model, forward_call, make_batch, tokens, 1, seed_of, capture, mutate)
        br = bridge_records(adapter, tokens)
        j = judge_pair(tr, br)
        raised = None
    except Exception as ex:                                              # noqa: BLE001
        j, raised = None, f"{type(ex).__name__}: {str(ex)[:200]}"
    finally:
        for k, v in undo:
            if k == "__training__":
                model.train(v)
            else:
                setattr(model, k, v)
    ok = (raised is None) and j["exact"] and st_arm["legal_stamp"] and st_arm["eval_mode"]
    return {"arm": arm or "none", "verdict": "PASS" if ok else "FAIL", "provenance": st_arm, "raised": raised, "b1": j, "n_tokens": len(tokens)}


def run_all(model, forward_call, make_batch, adapter, tokens, capture, *, seed_of, n_required: int = N_TOKENS, big_batch: int = BIG_BATCH, arm_n: int = N_ARM_TOKENS,
            tokens_sha256: str | None = None, extra: dict | None = None) -> dict:
    tokens = list(tokens)
    problems = []
    if len(tokens) != n_required:
        problems.append(f"{len(tokens)} tokens, the check needs exactly {n_required}")
    if len(set(tokens)) != len(tokens):
        problems.append("duplicate tokens")
    main = run_arm(model, forward_call, make_batch, adapter, tokens, capture, None, seed_of)
    # batch 16: inputs barred, outputs recorded
    b16 = {"batch": big_batch}
    try:
        with_b = trainer_records(model, forward_call, make_batch, tokens, big_batch, seed_of, capture)
        br = bridge_records(adapter, tokens)
        b16["inputs"] = judge_pair(with_b, br, only_inputs=True)
        full = judge_pair(with_b, br)
        b16["outputs_recorded"] = {"max_dev": {k: v for k, v in full["max_dev"].items() if not k.startswith("in::")}, "pick_agree": full["pick_agree"],
                                   "barred": False, "internal_max_dev": full["internal_max_dev"], "internal_n_tokens_off": full["internal_n_tokens_off"]}
        b16["raised"] = None
    except Exception as ex:                                              # noqa: BLE001
        b16.update(inputs=None, outputs_recorded=None, raised=f"{type(ex).__name__}: {str(ex)[:200]}")
    arms = {a: run_arm(model, forward_call, make_batch, adapter, tokens[:arm_n], capture, a, seed_of) for a in ARMS}
    main_ok = main["verdict"] == "PASS" and b16.get("raised") is None and b16["inputs"] is not None and b16["inputs"]["exact"]
    arms_red = {a: arms[a]["verdict"] == "FAIL" for a in ARMS}
    verdict = "PASS" if (main_ok and all(arms_red.values()) and not problems) else "FAIL"
    rec = {"schema": SCHEMA, "verdict": verdict, "tolerance": TOLERANCE, "n_tokens": len(tokens), "tokens_sha256": tokens_sha256 or hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest(),
           "problems": problems, "main": main, "batch16": b16, "arms": arms, "arms_red": arms_red, "main_ok": main_ok}
    if extra:
        rec["provenance"] = extra
    return rec


def write_record(rec: dict, out: str) -> str:
    text = json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n"
    p = Path(out)
    if p.exists() and p.read_bytes() != text.encode("utf-8"):
        raise SystemExit(f"[ktrl] REFUSED: {out} exists and differs: a banked record is never rewritten")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
    return sha256_file(out)


def report(rec: dict, out: str) -> int:
    sha = write_record(rec, out)
    print(f"KTRL verdict={rec['verdict']} n={rec['n_tokens']} main={rec['main']['verdict']} b16_inputs_exact={rec['batch16'].get('inputs') and rec['batch16']['inputs']['exact']} "
          f"arms_red={rec['arms_red']}")
    for bk in rec["main"]["b1"]["bad_keys"] if rec["main"].get("b1") else []:
        print(f"KTRL-BAD-KEY b1 {bk} max_dev={rec['main']['b1']['max_dev'][bk]}")
    print(f"KTRL-RECORD path={out} sha256={sha}")
    print(f"ZZR10RL_KTRL_{rec['verdict']}ZZ")
    return 0 if rec["verdict"] == "PASS" else 1


# ------------------------------------------------------------------------------------------------ dry: the tiny rig
def tiny_world() -> dict:
    """The dry rig: the tiny refcv8-type CPU model (stack/tests/_refcv8_rig.py), its trainer-style eval forward, a batch maker and a toy bridge that assembles the same inputs by its
    own route (one scene, batch 1).  Dev box only: it imports the test rig."""
    import torch
    import _refcv8_rig as R
    from tanitad.refs import refcv10_rl as RL
    from tanitad.refs import refcv10_rl_train as TR
    from tanitad.rl import ddv2_refcv10 as V
    T = R.trainer()
    cfg, m = R.build(T, True, n_alloc=8, extra_argv=["--r10-rl-split"])
    RL.freeze_all_but_gen(m)
    m._r8_legal_row = True
    m.eval()
    n = 5
    bt = R.batch(cfg, b=n)
    toks = [f"k{i}" for i in range(n)]

    def make_batch(ts):
        idx = [toks.index(t) for t in ts]
        return {k: v[idx].clone() for k, v in bt.items()}, [{"token": t} for t in ts]

    def fwd(model, batch):                                               # the trainer's eval forward (R.forward minus its own m.train(False))
        ph = batch["pose_hist"]
        with torch.no_grad():
            model.core.set_ego_window(ph, int(ph.shape[1]))
            return model(batch["frames"], nav_cmd=batch["nav_cmd"], v0=batch["v0"], steps=cfg.core.decoder.diffusion_steps)

    class Toy:
        model = m

        def forward(self, tok):
            b1, _ = make_batch([tok])
            torch.manual_seed(7)
            with V.capture_sampler_inputs(m.core.decoder) as recs, torch.no_grad():
                out = fwd(m, b1)
            return out, recs[0]

    return {"model": m, "fwd": fwd, "make_batch": make_batch, "bridge": Toy(), "tokens": toks, "capture": TR.capture_forward, "seed_of": lambda t: 7, "n": n}


def dry_main(out: str) -> int:
    w = tiny_world()
    rec = run_all(w["model"], w["fwd"], w["make_batch"], w["bridge"], w["tokens"], w["capture"], seed_of=w["seed_of"], n_required=w["n"], big_batch=w["n"], arm_n=w["n"],
                  extra={"rig": "tiny refcv8-type CPU rig (dry)"})
    return report(rec, out)


# ------------------------------------------------------------------------------------------------ Thor
class _Done(Exception):
    pass


def thor_run(a) -> int:
    """THOR / GPU.  UNTESTED against the real trainer: the seam is `refcv10_rl_data.launch`, which `refc_v3_train` calls (line 12338) AFTER it has built the model, attached the RL
    mode, built the dataset and the optimiser, exactly as the pilot will."""
    code = os.path.abspath(a.code)
    for p in (os.path.join(code, "stack"), os.path.join(code, "stack", "scripts"), os.path.join(code, "taniteval")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    import r10rl_inrun_probe as IP
    import r10rl_probe as P
    from tanitad.refs import refcv10_rl_data as RLD
    from tanitad.refs import refcv10_rl_train as TR
    import refc_v3_train as T3
    toks_doc = json.loads(Path(a.tokens).read_text(encoding="utf-8"))
    tokens = list(toks_doc["tokens"] if isinstance(toks_doc, dict) else toks_doc)
    tsha = sha256_file(a.tokens)
    argv = json.loads(Path(a.trainer_argv).read_text(encoding="utf-8"))["argv"]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "ktrl_trainer_out")
    argv = list(argv)
    argv[argv.index("--out") + 1] = out_dir
    side = IP.read_sidecar(a.probe_code)
    bridge_argv = list(side["argv"]) + ["--config", a.config, "--ckpt", a.ckpt, "--out", os.path.join(out_dir, "bridge"), "--tokens-file", a.tokens, "--mode", "sample",
                                        "--chains", "off", "--full-fan", "--parity-n", "0"]
    ns = P.parse(bridge_argv)
    holder = {}

    def seam(model, args, *, dataset, row_meta, forward_call=None, loader_kw=None, **_kw):
        RLD.load_init(model, args.r10_rl_init, args.r10_rl_init_md5)       # the split model reproduces A1X-C (rank copy := gen copy): the identity KT-RL measures
        model.eval()                                                      # TR.run's own first act (refcv10_rl_train.py:844)
        src = P.BridgeSource(ns)
        by_tok = {m["token"]: i for i, m in enumerate(row_meta)}
        miss = [t for t in tokens if t not in by_tok]
        if miss:
            raise SystemExit(f"[ktrl] REFUSED: {len(miss)} tokens are not in the trainer's dataset")

        def make_batch(ts):
            idx = [by_tok[t] for t in ts]
            dl = torch.utils.data.DataLoader(dataset, batch_sampler=[idx], **dict(loader_kw or {}))
            return next(iter(dl)), [dict(row_meta[i]) for i in idx]

        class Adapter:
            model = src.model

            def forward(self, tok):
                out, rec, _res = src.forward(tok)
                return out, rec

        def seed_of(tok):
            return src.B.scene_seed(src.spec["seed"], tok)

        rl_forward = RLD.make_forward(forward_call)                      # THE RL loop's forward (refcv10_rl_data.launch: `make_forward(forward_call)`), not the loss call
        holder["rec"] = run_all(model, rl_forward, make_batch, Adapter(), tokens, TR.capture_forward, seed_of=seed_of, tokens_sha256=tsha,
                                extra={"init_md5": args.r10_rl_init_md5, "trainer_argv_sha256": hashlib.sha256(json.dumps(argv, separators=(",", ":")).encode()).hexdigest(),
                                       "probe_sidecar_sha256": side["sha256"], "device": str(ns.device)})
        raise _Done()

    RLD.launch = seam
    try:
        T3.main(argv)
    except _Done:
        pass
    if "rec" not in holder:
        print("ZZR10RL_KTRL_REFUSEDZZ the trainer returned without reaching the RL launch seam")
        return 2
    return report(holder["rec"], a.out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--pool-file", required=True)
    s.add_argument("--pool-sha256", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--restrict-to-inputs", default="", help="the bridge's --inputs doc (json / json.gz, {'tokens': {token: ...}}): only pool tokens it holds can be run through the bridge")
    s.add_argument("-n", type=int, default=N_TOKENS)
    r = sub.add_parser("run")
    for f in ("code", "trainer-argv", "probe-code", "ckpt", "config", "tokens", "out"):
        r.add_argument("--" + f, required=True)
    d = sub.add_parser("dry")
    d.add_argument("--out", required=True)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "select":
        got = sha256_file(a.pool_file)
        if got != a.pool_sha256.lower():
            print(f"REFUSED: {a.pool_file} sha256 {got[:16]}.. != {a.pool_sha256[:16]}..")
            return 3
        doc = json.loads(Path(a.pool_file).read_text(encoding="utf-8"))
        pool = doc["tokens"] if isinstance(doc, dict) else doc
        if a.restrict_to_inputs:
            import gzip
            op = gzip.open if a.restrict_to_inputs.endswith(".gz") else open
            held = set(json.load(op(a.restrict_to_inputs, "rt", encoding="utf-8"))["tokens"])
            pool = [t for t in pool if t in held]
        toks = select_tokens(pool, a.n)
        text = json.dumps({"tokens": toks, "count": len(toks), "rule": "smallest sha256(token) of the pool list"}, indent=1) + "\n"
        Path(a.out).write_bytes(text.encode("utf-8"))
        print(f"KTRL-TOKENS n={len(toks)} sha256={sha256_file(a.out)} out={a.out}")
        return 0
    if a.cmd == "dry":
        return dry_main(a.out)
    return thor_run(a)


if __name__ == "__main__":
    sys.exit(main())
