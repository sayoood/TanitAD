#!/usr/bin/env python3
"""R10-RL WP-B3: the IN-RUN PROBE (WPB_TRAINER_PLAN sec. 3 row P; PREREG_R10RL_DRAFT sec. 4; LITERALS_DECIDED_MM rows 10-14).

``make_probe(args, labeller=None)`` -> an :class:`InRunProbe`, the ``probe(update=, model=, ema=, out_dir=)`` callable that ``refcv10_rl_train.run`` calls after
updates 284 / 569 / 853 / 1,138 / 1,422.  At each call it
  1. re-checks the sha256 of the probe token list and of the A1X-C base dump (a file is read by its hash or not at all),
  2. closes the trainer's labeller (the probe's own NAVSIM workers must not run beside it),
  3. writes the EMA weights (``ema.model_state_dict(model)``: the gen tensors at their EMA value, the frozen rank copy as it is; LITERALS row 14) as
     ``<out>/probe_<u>/ckpt_ema_<u>.pt`` ({"model", "step", "kind"}: the layout every loader of a ``ckpt_ema_*.pt`` takes),
  4. runs ``r10rl_probe.py --mode sample --chains off --full-fan`` on the probe tokens as a BLOCKING subprocess (batch 1, scene seed: the same noise as the
     base dump), with the labeller backend of the run,
  5. reads the dump (``r10rl_probe_read.load_dir``), pairs it with the base dump on the same tokens, and applies K4, K5, K6 (``tanitad.rl.r10rl_probe_rules``) with the
     paired log-cluster interval of ``r10rl_read.paired``,
  6. writes ``<out>/probe_<u>.json`` and returns the halt dicts ``run()`` latches (empty = no rule fired).

FAIL CLOSED: a crashed / timed-out subprocess, a missing or non-finite column, a sha mismatch, any exception -> ``PROBE-UNEVALUABLE`` (outcome row FAIL-BUILD).  Never "no halt".

K4 needs the last TWO probes.  Each probe's safety row rides in that update's ``history`` row (``hist[-1]["probe"]``; ``run()`` copies ``probe.last_row`` there), so it is in
``ckpt.pt``; :meth:`InRunProbe.restore` rebuilds the probe history from it on a resume, falls back to ``probe_<u>.json`` for a probe whose update equals the checkpoint's
(the checkpoint is written BEFORE the probe of that update), and REFUSES a resume past a probe point that has no verdict.

THE BRIDGE ARGV.  The trainer has no flag for the bridge instrument's own inputs (--bridge-code, --config, --inputs, --bank1, --logs-root, --road-plane, --arm, --go-file,
--device ...) and a new trainer flag was out of scope.  They are pinned in ``<--r10-rl-probe-code>/probe_bridge.json`` {"argv": [...]}; ``--config`` there must be the run's
config.json, which carries ``--r10-rl-split``.  The base-dump step reads the same file (its ``--config`` is overridden: the A1X-C init is not split), so base and probes share one argv.

CLI (the Thor kit, B5):
  base-dump  --probe-code D --ckpt INIT --config CFG --tokens T --tokens-sha256 S --out-npz F [--label-* ...]   one A1X-C dump -> one npz + its sha256 (``--r10-rl-probe-base``)
  evaluate   --base F --rl-dump DIR --tokens T [--prior-rows J ...]                                            K4-K6 of one dump against the base (prints JSON)

Evidence class: MEASURED by ``stack/tests/test_r10rl_inrun_probe.py`` on synthetic dumps and a fake subprocess; NOT run on the real bridge, NAVSIM or Thor.  Tier: T0 machinery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
for _p in (_HERE, _STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10rl_probe_read as RD  # noqa: E402
import r10rl_read as RR  # noqa: E402
from tanitad.rl import r10rl_probe_rules as PR  # noqa: E402

SCHEMA = "r10rl-inrun-probe/1"
SIDECAR = "probe_bridge.json"
PROBE_SCRIPT = "r10rl_probe.py"
FLAGS = ("r10_rl_probe_tokens", "r10_rl_probe_tokens_sha256", "r10_rl_probe_base", "r10_rl_probe_base_sha256", "r10_rl_probe_code")
REQUIRED_COLS = ("token", "log_name", "pick", "fan_terms", "fan_end_xy")
DEFAULT_TIMEOUT_S = 4 * 3600.0
RULE_THRESHOLDS = {"K4": PR.K4_CONSECUTIVE, "K5": -PR.K5_PDMS_DROP, "K6": PR.K6_BEST_DROP}


class ProbeUnevaluable(RuntimeError):
    """The probe could not be read: it fires PROBE-UNEVALUABLE (FAIL-BUILD)."""


def _input_error(msg):
    from tanitad.refs import refcv10_rl_train as TR
    return TR.RlInputError(msg)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_sha(path, want, what, exc):
    if not want or not isinstance(want, str) or len(want) != 64:
        raise exc(f"[r10-rl-probe] {what}: no pinned sha256 ({want!r}); a file is never read unpinned")
    if not os.path.isfile(path):
        raise exc(f"[r10-rl-probe] {what}: {path!r} is not a file")
    got = sha256_file(path)
    if got != str(want).lower():
        raise exc(f"[r10-rl-probe] {what}: sha256 {got[:16]} != pinned {str(want)[:16]}: refused")


def read_tokens(path) -> list:
    with open(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    toks = doc["tokens"] if isinstance(doc, dict) else doc
    return [str(t) for t in toks]


# ------------------------------------------------------------------------------------------------ the read: K4-K6 inputs from two dumps
def _finite(x) -> bool:
    return bool(np.isfinite(np.asarray(x, np.float64)).all())


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _prepare(d: dict, name: str, tokens, expect_k) -> dict:
    miss = [c for c in REQUIRED_COLS if c not in d]
    if miss:
        raise ProbeUnevaluable(f"{name} dump lacks columns {miss} (was it made with --full-fan?)")
    toks = [str(t) for t in d["token"]]
    if len(set(toks)) != len(toks):
        raise ProbeUnevaluable(f"{name} dump: a token appears twice")
    order = np.argsort(np.asarray(toks))
    out = {c: np.asarray(d[c])[order] for c in REQUIRED_COLS}
    out["token"] = [toks[i] for i in order]
    t = np.asarray(out["fan_terms"], np.float64)
    e = np.asarray(out["fan_end_xy"], np.float64)
    if t.ndim != 3 or t.shape[2] != 5 or e.ndim != 3 or e.shape[2] != 2 or e.shape[:2] != t.shape[:2] or t.shape[0] != len(toks):
        raise ProbeUnevaluable(f"{name} dump: fan_terms {t.shape} / fan_end_xy {e.shape} are not [n, K, 5] / [n, K, 2]")
    if expect_k is not None and t.shape[1] != int(expect_k):
        raise ProbeUnevaluable(f"{name} dump: K = {t.shape[1]}, expected {expect_k}")
    if not _finite(t) or not _finite(e):
        raise ProbeUnevaluable(f"{name} dump: non-finite fan_terms / fan_end_xy")
    pick = np.asarray(out["pick"], np.int64)
    if pick.shape != (len(toks),) or pick.min() < 0 or pick.max() >= t.shape[1]:
        raise ProbeUnevaluable(f"{name} dump: pick out of range")
    out.update(fan_terms=t, fan_end_xy=e, pick=pick, log_name=[str(x) for x in out["log_name"]])
    out["sel_idx"] = np.asarray(d["sel_idx"])[order] if "sel_idx" in d else None       # optional: the candidate selection (LITERALS row 22 overlap)
    return out


def selection_overlap(base_sel, rl_sel):
    """LITERALS rows 16 / 22: the mean over tokens of the fraction of the RL model's selected candidates (``sel_idx [n, S]``: the 16 + 4 indices its rank key picks) that
    A1X-C's base selection shares.  ``None`` unless BOTH dumps carry ``sel_idx`` with the same shape."""
    if base_sel is None or rl_sel is None:
        return None
    b, r = np.asarray(base_sel, np.int64), np.asarray(rl_sel, np.int64)
    if b.ndim != 2 or b.shape != r.shape or b.shape[1] < 1:
        raise ProbeUnevaluable(f"sel_idx shapes differ: base {b.shape}, rl {r.shape}")
    shared = [len(set(b[i].tolist()) & set(r[i].tolist())) / b.shape[1] for i in range(b.shape[0])]
    return float(np.mean(shared))


def _pair(a, b, clusters, n_boot, taniteval_dir):
    r = RR.paired(a, b, clusters, n_boot=n_boot, taniteval_dir=taniteval_dir)
    if r.get("status") != "OK" or _num(r.get("hi")) is None or _num(r.get("delta")) is None:
        return {"delta": None, "hi": None, "status": r.get("status"), "reason": r.get("reason")}
    return {"delta": float(r["delta"]), "hi": float(r["hi"]), "lo": float(r["lo"]), "status": "OK", "n_clusters": r.get("n_clusters")}


def read_probe(base: dict, rl: dict, *, tokens=None, expect_k=RR.EXPECT_K, n_boot=RR.N_BOOT, taniteval_dir=None) -> dict:
    """Two dumps (dict of columns each) -> the probe's numbers.  Raises :class:`ProbeUnevaluable` on any defect of the inputs."""
    b = _prepare(base, "base", tokens, expect_k)
    r = _prepare(rl, "rl", tokens, expect_k)
    if b["token"] != r["token"]:
        raise ProbeUnevaluable(f"the base and the RL dump hold different tokens ({len(b['token'])} vs {len(r['token'])})")
    if tokens is not None and set(b["token"]) != set(str(t) for t in tokens):
        raise ProbeUnevaluable("the dumps do not hold exactly the probe token list")
    if b["log_name"] != r["log_name"]:
        raise ProbeUnevaluable("the base and the RL dump disagree on log_name")
    ab = RR.per_token_aggs(b["fan_terms"], b["pick"])
    ar = RR.per_token_aggs(r["fan_terms"], r["pick"])
    cl = b["log_name"]
    row = {"n_tokens": len(cl), "n_logs": len(set(cl))}
    for i, term in enumerate(PR.SAFETY_TERMS):                           # SCORES = NC, DAC, TTC, EP, COMFORT, PDMS
        row[term] = _pair(ar["pick"][:, i], ab["pick"][:, i], cl, n_boot, taniteval_dir)
    row["pick_pdms"] = _pair(ar["pick"][:, 5], ab["pick"][:, 5], cl, n_boot, taniteval_dir)
    bf = _pair(ar["best_of_fan"][:, 5], ab["best_of_fan"][:, 5], cl, n_boot, taniteval_dir)
    row["best_of_fan_delta"] = bf["delta"]
    row["spread_rl"] = _num(PR.endpoint_spread(r["fan_end_xy"]))
    row["spread_base"] = _num(PR.endpoint_spread(b["fan_end_xy"]))
    row["selection_overlap"] = _num(selection_overlap(b["sel_idx"], r["sel_idx"]))      # None when a dump has no sel_idx
    return row


def _slim(row: dict) -> dict:
    """The part of a probe row that rides in ckpt.pt (history row) and feeds K4."""
    return {"update": row.get("update"), "NC": {"hi": (row.get("NC") or {}).get("hi")}, "DAC": {"hi": (row.get("DAC") or {}).get("hi")},
            "TTC": {"hi": (row.get("TTC") or {}).get("hi")}, "fired": list(row.get("fired", [])), "unevaluable": row.get("unevaluable")}


def judge(prior_rows: list, row: dict) -> list:
    """The rules that fire at this probe (K4, K5, K6, PROBE-UNEVALUABLE), as halt dicts ordered by the outcome precedence of sec. 7 (headline first)."""
    hist = [_slim(p) for p in prior_rows] + [_slim(row)]
    pp = row.get("pick_pdms") or {}
    fired = PR.evaluate_probe(hist, pp.get("delta"), pp.get("hi"), row.get("best_of_fan_delta"), row.get("spread_rl"), row.get("spread_base"))
    fired = sorted(fired, key=lambda f: PR._ROW_ORDER.get(f["outcome_row"], 0))
    out = []
    for f in fired:
        why = {"K4": "NC, DAC or TTC separated worse (CI-hi < 0) at two consecutive probes",
               "K5": f"pick PDMS delta {pp.get('delta')} < -{PR.K5_PDMS_DROP} points with CI-hi {pp.get('hi')} < 0",
               "K6": f"collapse: {f.get('by')} (best-of-fan delta {row.get('best_of_fan_delta')}, spread {row.get('spread_rl')} vs base {row.get('spread_base')})",
               PR.UNEVALUABLE: f"in-run probe could not be evaluated: {f.get('value')} (FAIL-BUILD: fix, relaunch; not a result)"}[f["rule"]]
        out.append({"rule": f["rule"], "value": f.get("value"), "threshold": RULE_THRESHOLDS.get(f["rule"]), "outcome_row": f["outcome_row"],
                    "reason": f"{f['rule']} ({f['outcome_row']}) at update {row.get('update')}: {why}"})
    return out


def unevaluable_halt(update, reason: str) -> dict:
    return {"rule": PR.UNEVALUABLE, "value": {"reason": reason[:400]}, "threshold": None, "outcome_row": "FAIL-BUILD",
            "reason": f"{PR.UNEVALUABLE} (FAIL-BUILD) at update {update}: {reason[:400]}"}


# ------------------------------------------------------------------------------------------------ the subprocess
def default_runner(cmd, env, log_path, timeout_s) -> int:
    with open(log_path, "wb") as lf:
        return subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s).returncode


def read_sidecar(code_dir) -> dict:
    p = os.path.join(code_dir, SIDECAR)
    if not os.path.isfile(p):
        raise _input_error(f"[r10-rl-probe] {p}: the bridge argv of the probe is not pinned (expected {SIDECAR} next to {PROBE_SCRIPT})")
    doc = json.load(open(p, encoding="utf-8"))
    argv = doc.get("argv") if isinstance(doc, dict) else None
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise _input_error(f"[r10-rl-probe] {p}: needs {{'argv': [str, ...]}}")
    return {"argv": argv, "sha256": sha256_file(p)}


def argv_value(argv: list, flag: str):
    v = None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            v = argv[i + 1]
    return v


def label_argv_from_args(args) -> list:
    out = []
    for flag, dest in (("--label-backend", "r10_label_backend"), ("--label-workers", "r10_label_workers"), ("--label-timeout", "r10_label_timeout"),
                       ("--label-python", "r10_label_python"), ("--pdm-code-dir", "r10_pdm_code_dir"), ("--metric-cache", "r10_metric_cache")):
        v = getattr(args, dest, None)
        if v not in (None, ""):
            out += [flag, str(v)]
    return out


def build_cmd(python, code_dir, label_argv, bridge_argv, ckpt, out_dir, tokens_path) -> list:
    """Fixed arguments LAST (argparse takes the last occurrence): the sidecar cannot change what the probe measures."""
    fixed = ["--ckpt", ckpt, "--out", out_dir, "--tokens-file", tokens_path, "--mode", "sample", "--chains", "off", "--full-fan"]
    return [python, os.path.join(code_dir, PROBE_SCRIPT), "--parity-n", "0", *label_argv, *bridge_argv, *fixed]


class InRunProbe:
    """``probe(update=, model=, ema=, out_dir=)`` -> list of halt dicts (empty = nothing fired)."""

    def __init__(self, *, tokens_path, tokens_sha256, base_path, base_sha256, code_dir, bridge_argv, label_argv=(), total_updates=0, labeller=None, runner=None,
                 python=None, env=None, expect_k=RR.EXPECT_K, n_boot=RR.N_BOOT, taniteval_dir=None, timeout_s=DEFAULT_TIMEOUT_S, keep_ckpt=True, sidecar_sha256=None):
        self.tokens_path, self.tokens_sha256, self.base_path, self.base_sha256 = tokens_path, tokens_sha256, base_path, base_sha256
        self.code_dir, self.bridge_argv, self.label_argv = code_dir, list(bridge_argv), list(label_argv)
        self.total_updates, self.labeller, self.runner = int(total_updates), labeller, runner or default_runner
        self.python, self.env = python or sys.executable, env
        self.expect_k, self.n_boot, self.taniteval_dir, self.timeout_s, self.keep_ckpt = expect_k, int(n_boot), taniteval_dir, float(timeout_s), bool(keep_ckpt)
        self.sidecar_sha256 = sidecar_sha256
        self.rows: list = []                 # one probe row per probe update so far, oldest first (the K4 history)
        self.last_row = None                 # what run() copies into hist[-1]["probe"] (ckpt.pt)

    def bind_labeller(self, labeller) -> None:
        self.labeller = labeller

    # ---- resume
    def restore(self, hist: list, start_update: int, out_dir) -> None:
        from tanitad.refs import refcv10_rl_train as TR
        rows = {}
        for h in hist:
            p = h.get("probe") if isinstance(h, dict) else None
            if isinstance(p, dict) and p.get("update") is not None:
                rows[int(p["update"])] = p
        for u in TR.probe_updates(self.total_updates):
            if u > int(start_update) or u in rows:
                continue
            f = os.path.join(os.fspath(out_dir), f"probe_{u}.json")
            if not os.path.isfile(f):
                raise _input_error(f"[r10-rl-probe] resume REFUSED: the checkpoint is at update {start_update}, past the probe point {u}, and neither ckpt.pt's history nor {f} holds its verdict")
            rows[u] = json.load(open(f, encoding="utf-8"))["row"]
        self.rows = [rows[u] for u in sorted(rows) if u <= int(start_update)]
        self.last_row = None

    # ---- the call
    def __call__(self, update, model, ema, out_dir):
        update = int(update)
        out_dir = os.fspath(out_dir)
        pdir = os.path.join(out_dir, f"probe_{update}")
        row = {"update": update}
        reason = None
        try:
            _check_sha(self.tokens_path, self.tokens_sha256, "--r10-rl-probe-tokens", ProbeUnevaluable)
            _check_sha(self.base_path, self.base_sha256, "--r10-rl-probe-base", ProbeUnevaluable)
            if callable(getattr(self.labeller, "close", None)):
                self.labeller.close()                                    # lazily reopened by the next label(): no NAVSIM worker is resident during the probe
            self._reset(pdir, out_dir)
            ckpt = self.write_ckpt(model, ema, update, pdir)
            dump = os.path.join(pdir, "dump")
            cmd = build_cmd(self.python, self.code_dir, self.label_argv, self.bridge_argv, ckpt, dump, self.tokens_path)
            env = dict(os.environ if self.env is None else self.env)
            try:
                rc = self.runner(cmd, env, os.path.join(pdir, "probe.log"), self.timeout_s)
            except subprocess.TimeoutExpired as e:
                raise ProbeUnevaluable(f"the probe subprocess timed out after {self.timeout_s:.0f} s") from e
            if rc != 0:
                raise ProbeUnevaluable(f"the probe subprocess exited {rc} (log {os.path.join(pdir, 'probe.log')})")
            rl = RD.load_dir(dump)
            if rl is None:
                raise ProbeUnevaluable("the probe subprocess wrote no dump parts")
            base = dict(np.load(self.base_path, allow_pickle=False))
            row.update(read_probe(base, rl, tokens=read_tokens(self.tokens_path), expect_k=self.expect_k, n_boot=self.n_boot, taniteval_dir=self.taniteval_dir))
            row["update"] = update
        except Exception as e:                                           # noqa: BLE001 -- a probe that cannot be read FIRES; it is never "no halt"
            reason = f"{type(e).__name__}: {e}"
            row = {"update": update, "NC": {"hi": None}, "DAC": {"hi": None}, "TTC": {"hi": None}}
        prior = [p for p in self.rows if int(p["update"]) < update]
        if reason is None:
            halts = judge(prior, {**row, "fired": [], "unevaluable": None})
        else:
            halts = [unevaluable_halt(update, reason)]
        row["fired"] = [h["rule"] for h in halts]
        row["unevaluable"] = reason
        self.rows = prior + [row]
        self.last_row = _slim(row)
        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, f"probe_{update}.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"schema": SCHEMA, "update": update, "row": row, "halts": halts, "evaluable": reason is None, "tokens_sha256": self.tokens_sha256,
                       "base_sha256": self.base_sha256, "bridge_argv_sha256": self.sidecar_sha256, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                      fh, indent=1, default=float)
        os.replace(tmp, os.path.join(out_dir, f"probe_{update}.json"))
        return halts

    @staticmethod
    def _reset(pdir, out_dir):
        """A replayed probe (resume) must not resume the dump of a DIFFERENT weight state: its own scratch folder is cleared first."""
        pdir_a, out_a = os.path.abspath(pdir), os.path.abspath(out_dir)
        if os.path.dirname(pdir_a) != out_a or not os.path.basename(pdir_a).startswith("probe_"):
            raise ProbeUnevaluable(f"refusing to clear {pdir_a!r}: not a probe folder of {out_a!r}")
        if os.path.isdir(pdir_a):
            shutil.rmtree(pdir_a)
        os.makedirs(pdir_a)

    @staticmethod
    def write_ckpt(model, ema, update, pdir) -> str:
        import torch
        path = os.path.join(pdir, f"ckpt_ema_{update}.pt")
        sd = ema.model_state_dict(model)                                 # EMA values for the gen tensors; NOT model.state_dict() (LITERALS row 14)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            torch.save({"model": {k: v.detach().clone().cpu() for k, v in sd.items()}, "step": int(update), "kind": "ema_model_only"}, fh)
        os.replace(tmp, path)
        return path


def require_flags(args) -> None:
    miss = [f for f in FLAGS if getattr(args, f, None) in (None, "")]
    if miss:
        raise _input_error(f"[r10-rl-probe] an RL launch needs the in-run probe: the argv does not name {miss} (a run with no probe trains unguarded against K4-K6)")


def make_probe(args, *, labeller=None, runner=None, **kw) -> InRunProbe:
    """Build the probe of an RL launch from the argv.  Refuses (``RlInputError``) when a probe flag is missing, a pinned file does not hash, the probe code or its
    bridge argv is absent, or the bridge ``--config`` does not carry ``--r10-rl-split``."""
    from tanitad.refs import refcv10_rl_train as TR
    require_flags(args)
    _check_sha(args.r10_rl_probe_tokens, args.r10_rl_probe_tokens_sha256, "--r10-rl-probe-tokens", TR.RlInputError)
    _check_sha(args.r10_rl_probe_base, args.r10_rl_probe_base_sha256, "--r10-rl-probe-base", TR.RlInputError)
    code = os.fspath(args.r10_rl_probe_code)
    if not os.path.isfile(os.path.join(code, PROBE_SCRIPT)):
        raise TR.RlInputError(f"[r10-rl-probe] --r10-rl-probe-code {code!r} has no {PROBE_SCRIPT}")
    side = read_sidecar(code)
    cfg = argv_value(side["argv"], "--config")
    if not cfg or not os.path.isfile(cfg) or "--r10-rl-split" not in open(cfg, encoding="utf-8").read():
        raise TR.RlInputError(f"[r10-rl-probe] the bridge --config {cfg!r} is missing or does not carry --r10-rl-split (the probe loader could not rebuild the split model)")
    if int(getattr(args, "steps", 0) or 0) < 1:
        raise TR.RlInputError("[r10-rl-probe] --steps is not named: the probe points are fractions of it")
    return InRunProbe(tokens_path=args.r10_rl_probe_tokens, tokens_sha256=args.r10_rl_probe_tokens_sha256, base_path=args.r10_rl_probe_base,
                      base_sha256=args.r10_rl_probe_base_sha256, code_dir=code, bridge_argv=side["argv"], label_argv=label_argv_from_args(args),
                      total_updates=int(args.steps), labeller=labeller, runner=runner, sidecar_sha256=side["sha256"], **kw)


# ------------------------------------------------------------------------------------------------ the A1X-C base dump
def make_base_dump(*, code_dir, ckpt, config, tokens_path, tokens_sha256, out_npz, label_argv=(), work_dir=None, runner=None, python=None, env=None,
                   timeout_s=DEFAULT_TIMEOUT_S, expect_k=RR.EXPECT_K) -> dict:
    """The A1X-C base dump, once, from the INIT checkpoint, by the same subprocess, argv and noise as every in-run probe.  Writes ONE npz (sorted by token) and returns
    {"path", "sha256", "n", "k"}.  Refuses a token set that is not the pinned one, a non-finite column or a missing ``fan_end_xy``."""
    _check_sha(tokens_path, tokens_sha256, "--tokens", ProbeUnevaluable)
    side = read_sidecar(code_dir)
    bridge = list(side["argv"]) + ["--config", config]                   # the A1X-C init is not split: its own config wins
    work = os.path.abspath(work_dir or (os.fspath(out_npz) + ".work"))
    dump = os.path.join(work, "dump")
    if os.path.isdir(dump):
        raise ProbeUnevaluable(f"{dump} exists: a base dump is made once into a new folder")
    os.makedirs(work)
    cmd = build_cmd(python or sys.executable, code_dir, list(label_argv), bridge, ckpt, dump, tokens_path)
    rc = (runner or default_runner)(cmd, dict(os.environ if env is None else env), os.path.join(work, "base_dump.log"), float(timeout_s))
    if rc != 0:
        raise ProbeUnevaluable(f"the base-dump subprocess exited {rc}")
    rows = RD.load_dir(dump)
    if rows is None:
        raise ProbeUnevaluable("the base-dump subprocess wrote no parts")
    p = _prepare(rows, "base", None, expect_k)
    if set(p["token"]) != set(read_tokens(tokens_path)):
        raise ProbeUnevaluable("the base dump does not hold exactly the probe token list")
    order = np.argsort(np.asarray([str(t) for t in rows["token"]]))
    cols = {k: np.asarray(v)[order] for k, v in rows.items()}
    tmp = os.fspath(out_npz) + ".tmp.npz"
    np.savez_compressed(tmp, **cols)
    os.replace(tmp, os.fspath(out_npz))
    return {"path": os.fspath(out_npz), "sha256": sha256_file(out_npz), "n": len(p["token"]), "k": int(p["fan_terms"].shape[1])}


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base-dump")
    b.add_argument("--probe-code", required=True)
    b.add_argument("--ckpt", required=True)
    b.add_argument("--config", required=True)
    b.add_argument("--tokens", required=True)
    b.add_argument("--tokens-sha256", required=True)
    b.add_argument("--out-npz", required=True)
    b.add_argument("--work-dir", default=None)
    b.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    b.add_argument("--expect-k", type=int, default=RR.EXPECT_K)
    for fl in ("label-backend", "label-workers", "label-timeout", "label-python", "pdm-code-dir", "metric-cache"):
        b.add_argument("--" + fl, default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("--base", required=True)
    e.add_argument("--rl-dump", required=True)
    e.add_argument("--tokens", required=True)
    e.add_argument("--prior-rows", nargs="*", default=[], help="probe_<u>.json of the earlier probes, oldest first")
    e.add_argument("--update", type=int, default=0)
    e.add_argument("--expect-k", type=int, default=RR.EXPECT_K)
    e.add_argument("--n-boot", type=int, default=RR.N_BOOT)
    e.add_argument("--taniteval-dir", default=None)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "base-dump":
        lab = []
        for fl in ("label-backend", "label-workers", "label-timeout", "label-python", "pdm-code-dir", "metric-cache"):
            v = getattr(a, fl.replace("-", "_"))
            if v not in (None, ""):
                lab += ["--" + fl, str(v)]
        try:
            r = make_base_dump(code_dir=a.probe_code, ckpt=a.ckpt, config=a.config, tokens_path=a.tokens, tokens_sha256=a.tokens_sha256, out_npz=a.out_npz,
                               label_argv=lab, work_dir=a.work_dir, timeout_s=a.timeout, expect_k=a.expect_k)
        except ProbeUnevaluable as ex:
            print(f"ZZR10RL_BASE_DUMP_REFUSED {ex}")
            return 2
        print(f"ZZR10RL_BASE_DUMP path={r['path']} sha256={r['sha256']} n={r['n']} k={r['k']}")
        return 0
    prior = [json.load(open(p, encoding="utf-8"))["row"] for p in a.prior_rows]
    try:
        row = read_probe(dict(np.load(a.base, allow_pickle=False)), RD.load_dir(a.rl_dump), tokens=read_tokens(a.tokens), expect_k=a.expect_k, n_boot=a.n_boot,
                         taniteval_dir=a.taniteval_dir)
        row.update(update=a.update, fired=[], unevaluable=None)
        halts = judge(prior, row)
    except Exception as ex:                                              # noqa: BLE001
        halts = [unevaluable_halt(a.update, f"{type(ex).__name__}: {ex}")]
        row = None
    print(json.dumps({"row": row, "halts": halts}, default=float, indent=1))
    return 1 if halts else 0


if __name__ == "__main__":
    sys.exit(main())
