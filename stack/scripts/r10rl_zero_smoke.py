#!/usr/bin/env python3
"""r10rl_zero_smoke.py -- the 40-update ZERO-LR smoke of the R10-RL pilot and the derivation of its kill-switch literals K1 / K2 (B5 step 3).

THE RULE (LITERALS_DECIDED_MM rows 5a, 5b, 5d; `ddv2_refcv10.halt_check_r10`):
  K1  --halt-k1 = 3 x the PER-UPDATE MAXIMUM of the pre-clip gen grad norm over the 40 smoke updates   (the run halts when the median of 20 updates exceeds it)
  K2  --halt-k2 = max(3 x the per-update maximum of the out-of-box share, 0.02)                         (0.02 = `K2_FLOOR`, so "3 x 0" cannot switch the rule off)
  each is written as `str(float)` of the value ROUNDED UP at 9 significant digits (so the literal is never below 3 x the maximum), and must be > 0 and finite.
  K3 is NOT derived here: it arms from the run itself at update 40 (row 5c).  At lr 0 the distance d(40) is exactly 0, so the trainer's own K3-UNARMED rule fires at update 40 of the
  smoke by design; that single halt (rule K3-UNARMED, update 40) is EXPECTED and is the only halt the smoke may end with.

MODES
  run     --code DIR --argv SMOKE.argv.json --init INIT_EMA --out-record R.json [--timeout S] [--python PY]
          THOR, GPU, under the Thor GPU lock.  Refuses unless the argv is the smoke argv (lr 0.0, steps 40, both halt literals the disarm value) and its --out does not exist; runs
          the trainer to the end as a child process, then does `check`.  NOT run on Thor yet.
  check   --run-dir D --init INIT_EMA --out-record R.json        reads D/ckpt.pt (+ D/HALT.json) and the init file; writes the record (status OK / FAIL)
  derive  --history H.json --out-record R.json                   pure derivation from a list of per-update rows (tests)
THE RECORD (schema r10rl-k12/1) is what `r10rl_fill.py --stage final --k12-record` reads and what closes R10RL-K12 once its two literals are written into `launch_gate._R10RL_HALT`.
STATUS FAIL (and no literals the fill tool will read) when: not exactly 40 updates in the checkpoint; any gen tensor of the smoke differs from the init BIT FOR BIT (lr 0 must not move
the generator); a `param_delta_norm` above 0; a non-finite or <= 0 grad norm (the zero-gradient class: the trained tensors received no gradient); a non-finite K2 share; a HALT file whose
rule is anything but K3-UNARMED at update 40.

Evidence class: MEASURED by stack/tests/test_r10rl_thor_kit.py on synthetic histories / checkpoints; the `run` mode is UNTESTED on Thor.  Tier: T0 machinery.
"""
from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

SCHEMA = "r10rl-k12/1"
N_UPDATES = 40
FACTOR = 3.0
K2_FLOOR = 0.02                       # == tanitad.rl.ddv2_refcv10.K2_FLOOR (pinned equal by tests)
SMOKE_DISARM = "1000000000.0"         # == r10rl_fill.SMOKE_DISARM
EXPECTED_HALT = ("K3-UNARMED", N_UPDATES)
GN, K2S, PDN = "grad_norm", "x0_out_of_box_frac_final_a_lon", "param_delta_norm"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def round_up_literal(x: float) -> str:
    """`str(float)` of x rounded UP (toward +inf) at 9 significant digits: never below x."""
    d = decimal.Decimal(repr(float(x)))
    with decimal.localcontext() as c:
        c.prec = 9
        c.rounding = decimal.ROUND_CEILING
        r = +d
    return str(float(r))


def derive(history: list) -> dict:
    """Pure.  `history` = the per-update rows of the smoke.  -> {"status", "why", ...}; the literals only when every precondition holds."""
    rec = {"schema": SCHEMA, "n_updates": len(history), "rule": {"K1": f"{FACTOR:g} x max(grad_norm) over {N_UPDATES} updates", "K2": f"max({FACTOR:g} x max(out-of-box share), {K2_FLOOR})",
                                                                   "rounding": "up, 9 significant digits"}}
    why = []
    if len(history) != N_UPDATES:
        why.append(f"{len(history)} update rows, the smoke is exactly {N_UPDATES}")
    gn = [h.get(GN) for h in history]
    k2 = [h.get(K2S) for h in history]
    pd = [h.get(PDN) for h in history]
    if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in gn):
        why.append("a grad_norm is missing or not finite")
    elif any(float(v) <= 0.0 for v in gn):
        why.append("a grad_norm is 0 (the trained tensors received no gradient: the zero-gradient class; a literal from it would switch K1 off)")
    if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0 for v in k2):
        why.append("an out-of-box share is missing, negative or not finite")
    if any(not isinstance(v, (int, float)) or float(v) != 0.0 for v in pd):
        why.append("param_delta_norm is not exactly 0.0 in every update: the generator moved at lr 0")
    if not why:
        gmax, kmax = max(float(v) for v in gn), max(float(v) for v in k2)
        s = sorted(float(v) for v in gn)
        rec["grad_norm"] = {"max": gmax, "median": s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2]), "min": s[0], "values": [float(v) for v in gn]}
        rec["k2_share"] = {"max": kmax, "values": [float(v) for v in k2], "floor": K2_FLOOR}
        rec["halt_k1_literal"] = round_up_literal(FACTOR * gmax)
        rec["halt_k2_literal"] = round_up_literal(max(FACTOR * kmax, K2_FLOOR))
        assert float(rec["halt_k1_literal"]) >= FACTOR * gmax and float(rec["halt_k2_literal"]) >= max(FACTOR * kmax, K2_FLOOR)
    rec["status"] = "OK" if not why else "FAIL"
    rec["why"] = "; ".join(why)
    return rec


def gen_identity(ckpt_model: dict, init_model: dict) -> dict:
    """Every tensor of the init that the smoke checkpoint carries under the same name must be bit-identical (the rank copy is extra keys; the gen keys keep their names)."""
    import torch
    n_cmp = n_eq = 0
    bad = []
    for k, v in init_model.items():
        if k in ckpt_model and hasattr(v, "shape"):
            n_cmp += 1
            a, b = ckpt_model[k], v
            if a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu()):
                n_eq += 1
            else:
                bad.append(k)
    return {"n_compared": n_cmp, "n_equal": n_eq, "exact": n_cmp > 0 and n_eq == n_cmp, "first_differing": bad[:5]}


def check(run_dir: str, init_path: str) -> dict:
    import torch
    rd = Path(run_dir)
    ck = rd / "ckpt.pt"
    if not ck.is_file():
        return {"schema": SCHEMA, "status": "FAIL", "why": f"no ckpt.pt in {run_dir}"}
    st = torch.load(ck, map_location="cpu", weights_only=False)
    hist = list(st["history"])
    rec = derive(hist)
    why = [rec["why"]] if rec["why"] else []
    if int(st.get("update", -1)) != N_UPDATES:
        why.append(f"the checkpoint is at update {st.get('update')}, not {N_UPDATES}")
    init = torch.load(init_path, map_location="cpu", weights_only=False)
    init_model = init["model"] if isinstance(init, dict) and "model" in init else init
    gi = gen_identity(st["model"], init_model)
    rec["gen_identity"] = gi
    if not gi["exact"]:
        why.append(f"the generator moved at lr 0: {gi['n_equal']}/{gi['n_compared']} tensors equal the init (first differing: {gi['first_differing'][:2]})")
    hp = rd / "HALT.json"
    if hp.is_file():
        h = json.loads(hp.read_text(encoding="utf-8"))
        rules = ([h] if h.get("rule") else []) + [r for r in (h.get("also") or []) if isinstance(r, dict)]      # write_halt: the headline + `also`
        names = sorted({str(r.get("rule")) for r in rules if isinstance(r, dict)})
        rec["halt_file"] = {"rules": names, "update": h.get("update") or h.get("step")}
        if names != [EXPECTED_HALT[0]] or int(rec["halt_file"]["update"] or -1) != EXPECTED_HALT[1]:
            why.append(f"HALT.json holds {names} at update {rec['halt_file']['update']}: only {EXPECTED_HALT[0]} at update {EXPECTED_HALT[1]} is expected at lr 0")
    else:
        rec["halt_file"] = None                                         # no halt at all is also fine (a trainer that does not arm K3 on a zero distance)
    rec["ckpt_sha256"] = sha256_file(ck)
    rec["init_md5"] = md5_file(init_path)
    if why:
        rec["status"] = "FAIL"
        rec["why"] = "; ".join(why)
        rec.pop("halt_k1_literal", None)
        rec.pop("halt_k2_literal", None)
    return rec


def write_record(rec: dict, out: str) -> str:
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    p = Path(out)
    if p.exists() and p.read_bytes() != text.encode("utf-8"):
        raise SystemExit(f"[smoke] REFUSED: {out} exists and differs: a banked record is never rewritten")
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
    return sha256_file(out)


def report(rec: dict, out: str) -> int:
    sha = write_record(rec, out)
    print(f"SMOKE-K12 status={rec['status']} k1={rec.get('halt_k1_literal')} k2={rec.get('halt_k2_literal')} why={rec.get('why') or '-'}")
    print(f"SMOKE-K12-RECORD path={out} sha256={sha}")
    print(f"ZZR10RL_SMOKE_{rec['status']}ZZ")
    return 0 if rec["status"] == "OK" else 1


def smoke_argv_problems(argv: list) -> list:
    """Refuse a pilot argv: the smoke is lr 0.0, 40 updates, both halt literals the disarm value, and no marker left."""
    bad = []

    def val(f):
        return argv[argv.index(f) + 1] if f in argv and argv.index(f) + 1 < len(argv) else None
    for f, want in (("--lr", "0.0"), ("--steps", str(N_UPDATES)), ("--halt-k1", SMOKE_DISARM), ("--halt-k2", SMOKE_DISARM)):
        if val(f) != want:
            bad.append(f"{f} is {val(f)!r}, the smoke needs {want!r}")
    if any("@@FILL" in t for t in argv):
        bad.append("an unfilled marker")
    if "--r10-rl" not in argv:
        bad.append("not an R10-RL argv")
    return bad


def run(a) -> int:
    doc = json.loads(Path(a.argv).read_text(encoding="utf-8"))
    argv = doc["argv"]
    bad = smoke_argv_problems(argv)
    if bad:
        print("REFUSED: " + "; ".join(bad))
        return 3
    out_dir = argv[argv.index("--out") + 1]
    if os.path.exists(out_dir):
        print(f"REFUSED: the smoke's run dir {out_dir} exists (a fresh dir only: a resume would not be 40 updates of the exact launch tree)")
        return 3
    code = os.path.abspath(a.code)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(code, "stack"), os.path.join(code, "stack", "scripts"), os.path.join(code, "taniteval")])
    cmd = [a.python or sys.executable, os.path.join(code, "stack", "scripts", "refc_v3_train.py"), *argv]
    log = Path(a.out_record).with_suffix(".trainer.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"SMOKE-RUN {' '.join(cmd[:3])} ... ({len(argv)} argv tokens) log={log}")
    with open(log, "wb") as lf:
        rc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=float(a.timeout)).returncode
    print(f"SMOKE-TRAINER rc={rc} (informational: the verdict is read from the artifacts, never from rc)")
    return report(check(out_dir, a.init), a.out_record)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--code", required=True)
    r.add_argument("--argv", required=True)
    r.add_argument("--init", required=True)
    r.add_argument("--out-record", required=True)
    r.add_argument("--timeout", type=float, default=7200.0)
    r.add_argument("--python", default=None)
    c = sub.add_parser("check")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--init", required=True)
    c.add_argument("--out-record", required=True)
    d = sub.add_parser("derive")
    d.add_argument("--history", required=True)
    d.add_argument("--out-record", required=True)
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "check":
        return report(check(a.run_dir, a.init), a.out_record)
    return report(derive(json.loads(Path(a.history).read_text(encoding="utf-8"))), a.out_record)


if __name__ == "__main__":
    sys.exit(main())
