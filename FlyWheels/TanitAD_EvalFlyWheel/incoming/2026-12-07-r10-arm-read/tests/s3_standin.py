"""STAND-IN run folders and a stand-in H / F pair for the S3 mode tests and the dry run. NOT A RESULT: every score, label and run row is synthetic (standin.py)."""
from __future__ import annotations

import json
import os

import standin as S

STOP, STEPS = 21837, 24956      # the card's registered values; the code under test reads them from the run's argv, these only WRITE the stand-in argv
COMMIT_H = "a" * 40
COMMIT_F = "b" * 40


def make_s3_run(root: str, letter: str, seed: int, *, stop: int = STOP, steps: int = STEPS, argv=None, summary_over=None, drop=(), name=None) -> str:
    d = os.path.join(root, name or f"nt-r10s3{letter}-s{seed}")
    os.makedirs(d, exist_ok=True)
    feed = "live" if letter == "h" else "const"
    a = list(argv) if argv is not None else ["--arm", "hier", "--steps", str(steps), "--stop-at-step", str(stop), "--uplink-grad", "on", "--r10-hier-feed", feed]
    json.dump({"argv": a}, open(os.path.join(d, "config.json"), "w"))
    summ = {"done": True, "step": stop, "final_step": stop, "arm": f"nt-r10s3{letter}-s{seed}",
            "r10_stop": {"schema": "tanitad.r10_s3_run/1", "stopped_at_step": stop, "steps": steps, "lr_schedule_reads": "--steps (unchanged)", "complete": False},
            "zerograd_gate": {"status": "PASS", "n_untrained": 0, "untrained": []}}
    summ.update(summary_over or {})
    for k in drop:
        summ.pop(k, None)
    json.dump(summ, open(os.path.join(d, "summary.json"), "w"))
    with open(os.path.join(d, "metrics.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"step": 12500, "loss": 1.0}) + "\n")
    json.dump({"gate": "zerograd_gate", "verdict": "PASS", "offenders": [], "allowed": []}, open(os.path.join(d, "zerograd_gate.json"), "w"))
    return d


def build_pair(root: str, *, h_shift=(0.06, 0.06), f_shift=(0.02, 0.02), **kw) -> dict:
    """H and F stand-in score files on the same 600 stand-in tokens; the control is the stand-in A1X-C of the H build. Returns the paths pair_hf needs."""
    ph = S.build(os.path.join(root, "h"), arm="r10s3h", shift=h_shift, **kw)
    pf = S.build(os.path.join(root, "f"), arm="r10s3f", shift=f_shift, **kw)
    return {"root": root, "inputs": ph["inputs"], "ctrl": ph["ctrl"], "h": ph["arm"], "f": pf["arm"], "h_build": ph, "f_build": pf}


def pair_argv(p: dict, out: str, h_run: str, f_run: str, sel: str, *, h_commit=COMMIT_H, f_commit=COMMIT_F, step="21837", extra=()) -> list:
    return ["pair_hf", "--inputs", p["inputs"], "--h-s0", p["h"]["s0"], "--h-s1", p["h"]["s1"], "--f-s0", p["f"]["s0"], "--f-s1", p["f"]["s1"], "--ctrl-s0", p["ctrl"]["s0"],
            "--ctrl-s1", p["ctrl"]["s1"], "--h-step", step, "--f-step", step, "--ctrl-step", step, "--a1xc-selection", sel, "--h-run-dir", h_run, "--f-run-dir", f_run,
            "--h-tree-commit", h_commit, "--f-tree-commit", f_commit, "--out-dir", out, "--expect-n", str(S.N), "--dry-standin", *extra]


def write_eq(path: str, *, tree_commit=COMMIT_F, verdict="PASS", n=20, tol=1e-4, worst=(0.0, 0.0), schema="eq_a1xc-1") -> str:
    json.dump({"schema": schema, "verdict": verdict, "n_tokens": n, "max_abs_m": {"R8_LEGAL": worst[0], "R8_LEGAL_s1": worst[1]}, "tolerance_m": tol, "plan_fields": ["poses", "knots"],
               "md5": {}, "tree_commit": tree_commit}, open(path, "w"))
    return path


def read_argv(p: dict, build: dict, out: str, run_dir: str, sel: str, fi: str, *, arm="r10s3h", seed="0", step="21837", extra=()) -> list:
    """``r10_read read`` for an S3 arm against the stand-in A1X-C. ``build`` = p['h_build'] (arm csvs) or p['f_build']."""
    return ["read", "--arm", arm, "--inputs", p["inputs"], "--arm-s0", build["arm"]["s0"], "--arm-s1", build["arm"]["s1"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"],
            "--arm-step", step, "--ctrl-step", step, "--f-inf-file", fi, "--a1xc-selection", sel, "--run-dir", run_dir, "--cap-labels-dir", build["cap_dir"],
            "--families-dir", build["families_dir"], "--k0pod-json", build["k0pod"], "--out-dir", out, "--expect-n", str(S.N), "--no-sub-scores", "--dry-standin",
            *(["--train-seed", seed] if seed is not None else []), *extra]
