"""A1X-C control R3: schedule at the first LOGGED step after the resume (PREREG_NT_DECIDE_AMENDMENT2): LR/peak = 0.5328 +- 1e-3,
teacher-forcing ratio = 0.625 +- 1e-3.  Pure stdlib (re-implements the two one-line formulas; pinned against the tree by the test).

Observed vs computed (read from the trainer 8cc8f869 and from A1's own metrics.jsonl on Thor):
  * LR: metrics.jsonl rows carry key "lr" = opt.param_groups[0]["lr"] (refc_v3_train.py:12085) = initial_lr * cosine_factor(step)
    (lr_schedule.py:55; :9204). OBSERVED. Peak = that group's initial lr = A1's row "lr" at step 1000 (5e-05, MEASURED on Thor
    nt-a1-s0/metrics.jsonl), passed as --peak or read with --a1-metrics. Warm-up 1000 / steps 24956 from the run's config.json.
  * teacher-forcing ratio: NOT LOGGED in metrics.jsonl or train.log (no tf key; MEASURED by grep on A1's rows). It is a pure function
    of the step, refcv8_train.tf_ratio(step, steps, tf_start, tf_end) (:353) fed to model._r8_tf_ratio (:11889): COMPUTED here at the
    observed step, tf_start/tf_end from the run's config.json argv (--r8-tf-start/--r8-tf-end, A1 default 1.0/0.25). Said so in the verdict.
  * LITERAL band: the amendment's 0.5328 is the factor AT step 12,478. A row is first logged at step 12,500 (log_every 50), where the
    correct factor is 0.5313 (|d| 1.5e-3 > 1e-3). So the verdict has two parts: (i) OBSERVED factor within 1e-3 of the formula at the
    observed step (= the schedule that was registered), (ii) the formula value extrapolated back to 12,478 within 1e-3 of 0.5328 and
    tf likewise 0.625. Part (ii) is what the registered numbers mean; the raw literal is also printed.
Exit 0 R3_PASS, 1 FAIL, 2 IO/usage, 3 no logged step after the resume yet.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def cosine_factor(step, warmup, steps):                      # lr_schedule.py:55, verbatim
    return (step + 1) / max(1, warmup) if step < warmup else \
        0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))


def tf_ratio(step, steps, start, end):                      # refcv8_train.py:353, verbatim
    if steps <= 1:
        return float(end)
    a = min(max(step / float(steps - 1), 0.0), 1.0)
    return float(start + (end - start) * a)


def _rows(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                yield json.loads(line.replace("NaN", "null"))
            except ValueError:
                continue


def _argval(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def check(rows, resume_step, steps, warmup, peak, tf_start, tf_end, tol=1e-3, want_factor=0.5328, want_tf=0.625):
    cand = [r for r in rows if "lr" in r and "step" in r and int(r["step"]) > resume_step]
    if not cand:
        return {"verdict": "WAIT", "reasons": [f"no logged row with step > {resume_step} yet"]}
    r = min(cand, key=lambda x: int(x["step"]))
    s = int(r["step"])
    obs = float(r["lr"]) / peak
    exp = cosine_factor(s, warmup, steps)
    back = cosine_factor(resume_step, warmup, steps)
    tf_s, tf_back = tf_ratio(s, steps, tf_start, tf_end), tf_ratio(resume_step, steps, tf_start, tf_end)
    why = []
    if abs(obs - exp) > tol:
        why.append(f"observed LR/peak {obs:.5f} at step {s} != schedule {exp:.5f} (|d|>{tol}): not the registered schedule")
    if abs(back - want_factor) > tol:
        why.append(f"schedule at step {resume_step} = {back:.5f} != registered {want_factor} (check --steps/--warmup)")
    if abs(tf_back - want_tf) > tol:
        why.append(f"teacher-forcing at step {resume_step} = {tf_back:.5f} != registered {want_tf} (check tf start/end)")
    return {"verdict": "FAIL" if why else "R3_PASS", "reasons": why, "first_logged_step": s,
            "observed_lr": float(r["lr"]), "peak": peak, "observed_factor": obs, "schedule_factor_at_step": exp,
            "factor_at_resume_step": back, "literal_dev_from_0.5328_at_logged_step": obs - want_factor,
            "tf_ratio_at_step_COMPUTED_not_logged": tf_s, "tf_ratio_at_resume_step_COMPUTED": tf_back}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True, help="the A1X-C --out dir (metrics.jsonl, config.json)")
    ap.add_argument("--a1-metrics", default=None, help="A1's metrics.jsonl: peak = its row lr at step 1000")
    ap.add_argument("--peak", type=float, default=None)
    ap.add_argument("--resume-step", type=int, default=12478)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.run_dir)
    # MM 2026-12-05: a run that has not yet WRITTEN its config.json / metrics.jsonl is still starting (dataset build takes minutes), so the
    # answer is WAIT (3), never an IO error (2). Polled 60 s after the fire, the old code raised FileNotFoundError and the chain's R3 loop
    # (which stops the run on any rc other than 3) killed a healthy A1X-C launch (07:05Z). A trainer that never writes them is still
    # bounded by the caller's 40-min cap.
    missing = [n for n in ("config.json", "metrics.jsonl") if not (d / n).exists()]
    if missing:
        res = {"verdict": "WAIT", "reasons": [f"the trainer has not written {' / '.join(missing)} yet (still starting)"], "schema": "a1x_r3/1"}
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps(res))
        return 3
    try:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        av = cfg["argv"]
        steps, warmup = int(_argval(av, "--steps")), int(_argval(av, "--warmup", 1000))
        tfs, tfe = float(_argval(av, "--r8-tf-start", 1.0)), float(_argval(av, "--r8-tf-end", 0.25))
        peak = a.peak
        if peak is None and a.a1_metrics:
            peak = next(float(r["lr"]) for r in _rows(a.a1_metrics) if int(r.get("step", -1)) == warmup and "lr" in r)
        if peak is None:
            raise SystemExit("need --peak or --a1-metrics (peak = A1's row lr at step == warmup)")
        res = check(list(_rows(d / "metrics.jsonl")), a.resume_step, steps, warmup, peak, tfs, tfe)
    except Exception as e:
        print(f"[r3] ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    res.update(schema="a1x_r3/1", steps=steps, warmup=warmup)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(res))
    return {"R3_PASS": 0, "FAIL": 1, "WAIT": 3}[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
