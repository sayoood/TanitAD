#!/usr/bin/env python3
"""Level 2 chain helper (build agent 2026-12-02).  Run with the driverl-eval interpreter, cwd anything (it adds the export's refe dir itself).  No GPU, no write outside the paths it is given.

  profiles <refe dir>                        the four l2 profiles are registered AND mintable in the EXPORTED launch_gate  -> ZZL2_B_OK
  paths <index csv>                          every npz + frame file the sealed index names exists                          -> ZZL2_PATHS_OK
  precision <ctrl_repro.json> <out json>     Amendment 1 sec 2.3 + Amendment 2 sec 3: the FIRST setting in the ordered list that passes CTRL-REPRO
                                             (a) trunk bf16/scorer fp32 TF32 on b4, (b) fp32/fp32 TF32 on b4, (c) fp32/fp32 TF32 off b4, (d) fp32/fp32 TF32 off b1
                                             -> writes <out json> (trunk_precision, scorer_precision, tf32, batch), prints ZZL2_PRECISION_OK <trunk> <scorer> <tf32> <batch> | ZZL2_PRECISION_NONE (INVALID)
  str <name> <RUN> <PRECISION.json>          the registered launch argv of a training invocation, ONE line.  name: s0red (seed 0, arms s0,red) | s1 (seed 1, arm s1)
  check <refe dir> <RUN> <PRECISION.json>    both argvs against the EXPORTED l2_gate profile: exact flag set, every registered value, parser dests all covered  -> ZZL2_ARGV_OK
  assert_train <dir> <arms> <steps>          post-train asserts on a finished run dir                                       -> ZZL2_TRAIN_OK
  assert_oof <dir> <arms> <steps-csv>        post-OOF asserts                                                                -> ZZL2_OOF_OK
  assert_cv <json>                           the selection file is complete                                                  -> ZZL2_CV_OK
"""
import csv
import json
import os
import sys
from pathlib import Path

BUILD = "E:/Projects/TanitAD-artifacts/level2/build"
IDX = BUILD + "/index_l2/index_l2.csv"
C1_SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
C1 = os.environ.get("L2_C1", "F:/safehead_cache/ckpt/C1/model_final.pt")
CALIB = "F:/vdactrk_meta/calib_table_564.json"
ORDER = (("bf16", "fp32", "on", 4), ("fp32", "fp32", "on", 4), ("fp32", "fp32", "off", 4), ("fp32", "fp32", "off", 1))     # Amendment 1 sec 2.3 + Amendment 2 sec 3, (a) (b) (c) (d) in this order
LETTER = "abcd"


def combo_key(t, s, tf32, batch):                                # == l2_repro.combo_key (tests/test_l2_tf32.py pins the two together)
    return f"trunk_{t}_scorer_{s}_tf32{tf32}_b{int(batch)}"
RUNS = {"s0red": ("l2_seed0", "0", "s0,red"), "s1": ("l2_seed1", "1", "s1")}
SAVE = "0,250,500,1000,2000"


def need_refe(refe):
    sys.path.insert(0, str(refe))


def cmd_profiles(refe):
    need_refe(refe)
    import launch_gate as L
    P = L.PROFILES
    want = ("refe_l2_s0", "refe_l2_s1", "refe_l2_red", "refe_l2_s0red")
    bad = [n for n in want if n not in P or P[n].get("mintable") is not True or P[n].get("runner") != "l2"]
    if bad:
        print("FAIL profiles not registered/mintable:", bad)
        return 1
    print("ZZL2_B_OK", len(P), "profiles;", ", ".join(f"{n}:mintable={P[n]['mintable']}:runner={P[n]['runner']}" for n in want))
    return 0


def cmd_paths(idx):
    rows = list(csv.DictReader(open(idx, newline="", encoding="utf-8")))
    nf = miss = 0
    for r in rows:
        if not os.path.exists(r["file"]):
            miss += 1
        for f in r["frames"].split("|"):
            nf += 1
            miss += 0 if os.path.exists(f) else 1
    if miss:
        print(f"FAIL {miss} missing of {len(rows)} npz + {nf} frames")
        return 1
    print(f"ZZL2_PATHS_OK {len(rows)} npz, {nf} frames present")
    return 0


def _combo(r, t, s, tf32, batch):
    """The report's record of one setting.  A report from Amendment 1's run (before --tf32 existed) keys its two settings `trunk_<t>_scorer_<s>`: that run was TF32 on (the torch default) at batch 4,
    so the legacy key answers (a) and (b) only; a record that states its own tf32 / batch must agree with the setting it is read as."""
    c = r["combos"].get(combo_key(t, s, tf32, batch))
    if c is None and tf32 == "on" and int(batch) == 4:
        c = r["combos"].get(f"trunk_{t}_scorer_{s}")
    if c is not None and (c.get("tf32", tf32) != tf32 or int(c.get("batch", batch)) != int(batch)):
        return None
    return c


def cmd_precision(repro_json, out_json):
    r = json.loads(Path(repro_json).read_text(encoding="utf-8"))
    chosen, seen = None, {}
    for i, (t, s, tf32, batch) in enumerate(ORDER):
        c = _combo(r, t, s, tf32, batch)
        seen[f"({LETTER[i]}) {t}/{s}/tf32{tf32}/b{batch}"] = None if c is None else {"pass": c["pass"], "agree": c["argmax_agg32_agreement"], "median_max_abs": c["median_max_abs_dlogit"]}
        if c is not None and c["pass"] and chosen is None:
            chosen = (i, t, s, tf32, batch)
    ok = chosen is not None and bool(r.get("trunk_unchanged"))
    ch = None if not ok else {"trunk_precision": chosen[1], "scorer_precision": chosen[2], "tf32": chosen[3], "batch": chosen[4]}
    doc = {"chosen": ch, "setting": None if not ok else LETTER[chosen[0]], "calib": "table", "declared_order": [f"({LETTER[i]}) {t}/{s}/tf32{tf32}/b{batch}" for i, (t, s, tf32, batch) in enumerate(ORDER)], "seen": seen,
           "trunk_unchanged": r.get("trunk_unchanged"), "declared_in_run": r.get("declared"),
           "source": "Amendment 1 sec 2.3 + Amendment 2 sec 3: the first setting of (a)-(d) that PASSes CTRL-REPRO; none = INVALID"}
    if ok:
        doc.update(ch)                                           # PRECISION.json carries trunk_precision, scorer_precision, tf32, batch at the top level (and under `chosen`, which the chains read)
    Path(out_json).write_text(json.dumps(doc, indent=1), encoding="utf-8")
    if not ok:
        print("ZZL2_PRECISION_NONE", json.dumps(seen))
        return 3
    print("ZZL2_PRECISION_OK", chosen[1], chosen[2], chosen[3], chosen[4], f"(setting {LETTER[chosen[0]]}: first in list order that passes)")
    return 0


def argv_for(name, run, prec_json):
    p = json.loads(Path(prec_json).read_text(encoding="utf-8"))["chosen"]
    out, seed, arms = RUNS[name]
    a = ["--index", IDX, "--ckpt", C1, "--ckpt-sha256", C1_SHA, "--calib-table", CALIB, "--calib", "table", "--out", f"{run}/runs/{out}", "--seed", seed, "--arms", arms, "--steps", "2000",
         "--lr", "5e-05", "--warmup", "50", "--weight-decay", "0.01", "--batch", "8", "--gamma", "2.0", "--save-steps", SAVE, "--red-seed", "20261127",
         "--trunk-precision", p["trunk_precision"], "--scorer-precision", p["scorer_precision"], "--tf32", p["tf32"], "--io-threads", "6", "--device", "cuda"]
    return a


def cmd_str(name, run, prec_json):
    print(" ".join(argv_for(name, run, prec_json)))
    return 0


def cmd_check(refe, run, prec_json):
    need_refe(refe)
    import l2_gate as G
    import l2_train as T
    prof = G.profiles()
    dests = {x.dest for x in T.build_train_parser()._actions if x.dest != "help"}
    reasons = []
    for name, pn in (("s0red", "refe_l2_s0red"), ("s1", "refe_l2_s1")):
        a = argv_for(name, run, prec_json)
        pairs = {a[i]: a[i + 1] for i in range(0, len(a), 2)}
        req = prof[pn]["required_flags"]
        if set(pairs) != set(req):
            reasons.append(f"{name}: flag set differs: argv-only {sorted(set(pairs) - set(req))}, profile-only {sorted(set(req) - set(pairs))}")
        for f, v in req.items():
            if v is not None and pairs.get(f) != v:
                reasons.append(f"{name}: {f} argv {pairs.get(f)!r} != registered {v!r}")
        ns = T.build_train_parser().parse_args(a)           # the parser accepts it
        if {d for d in vars(ns)} != dests:
            reasons.append(f"{name}: namespace dests differ from the parser's")
        if G.profile_name_for_argv(a) != pn:
            reasons.append(f"{name}: profile_name_for_argv -> {G.profile_name_for_argv(a)} not {pn}")
    uncovered = sorted(dests - set(G.DVB))
    if uncovered:
        reasons.append(f"parser dests without a G-DVB entry: {uncovered}")
    if reasons:
        print("FAIL", " | ".join(reasons))
        return 1
    print("ZZL2_ARGV_OK s0red=refe_l2_s0red s1=refe_l2_s1;", len(dests), "parser dests all covered by G-DVB")
    return 0


def cmd_assert_train(d, arms, steps):
    d = Path(d)
    steps = int(steps)
    arms = arms.split(",")
    reasons = []
    for f in ("run.json", "built.json", "metrics.jsonl", "ctrl_frozen.json"):
        if not (d / f).is_file():
            reasons.append(f"missing {f}")
    if reasons:
        print("FAIL", reasons)
        return 1
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    cf = json.loads((d / "ctrl_frozen.json").read_text(encoding="utf-8"))
    built = json.loads((d / "built.json").read_text(encoding="utf-8"))
    if not cf["frozen"]["unchanged"]:
        reasons.append("CTRL-FROZEN: the trunk state sha256 changed")
    if cf["frozen"]["optimizer_param_ids_in_trunk"] != 0 or cf["frozen"]["trunk_params_requiring_grad"] != 0:
        reasons.append(f"CTRL-FROZEN: trunk params in an optimiser / requiring grad: {cf['frozen']}")
    if not cf["zg"]["all_nonzero"]:
        reasons.append(f"ZG: {cf['zg'].get('n_bad')} trainable param(s) with zero / missing exp_avg: {cf['zg'].get('zero_or_missing', [])[:3]}")
    nm = built.get("n_models")
    nu = run["n_updates"]          # a fold model SKIPS a step whose 8 tokens are all in its held-out fold (l2_train.L2Trainer.step), so a fold model may fall a few updates short; 'full' never does
    if nm != len(arms) * 6 or len(nu) != nm or any(v != steps for k, v in nu.items() if k.endswith("/full")) or any(not (steps - 10 <= v <= steps) for v in nu.values()):
        reasons.append(f"n_updates {sorted(set(nu.values()))} over {len(nu)} models (want full = {steps}, fold models within 10 of it, {len(arms) * 6} models)")
    lines = [json.loads(x) for x in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != steps:
        reasons.append(f"metrics.jsonl has {len(lines)} steps, not {steps}")
    if any(m.get("trunk_grad_abs") != 0.0 for m in lines):
        reasons.append("the trunk received a non-zero gradient in some step")
    for s in (0, 250, 500, 1000, 2000):
        if not (d / "ckpt" / f"step{s:05d}.pt").is_file():
            reasons.append(f"missing ckpt step{s:05d}.pt")
    if arms == ["s0", "red"] or "red" in arms:
        red = run.get("red") or {}
        if red.get("n_fixed_points") != 0:
            reasons.append(f"red arm derangement has {red.get('n_fixed_points')} fixed points")
    if reasons:
        print("FAIL", " | ".join(reasons))
        return 1
    print(f"ZZL2_TRAIN_OK arms={arms} steps={steps} models={nm} trunk_unchanged zg_all_nonzero seconds={run.get('seconds')}")
    return 0


def cmd_assert_oof(d, arms, steps):
    d = Path(d)
    arms = arms.split(",")
    steps = [int(x) for x in steps.split(",")]
    reasons = []
    meta = json.loads((d / "oof_meta.json").read_text(encoding="utf-8")) if (d / "oof_meta.json").is_file() else {}
    if not meta:
        reasons.append("no oof_meta.json")
    if meta and (sorted(meta.get("arms", [])) != sorted(arms) or sorted(meta.get("steps", [])) != sorted(steps) or meta.get("n") != 7760):
        reasons.append(f"oof_meta arms/steps/n = {meta.get('arms')}/{meta.get('steps')}/{meta.get('n')}")
    if meta and meta.get("trunk_unchanged") is not True:
        reasons.append("trunk_unchanged is not true")
    import numpy as np
    for a in arms:
        for s in steps:
            f = d / f"oof_{a}_step{s:05d}.npy"
            if not f.is_file():
                reasons.append(f"missing {f.name}")
                continue
            z = np.load(f, mmap_mode="r")
            if z.shape != (7760, 64, 6) or not np.isfinite(np.asarray(z[::37])).all() or float(np.abs(np.asarray(z[::37])).max()) == 0.0:
                reasons.append(f"{f.name}: shape {z.shape} or sampled rows non-finite / all zero (an unwritten memmap row stays zero)")
    if reasons:
        print("FAIL", " | ".join(reasons))
        return 1
    print(f"ZZL2_OOF_OK arms={arms} steps={steps}")
    return 0


def cmd_assert_cv(f):
    j = json.loads(Path(f).read_text(encoding="utf-8"))
    miss = [k for k in ("chosen_step", "eligible_steps", "no_margin_argmax_step", "ctrl_cv") if k not in j]
    if miss or not isinstance(j["ctrl_cv"], dict):
        print("FAIL missing keys", miss)
        return 1
    print("ZZL2_CV_OK", json.dumps({"chosen_step": j["chosen_step"], "eligible": j["eligible_steps"], "ctrl_cv_pass": j["ctrl_cv"].get("pass")}))
    return 0


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    c, a = argv[0], argv[1:]
    fn = {"profiles": cmd_profiles, "paths": cmd_paths, "precision": cmd_precision, "str": cmd_str, "check": cmd_check, "assert_train": cmd_assert_train, "assert_oof": cmd_assert_oof,
          "assert_cv": cmd_assert_cv}.get(c)
    if fn is None:
        print(__doc__)
        return 2
    return fn(*a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
