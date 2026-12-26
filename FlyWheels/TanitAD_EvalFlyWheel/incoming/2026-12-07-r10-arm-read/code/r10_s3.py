#!/usr/bin/env python3
"""r10_s3 -- the S3 mode of the R10 read kit (open item R10S3-READKIT of PREREG_R10S3.md DRAFT, sec. 8 / sec. 9 item 7). CPU only. OPT-IN: nothing here is reached by an S2 arm
(r10bev / r10scr / r10wps) or by A1X-C's read; ``r10_read.ARMS`` gains the two S3 entries below and every S2 code path keeps its exact bytes.

Three pieces (each with a RED arm in tests/test_s3_read.py):

  1. THE RUN-FINISHED CHECK of a ``--stop-at-step`` run (card sec. 6.3 C-RUN, which REPLACES D1's ``final_step == 24956`` for S3). The step is read from the arm's OWN
     ``config.json`` argv (the trainer stamps ``config.json["argv"]``; ``stack/ops/runs.d/*.argv.json`` is the same token list), never typed here:
        summary ``done`` true AND ``final_step`` == argv ``--stop-at-step`` AND ``summary["r10_stop"]["stopped_at_step"]`` == it AND ``r10_stop["steps"]`` == argv ``--steps``.
     (``r10_stop`` is written by ``refc_v3_train.py:12923`` from ``StopPlan.stopped_marker``, ``r10_s3_run.py:245-247``.) The S2 arms keep ``final_step == 24956`` (r10_read.py:42, :328).
  2. ``read --arm r10s3h|r10s3f --train-seed N``: the same paired read against A1X-C as the S2 arms (identical estimator, controls, CAP / metric guards as BESIDE rows), run
     name ``nt-r10s3<h|f>-s<N>``, the S3 run-finished check, NO S2 LEVER-PASS / dose / fail-build outcome (HIER-1 is a card verdict over the four H-F cells, not an arm verdict).
  3. ``pair_hf``: the H - F pairing of ONE training-seed pair at EMA 21,837: Delta(t, i) = paired mean H - F per inference seed i on identical tokens (paired log-cluster
     bootstrap, the pinned x2_read / navsim_bars8 / navsim_ci), each arm also paired to A1X-C, the four guard metrics H - F, and C-EQHF (card sec. 6.3): H and F of a pair are
     paired under ONE eval tree -- same launch commit, or a PASS ``eq_a1xc.py`` record whose ``tree_commit`` is F's (H re-rolled under F's tree reproduces H's own rows <= 1e-4 m);
     otherwise REFUSED. It computes NO HIER-1 verdict: H1-H4, F_train, the guard and the outcome table need both training-seed pairs and a SEALED card.

The card is a DRAFT at the time of this build: every verdict this module writes carries ``card_sealed: false`` and ``presentable: false`` until the MM sets ``CARD_SEALED_SHA256``.
ESTIMATOR / QUESTION (as r10_read): paired log-cluster bootstrap, B 2000, seed 0 -- another draw of LOGS only; blind to TRAINING variance (H-ESTIM-SEED-1) and inference variance.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SCHEMA = "r10_s3-1"
#: the MM sets this to the sealed card's sha256 when it seals PREREG_R10S3.md (sec. "Seal"); until then no S3 verdict is presentable.
CARD_SEALED_SHA256 = "5a0afb9c97ae1341f9a4e3c4e8ee34b3f3a5e28870e17420bfd773b7faf9d0d2"
CARD = "PREREG_R10S3.md (SEALED 2026-12-15; 2026-12-11-r10s3-prereg)"
EQHF_TOL_M = 1e-4          # card sec. 6.3 C-EQHF: <= 1e-4 m, both inference seeds (the K0 bit-identity rule allows 0; 1e-4 absorbs float formatting only)
EQHF_N_TOKENS = 20         # SMOKE20, as eq_a1xc.N_EXPECTED
S3_RUN_RE = re.compile(r"^nt-r10s3(?P<letter>[hf])-s(?P<seed>\d+)$")


class S3Refusal(ValueError):
    """Caught by r10_read.main's ``except (R10Refusal, ValueError)`` -> exit 2."""


# ---------------------------------------------------------------------------------------------------------------------- per-arm encoding (sealed card text only)
ARMS = {
    "r10s3h": {
        "s3": True, "letter": "h", "run_tmpl": "nt-r10s3h-s{seed}", "run": "nt-r10s3h-s0", "tag": "r3h", "sealed": CARD, "sealed_sha256": None, "claim": "H-HIER-1",
        "feed": "live", "expected_moves": ["card sec. 1 H-HIER-1: the live hierarchy incl. its uplink raises navtest PDMS over R10-F (a CARD verdict over the H - F cells, not this arm's)"],
        "named_next": None, "telemetry": [], "dose": None, "prediction_1": None, "prediction_2": None,
    },
    "r10s3f": {
        "s3": True, "letter": "f", "run_tmpl": "nt-r10s3f-s{seed}", "run": "nt-r10s3f-s0", "tag": "r3f", "sealed": CARD, "sealed_sha256": None, "claim": "H-HIER-1",
        "feed": "const", "expected_moves": ["card sec. 2.2: R10-F is the OFF twin (every hierarchy-to-planner feed a sealed constant); it is read beside, as H's partner"],
        "named_next": None, "telemetry": [], "dose": None, "prediction_1": None, "prediction_2": None,
    },
}


def is_s3(arm_name: str) -> bool:
    return arm_name in ARMS


def resolve_arm(carm: dict, train_seed) -> dict:
    """``run`` carries the training seed: ``nt-r10s3<h|f>-s<N>`` (card sec. 2.2). The seed is an explicit argument (``--train-seed``), never a default of the pair."""
    if train_seed is None or isinstance(train_seed, bool) or not isinstance(train_seed, int) or train_seed < 0:
        raise S3Refusal(f"--train-seed {train_seed!r}: an S3 arm's run dir is nt-r10s3<h|f>-s<N>; pass the training seed N (0 or 1) explicitly")
    return {**carm, "train_seed": int(train_seed), "run": carm["run_tmpl"].format(seed=int(train_seed))}


# ---------------------------------------------------------------------------------------------------------------------- 1. the run-finished check
def _argv_values(argv, flag: str) -> list:
    """Every value of ``flag`` in a token list: ``--flag V`` and ``--flag=V`` forms."""
    out = []
    for i, t in enumerate(argv):
        t = str(t)
        if t == flag:
            out.append(str(argv[i + 1]) if i + 1 < len(argv) else None)
        elif t.startswith(flag + "="):
            out.append(t[len(flag) + 1:])
    return out


def _one_int(argv, flag: str, where: str) -> int:
    v = _argv_values(argv, flag)
    if len(v) != 1:
        raise S3Refusal(f"{where}: argv names {flag} {len(v)} times (an S3 run names it exactly once); no read")
    try:
        n = int(v[0])
    except (TypeError, ValueError):
        raise S3Refusal(f"{where}: argv {flag} value {v[0]!r} is not an integer; no read")
    if isinstance(n, bool) or n <= 0:
        raise S3Refusal(f"{where}: argv {flag} {n} is not a positive step")
    return n


def stop_plan(config: dict, where: str = "config.json") -> dict:
    """The run's own registered stop: ``--stop-at-step K`` and ``--steps`` from ``config["argv"]`` (the trainer stamps ``sys.argv[1:]``). 0 < K <= steps (the trainer refuses otherwise,
    ``r10_s3_run.check_args``); a run without ``--stop-at-step`` is NOT an S3 run and is refused here (an S3 arm is registered with it, card sec. 2.1 L8 block)."""
    argv = config.get("argv") if isinstance(config, dict) else None
    if not isinstance(argv, list) or not argv:
        raise S3Refusal(f"{where}: no `argv` list: the run's own stop step cannot be read; no read")
    k = _one_int(argv, "--stop-at-step", where)
    steps = _one_int(argv, "--steps", where)
    if k > steps:
        raise S3Refusal(f"{where}: --stop-at-step {k} > --steps {steps}")
    return {"stop_at_step": k, "steps": steps}


def check_run_finished(summ: dict, plan: dict, where: str = "summary.json") -> dict:
    """C-RUN. ``final_step`` (or, when the trainer's own writer is the source, ``step``: refc_v3_train.py:12920 writes ``step``) == the argv stop step; ``r10_stop`` agrees."""
    k, steps = plan["stop_at_step"], plan["steps"]
    if not summ.get("done"):
        raise S3Refusal(f"{where}: done={summ.get('done')}: the run is not finished; no read verdict")
    used, vals = None, {}
    for key in ("final_step", "step"):
        if key in summ:
            vals[key] = summ[key]
    if not vals:
        raise S3Refusal(f"{where}: neither `final_step` nor `step`: the finished step cannot be read; no read verdict")
    for key, v in vals.items():
        if isinstance(v, bool) or not isinstance(v, int) or v != k:
            raise S3Refusal(f"{where}: {key}={v!r} != the run's own --stop-at-step {k}: the run is not finished at its registered stop; no read verdict")
        used = used or key
    rs = summ.get("r10_stop")
    if not isinstance(rs, dict):
        raise S3Refusal(f"{where}: no `r10_stop` record: a run stopped by --stop-at-step carries it (r10_s3_run.StopPlan.stopped_marker); no read verdict")
    if rs.get("stopped_at_step") != k or rs.get("steps") != steps:
        raise S3Refusal(f"{where}: r10_stop {{stopped_at_step {rs.get('stopped_at_step')!r}, steps {rs.get('steps')!r}}} != argv {{stop {k}, steps {steps}}}; no read verdict")
    return {"done": True, "stop_at_step": k, "steps": steps, "final_step_key_used": used, "values_read": vals, "r10_stop": rs,
            "note": "C-RUN replaces D1's final_step == 24,956 for S3 (card sec. 6.3); the S2 arms keep 24,956 exactly"}


def load_run(run_dir: str) -> dict:
    """Reads the run folder's records; -> {config, summary, plan, finished, files}. Refuses on a missing file (a truncated copy reads like a complete one)."""
    import r10_read as R
    names = ("config.json", "summary.json", "metrics.jsonl", "zerograd_gate.json")
    paths = {n: os.path.join(run_dir, n) for n in names}
    for n, p in paths.items():
        if not os.path.exists(p):
            raise S3Refusal(f"run record missing: {p}")
    cfg = json.load(open(paths["config.json"], encoding="utf-8"))
    summ = json.load(open(paths["summary.json"], encoding="utf-8"))
    plan = stop_plan(cfg, paths["config.json"])
    fin = check_run_finished(summ, plan, paths["summary.json"])
    return {"config": cfg, "summary": summ, "plan": plan, "finished": fin, "paths": paths, "files": {n: R._sha256(p) for n, p in paths.items()}}


def run_record_s3(run_dir: str, carm: dict, glive_rec=None) -> dict:
    """The S3 counterpart of ``r10_read.run_record``: finished-at-the-stop check + the run's records BESIDE. The decisions the card gives to the run's own records (C-ZG zerograd
    with R10-F's pre-registered dead goal-path groups, C-UPLINK / C-LIVE on the minting gate's G-LIVE, C-PREM) are other instruments' (WP9 / WP10, s3_premises); nothing here
    decides FAIL-BUILD for an S3 arm, and the record says so."""
    import r10_read as R
    run = load_run(run_dir)
    zg = json.load(open(run["paths"]["zerograd_gate.json"], encoding="utf-8"))
    names = []
    for o in zg.get("offenders", []) or []:
        names += [str(n) for n in (o.get("names") or [])] if isinstance(o, dict) else [str(o)]
    zs = run["summary"].get("zerograd_gate") or {}
    names += [str(n) for n in (zs.get("untrained") or [])]
    rows = R.read_metrics(run["paths"]["metrics.jsonl"])
    base = os.path.basename(os.path.normpath(run_dir))
    return {"summary_done": True, "final_step": run["plan"]["stop_at_step"], "finished": run["finished"], "stop_plan": run["plan"], "run_dir_name": base,
            "run_dir_name_matches_arm": base == carm["run"], "zerograd_status": zs.get("status", zg.get("verdict")), "zerograd_names_listed_beside_never_decide": sorted(set(names)),
            "metrics_rows": len(rows), "glive": glive_rec, "files": run["files"],
            "fail_build": {"fail_build": None, "reasons": [], "note": "S3: not decided by this reader. C-ZG / C-UPLINK / C-LIVE / C-PREM are read from the zerograd gate, the minting G-LIVE and s3_premises (card sec. 6.3)."}}


def load_glive_s3(glive_json: str, run_name: str) -> dict:
    """OPTIONAL for S3: the minting gate's G-LIVE record is recorded (sha256) after the same identity checks as D6 -- a recorded PASS, and a gate dir ``gate_<commit12>_<run>``. The
    C-UPLINK / C-LIVE group readings are the gate's own evidence and are not re-read here."""
    import r10_read as R
    if not glive_json or not os.path.isfile(glive_json):
        raise S3Refusal(f"--glive-json {glive_json!r} is not a file")
    g = json.load(open(glive_json, encoding="utf-8"))
    if not isinstance(g, dict) or g.get("check") != "G-LIVE" or g.get("status") != "PASS":
        raise S3Refusal(f"{glive_json}: not a recorded G-LIVE PASS; refused")
    commit = str((g.get("binding") or {}).get("commit") or "")
    cited = str((g.get("details") or {}).get("run_dir") or "").replace("\\", "/").rstrip("/").split("/")
    if len(commit) < 12 or len(cited) < 3 or cited[-3] != f"gate_{commit[:12]}_{run_name}":
        raise S3Refusal(f"{glive_json}: cited gate dir {cited[-3:] if len(cited) >= 3 else cited!r} != gate_{commit[:12]}_{run_name}: not this run's minting gate; refused")
    return {"glive_json": {"file": glive_json, "sha256": R._sha256(glive_json)}, "binding_commit": commit, "gate_dir": cited[-3],
            "note": "recorded only: the group gradients (C-UPLINK, C-LIVE) are the gate's own evidence"}


# ---------------------------------------------------------------------------------------------------------------------- 2. the arm read (beside rows only)
def pi_list_rows(by_metric: dict, capr: dict) -> list:
    """Every separated-worse row goes to the PI (D3 standing rule). Same rows and keys as ``r10_read.read``'s list."""
    import r10_read as R
    RR = R.RR
    out = []
    for m in RR.GUARD_METRICS:
        for s in RR.SEEDS:
            r = by_metric[m][s]
            if r["log"]["hi"] < 0:
                out.append({"row": f"all tokens {m} {s}", "delta_x100": r["delta_x100"], "ci_log": [r["log"]["lo"], r["log"]["hi"]], "ci_drive": r["drive"], "n": r["n"], "deciding": RR.sep_below(r)})
    for name, r in capr.items():
        for s in RR.SEEDS:
            p = r["pdms"][s]
            if p.get("status") == "OK" and p["log"]["hi"] < 0:
                out.append({"row": f"{name} PDMS {s}", "n": r["n"], "delta_x100": p["delta_x100"], "ci_log": [p["log"]["lo"], p["log"]["hi"]], "ci_drive": p["drive"],
                            "deciding": bool(r["n"] >= RR.MIN_N_SLICE and all(RR.sep_below(r["pdms"][q]) for q in RR.SEEDS))})
            for c, q in (r.get("sub_scores_beside", {}).get(s, {}) or {}).items():
                if q.get("status") == "OK" and q["log"]["hi"] < 0:
                    out.append({"row": f"{name} {c} {s}", "n": r["n"], "delta_x100": q["delta_x100"], "ci_log": [q["log"]["lo"], q["log"]["hi"]], "ci_drive": q["drive"], "deciding": False,
                                "note": "slice sub-score beside; not a sealed deciding row (HANDOFF D4)"})
    return out


def finish_read(spec: dict, carm: dict, sel: dict, ctx: dict) -> dict:
    """The S3 tail of ``r10_read.read`` (called after the shared pairing, controls, metric guard and CAP guard). ``ctx`` carries those results."""
    import r10_read as R
    RR, controls = R.RR, ctx["controls"]
    glive_rec = None
    if spec.get("glive_json"):
        glive_rec = load_glive_s3(spec["glive_json"], carm["run"])
    run = run_record_s3(spec["run_dir"], carm, glive_rec)
    controls["run_stop_step_equals_the_read_step"] = {"pass": bool(run["final_step"] == int(spec["arm_step"]) == sel["chosen_step"]),
                                                      "run_stop_at_step": run["final_step"], "arm_step": int(spec["arm_step"]), "selection_chosen_step": sel["chosen_step"],
                                                      "note": "card sec. 2.1: --stop-at-step is the read step (MM Q3); the read is of the snapshot the run stopped at"}
    controls["run_dir_is_this_arms_and_training_seed"] = {"pass": bool(run["run_dir_name_matches_arm"]), "run_dir_name": run["run_dir_name"], "want": carm["run"]}
    fam = R.families_block(spec.get("families_dir", ""), spec["arm"])
    pi_list = pi_list_rows(ctx["by_metric"], ctx["capr"])
    failed = [k for k, c in controls.items() if c.get("pass") is False]
    sealed = CARD_SEALED_SHA256 is not None
    res = {"id": "R10S3_ARM_VERDICT", "schema": SCHEMA, "arm": spec["arm"], "train_seed": carm["train_seed"], "run": carm["run"], "sealed": carm["sealed"], "card_sealed": sealed,
           "tier": R.TIER, "estimator": R.ESTIMATOR, "evidence_class": "MEASURED (artifact paths in `inputs`) for every number",
           "a1xc_selection": {"file": sel["file"], "sha256": sel["sha256"], "chosen_step": sel["chosen_step"], "status": sel["status"]},
           "inputs": {"arm_csv": spec["arm_csv"], "ctrl_csv": spec["ctrl_csv"], "f_inf_file": spec["f_inf_file"], "run_files_sha256": run["files"], "cap_labels_dir": spec["cap_labels_dir"],
                      "inputs": spec["inputs"]},
           "checkpoint": {"arm_step": int(spec["arm_step"]), "ctrl_step": int(spec["ctrl_step"]), "matched": True},
           "reads_x100": {"arm": ctx["P_arm"], "a1xc": ctx["P_ctrl"], "delta": ctx["deltas"]}, "paired_all_tokens": {"PDMS": ctx["pairs"], **{m: ctx["by_metric"][m] for m in RR.GUARD_METRICS}},
           "F_inf_a1xc_beside": ctx["fi"]["F_inf"], "metric_guard_beside": ctx["mg"], "cap_guard_beside": ctx["cg"], "cap_slices": ctx["capr"], "run_record": run,
           "outcome": "BESIDE-ONLY", "named_next_arm": None,
           "outcome_note": ("an S3 arm read is not a HIER-1 verdict: HIER-1 is the card's four H - F cells (pair_hf) across both training seeds (sec. 3.1), and R10-DD's comparison to A1X-C "
                            "is a two-seed mean (sec. 3.3). This read supplies the arm's paired rows vs A1X-C and the run-finished check (C-RUN); no S2 LEVER-PASS / dose / fail-build outcome exists for it."),
           "pi_list_every_separated_worse_row": pi_list, "families": fam, "controls": controls,
           "claim_status": f"one training seed of {carm['claim']}: a seed-0 pair is not a HIER-1 reading (card sec. 2.3; H-ESTIM-SEED-1)"}
    res["failed_controls"] = failed
    res["presentable"] = bool(not failed and fam["complete"] and sealed and not spec.get("dry_standin"))
    res["status"] = "OK" if not failed else "STOPPED_CONTROL_FAILED"
    if not sealed:
        res["not_presentable_reason"] = "the S3 card is a DRAFT (r10_s3.CARD_SEALED_SHA256 is None): no S3 number is presentable until the MM seals it"
    if failed:
        res["verdict_withheld_reason"] = "a control did not read its known value: no verdict may be quoted (each control must pass)"
    if not fam["complete"]:
        res["incomplete_reason"] = "the four-family report is incomplete (CLAUDE.md: an eval reporting PDMS alone is INCOMPLETE)"
    if spec.get("dry_standin"):
        res["WARNING"] = "DRY RUN on STAND-IN data. NOT A RESULT. Never quote."
    return res


# ---------------------------------------------------------------------------------------------------------------------- 3. the H - F pairing
def _commit40(v, flag):
    if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{40}", v):
        raise S3Refusal(f"{flag} {v!r}: a 40-hex launch commit is required (the arm's own launch gate commit)")
    return v


def check_eqhf(h_commit: str, f_commit: str, eqhf_json: str = "") -> dict:
    """C-EQHF (card sec. 6.3). Same launch commit => the two arms are read under one tree by construction. Different => a PASS ``eq_a1xc`` record of R10-H's EMA-21,837 re-rolled
    under R10-F's tree on SMOKE20 (both inference seeds, 20 tokens, <= 1e-4 m) whose ``tree_commit`` is F's. Anything else is REFUSED (no H - F pairing)."""
    if h_commit == f_commit:
        return {"pass": True, "mode": "SAME_TREE", "h_commit": h_commit, "f_commit": f_commit}
    if not eqhf_json or not os.path.isfile(eqhf_json):
        raise S3Refusal(f"C-EQHF: H's launch commit {h_commit[:12]} != F's {f_commit[:12]} and no --eqhf-json: the pair is not under ONE eval tree; H - F pairing refused "
                        "(re-roll R10-H's EMA-21,837 on SMOKE20 under F's tree: eq_a1xc.py --tree-commit <F's commit>)")
    r = json.load(open(eqhf_json, encoding="utf-8"))
    ok = (isinstance(r, dict) and r.get("schema") == "eq_a1xc-1" and r.get("verdict") == "PASS" and r.get("tree_commit") == f_commit and r.get("n_tokens") == EQHF_N_TOKENS
          and isinstance(r.get("tolerance_m"), (int, float)) and r["tolerance_m"] <= EQHF_TOL_M
          and isinstance(r.get("max_abs_m"), dict) and set(r["max_abs_m"]) == {"R8_LEGAL", "R8_LEGAL_s1"} and all(isinstance(v, (int, float)) and v <= EQHF_TOL_M for v in r["max_abs_m"].values()))
    if not ok:
        raise S3Refusal(f"C-EQHF: {eqhf_json} is not a PASS eq_a1xc record under F's tree {f_commit[:12]} (n 20, both seeds <= {EQHF_TOL_M} m): the H - F pairing is refused")
    return {"pass": True, "mode": "EQ_RECORD", "h_commit": h_commit, "f_commit": f_commit, "eqhf_json": eqhf_json, "max_abs_m": r["max_abs_m"], "tolerance_m": r["tolerance_m"]}


def _run_seed(run_dir: str, letter: str) -> int:
    m = S3_RUN_RE.match(os.path.basename(os.path.normpath(run_dir)))
    if not m or m.group("letter") != letter:
        raise S3Refusal(f"{run_dir}: the run dir must be named nt-r10s3{letter}-s<N>")
    return int(m.group("seed"))


def pair_hf(spec: dict) -> dict:
    """One training-seed pair, H - F. ``spec`` keys: inputs, h_csv{s0,s1}, f_csv{s0,s1}, ctrl_csv{s0,s1}, h_step, f_step, ctrl_step, a1xc_selection, h_run_dir, f_run_dir,
    h_tree_commit, f_tree_commit, [eqhf_json], [f_inf_file], [a1read_code, bars8_path, ci_path, require_counts, expect_n, dry_standin]."""
    import r10_read as R
    import numpy as np
    RR = R.RR
    sel = R.load_selection(spec.get("a1xc_selection", ""))
    steps = {k: int(spec[k]) for k in ("h_step", "f_step", "ctrl_step")}
    if len(set(steps.values())) != 1 or steps["h_step"] != sel["chosen_step"]:
        raise S3Refusal(f"steps {steps} must all equal the selection's chosen_step {sel['chosen_step']}: H, F and A1X-C are read at ONE step (MM D1/D2)")
    sh, sf = _run_seed(spec["h_run_dir"], "h"), _run_seed(spec["f_run_dir"], "f")
    if sh != sf:
        raise S3Refusal(f"R10-H's run is training seed {sh} but R10-F's is {sf}: a pair is one training seed (card sec. 2.2)")
    h_commit, f_commit = _commit40(spec.get("h_tree_commit"), "--h-tree-commit"), _commit40(spec.get("f_tree_commit"), "--f-tree-commit")
    eqhf = check_eqhf(h_commit, f_commit, spec.get("eqhf_json", ""))
    rh, rf = load_run(spec["h_run_dir"]), load_run(spec["f_run_dir"])          # C-RUN for BOTH arms before any number is read
    for nm, rr in (("H", rh), ("F", rf)):
        if rr["plan"]["stop_at_step"] != sel["chosen_step"]:
            raise S3Refusal(f"R10-{nm}'s own --stop-at-step {rr['plan']['stop_at_step']} != the read step {sel['chosen_step']}")
    for s in RR.SEEDS:
        if len({os.path.abspath(spec[k][s]) for k in ("h_csv", "f_csv")}) != 2:
            raise S3Refusal(f"the H and F score files of inference seed {s} are the same file: a self-pairing reads exactly 0 and proves nothing")
    X, B = R.load_a1_read(spec.get("a1read_code", ""), spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise S3Refusal(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not the sealed B 2000, seed 0")
    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    exp_n = spec.get("expect_n", 12146)
    if exp_n and len(toks) != exp_n:
        raise S3Refusal(f"inputs carry {len(toks)} tokens, expected {exp_n}")
    cl = [str(c) for c in ti.loc[toks]["log"]]
    if len(set(cl)) < 8:
        raise S3Refusal("fewer than 8 log clusters: the log-cluster bootstrap cannot rule")
    expect, guards, req = set(toks), {}, spec.get("require_counts", True)
    H = {s: X.read_arm(B, spec["h_csv"][s], f"r10s3h_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    F = {s: X.read_arm(B, spec["f_csv"][s], f"r10s3f_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    C = {s: X.read_arm(B, spec["ctrl_csv"][s], f"a1xc_{s}", expect, require_counts=req, guards=guards) for s in RR.SEEDS}
    P = lambda df: round(100.0 * float(df.loc[toks]["PDMS"].mean()), 4)   # noqa: E731
    P_h, P_f, P_c = ({s: P(d[s]) for s in RR.SEEDS} for d in (H, F, C))
    controls = {}
    controls["C_EQHF"] = eqhf
    controls["C_RUN_both_arms"] = {"pass": True, "h": rh["finished"], "f": rf["finished"]}
    controls["one_training_seed_pair"] = {"pass": True, "training_seed": sh}
    same_bytes = {s: R._sha256(spec["h_csv"][s]) == R._sha256(spec["f_csv"][s]) for s in RR.SEEDS}
    controls["H_and_F_score_files_differ_in_content"] = {"pass": not any(same_bytes.values()), "identical_content_at_seeds": [s for s, v in same_bytes.items() if v],
                                                         "note": "a copy of one arm under the other name pairs to exactly 0 [0, 0] and proves nothing"}
    sp = R._pair(B, H["s0"], H["s0"], toks, cl, cfg)
    controls["K6_self_pair_zero"] = {"pass": bool(sp.get("status") == "OK" and sp["delta_x100"] == 0.0 and sp["log"]["lo"] == 0.0 and sp["log"]["hi"] == 0.0), "read": sp}
    shuf = F["s0"].copy()
    shuf.index = list(reversed(list(shuf.index)))
    tp, sh_p = R._pair(B, H["s0"], F["s0"], toks, cl, cfg), R._pair(B, H["s0"], shuf, toks, cl, cfg)
    controls["K6_shuffled_pairing_widens"] = {"pass": bool(R._width(sh_p) > R._width(tp)), "width_true": R._width(tp), "width_shuffled": R._width(sh_p)}
    controls["identical_tokens_all_arms"] = {"pass": True, "n": len(toks), "note": "read_arm refused any token-set difference"}
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS"}
    controls["scorer_count_guards"] = {"pass": not bad, "n_guards": len(guards), "bad": bad}
    if spec.get("f_inf_file"):
        fi = json.load(open(spec["f_inf_file"], encoding="utf-8"))
        controls["F_inf_basis_is_A1XC_read_step"] = {"pass": bool(fi.get("id") == "F_INF_A1XC" and int(fi.get("ctrl_step", -1)) == sel["chosen_step"] and
                                                                 all(abs(fi[f"p_{s}"] - P_c[s]) <= R.KNOWN_TOL for s in RR.SEEDS)), "record": {k: fi.get(k) for k in ("F_inf", "p_s0", "p_s1", "ctrl_step")}, "read_now": P_c}
    pair = lambda a, b, col="PDMS": {s: R._pair(B, a[s], b[s], toks, cl, cfg, col) for s in RR.SEEDS}   # noqa: E731
    hf = pair(H, F)
    hc, fc = pair(H, C), pair(F, C)
    for nm, d in (("H - F", hf), ("H - A1X-C", hc), ("F - A1X-C", fc)):
        if any(r.get("status") != "OK" for r in d.values()):
            raise S3Refusal(f"the all-token paired PDMS interval of {nm} is unavailable: {d}")
    by_metric = {m: pair(H, F, m) for m in RR.GUARD_METRICS}
    gap = {"H": abs(P_h["s0"] - P_h["s1"]), "F": abs(P_f["s0"] - P_f["s1"])}
    failed = [k for k, c in controls.items() if c.get("pass") is False]
    sealed = CARD_SEALED_SHA256 is not None
    cell = lambda s: {"delta_x100": hf[s]["delta_x100"], "log": hf[s]["log"], "drive": hf[s]["drive"], "separated_above_0_log_and_drive": RR.sep_above(hf[s]),   # noqa: E731
                      "separated_below_0_log_and_drive": RR.sep_below(hf[s]), "wins": hf[s]["wins"], "ties": hf[s]["ties"], "losses": hf[s]["losses"], "n": hf[s]["n"]}
    res = {"id": "R10S3_HF_PAIR", "schema": SCHEMA, "training_seed": sh, "card": CARD, "card_sealed": sealed, "tier": R.TIER, "estimator": R.ESTIMATOR,
           "evidence_class": "MEASURED (artifact paths in `inputs`)", "read_step": sel["chosen_step"],
           "inputs": {"inputs": spec["inputs"], "h_csv": spec["h_csv"], "f_csv": spec["f_csv"], "ctrl_csv": spec["ctrl_csv"], "a1xc_selection_sha256": sel["sha256"],
                      "h_run_files_sha256": rh["files"], "f_run_files_sha256": rf["files"]},
           "reads_x100": {"H": P_h, "F": P_f, "A1XC": P_c}, "delta_HF": {f"i{i}": cell(s) for i, s in enumerate(RR.SEEDS)},
           "delta_HF_mean_over_inference_seeds_x100": sum(hf[s]["delta_x100"] for s in RR.SEEDS) / len(RR.SEEDS),
           "H_minus_A1XC": {s: {"delta_x100": hc[s]["delta_x100"], "log": hc[s]["log"], "drive": hc[s]["drive"]} for s in RR.SEEDS},
           "F_minus_A1XC": {s: {"delta_x100": fc[s]["delta_x100"], "log": fc[s]["log"], "drive": fc[s]["drive"]} for s in RR.SEEDS},
           "guard_metrics_HF": by_metric, "inference_seed_gap_x100_per_arm": gap,
           "not_decided_here": ("HIER-1 H1-H4, F_train, the convergence guard, the family guard and the outcome table need BOTH training-seed pairs and a SEALED card (sec. 3.1-3.3, 6.1); "
                                "a one-pair H - F is beside-only (sec. 2.3)"),
           "controls": controls, "failed_controls": failed, "presentable": bool(not failed and sealed and not spec.get("dry_standin")),
           "status": "OK" if not failed else "STOPPED_CONTROL_FAILED"}
    if not sealed:
        res["not_presentable_reason"] = "the S3 card is a DRAFT (r10_s3.CARD_SEALED_SHA256 is None)"
    if spec.get("dry_standin"):
        res["WARNING"] = "DRY RUN on STAND-IN data. NOT A RESULT. Never quote."
    return res


def main_pair_hf(argv) -> int:
    import r10_read as R
    ap = argparse.ArgumentParser(prog="r10_read.py pair_hf", description="H - F pairing of one S3 training-seed pair at EMA 21,837 (card sec. 6.3 C-EQHF enforced or refused)")
    ap.add_argument("--inputs", required=True)
    for k in ("h-s0", "h-s1", "f-s0", "f-s1", "ctrl-s0", "ctrl-s1", "a1xc-selection", "h-run-dir", "f-run-dir", "h-tree-commit", "f-tree-commit", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    for k in ("h-step", "f-step", "ctrl-step"):
        ap.add_argument(f"--{k}", required=True, type=int)
    for k in ("eqhf-json", "f-inf-file", "a1read-code", "bars8-path", "ci-path"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--expect-n", type=int, default=12146)
    ap.add_argument("--no-require-counts", action="store_true")
    ap.add_argument("--dry-standin", action="store_true")
    a = ap.parse_args(argv)
    spec = {"inputs": a.inputs, "h_csv": {"s0": a.h_s0, "s1": a.h_s1}, "f_csv": {"s0": a.f_s0, "s1": a.f_s1}, "ctrl_csv": {"s0": a.ctrl_s0, "s1": a.ctrl_s1}, "h_step": a.h_step, "f_step": a.f_step,
            "ctrl_step": a.ctrl_step, "a1xc_selection": a.a1xc_selection, "h_run_dir": a.h_run_dir, "f_run_dir": a.f_run_dir, "h_tree_commit": a.h_tree_commit, "f_tree_commit": a.f_tree_commit,
            "eqhf_json": a.eqhf_json, "f_inf_file": a.f_inf_file, "a1read_code": a.a1read_code, "bars8_path": a.bars8_path, "ci_path": a.ci_path, "expect_n": a.expect_n,
            "require_counts": not a.no_require_counts, "dry_standin": a.dry_standin}
    try:
        res = pair_hf(spec)
    except (R.R10Refusal, ValueError) as e:
        print(f"[r10_read pair_hf] REFUSED: {e}", file=sys.stderr)
        return 2
    except Exception as e:   # noqa: BLE001  (x2_read.ReadRefusal lives in the pinned module)
        if type(e).__name__ == "ReadRefusal":
            print(f"[r10_read pair_hf] REFUSED: {e}", file=sys.stderr)
            return 2
        raise
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"R10S3_HF_PAIR_s{res['training_seed']}.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=R._jd)
    print(json.dumps({"status": res["status"], "presentable": res["presentable"], "training_seed": res["training_seed"], "out": path}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main_pair_hf(sys.argv[1:]))
