#!/usr/bin/env python3
"""SSPOOL navtest: the CV gate + comparator plan, and the controls + arm-seam builder after the seam pass.  CPU, numpy.  ADAPTED from level2/navtest/l2_nav_arms.py (that file is untouched).

  ssp_nav_arms.py gate --out gate.json --arm LABEL,RUNDIR,ARM,CV_SELECT ... [--cv-ss-red F] [--cv-l2p-red F] [--l2-read read_L2.json] [--l2-picks picks.npz]
      Labels: ss_s0 (required), ss_s1, l2p_s0 (required), l2p_s1, l2_s0, l2_s1.  RUNDIR = the training run dir (ckpt/stepNNNNN.pt), ARM = the arm inside the checkpoint (s0 | s1).
      Card 4.3: navtest opens ONLY if SS_s0 is CV-eligible (a step > 0 chosen AND listed eligible): else rc 10 'NULL-CV' and this command read NOTHING but the cv_select files.
      Card 4.2 / R5: the comparator is fixed by L2p's OWN cv outcome: L2p_s0 NULL-CV => comp_0 = comp_1 = C1; else comp_k = L2p_sk at its chosen step (C1 if that step is 0).
      Card 5 (D_dev form): the NAVTEST form needs a VALID Level 2 navtest read (outcome != NULL-CV, stamp VALID); otherwise the POOL form applies and the Level 2 scorers are NOT put in the seam pass.
      A cv_select file whose text starts 'NOT TRAINED' (R7) marks that arm not trained.
      rc 0 ELIGIBLE | 10 NULL-CV | 12 inconsistent inputs (e.g. SS_s1 trained, comparator L2p, L2p_s1 absent: Q3 / Q8) | 2 usage
  ssp_nav_arms.py arms --banked-seam F --banked-props F --new-seam F --new-props F --dump F --gate gate.json --seams-dir D --out-dir D --report-src banked.report.json
                       [--l2-picks banked_L2_picks.npz] [--comp-same-device]
      CTRL-DET (bit equality with the banked C1 seam), the identity control, CTRL-SCORER-SET (the dump holds exactly the gate's scorers at the gate's steps), CTRL-COMP (navtest form only: the L2 scorers
      re-scored in this pass reproduce Level 2's banked picks: EXACT only on the same device that produced them, else pick agreement >= 99 %, MM resolution Q5), the arms' picks (float32 argmax of agg32 on the
      scorer logits, recomputed from the dump; a step-0 arm IS C1's banked pick), and the arm seams stage2_<label>.* (the form convert / pass-1 / stage2_sft consume) for every arm whose step > 0.
      DET / identity / count / scorer-set FAIL (rc 3) builds nothing: the stage FAILS = INVALID.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

RC_NULL_CV, RC_DET_FAIL, RC_INCONSISTENT = 10, 3, 12
LABELS = ("ss_s0", "ss_s1", "l2p_s0", "l2p_s1", "l2_s0", "l2_s1")
BUILT_SEAM_LABELS = ("ss_s0", "ss_s1", "l2p_s0", "l2p_s1")        # arms whose harness CSV the reader needs; l2_* are only checked (CTRL-COMP)
CTRL_COMP_AGREE = 0.99                                              # CTRL-REPRO's bar, MM resolution Q5 (cross-device recomputation)


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def _cv_or_none(path):
    """-> the cv_select dict, or None if the arm is NOT TRAINED (R7: absent file, or text starting 'NOT TRAINED')."""
    if not path or not Path(path).is_file():
        return None
    txt = Path(path).read_text(encoding="utf-8")
    if txt.lstrip().upper().startswith("NOT TRAINED"):
        return None
    return json.loads(txt)


def l2_read_state(l2_read) -> dict:
    """Card 4.2: is Level 2's navtest read VALID (D_dev takes its navtest form only then)?  NULL-CV, NOT RUN, INVALID or a missing file = not valid."""
    j = json.loads(Path(l2_read).read_text(encoding="utf-8")) if l2_read and Path(l2_read).is_file() else None
    if not j:
        return {"valid": False, "adopted": False, "outcome": None, "reason": "no Level 2 read file"}
    out, stamp = j.get("outcome"), str(j.get("run_stamp", j.get("status", "")))
    valid = bool(out not in (None, "NULL-CV", "NOT RUN", "INVALID") and stamp.startswith("VALID"))
    return {"valid": valid, "adopted": out == "ADOPT", "outcome": out, "stamp": stamp,
            "reason": "Level 2's read is a VALID navtest read" if valid else f"Level 2 read outcome {out!r} stamp {stamp!r}: no valid navtest read exists"}


def parse_arm(s: str):
    p = s.split(",")
    if len(p) != 4 or p[0] not in LABELS:
        raise SystemExit(f"REFUSED: --arm {s!r} is not LABEL,RUNDIR,ARM,CV_SELECT with LABEL in {LABELS}")
    return p[0], p[1], p[2], p[3]


def build_gate(arms: list, cv_ss_red=None, cv_l2p_red=None, l2_read=None) -> dict:
    """Pure: arms = [(label, rundir, arm, cv_path)].  -> the gate dict (no rc)."""
    info = {}
    for lb, rd, ar, cvp in arms:
        cv = _cv_or_none(cvp)
        if cv is None:
            info[lb] = {"trained": False, "cv_select": cvp}
            continue
        cs = NC.chosen_step(cv)
        info[lb] = {"trained": True, "rundir": rd, "arm": ar, "cv_select": cvp, **cs, "ctrl_cv": (cv.get("ctrl_cv") or {}).get("pass")}
    for need in ("ss_s0", "l2p_s0"):
        if not info.get(need, {}).get("trained"):
            raise ValueError(f"{need} has no usable cv_select (SS_s0 and L2p_s0 always train: card 3 / R7)")
    g = {"rule": "PREREG_SSPOOL 4.3: navtest is read only if SS_s0 is CV-eligible (a step > 0 chosen AND eligible); comparator by L2p's own CV outcome (4.2, R5)", "arms": info}
    ss0, l2p0 = info["ss_s0"], info["l2p_s0"]
    comp_is_l2p = bool(l2p0["step"] > 0 and l2p0["eligible"])
    g["comp_is_l2p"] = comp_is_l2p
    g["comp0"] = "l2p_s0" if comp_is_l2p else "c1"
    ss1, l2p1 = info.get("ss_s1", {"trained": False}), info.get("l2p_s1", {"trained": False})
    g["comp1"] = ("l2p_s1" if (l2p1.get("trained") and l2p1.get("step", 0) > 0 and l2p1.get("eligible")) else "c1") if comp_is_l2p else "c1"
    if comp_is_l2p and ss1.get("trained") and not l2p1.get("trained"):
        raise RuntimeError("inconsistent: SS_s1 is trained and the comparator is L2p, but L2p_s1 is NOT trained (Q3: L2p_s1 trains iff SS_s0 is eligible AND comp is L2p)")
    g["s1_trained"] = bool(ss1.get("trained"))
    g["f_terms"] = {"F_SS": g["s1_trained"], "F_L2": comp_is_l2p, "F_L2p": bool(comp_is_l2p and l2p1.get("trained")), "D_dev": comp_is_l2p}
    st = l2_read_state(l2_read)
    g["level2_read"] = st
    g["d_dev_form"] = ("navtest" if st["valid"] else "pool") if comp_is_l2p else "not needed (comp = C1: F = |PDMS(SS_s0) - PDMS(SS_s1)|)"
    # scorers the seam pass must hold (step > 0 only: a step-0 arm IS C1's own pick)
    need = ["ss_s0"] + (["ss_s1"] if ss1.get("trained") else [])
    if comp_is_l2p:
        need += ["l2p_s0"] + (["l2p_s1"] if l2p1.get("trained") else [])
    if g["d_dev_form"] == "navtest":
        need += [x for x in ("l2_s0", "l2_s1") if info.get(x, {}).get("trained")]
    g["scorers"] = {lb: {"ckpt": str(Path(info[lb]["rundir"]) / "ckpt" / f"step{info[lb]['step']:05d}.pt"), "arm": info[lb]["arm"], "step": info[lb]["step"]} for lb in need if info[lb]["step"] > 0}
    g["aliases_to_c1"] = sorted(lb for lb in need if info[lb]["step"] == 0)
    for nm, p in (("ss", cv_ss_red), ("l2p", cv_l2p_red)):
        if p:
            red = json.loads(Path(p).read_text(encoding="utf-8"))
            g["red_" + nm] = NC.ctrl(int(red["chosen_step"]) == 0, chosen_step=int(red["chosen_step"]), card=f"CTRL-RED: {nm.upper()}_red must choose step 0")
    g["ctrl_cv"] = {lb: v.get("ctrl_cv") for lb, v in info.items() if v.get("trained")}
    g["s0"] = {k: ss0[k] for k in ("step", "eligible", "eligible_steps")}          # the shape l2_nav_arms / the reader use
    g["verdict"] = "ELIGIBLE" if ss0["eligible"] else "NULL-CV"
    return g


def cmd_gate(a) -> int:
    try:
        g = build_gate([parse_arm(x) for x in a.arm], a.cv_ss_red, a.cv_l2p_red, a.l2_read)
    except RuntimeError as e:
        print("ZZSSNAV_GATE INCONSISTENT", e)
        return RC_INCONSISTENT
    except ValueError as e:
        print("ZZSSNAV_GATE REFUSED", e)
        return 2
    if g["verdict"] != "ELIGIBLE":                       # NULL-CV: the arms' scorer plan is moot; navtest is never opened
        g["scorers"], g["aliases_to_c1"] = {}, []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1), encoding="utf-8")
    print("ZZSSNAV_GATE", json.dumps({"verdict": g["verdict"], "ss_s0": g["s0"], "comp0": g["comp0"], "comp1": g["comp1"], "d_dev_form": g["d_dev_form"], "scorers": sorted(g["scorers"])}))
    return 0 if g["verdict"] == "ELIGIBLE" else RC_NULL_CV


def build_arm_files(banked_seam, banked_props, props20, k, name, arm_logits, seams_dir, report_src, meta) -> dict:
    """One arm's seam in ENS-consumable form.  poses = proposals[k] (bit-exact with the seam's executed plan: MEASURED on the banked C1 seam)."""
    n = len(k)
    ar = np.arange(n)
    seams_dir = Path(seams_dir)
    seams_dir.mkdir(parents=True, exist_ok=True)
    sp, pp, rp = seams_dir / f"stage2_{name}.npz", seams_dir / f"stage2_{name}.proposals.npz", seams_dir / f"stage2_{name}.report.json"
    for p in (sp, pp, rp):
        if p.exists():
            raise SystemExit(f"REFUSED: {p} exists (move it aside; an arm seam is never overwritten)")
    np.savez(sp, token=banked_seam["token"], fingerprint=banked_seam["fingerprint"], poses=banked_props["proposals"][ar, k].astype(np.float32), sampling=banked_seam["sampling"], arm=np.array(f"REFe_{name}"))
    prop_keys = {kk: banked_props[kk] for kk in ("token", "fingerprint", "proposals", "logits", "select", "rule", "repair_last_heading", "ckpt", "sampling")}
    np.savez(pp, **prop_keys, pick=np.asarray(k, np.int64), pick20=props20[ar, k].astype(np.float32), logits_arm=np.asarray(arm_logits, np.float32))
    rep = json.loads(Path(report_src).read_text(encoding="utf-8"))
    rep.update(arm=f"REFe_{name}", built_offline_from="SSPOOL navtest seam pass: C1's banked-identical set, pick = the scorer's argmax of agg32 (ssp_nav_arms.py)", proposal_dump=str(pp), misses=0, rows=n, tokens_asked=n, **meta)
    rp.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return {"seam": str(sp), "proposals": str(pp), "report": str(rp), "seam_sha256": NC.sha256_file(sp), "proposals_sha256": NC.sha256_file(pp)}


def ctrl_scorer_set(dump_labels: set, dump_meta: dict, gate: dict) -> dict:
    """The dump holds exactly the gate's scorers, each at the gate's step (a seam pass launched with another arm / another step would mis-attribute every number)."""
    want = gate["scorers"]
    got_meta = (dump_meta.get("scorers") or {})
    bad = []
    if set(want) != set(dump_labels):
        bad.append(f"labels: gate {sorted(want)} != dump {sorted(dump_labels)}")
    for lb, w in want.items():
        g_ = got_meta.get(lb)
        if not g_ or int(g_.get("step", -1)) != int(w["step"]) or str(g_.get("arm")) != str(w["arm"]):
            bad.append(f"{lb}: gate (arm {w['arm']}, step {w['step']}) != dump {g_ and (g_.get('arm'), g_.get('step'))}")
    return NC.ctrl(not bad, reasons=bad)


def ctrl_comp(gate: dict, l2_picks, picks: dict, same_device: bool) -> dict:
    """Card 6 CTRL-COMP (navtest form only): the L2_s0 / L2_s1 full-pool scorers re-scored in THIS pass reproduce Level 2's banked navtest picks.  Same device: EXACT on every token.  Another device:
    pick agreement >= 99 % (CTRL-REPRO's bar, MM resolution Q5), never exactness."""
    if gate.get("d_dev_form") != "navtest":
        return {"pass": None, "applicable": False, "status": "NOT-APPLICABLE",
                "reason": "D_dev takes its POOL form (no valid Level 2 navtest read exists): the L2 scorers are not in the seam pass and there are no banked L2 navtest picks to reproduce"}
    if l2_picks is None:
        return NC.ctrl(None, applicable=True, reason="navtest form needs --l2-picks (Level 2's banked picks.npz)")
    out, ok = {}, True
    for lb in ("l2_s0", "l2_s1"):
        if lb not in gate["arms"] or not gate["arms"][lb].get("trained"):
            continue
        key = "k_" + lb.split("_")[1]
        mine = picks.get("k_" + lb)
        if mine is None:
            mine = picks["k_c1_banked"]                      # a step-0 Level 2 arm IS C1
        banked = np.asarray(l2_picks[key], np.int64)
        eq = bool(mine.shape == banked.shape and np.array_equal(mine, banked))
        agree = float((mine == banked).mean()) if mine.shape == banked.shape else 0.0
        passed = eq if same_device else bool(agree >= CTRL_COMP_AGREE)
        ok &= passed
        out[lb] = {"exact": eq, "agreement": agree, "pass": passed}
    return NC.ctrl(bool(ok and out), applicable=True, same_device=bool(same_device), bar=("exact on every token" if same_device else f"pick agreement >= {CTRL_COMP_AGREE}"), per_arm=out)


def cmd_arms(a) -> int:
    gate = json.loads(Path(a.gate).read_text(encoding="utf-8"))
    if gate.get("verdict") != "ELIGIBLE":                    # checked BEFORE any seam / dump is opened
        print("ZZSSNAV_ARMS REFUSED: the gate is not ELIGIBLE (navtest is never opened under NULL-CV)")
        return 2
    bs, bp, ns, npz, dump = _z(a.banked_seam), _z(a.banked_props), _z(a.new_seam), _z(a.new_props), _z(a.dump)
    labels = sorted(gate["scorers"])
    out = {"card": "PREREG_SSPOOL.md 4.3 / 6 (CTRL-DET, identity, scorer set, CTRL-COMP)", "labels": labels, "aliases_to_c1": gate["aliases_to_c1"]}
    det = NC.ctrl_det(bs, bp, ns, npz, dump)
    out["CTRL-DET"] = det
    ident = NC.identity_control(bp["pick"], bp["logits"], dump["logits_id"])
    out["CTRL-IDENTITY"] = ident
    n = len(bp["pick"])
    out["CTRL-N"] = NC.ctrl(bool(n == a.expect_n), n=int(n), expected=int(a.expect_n))
    meta = json.loads(str(dump["meta"]))
    dump_labels = {k[len("logits_"):] for k in dump if k.startswith("logits_") and k != "logits_id"}
    out["CTRL-SCORER-SET"] = ctrl_scorer_set(dump_labels, meta, gate)
    picks = {"token": bs["token"], "k_c1_banked": np.asarray(bp["pick"], np.int64), "k_id": NC.picks_from_logits(dump["logits_id"])}
    rec = {}
    for lb in sorted(dump_labels):
        k = NC.picks_from_logits(dump["logits_" + lb])
        picks["k_" + lb] = k
        rec[lb] = {"dump_k_equals_recomputed": bool(np.array_equal(k, dump["k_" + lb])), "n_switch_vs_c1": int((k != bp["pick"]).sum()), "switch_rate": float((k != bp["pick"]).mean())}
    for lb in gate["aliases_to_c1"]:                        # a step-0 arm IS C1's banked pick
        picks["k_" + lb] = picks["k_c1_banked"].copy()
    out["picks"] = rec
    out["CTRL-PICK-RECOMPUTE"] = NC.ctrl(all(v["dump_k_equals_recomputed"] for v in rec.values()), per_arm=rec, note="the pick recomputed from the stored float32 logits (safehead_data.select) equals the pick the launcher took in-process")
    out["dump_meta"] = meta
    l2p = _z(a.l2_picks) if a.l2_picks else None
    out["CTRL-COMP"] = ctrl_comp(gate, l2p, picks, a.comp_same_device)
    out["dump_meta"] = meta
    ok = det["pass"] and ident["pass"] and out["CTRL-N"]["pass"] and out["CTRL-SCORER-SET"]["pass"] and out["CTRL-COMP"]["pass"] is not False
    out["stage"] = "PASS" if ok else "FAIL"
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if not ok:
        (od / "ctrl_det.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("ZZSSNAV_ARMS FAIL", json.dumps({"det": det["status"], "identity": ident["status"], "n": out["CTRL-N"]["status"], "scorer_set": out["CTRL-SCORER-SET"]["status"], "comp": out["CTRL-COMP"].get("status")}))
        return RC_DET_FAIL
    np.savez(od / "picks.npz", **picks)
    built = {}
    for lb in BUILT_SEAM_LABELS:
        if lb in gate["scorers"]:
            built[lb] = build_arm_files(bs, bp, dump["props20"], picks["k_" + lb], lb, dump["logits_" + lb], a.seams_dir, a.report_src, {"scorer": meta.get("scorers", {}).get(lb)})
    out["built"] = built
    (od / "ctrl_det.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("ZZSSNAV_ARMS PASS", json.dumps({"det": det["status"], "identity": ident["status"], "switch": {k: v["n_switch_vs_c1"] for k, v in rec.items()}, "built": sorted(built)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--arm", action="append", required=True)
    g.add_argument("--cv-ss-red", default=None)
    g.add_argument("--cv-l2p-red", default=None)
    g.add_argument("--l2-read", default=None)
    g.add_argument("--out", required=True)
    r = sub.add_parser("arms")
    for k in ("--banked-seam", "--banked-props", "--new-seam", "--new-props", "--dump", "--gate", "--seams-dir", "--out-dir", "--report-src"):
        r.add_argument(k, required=True)
    r.add_argument("--expect-n", type=int, default=NC.EXPECTED_TOKENS)
    r.add_argument("--l2-picks", default=None)
    r.add_argument("--comp-same-device", action="store_true")
    a = ap.parse_args(argv)
    return cmd_gate(a) if a.cmd == "gate" else cmd_arms(a)


if __name__ == "__main__":
    sys.exit(main())
