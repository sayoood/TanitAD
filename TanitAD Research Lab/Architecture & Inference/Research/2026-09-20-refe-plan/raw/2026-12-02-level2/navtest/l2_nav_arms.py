#!/usr/bin/env python3
"""LEVEL 2 navtest: the cv gate, and the controls + arm-seam builder after the seam pass.  CPU, numpy.

  l2_nav_arms.py gate --cv-s0 F --cv-s1 F [--cv-red F] --out gate.json
      the card's 4.1 outcome: L2_s0 CV-eligible (a step > 0 chosen and eligible) -> rc 0 'ELIGIBLE'; else rc 10 'NULL-CV' (the arm IS C1).  Reads the three cv_select files ONLY: it never opens a navtest path.
  l2_nav_arms.py arms --banked-seam F --banked-props F --new-seam F --new-props F --dump F --labels s0,s1 --names l2_s0,l2_s1 --seams-dir D --out-dir D --report-src banked.report.json
      CTRL-DET (bit equality with the banked C1 seam), the identity control, the arms' picks (float32 argmax of agg32 on the scorers' logits, recomputed from the dump), and the arms' seams in the form
      the ENS convert / pass-1 / harness path consumes: stage2_<name>.npz (poses = proposals[k], the executed plan), stage2_<name>.proposals.npz (pick = k, pick20 = props20[k]), stage2_<name>.report.json.
      DET FAIL (rc 3) builds nothing: the stage FAILS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

RC_NULL_CV, RC_DET_FAIL = 10, 3


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cmd_gate(a) -> int:
    cv0 = json.loads(Path(a.cv_s0).read_text(encoding="utf-8"))
    cv1 = json.loads(Path(a.cv_s1).read_text(encoding="utf-8"))
    g = {"s0": NC.chosen_step(cv0), "s1": NC.chosen_step(cv1), "rule": "PREREG_LEVEL2 4.2: navtest is read only if L2_s0 is CV-eligible (a step > 0 chosen AND eligible)"}
    if a.cv_red:
        red = json.loads(Path(a.cv_red).read_text(encoding="utf-8"))
        g["red"] = NC.ctrl(int(red["chosen_step"]) == 0, chosen_step=int(red["chosen_step"]), card="CTRL-RED: L2_red must choose step 0")
    g["ctrl_cv"] = {"s0": cv0.get("ctrl_cv", {}).get("pass"), "s1": cv1.get("ctrl_cv", {}).get("pass")}
    g["verdict"] = "ELIGIBLE" if g["s0"]["eligible"] else "NULL-CV"
    Path(a.out).write_text(json.dumps(g, indent=1), encoding="utf-8")
    print("ZZL2NAV_GATE", json.dumps({"verdict": g["verdict"], "s0": g["s0"], "s1": g["s1"]}))
    return 0 if g["s0"]["eligible"] else RC_NULL_CV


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
    rep.update(arm=f"REFe_{name}", built_offline_from="l2 navtest seam pass: C1's banked-identical set, pick = the Level 2 scorer's argmax of agg32 (l2_nav_arms.py)", proposal_dump=str(pp), misses=0, rows=n, tokens_asked=n, **meta)
    rp.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return {"seam": str(sp), "proposals": str(pp), "report": str(rp), "seam_sha256": NC.sha256_file(sp), "proposals_sha256": NC.sha256_file(pp)}


def cmd_arms(a) -> int:
    bs, bp, ns, npz, dump = _z(a.banked_seam), _z(a.banked_props), _z(a.new_seam), _z(a.new_props), _z(a.dump)
    labels, names = a.labels.split(","), a.names.split(",")
    out = {"card": "PREREG_LEVEL2.md 4.2 / 6 (CTRL-DET, identity)", "labels": labels}
    det = NC.ctrl_det(bs, bp, ns, npz, dump)
    out["CTRL-DET"] = det
    ident = NC.identity_control(bp["pick"], bp["logits"], dump["logits_id"])
    out["CTRL-IDENTITY"] = ident
    n = len(bp["pick"])
    out["CTRL-N"] = NC.ctrl(bool(n == a.expect_n), n=int(n), expected=int(a.expect_n))
    picks = {"token": bs["token"], "k_c1_banked": np.asarray(bp["pick"], np.int64), "k_id": NC.picks_from_logits(dump["logits_id"])}
    rec = {}
    for lb in labels:
        k = NC.picks_from_logits(dump["logits_" + lb])
        picks["k_" + lb] = k
        rec[lb] = {"dump_k_equals_recomputed": bool(np.array_equal(k, dump["k_" + lb])), "n_switch_vs_c1": int((k != bp["pick"]).sum()), "switch_rate": float((k != bp["pick"]).mean())}
    out["picks"] = rec
    out["CTRL-PICK-RECOMPUTE"] = NC.ctrl(all(v["dump_k_equals_recomputed"] for v in rec.values()), per_arm=rec, note="the pick recomputed from the stored float32 logits (safehead_data.select) equals the pick the launcher took in-process")
    out["dump_meta"] = json.loads(str(dump["meta"]))
    ok = det["pass"] and ident["pass"] and out["CTRL-N"]["pass"]
    out["stage"] = "PASS" if ok else "FAIL"
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if not ok:
        (od / "ctrl_det.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("ZZL2NAV_ARMS FAIL", json.dumps({"det": det["status"], "identity": ident["status"], "n": out["CTRL-N"]["status"]}))
        return RC_DET_FAIL
    np.savez(od / "picks.npz", **picks)
    built = {}
    for lb, nm in zip(labels, names):
        built[lb] = build_arm_files(bs, bp, dump["props20"], picks["k_" + lb], nm, dump["logits_" + lb], a.seams_dir, a.report_src, {"scorer": out["dump_meta"].get("scorers", {}).get(lb)})
    out["built"] = built
    (od / "ctrl_det.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("ZZL2NAV_ARMS PASS", json.dumps({"det": det["status"], "identity": ident["status"], "switch": {k: v["n_switch_vs_c1"] for k, v in rec.items()}}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--cv-s0", required=True)
    g.add_argument("--cv-s1", required=True)
    g.add_argument("--cv-red", default=None)
    g.add_argument("--out", required=True)
    r = sub.add_parser("arms")
    for k in ("--banked-seam", "--banked-props", "--new-seam", "--new-props", "--dump", "--labels", "--names", "--seams-dir", "--out-dir", "--report-src"):
        r.add_argument(k, required=True)
    r.add_argument("--expect-n", type=int, default=NC.EXPECTED_TOKENS)
    a = ap.parse_args(argv)
    return cmd_gate(a) if a.cmd == "gate" else cmd_arms(a)


if __name__ == "__main__":
    sys.exit(main())
