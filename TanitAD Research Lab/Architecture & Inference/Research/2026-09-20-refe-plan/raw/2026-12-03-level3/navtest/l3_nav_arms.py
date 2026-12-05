#!/usr/bin/env python3
"""LEVEL 3 navtest: the cv gate, and the controls + arm-seam builder after the seam pass.  CPU, numpy.  Adapted from level2/navtest/l2_nav_arms.py (copied; level2/ untouched).

  l3_nav_arms.py gate --cv-s0 F [--cv-s1 F] [--cv-red F] --out gate.json
      the card's 4.1 outcome: L3_s0 CV-eligible (a step > 0 chosen and eligible) -> rc 0 'ELIGIBLE'; else rc 10 'NULL-CV' (the arm IS C1).  Reads the cv_select_l3_* files ONLY: it never opens a navtest path.
      s1 'NOT TRAINED (Amendment 1 sec 3)' is legal: gate.s1.not_trained = true (F, P2, R are then PENDING in the reader, never a pass).
  l3_nav_arms.py arms --banked-seam F --banked-props F --new-seam F --new-props F --dump F --labels s0,s1 --names l3_s0,l3_s1 --seams-dir D --out-dir D --report-src banked.report.json [--device devbox|pod]
      devbox (default): CTRL-DET (bit equality with the banked C1 seam) + CTRL-ID (C1's own trunk+scorer reproduce the banked pick on EVERY token) bind.  pod: CTRL-ID-X binds
      (>= 99.5 % reproduced, every miss a banked top-2 agg32 margin <= 1e-3); CTRL-DET is then descriptive.  Both: CTRL-PATH (L3 bind/trunk path with C1's own adapters == C1's captured context and pick,
      on the sampled tokens), CTRL-SWAP-FROZEN (C1 trunk state sha256 unchanged in every chunk), CTRL-N, CTRL-PICK-RECOMPUTE.  Writes <out-dir>/ctrl_det_<labels>.json, picks_<labels>.npz and the arm seams
      stage2_<name>.npz / .proposals.npz / .report.json in the form the ENS convert / pass-1 / harness path consumes (poses = proposals[k]).  A binding FAIL (rc 3) builds nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l3_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

RC_NULL_CV, RC_DET_FAIL = 10, 3


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def cmd_gate(a) -> int:
    cv0 = json.loads(Path(a.cv_s0).read_text(encoding="utf-8"))
    g = {"s0": NC.chosen_step(cv0), "rule": "PREREG_LEVEL3 4.2: navtest is read only if L3_s0 is CV-eligible (a step > 0 chosen AND eligible)"}
    g["s1"] = NC.chosen_step(json.loads(Path(a.cv_s1).read_text(encoding="utf-8"))) if (a.cv_s1 and Path(a.cv_s1).is_file()) else {"step": None, "eligible": False, "eligible_steps": [], "not_trained": True}
    if a.cv_red:
        red = json.loads(Path(a.cv_red).read_text(encoding="utf-8"))
        g["red"] = NC.ctrl(int(red["chosen_step"]) == 0, chosen_step=int(red["chosen_step"]), card="CTRL-RED: L3_red must choose step 0")
    g["ctrl_cv"] = {"s0": cv0.get("ctrl_cv", {}).get("pass")}
    g["verdict"] = "ELIGIBLE" if g["s0"]["eligible"] else "NULL-CV"
    Path(a.out).write_text(json.dumps(g, indent=1), encoding="utf-8")
    print("ZZL3NAV_GATE", json.dumps({"verdict": g["verdict"], "s0": g["s0"], "s1": g["s1"]}))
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
    rep.update(arm=f"REFe_{name}", built_offline_from="l3 navtest seam pass: C1's banked-identical set, pick = the Level 3 model's (its own LoRA trunk + scorer) argmax of agg32 (l3_nav_arms.py)", proposal_dump=str(pp), misses=0, rows=n, tokens_asked=n, **meta)
    rp.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return {"seam": str(sp), "proposals": str(pp), "report": str(rp), "seam_sha256": NC.sha256_file(sp), "proposals_sha256": NC.sha256_file(pp)}


def cmd_arms(a) -> int:
    bs, bp, ns, npz, dump = _z(a.banked_seam), _z(a.banked_props), _z(a.new_seam), _z(a.new_props), _z(a.dump)
    labels, names = a.labels.split(","), a.names.split(",")
    out = {"card": "PREREG_LEVEL3.md 4.2 / 6 (CTRL-DET, identity)", "labels": labels}
    det = NC.ctrl_det(bs, bp, ns, npz, dump)
    out["CTRL-DET"] = det
    if a.device == "devbox":
        ident = NC.identity_control(bp["pick"], bp["logits"], dump["logits_id"])
        out["CTRL-ID"] = ident
        binding = [det["pass"], ident["pass"]]
    else:
        ident = NC.ctrl_id_x(bp["pick"], bp["logits"], dump["logits_id"])
        out["CTRL-ID-X"] = ident
        det = dict(det, binding_here=False)
        binding = [ident["pass"]]
    out["device"] = a.device
    out["CTRL-IDENTITY"] = ident                                           # the reader's key: whichever identity control binds on this device
    meta = json.loads(str(dump["meta"]))
    pc = meta.get("path_check") or {}
    out["CTRL-PATH"] = NC.ctrl(bool(pc.get("n", 0) > 0 and pc.get("all_pick_equal") is True), **pc, note="C1's OWN adapters through the L3 bind -> trunk_ctx -> unbind path must give C1's captured context / pick on the sampled tokens (n >= 1)")
    out["CTRL-SWAP-FROZEN"] = NC.ctrl(bool(meta.get("trunk_unchanged_every_chunk", meta.get("trunk_state_sha256_before") == meta.get("trunk_state_sha256_after") and meta.get("trunk_state_sha256_before") is not None)),
                                      before=meta.get("trunk_state_sha256_before"), after=meta.get("trunk_state_sha256_after"), note="C1 trunk state sha256 equal before and after the adapter swaps (every chunk)")
    binding += [out["CTRL-PATH"]["pass"], out["CTRL-SWAP-FROZEN"]["pass"]]
    n = len(bp["pick"])
    out["CTRL-N"] = NC.ctrl(bool(n == a.expect_n), n=int(n), expected=int(a.expect_n))
    binding.append(out["CTRL-N"]["pass"])
    picks = {"token": bs["token"], "k_c1_banked": np.asarray(bp["pick"], np.int64), "k_id": NC.picks_from_logits(dump["logits_id"])}
    rec = {}
    for lb in labels:
        k = NC.picks_from_logits(dump["logits_" + lb])
        picks["k_" + lb] = k
        rec[lb] = {"dump_k_equals_recomputed": bool(np.array_equal(k, dump["k_" + lb])), "n_switch_vs_c1": int((k != bp["pick"]).sum()), "switch_rate": float((k != bp["pick"]).mean())}
    out["picks"] = rec
    out["CTRL-PICK-RECOMPUTE"] = NC.ctrl(all(v["dump_k_equals_recomputed"] for v in rec.values()), per_arm=rec, note="the pick recomputed from the stored float32 logits (safehead_data.select) equals the pick the launcher took in-process")
    out["dump_meta"] = json.loads(str(dump["meta"]))
    ok = all(binding)
    out["stage"] = "PASS" if ok else "FAIL"
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    if not ok:
        (od / f"ctrl_det_{a.labels.replace(',', '_')}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        print("ZZL3NAV_ARMS FAIL", json.dumps({k: out[k]["status"] for k in out if k.startswith("CTRL-") and isinstance(out[k], dict) and "status" in out[k]}))
        return RC_DET_FAIL
    np.savez(od / f"picks_{a.labels.replace(',', '_')}.npz", **picks)
    built = {}
    for lb, nm in zip(labels, names):
        built[lb] = build_arm_files(bs, bp, dump["props20"], picks["k_" + lb], nm, dump["logits_" + lb], a.seams_dir, a.report_src, {"model": out["dump_meta"].get("models", {}).get(lb)})
    out["built"] = built
    (od / f"ctrl_det_{a.labels.replace(',', '_')}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("ZZL3NAV_ARMS PASS", json.dumps({"device": a.device, "det": det["status"], "identity": ident["status"], "switch": {k: v["n_switch_vs_c1"] for k, v in rec.items()}}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--cv-s0", required=True)
    g.add_argument("--cv-s1", default=None)
    g.add_argument("--cv-red", default=None)
    g.add_argument("--out", required=True)
    r = sub.add_parser("arms")
    for k in ("--banked-seam", "--banked-props", "--new-seam", "--new-props", "--dump", "--labels", "--names", "--seams-dir", "--out-dir", "--report-src"):
        r.add_argument(k, required=True)
    r.add_argument("--expect-n", type=int, default=NC.EXPECTED_TOKENS)
    r.add_argument("--device", choices=("devbox", "pod"), default="devbox")
    a = ap.parse_args(argv)
    return cmd_gate(a) if a.cmd == "gate" else cmd_arms(a)


if __name__ == "__main__":
    sys.exit(main())
