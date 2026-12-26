#!/usr/bin/env python3
"""L3-SH fit (PREREG_L3SH_L2.md sec 3).  Level 2's OOF table only; no navtest file is opened.  RUN ONLY after the card is FROZEN and Level 2 is ADOPTed on its own navtest read.

    l3sh_fit.py --index <index_l2.csv> --oof-dir <dir with oof_<arm>_step*.npy> --arm s0 --step <ADOPTED step> --cv-select <cv_select_s0.json> \
                --l2-read <read_L2.json> --out-dir <new dir>

Refuses (rc 2): Level 2's read outcome is not ADOPT (the trigger), the step is not Level 2's chosen+eligible step, the OOF was written for another pool, a frozen EP-GEOM file differs.
Writes L3SH_FIT.json, and (PASS-CV only) FROZEN_PARAMS_L3SH.json + .sha256.  rc 0 on PASS-CV, 4 on NULL-CV / NULL-NESTED (a valid outcome), 3 on a control FAIL.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3sh_lib as LIB  # noqa: E402


def trigger(l2_read_json) -> dict:
    """CTRL-TRIG: Level 2's navtest read outcome (first token of `outcome`) is ADOPT, stamp VALID, and its recorded decision arm is s0."""
    j = json.load(open(l2_read_json, encoding="utf-8"))
    out = str(j.get("outcome", "")).split(" ")[0]
    stamp = str(j.get("run_stamp", ""))
    return {"pass": bool(out == "ADOPT" and stamp.startswith("VALID")), "outcome": j.get("outcome"), "run_stamp": stamp, "read_sha256": LIB.sha256_file(l2_read_json)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True)
    ap.add_argument("--oof-dir", required=True)
    ap.add_argument("--arm", default="s0", choices=("s0",))
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--cv-select", required=True)
    ap.add_argument("--l2-read", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    trg = trigger(a.l2_read)
    if not trg["pass"]:
        print(f"REFUSE: Level 2 is not ADOPT-VALID ({trg['outcome']!r}, {trg['run_stamp']!r}); L3-SH does not run")
        return 2
    if not LIB.ctrl_code()["pass"]:
        print("REFUSE: a frozen EP-GEOM file differs from its recorded sha256")
        return 2
    if os.path.exists(os.path.join(a.out_dir, "L3SH_FIT.json")):
        print("REFUSE: L3SH_FIT.json exists (a fit is never overwritten; move it aside)")
        return 2
    inp = LIB.load_level2(a.index, a.oof_dir, a.arm, a.step, a.cv_select)
    rep = LIB.run_fit(inp)
    rep["trigger"] = trg
    rep["fitted_at_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    c = rep["controls"]
    valid = bool(c["CTRL-ID"] and c["CTRL-KNOWN"] and c["CTRL-SAFEQ"] and c["CTRL-RED"] and c["CTRL-SHUF"] and c["CTRL-CODE"])
    rep["controls_all_pass"] = valid
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out_dir, "L3SH_FIT.json"), "w"), indent=1, default=float)
    if rep["outcome"] == "PASS-CV" and valid:
        fz = LIB.frozen_params(rep, LIB.sha256_file(a.index), {"fitted_at_utc": rep["fitted_at_utc"], "l2_trigger": trg})
        p = os.path.join(a.out_dir, "FROZEN_PARAMS_L3SH.json")
        json.dump(fz, open(p, "w"), indent=1)
        open(os.path.join(a.out_dir, "FROZEN_PARAMS_L3SH.sha256"), "w").write(LIB.sha256_file(p) + " *FROZEN_PARAMS_L3SH.json\n")
    print(json.dumps({"outcome": rep["outcome"], "chosen": rep["chosen"], "nested": rep["nested"] and {k: rep["nested"][k] for k in ("gain", "guard_ok", "pass")}, "controls": c}, indent=1, default=float))
    return 3 if not valid else (0 if rep["outcome"] == "PASS-CV" else 4)


if __name__ == "__main__":
    raise SystemExit(main())
