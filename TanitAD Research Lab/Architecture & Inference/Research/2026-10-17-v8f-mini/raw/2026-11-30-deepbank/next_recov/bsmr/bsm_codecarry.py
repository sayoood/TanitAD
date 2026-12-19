"""bsm_codecarry.py read -- SECONDARY 2 of PREREG_L2_BSM: g_head per BSM arm = the OWN condition's g of next_recov/codecarry/codecarry.py + codecarry_read.py run on the BSM aged argv.
A THIN WRAPPER: both codecarry files are used READ-ONLY and unchanged (codecarry_read.read_arm and name_of are imported from their file; nothing is written under codecarry/).
Inputs (written by run_bsm_read.py step 7a): codecarry_out/BSM_sK_code.npz (codecarry.py: OWN, OWN2, GT*, SHUF, LABELS rows per aged window) and codecarry_out/KEY_BSM_sK_key.npz (the key replay, offset_replay_resume.py --key: the
banked dv_hat rows that codecarry_read's control C0 compares the OWN condition with).  Output: RESULT_CODECARRY_BSM.json, the same layout as codecarry/RESULT_CODECARRY_BS.json (arms.BSM_sK.conditions.OWN.g).
`name_beside` is codecarry_read's CODE-* name for the pair, reported beside and never used by the BSM read.
usage: python -I bsm_codecarry.py read"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BSM_NR") or os.path.dirname(HERE)).replace("\\", "/")
CC = NR + "/codecarry"
OUT = HERE + "/codecarry_out"
RESULT = HERE + "/RESULT_CODECARRY_BSM.json"
ARMS = ("BSM_s0", "BSM_s1")
sys.dont_write_bytecode = True


def load_codecarry_read(cc_dir=None):
    """codecarry_read.py imported from its own file (its __main__ block does not run on import)"""
    spec = importlib.util.spec_from_file_location("codecarry_read_ro", (cc_dir or CC) + "/codecarry_read.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(out_dir=None, arms=ARMS, cc_dir=None, result=None, cr=None):
    """codecarry_read's per-arm statistics and controls on the BSM files; writes RESULT_CODECARRY_BSM.json.  -> the result dict"""
    out_dir, cc_dir, result = out_dir or OUT, cc_dir or CC, result or RESULT
    cr = cr or load_codecarry_read(cc_dir)
    sha = hashlib.sha256(open(cc_dir + "/PREREG_CODECARRY.md", "rb").read()).hexdigest()
    res = {"prereg_sha256": sha, "arms": {}, "controls": {"P0": sha == open(cc_dir + "/PREREG_CODECARRY.sha256", encoding="utf-8").read().split()[0]}}
    for a in arms:
        res["arms"][a], res["controls"][a] = cr.read_arm(np.load(f"{out_dir}/{a}_code.npz"), np.load(f"{out_dir}/KEY_{a}_key.npz"))
    ok = bool(res["controls"]["P0"] and all(res["controls"][a][c] for a in arms for c in ("C0", "C1", "C2", "C3")))
    res["controls_all_pass"] = ok
    res["controls_own_pass"] = bool(res["controls"]["P0"] and all(res["controls"][a][c] for a in arms for c in ("C0", "C1", "C2")))
    res["name_beside"] = cr.name_of([res["arms"][a] for a in arms], ok)
    res["tier"] = "T1-kin aged P30 replay, first scored call; conditions other than OWN hand the model a label and are T0 diagnostics, never driving performance; episode-cluster bootstrap, B 2000, rng 0 (episode question only)"
    res["evidence_class"] = "MEASURED, bsm_codecarry.py (codecarry_read.py's read_arm, unchanged)"
    json.dump(res, open(result, "w", newline="\n", encoding="utf-8"), indent=1)
    return res


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] != ["read"]:
        print(__doc__)
        return 2
    res = read()
    print(json.dumps({"controls_own_pass": res["controls_own_pass"], "controls_all_pass": res["controls_all_pass"], "name_beside": res["name_beside"], "g_OWN": {x: res["arms"][x]["conditions"]["OWN"]["g"] for x in res["arms"]}}))
    return 0 if res["controls_own_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
