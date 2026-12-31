#!/usr/bin/env python3
"""bsm_chk.py -- l3_chk.py / db_chk.py for the along-head arms (BSM_s0, BSM_s1): `prep | mint | run ARM`.
Port of kit11/bhd_chk.py with: the CHECKER (kit14/dscale10k_check_bsm.py, patch_checker_bsm.py), the EVIDENCE (kit14/bsm_evidence.py: hyg / reach / clock INHERITED from the UE stage-A evidence;
G-EVAL, G-CKPT, G-SUITE = kit14's records ON tree_bsm (records/geval_bsm.json, gckpt_bsm.json, gsuite_bsm.json), read in place, refused unless each names the disk tree's manifest) and the arms of bsm_argv.
The pair of BSM_sK for the checker is T9_sK (its argv of record: <root>/runs/T9_sK/argv.json; the two differ in --out and the four appended flags); bsm_argv.verify_one separately pins BSM_sK to BS_sK + the code flag. The token is minted into <root>/runs/BSM_sK/gate/gate_gatetok.json.
`run` REFUSES (rc 2, nothing started) without a token that binds this exact argv, commit string, data (incl. the label cache), tree, trainer, checker, template and pair.
usage: bsm_chk.py prep ARM | mint ARM | run ARM   [--root C:/Users/Admin/lever3] [--selfcheck PATH] [--dry-gate-dir DIR] [--no-merge-record]"""
import argparse, glob, json, os, subprocess, sys

sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
sys.path.insert(0, KIT14)
import db_argv as DBA  # noqa: E402  (also puts lever 3's kit on sys.path)
import l3_chk as L  # noqa: E402
import bsm_argv as TA  # noqa: E402

PY = L.PY
KIT = L.KIT                                                   # lever 3's kit (read only): templates, records, rh_evidence inputs
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
CHECKER = KIT14 + "/dscale10k_check_bsm.py"
COMMIT = "TREE_BSM@bf35fe0f+along_sup_code_own"   # not a git commit: tree_bsm = tree_bs + the patched trainer (pure insertions) + test_v8f_along_sup_code.py; its manifest sha256 (records/TREE_OK_BSM.json) is bound beside it
ARMS = TA.ARMS


def pair_of(arm):
    return TA.t9_of(arm)


def prep(arm, root):
    seed = arm.split("_s")[1]
    GD = f"{root}/runs/{arm}/gate"
    os.makedirs(GD, exist_ok=True)
    json.dump({"argv": L.mapped_base(root)}, open(f"{GD}/base_B_s0.B.mapped.json", "w"), indent=1)
    json.dump({"argv": L.mapped_u_template(seed, root)}, open(f"{GD}/tmpl_U_s{seed}.B.mapped.json", "w"), indent=1)
    return subprocess.run([PY, "-I", KIT14 + "/bsm_evidence.py", "--arm", arm, "--tree", TREE, "--ue-evidence", f"{L.REC}/dscale10k/gate/evidence_UE_s{seed}.json", "--out", f"{GD}/evidence_{arm}.json"]).returncode


def files(arm, root, selfcheck=None, merge_record=True):
    seed = arm.split("_s")[1]
    D = f"{root}/runs/{arm}"
    GD = f"{D}/gate"
    return ["--evidence", f"{GD}/evidence_{arm}.json", "--dry", f"{L.REC}/dscale10k/dry/UE_s{seed}.A.dry.json", "--selfcheck", selfcheck or f"{D}/selfcheck/selfcheck.json"] + (
        ["--merge-record", f"{root}/merged/merge_record.json"] if merge_record else []) + [
        "--union-release", f"{root}/merged/v9_labels_union.npz", "--tenk-v9", L.TENK_V9, "--template", f"{GD}/tmpl_U_s{seed}.B.mapped.json",
        "--pair-argv", f"{root}/runs/{pair_of(arm)}/argv.json", "--readout-token", "causal_g1x"]


def common(arm, root, gate_dir):
    return ["--arm", arm, "--stage", "B", "--argv", f"{root}/runs/{arm}/argv.json", "--root", TREE, "--commit", COMMIT, "--gate-dir", gate_dir, "--py", PY, "--gpu", "0"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "mint", "run"])
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("--root", default=os.environ.get("L3_ROOT", "C:/Users/Admin/lever3"))
    ap.add_argument("--selfcheck", default=None)
    ap.add_argument("--dry-gate-dir", default=None)
    ap.add_argument("--no-merge-record", action="store_true", help="dry mint only: skip C-MERGE (its rebuild of the 2 GB v9 union needs a few GB of free commit)")
    ap.add_argument("--corpus-join", default=L.CORPUS_JOIN)
    ap.add_argument("--eval-ids", default=L.EVAL_IDS)
    a = ap.parse_args(argv)
    root, arm = a.root.replace("\\", "/"), a.arm
    D = f"{root}/runs/{arm}"
    gd = f"{D}/gate"
    if a.dry_gate_dir:
        if a.cmd != "mint" or "/dry_" not in a.dry_gate_dir.replace("\\", "/"):
            print("REFUSED: --dry-gate-dir is mint only and must contain /dry_")
            return 2
        gd = a.dry_gate_dir.replace("\\", "/")
    if a.cmd == "prep":
        return prep(arm, root)
    if a.cmd == "run" and a.selfcheck:
        print("REFUSED: --selfcheck is a dry-mint option; `run` binds the arm's own selfcheck")
        return 2
    os.makedirs(gd, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=";".join([f"{TREE}/stack", f"{TREE}/stack/scripts", TREE, KIT]), PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1",
               DS10K_TMP=os.environ.get("DS10K_TMP", "F:/TanitAD-scratch/rollhist/deepbank/kit2/tmp_cmerge"))
    if a.cmd == "mint":
        os.makedirs(env["DS10K_TMP"], exist_ok=True)
        rc = prep(arm, root)
        if rc:
            print("REFUSED: evidence:", rc)
            return 1
        dig = sorted(glob.glob(f"{TREE}/stack/tanitad/data/*_clip_digests.json"))
        cmd = [PY, CHECKER, "mint"] + common(arm, root, gd) + ["--base-argv", f"{D}/gate/base_B_s0.B.mapped.json"] + files(arm, root, a.selfcheck, not a.no_merge_record) + [
            "--corpus-join", a.corpus_join, "--union-join", f"{root}/merged/join_union.npz", "--eval-ids", a.eval_ids, "--holdout-manifest", L.CORPUS_MANIFEST, "--digest-json"] + dig
        return subprocess.run([str(c) for c in cmd], env=env, cwd=KIT14).returncode
    cmd = [PY, CHECKER, "run"] + common(arm, root, gd) + files(arm, root)
    return subprocess.run([str(c) for c in cmd], env=env, cwd=KIT14).returncode        # REFUSES (rc 2) without a binding token


if __name__ == "__main__":
    sys.exit(main())
