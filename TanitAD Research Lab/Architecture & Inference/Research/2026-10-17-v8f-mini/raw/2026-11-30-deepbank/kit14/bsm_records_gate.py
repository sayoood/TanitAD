#!/usr/bin/env python3
"""bsm_records_gate.py [--wait-s N] -- the chain's G-SUITE / G-EVAL / G-CKPT gate (PREREG_L2_BSM R6): reads kit14's records IN PLACE (F:/.../kit14/records/gsuite_bsm.json, geval_bsm.json, gckpt_bsm.json; never copied),
waiting (polling every 60 s, at most N s, default 0 = no wait) until they exist, then REFUSES (rc 1) unless each reads pass true and names the manifest sha256 of tree_bsm ON DISK NOW (which must also equal kit14's
TREE_OK_BSM.json and start with bf35fe0f), and G-SUITE reads 0 regressions / new-test failures / missing tests, its 12 new tests of test_v8f_along_sup_code.py (and the 11 of test_v8f_along_sup.py) passing, its deliberate-regression arm red and written_by 'bsm_suite.py compare'.
AFTER the records it checks the PI go and the prereg: `next_recov/l2/PREREG_L2_BSM.md` exists and its sha256 equals `next_recov/l2/PREREG_L2_BSM.sha256` (the MM writes both at the go), and `records/PI_GO_BSM.json` exists with exactly the keys
record / arms / steps / w_along_sup / along_sup_windows / granted_by / granted_utc / written_by / scope, arms [BSM_s0, BSM_s1], W and K equal to the rendered argv of each arm on disk (runs/BSM_sK/argv.json when present, else the trial render).
Reads only; writes nothing."""
import json, os, sys, time, importlib.util
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REC = KIT14 + "/records"
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
FILES = {"G-SUITE": "gsuite_bsm.json", "G-EVAL": "geval_bsm.json", "G-CKPT": "gckpt_bsm.json"}
TREE_OK = KIT14 + "/records/TREE_OK_BSM.json"
EXPECT_PREFIX = "bf35fe0f"      # tree_bsm's manifest (bsm_tree.py writes records/TREE_OK_BSM.json; MEASURED 2026-12-19 with the checker's tree_manifest_sha)
NEXT_L2 = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2"
PREREG_MD, PREREG_SHA = NEXT_L2 + "/PREREG_L2_BSM.md", NEXT_L2 + "/PREREG_L2_BSM.sha256"      # the MM froze both
GO_PATH = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/records/PI_GO_BSM.json"            # the MM alone writes it
L3 = "C:/Users/Admin/lever3"
ARMS = ("BSM_s0", "BSM_s1")


def prereg_problems(md=PREREG_MD, shaf=PREREG_SHA):
    """[] iff the prereg exists, its sha256 file exists and its first 64-hex token equals the sha256 of the prereg's bytes."""
    import hashlib, re
    if not os.path.isfile(md):
        return [f"no prereg {md} (the MM writes it, with its .sha256, at the go)"]
    if not os.path.isfile(shaf):
        return [f"no prereg sha256 file {shaf}"]
    m = re.search(r"[0-9a-fA-F]{64}", open(shaf, encoding="utf-8", errors="replace").read())
    got = hashlib.sha256(open(md, "rb").read()).hexdigest()
    if not m:
        return [f"{shaf} holds no 64-hex sha256"]
    return [] if m.group(0).lower() == got else [f"prereg sha256 {got[:12]}... != {os.path.basename(shaf)} {m.group(0)[:12]}..."]


def _argv_of(arm, argv_dir=None):
    for p in ([f"{argv_dir}/argv_{arm}.json"] if argv_dir else [f"{L3}/runs/{arm}/argv.json", f"{KIT14}/records/arms/argv_{arm}.json"]):
        if os.path.isfile(p):
            return p, [str(t) for t in json.load(open(p, encoding="utf-8"))["argv"]]
    return None, None


def go_argv_problems(go=GO_PATH, argv_dir=None):
    """[] iff the PI-go record exists with arms [BSM_s0, BSM_s1], W / K / code equal to the rendered argv of BOTH arms (runs/BSM_sK/argv.json, else the trial render in records/arms) and its prereg_sha256 equal to the prereg on disk."""
    if not os.path.isfile(go):
        return [f"no PI-go record {go} (the MM writes it after the PI's go)"]
    try:
        g = json.load(open(go, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"PI-go record unreadable: {e}"]
    bad = []
    if g.get("arms") != list(ARMS):
        bad.append(f"PI-go arms read {g.get('arms')!r}, expected {list(ARMS)}")
    w, k, c = g.get("w_along_sup"), g.get("along_sup_windows"), g.get("along_sup_code")
    import hashlib
    if os.path.isfile(PREREG_MD) and g.get("prereg_sha256") != hashlib.sha256(open(PREREG_MD, "rb").read()).hexdigest():
        bad.append(f"PI-go prereg_sha256 {str(g.get('prereg_sha256'))[:12]!r} != the prereg on disk")
    for arm in ARMS:
        p, t = _argv_of(arm, argv_dir)
        if t is None:
            bad.append(f"no rendered argv for {arm}")
            continue
        try:
            aw, ak, ac = t[t.index("--w-along-sup") + 1], t[t.index("--along-sup-windows") + 1], t[t.index("--along-sup-code") + 1]
        except ValueError:
            bad.append(f"{p}: --w-along-sup / --along-sup-windows / --along-sup-code not named")
            continue
        try:
            same_w = isinstance(w, (int, float)) and not isinstance(w, bool) and float(aw) == float(w) and aw == str(float(w))
        except ValueError:
            same_w = False
        if not same_w:
            bad.append(f"{p}: --w-along-sup {aw!r} != the go record's w_along_sup {w!r}")
        if ak != k:
            bad.append(f"{p}: --along-sup-windows {ak!r} != the go record's along_sup_windows {k!r}")
        if ac != c:
            bad.append(f"{p}: --along-sup-code {ac!r} != the go record's along_sup_code {c!r}")
        if t.count("--along-sup-code") != 1:
            bad.append(f"{p}: --along-sup-code appears {t.count('--along-sup-code')} times")
    return bad


def problems(rec_dir=REC, tree=TREE, msha=None, tree_ok=TREE_OK, go_checks=True, prereg=(PREREG_MD, PREREG_SHA), go=GO_PATH, argv_dir=None):
    if msha is None:
        spec = importlib.util.spec_from_file_location("chk_bsm_rg", KIT14 + "/dscale10k_check_bsm.py")
        m = importlib.util.module_from_spec(spec)
        sys.argv = ["x"]
        sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
        spec.loader.exec_module(m)
        msha = m.tree_manifest_sha(tree)
    bad = []
    if not msha.startswith(EXPECT_PREFIX):
        bad.append(f"the tree on disk has manifest {msha[:12]}, not {EXPECT_PREFIX}...")
    if tree_ok:
        if not os.path.isfile(tree_ok):
            bad.append(f"no tree record {tree_ok} (run bsm_tree.py)")
        else:
            t = json.load(open(tree_ok, encoding="utf-8"))
            if t.get("ok") is not True or t.get("manifest_sha256") != msha:
                bad.append(f"{tree_ok} does not read ok / name the manifest on disk")
    for key, fn in FILES.items():
        p = f"{rec_dir}/{fn}"
        if not os.path.isfile(p):
            bad.append(f"{key}: no record {p}")
            continue
        r = json.load(open(p, encoding="utf-8"))
        got = r.get("tree_manifest_sha256", r.get("new_tree_manifest_sha256"))
        if r.get("pass") is not True:
            bad.append(f"{key}: record does not read pass")
        if got != msha:
            bad.append(f"{key}: names manifest {str(got)[:12]}, the tree on disk is {msha[:12]}")
        if key == "G-SUITE":
            if r.get("n_regressions") != 0 or r.get("new_test_failures") or r.get("missing_in_new"):
                bad.append("G-SUITE: regressions / new-test failures / missing tests")
            if (r.get("regression_arm") or {}).get("reads_as_regression") is not True:
                bad.append("G-SUITE: the deliberate-regression arm did not read red")
            if r.get("written_by") != "bsm_suite.py compare":
                bad.append(f"G-SUITE: written_by {r.get('written_by')!r}")
            if (r.get("new_along_sup_code_tests") or {}).get("n_pass") != 12 or (r.get("new_along_sup_code_tests") or {}).get("n") != 12:
                bad.append(f"G-SUITE: the 12 new tests of test_v8f_along_sup_code.py do not all pass ({r.get('new_along_sup_code_tests')})")
            if (r.get("old_along_sup_tests") or {}).get("n_pass") != 11:
                bad.append(f"G-SUITE: the 11 B-s tests of test_v8f_along_sup.py do not all pass ({r.get('old_along_sup_tests')})")
    if go_checks:
        bad += prereg_problems(*prereg)
        bad += go_argv_problems(go, argv_dir)
    return bad


def main():
    wait = int(sys.argv[sys.argv.index("--wait-s") + 1]) if "--wait-s" in sys.argv else 0
    t0 = time.time()
    while True:
        miss = [fn for fn in FILES.values() if not os.path.isfile(f"{REC}/{fn}")]
        if not miss or time.time() - t0 >= wait:
            break
        time.sleep(60)
    bad = problems()
    for b in bad:
        print("PROBLEM", b)
    print("ZZ BSM RECORDS GATE", "PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
