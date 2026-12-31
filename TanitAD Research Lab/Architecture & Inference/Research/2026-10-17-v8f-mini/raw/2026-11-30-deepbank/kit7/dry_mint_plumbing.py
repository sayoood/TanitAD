"""dry_mint_plumbing.py -- exercises the T7 checker's real `mint` path end to end on SYNTHETIC T7 evidence, so a plumbing defect shows now and not after the 3-hour label caches.
NOT a record of the arm: the selfcheck is T6_s0's real selfcheck edited to look like a recov_v1 one, the cache is a few synthetic bytes in a scratch folder (the checker's cache dir is monkeypatched in
process), G-SUITE / G-EVAL / G-CKPT are stubs. Everything else is real: the argv, the pair, the bank, the data files, the tree_recov tree (manifest, trainer), the UE evidence, the dry record, the join, the mask.
Modes:  green   : every required check passes except C-MERGE and C-MD5 (no --merge-record, as the chain's dry mint)
        mutants : label human argv (T6's argv under the T7 name) / tree_db as root / a cache whose sha differs from the selfcheck's: the mint must REFUSE (rc 1) with C-ARGV / C-T7-PINS named.
Prints a JSON table and `ZZ DRY PLUMBING PASS|FAIL`.  Own scratch deleted at the end, by literal path, logged."""
import copy, hashlib, importlib.util, json, os, shutil, sys, time

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
TREE = "C:/Users/Admin/deepbank/tree_recov"
TREE_DB = "C:/Users/Admin/deepbank/tree_db"
SCR = "C:/Users/Admin/deepbank/t7_dry_plumbing"
sys.dont_write_bytecode = True
for p in (KIT7, KIT2, L3KIT, TREE + "/stack", TREE + "/stack/scripts", TREE):
    sys.path.insert(0, p)
os.environ["DS10K_TMP"] = KIT2 + "/tmp_cmerge"
import l3_chk as L  # noqa: E402

spec = importlib.util.spec_from_file_location("chk_t7_dry", KIT7 + "/dscale10k_check_t7.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
os.makedirs(SCR, exist_ok=True)
CACHE_DIR = SCR.replace("\\", "/")
M.T7_CACHE_DIR = CACHE_DIR
cache = f"{CACHE_DIR}/s0_recov_v1.npz"
open(cache, "wb").write(b"synthetic cache bytes " * 100)
csha = hashlib.sha256(open(cache, "rb").read()).hexdigest()


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


toks = setf(json.load(open(f"{L3}/runs/T7_s0/argv.json"))["argv"], "--dagger-label-cache", cache)
json.dump({"argv": toks}, open(f"{SCR}/argv_T7_s0.json", "w"))
sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
sc["levers"]["dagger"].update({"dagger_label": "recov_v1", "dagger_label_cache": cache, "dagger_label_cache_sha256": csha})
sc["info"]["dagger"]["speed_label"] = {"label": "recov_v1", "n_eligible": 1948062, "n_eligible_after": 2100000, "label_cache": {
    "path": cache, "sha256": csha, "read": True, "header": {"labeller_sha256": M.sha_file(f"{TREE}/stack/tanitad/data/v8f_recovery.py"), "dagger_sha256": M.sha_file(f"{TREE}/stack/tanitad/data/v8f_dagger.py")}}}
json.dump(sc, open(f"{SCR}/selfcheck.json", "w"))
ue = json.load(open(f"{L.REC}/dscale10k/gate/evidence_UE_s0.json"))
ev = {k: ue[k] for k in ("hyg", "reach", "clock")}
for g in ("G-EVAL", "G-CKPT", "G-SUITE"):
    ev[g] = {"pass": True, "stub": "dry_mint_plumbing (not a record)"}
json.dump(ev, open(f"{SCR}/evidence.json", "w"))
json.dump({"argv": L.mapped_base(L3)}, open(f"{SCR}/base.json", "w"))
json.dump({"argv": L.mapped_u_template(0, L3)}, open(f"{SCR}/tmpl.json", "w"))


def mint(argv_path, root, sc_path, gate_dir):
    import glob
    dig = sorted(glob.glob(f"{root}/stack/tanitad/data/*_clip_digests.json"))
    args = ["mint", "--arm", "T7_s0", "--stage", "B", "--argv", argv_path, "--root", root, "--commit", "TREE_RECOV@4097a89e+recov_v1", "--gate-dir", gate_dir, "--py", sys.executable, "--gpu", "0",
            "--base-argv", f"{SCR}/base.json", "--evidence", f"{SCR}/evidence.json", "--dry", f"{L.REC}/dscale10k/dry/UE_s0.A.dry.json", "--selfcheck", sc_path,
            "--union-release", f"{L3}/merged/v9_labels_union.npz", "--tenk-v9", L.TENK_V9, "--template", f"{SCR}/tmpl.json", "--pair-argv", f"{L3}/runs/T6_s0/argv.json", "--readout-token", "causal_g1x",
            "--corpus-join", L.CORPUS_JOIN, "--union-join", f"{L3}/merged/join_union.npz", "--eval-ids", L.EVAL_IDS, "--holdout-manifest", L.CORPUS_MANIFEST, "--digest-json"] + dig
    rc = M.main(args)
    ck = json.load(open(f"{gate_dir}/checks.json")) if os.path.isfile(f"{gate_dir}/checks.json") else {}
    return rc, ck


def table(ck, arm="T7_s0"):
    req = M.required_checks(arm, "B")
    return {c: bool((ck.get(c) or {}).get("pass")) for c in req}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "green"
    res, ok = {}, True
    if mode == "green":
        rc, ck = mint(f"{SCR}/argv_T7_s0.json", TREE, f"{SCR}/selfcheck.json", f"{SCR}/dry_green")
        t = table(ck)
        failing = sorted(k for k, v in t.items() if not v)
        res["green"] = {"rc": rc, "failing_checks": failing, "n_required": len(t)}
        ok = failing == ["C-MD5", "C-MERGE"] and rc == 1
    else:
        # mutant 1: T6's argv under the T7 name
        t6 = json.load(open(f"{L3}/runs/T6_s0/argv.json"))["argv"]
        json.dump({"argv": t6}, open(f"{SCR}/argv_mut_label.json", "w"))
        rc, ck = mint(f"{SCR}/argv_mut_label.json", TREE, f"{SCR}/selfcheck.json", f"{SCR}/dry_mut_label")
        res["t6_argv_under_t7_name"] = {"rc": rc, "failing": sorted(k for k, v in table(ck).items() if not v)}
        ok = ok and "C-ARGV" in res["t6_argv_under_t7_name"]["failing"] and "C-T7-PINS" in res["t6_argv_under_t7_name"]["failing"]
        # mutant 2: tree_db as the trainer tree
        rc, ck = mint(f"{SCR}/argv_T7_s0.json", TREE_DB, f"{SCR}/selfcheck.json", f"{SCR}/dry_mut_tree")
        res["tree_db_under_t7_name"] = {"rc": rc, "failing": sorted(k for k, v in table(ck).items() if not v)}
        ok = ok and "C-T7-PINS" in res["tree_db_under_t7_name"]["failing"]
        # mutant 3: the selfcheck read another cache
        bad = copy.deepcopy(sc)
        bad["levers"]["dagger"]["dagger_label_cache_sha256"] = "0" * 64
        json.dump(bad, open(f"{SCR}/selfcheck_badsha.json", "w"))
        rc, ck = mint(f"{SCR}/argv_T7_s0.json", TREE, f"{SCR}/selfcheck_badsha.json", f"{SCR}/dry_mut_sha")
        res["cache_sha_differs"] = {"rc": rc, "failing": sorted(k for k, v in table(ck).items() if not v)}
        ok = ok and "C-T7-PINS" in res["cache_sha_differs"]["failing"]
        # mutant 4: no cache file
        os.remove(cache)
        rc, ck = mint(f"{SCR}/argv_T7_s0.json", TREE, f"{SCR}/selfcheck.json", f"{SCR}/dry_mut_nocache")
        res["missing_cache"] = {"rc": rc, "failing": sorted(k for k, v in table(ck).items() if not v)}
        ok = ok and rc != 0
    print(json.dumps(res, indent=1))
    print("ZZ DRY PLUMBING", mode, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    if len(sys.argv) > 2 and sys.argv[2] == "clean":
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(SCR) for f in fn)
        shutil.rmtree(SCR, ignore_errors=True)
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {sz} B (dry_mint_plumbing own scratch)\n")
    sys.exit(rc)
