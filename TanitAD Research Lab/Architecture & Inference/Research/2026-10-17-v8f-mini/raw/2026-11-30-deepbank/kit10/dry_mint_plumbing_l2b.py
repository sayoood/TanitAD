"""dry_mint_plumbing_l2b.py -- exercises the L2B checker's real `mint` path end to end on SYNTHETIC L2B evidence (no GPU, no real mint: every gate dir is a /dry_ scratch folder, no token is written because C-MERGE
cannot pass without --merge-record), so a plumbing defect shows now and not at the go.
NOT a record of the arm: the selfcheck is T6_s0's real selfcheck edited to carry the along head's levers and probe (the pair is T6_s0's argv of record), and G-EVAL / G-CKPT / G-SUITE are SYNTHETIC records in the scratch
folder that name tree_l2b's real manifest (the real ones are kit10/records/*_l2b.json, which the chain's records_gate demands). Everything else is real: the argv (rendered from T6_s0's argv of record), the pair, the bank,
the data files, the tree_l2b tree (manifest, trainer), the UE evidence, the dry record, the join and the mask.
Modes:  green   : every required check passes except C-MERGE and C-MD5 (no --merge-record, as the chain's dry mint)
        mutants : T6's argv under the L2B name / head off / head missing / dose 0.5 / a label flag / tree_recov as root / the probe's identity bar read bad / the probe missing / the along_head lever off / a C5 record present: each
                  mint must REFUSE (rc 1) naming C-ARGV and / or C-L2B-PINS.
Prints a JSON table and `ZZ DRY PLUMBING L2B <mode> PASS|FAIL`.  Own scratch (F:/TanitAD-scratch/rollhist/deepbank/l2b_kit_tmp/dry_plumbing) is deleted when called with `clean`, by literal path, logged."""
import copy, glob, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
TREE_DB = "C:/Users/Admin/deepbank/tree_recov"             # another tree under the L2B name (tree_recov)
SCR = "F:/TanitAD-scratch/rollhist/deepbank/l2b_kit_tmp/dry_plumbing"
sys.dont_write_bytecode = True
for p in (KIT10, KIT2, L3KIT, TREE + "/stack", TREE + "/stack/scripts", TREE):
    sys.path.insert(0, p)
os.environ["DS10K_TMP"] = KIT2 + "/tmp_cmerge"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import l3_chk as L  # noqa: E402
import l2b_argv as TA  # noqa: E402

spec = importlib.util.spec_from_file_location("chk_l2b_dry", KIT10 + "/dscale10k_check_l2b.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
os.makedirs(SCR, exist_ok=True)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def synth_selfcheck(widen=False):
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
    sc["levers"]["along_head"] = "on"
    sc["levers"]["along_zero_init"] = True
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["levers"]["n_params_trainable"] = 7_477_152
    sc["along_head_probe"] = {"along": "on", "pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2.5e-7, "bias_x_at_6s": 1.9, "bias_y_max_abs": 0.0, "bias_p10_max_abs": 0.0,
                              "loss_grad_last_layer": 0.37, "control_y_head_grad": 0.0, "x_head_grad": 0.12, "control_prior_grad": 0.0}
    if widen:                                                                  # reused flag name: the probe's identity bar read bad
        sc["along_head_probe"]["identity_max_abs"] = 1e-3
    return sc


def scenario(name, sc, c5_edit=None, with_c5=False, bind_to=None):
    """writes <SCR>/<name>/selfcheck.json (+ a c5_t9.json beside it only for the mutant that must be refused) and returns the selfcheck path"""
    d = f"{SCR}/{name}"
    os.makedirs(d, exist_ok=True)
    scp = f"{d}/selfcheck.json"
    json.dump(sc, open(scp, "w"))
    if with_c5:
        json.dump({"schema": "t9-c5-v1", "arm": "L2B_s0", "pass": True}, open(f"{d}/c5_t9.json", "w"))
    return scp


def prepare_common():
    ue = f"{L.REC}/dscale10k/gate/evidence_UE_s0.json"
    ev = f"{SCR}/evidence.json"
    recs = f"{SCR}/synthetic_records"
    os.makedirs(recs, exist_ok=True)
    msha = M.tree_manifest_sha(TREE)
    for n in ("geval_l2b", "gckpt_l2b", "gsuite_l2b"):                     # SYNTHETIC stand-ins naming the real manifest (the real records are produced by l2b_records.py / l2b_suite.py)
        json.dump({"pass": True, "synthetic": True, "tree_manifest_sha256": msha, "new_tree_manifest_sha256": msha, "n_regressions": 0}, open(f"{recs}/{n}.json", "w"))
    r = subprocess.run([PY, "-I", KIT10 + "/l2b_evidence.py", "--arm", "L2B_s0", "--tree", TREE, "--ue-evidence", ue, "--out", ev, "--records", recs], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    json.dump({"argv": L.mapped_base(L3)}, open(f"{SCR}/base.json", "w"))
    json.dump({"argv": L.mapped_u_template(0, L3)}, open(f"{SCR}/tmpl.json", "w"))
    good = TA.render("L2B_s0")
    json.dump({"argv": good}, open(f"{SCR}/argv_L2B_s0.json", "w"))
    t6 = json.load(open(f"{L3}/runs/T6_s0/argv.json"))["argv"]
    t6o = list(t6); t6o[t6o.index("--out") + 1] = TA.out_path("L2B_s0")             # T6's argv under the L2B name (only --out changed, no head)
    json.dump({"argv": t6o}, open(f"{SCR}/argv_T6_under_l2b.json", "w"))
    def setf(t, f, v):
        t = list(t); t[t.index(f) + 1] = v; return t
    json.dump({"argv": setf(good, "--along-head", "off")}, open(f"{SCR}/argv_head_off.json", "w"))
    json.dump({"argv": setf(good, "--dagger-p", "0.5")}, open(f"{SCR}/argv_dose05.json", "w"))
    json.dump({"argv": good[:-2] + ["--dagger-label", "speed_v1"] + good[-2:]}, open(f"{SCR}/argv_label.json", "w"))
    return ev


def mint(argv_path, root, sc_path, gate_dir, ev):
    dig = sorted(glob.glob(f"{root}/stack/tanitad/data/*_clip_digests.json"))
    args = ["mint", "--arm", "L2B_s0", "--stage", "B", "--argv", argv_path, "--root", root, "--commit", "TREE_L2B@c81acc5a+along_head_L2B", "--gate-dir", gate_dir, "--py", sys.executable, "--gpu", "0",
            "--base-argv", f"{SCR}/base.json", "--evidence", ev, "--dry", f"{L.REC}/dscale10k/dry/UE_s0.A.dry.json", "--selfcheck", sc_path,
            "--union-release", f"{L3}/merged/v9_labels_union.npz", "--tenk-v9", L.TENK_V9, "--template", f"{SCR}/tmpl.json", "--pair-argv", f"{L3}/runs/T6_s0/argv.json", "--readout-token", "causal_g1x",
            "--corpus-join", L.CORPUS_JOIN, "--union-join", f"{L3}/merged/join_union.npz", "--eval-ids", L.EVAL_IDS, "--holdout-manifest", L.CORPUS_MANIFEST, "--digest-json"] + dig
    assert "/dry_" in gate_dir
    rc = M.main(args)
    ck = json.load(open(f"{gate_dir}/checks.json")) if os.path.isfile(f"{gate_dir}/checks.json") else {}
    return rc, ck


def table(ck, arm="L2B_s0"):
    return {c: bool((ck.get(c) or {}).get("pass")) for c in M.required_checks(arm, "B")}


def failing(ck):
    return sorted(k for k, v in table(ck).items() if not v)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "green"
    ev = prepare_common()
    argv = f"{SCR}/argv_L2B_s0.json"
    res, ok = {}, True
    if mode == "green":
        scp = scenario("green", synth_selfcheck())
        rc, ck = mint(argv, TREE, scp, f"{SCR}/dry_green", ev)
        t = table(ck)
        res["green"] = {"rc": rc, "failing_checks": failing(ck), "n_required": len(t), "C-L2B-PINS": t.get("C-L2B-PINS")}
        ok = failing(ck) == ["C-MD5", "C-MERGE"] and rc == 1
    else:
        cases = {
            "t6_argv_under_l2b_name": dict(argv=f"{SCR}/argv_T6_under_l2b.json", scp=scenario("m1", synth_selfcheck()), expect=("C-ARGV", "C-L2B-PINS")),
            "head_off": dict(argv=f"{SCR}/argv_head_off.json", scp=scenario("m2", synth_selfcheck()), expect=("C-ARGV", "C-L2B-PINS")),
            "dose_0.5": dict(argv=f"{SCR}/argv_dose05.json", scp=scenario("m3", synth_selfcheck()), expect=("C-ARGV", "C-L2B-PINS")),
            "label_flag_added": dict(argv=f"{SCR}/argv_label.json", scp=scenario("m4", synth_selfcheck()), expect=("C-ARGV", "C-L2B-PINS")),
            "tree_recov_as_root": dict(argv=argv, root=TREE_DB, scp=scenario("m5", synth_selfcheck()), expect=("C-L2B-PINS",)),
            "probe_identity_bar_bad": dict(argv=argv, scp=scenario("m6", synth_selfcheck(widen=True)), expect=("C-L2B-PINS",)),
            "probe_missing": dict(argv=argv, scp=scenario("m7", {k: v for k, v in synth_selfcheck().items() if k != "along_head_probe"}), expect=("C-L2B-PINS",)),
            "along_head_lever_off": dict(argv=argv, scp=scenario("m8", (lambda sc: (sc["levers"].update(along_head="off"), sc)[1])(synth_selfcheck())), expect=("C-L2B-PINS",)),
            "c5_record_present": dict(argv=argv, scp=scenario("m9", synth_selfcheck(), with_c5=True), expect=("C-L2B-PINS",)),
        }
        for k, c in cases.items():
            rc, ck = mint(c["argv"], c.get("root", TREE), c["scp"], f"{SCR}/dry_mut_{k}", ev)
            f = failing(ck)
            res[k] = {"rc": rc, "failing": f}
            ok = ok and rc != 0 and all(x in f for x in c["expect"])
    print(json.dumps(res, indent=1))
    print("ZZ DRY PLUMBING L2B", mode, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    if len(sys.argv) > 2 and sys.argv[2] == "clean":
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(SCR) for f in fn)
        shutil.rmtree(SCR, ignore_errors=True)
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {sz} B (dry_mint_plumbing_l2b own scratch)\n")
    sys.exit(rc)
