"""dry_mint_plumbing_bhd.py -- exercises the BHD checker's real `mint` path end to end on a SYNTHETIC BHD selfcheck (no GPU, no real mint: every gate dir is a /dry_ scratch folder, no token is written because C-MERGE
cannot pass without --merge-record), so a plumbing defect shows now and not at the go.
NOT a record of the arm: the selfcheck is T9_s0's REAL selfcheck edited to carry the along head's levers, parameter group and probe, and the C5 record is T9_s0's REAL per-tick reach record re-labelled for the BHD schema
and re-bound to the scratch selfcheck's sha256 (the pair is T9_s0's argv of record). Everything else is real: the argv (rendered from T9_s0's argv of record), the pair, the bank, the data files, the tree_l2b tree (manifest,
trainer), the UE evidence, the dry record, the join and the mask, and G-EVAL / G-CKPT / G-SUITE (kit10's REAL records on tree_l2b, read in place through bhd_evidence.py).
Modes:  green   : every required check passes except C-MERGE and C-MD5 (no --merge-record, as the chain's dry mint)
        mutants : T9's argv under the BHD name / head off / head missing / dose 0.1 / label missing / label cache flag / tree_recov_f as root / the probe's identity bar read bad / the probe missing / the along_head lever
                  off / no C5 record / C5 zero at tick 3 / C5 bound to another selfcheck / T9's groups changed: each mint must REFUSE (rc != 0) naming C-ARGV and / or C-BHD-PINS.
Prints a JSON table and `ZZ DRY PLUMBING BHD <mode> PASS|FAIL`.  Own scratch (F:/TanitAD-scratch/kit11_tmp/dry_plumbing) is deleted when called with `clean`, by literal path, logged."""
import copy, glob, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
TREE_OTHER = "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"          # another tree under the BHD name (tree_recov)
SCR = "F:/TanitAD-scratch/kit11_tmp/dry_plumbing"
sys.dont_write_bytecode = True
for p in (KIT11, KIT2, L3KIT, TREE + "/stack", TREE + "/stack/scripts", TREE):
    sys.path.insert(0, p)
os.environ["DS10K_TMP"] = KIT2 + "/tmp_cmerge"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import l3_chk as L  # noqa: E402
import bhd_argv as TA  # noqa: E402

spec = importlib.util.spec_from_file_location("chk_bhd_dry", KIT11 + "/dscale10k_check_bhd.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
os.makedirs(SCR, exist_ok=True)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def synth_selfcheck(widen=False):
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T9_s0/selfcheck/selfcheck.json")))
    sc["levers"]["along_head"] = "on"
    sc["levers"]["along_zero_init"] = True
    sc["levers"]["params"] = dict(sc["levers"]["params"], ALONG=262657)
    sc["levers"]["n_params_trainable"] = 7_477_152
    sc["along_head_probe"] = {"along": "on", "pass": True, "zero_init": True, "identity_max_abs": 0.0, "bias_x_err": 2.5e-7, "bias_x_at_6s": 1.9, "bias_y_max_abs": 0.0, "bias_p10_max_abs": 0.0,
                              "loss_grad_last_layer": 0.37, "control_y_head_grad": 0.0, "x_head_grad": 0.12, "control_prior_grad": 0.0}
    if widen:                                                                  # the probe's identity bar read bad
        sc["along_head_probe"]["identity_max_abs"] = 1e-3
    return sc


def scenario(name, sc, c5_edit=None, with_c5=True, bind_to=None):
    """writes <SCR>/<name>/selfcheck.json and, beside it, c5_bhd.json (T9_s0's real reach record, BHD schema, bound to this selfcheck's sha256); returns the selfcheck path"""
    d = f"{SCR}/{name}"
    os.makedirs(d, exist_ok=True)
    scp = f"{d}/selfcheck.json"
    json.dump(sc, open(scp, "w"))
    if with_c5:
        c5 = copy.deepcopy(json.load(open(f"{L3}/runs/T9_s0/selfcheck/c5_t9.json")))
        c5.update(schema="bhd-c5-v1", arm="BHD_s0", selfcheck_sha256=bind_to or sha(scp))
        if c5_edit:
            c5_edit(c5)
        json.dump(c5, open(f"{d}/c5_bhd.json", "w"))
    return scp


def prepare_common():
    ue = f"{L.REC}/dscale10k/gate/evidence_UE_s0.json"
    ev = f"{SCR}/evidence.json"
    r = subprocess.run([PY, "-I", KIT11 + "/bhd_evidence.py", "--arm", "BHD_s0", "--tree", TREE, "--ue-evidence", ue, "--out", ev], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    json.dump({"argv": L.mapped_base(L3)}, open(f"{SCR}/base.json", "w"))
    json.dump({"argv": L.mapped_u_template(0, L3)}, open(f"{SCR}/tmpl.json", "w"))
    good = TA.render("BHD_s0")
    json.dump({"argv": good}, open(f"{SCR}/argv_BHD_s0.json", "w"))
    t9 = json.load(open(f"{L3}/runs/T9_s0/argv.json"))["argv"]
    t9o = list(t9); t9o[t9o.index("--out") + 1] = TA.out_path("BHD_s0")             # T9's argv under the BHD name (only --out changed, no head)
    json.dump({"argv": t9o}, open(f"{SCR}/argv_T9_under_bhd.json", "w"))

    def setf(t, f, v):
        t = list(t); t[t.index(f) + 1] = v; return t
    json.dump({"argv": setf(good, "--along-head", "off")}, open(f"{SCR}/argv_head_off.json", "w"))
    json.dump({"argv": good[:-2]}, open(f"{SCR}/argv_head_missing.json", "w"))
    json.dump({"argv": setf(good, "--dagger-p", "0.1")}, open(f"{SCR}/argv_dose01.json", "w"))
    i = good.index("--dagger-label")
    json.dump({"argv": good[:i] + good[i + 2:]}, open(f"{SCR}/argv_label_missing.json", "w"))
    json.dump({"argv": good[:-2] + ["--dagger-label-cache", "C:/x/cache.npz"] + good[-2:]}, open(f"{SCR}/argv_label_cache.json", "w"))
    return ev


def mint(argv_path, root, sc_path, gate_dir, ev):
    dig = sorted(glob.glob(f"{root}/stack/tanitad/data/*_clip_digests.json"))
    args = ["mint", "--arm", "BHD_s0", "--stage", "B", "--argv", argv_path, "--root", root, "--commit", "TREE_L2B@c81acc5a+along_head_BHD", "--gate-dir", gate_dir, "--py", sys.executable, "--gpu", "0",
            "--base-argv", f"{SCR}/base.json", "--evidence", ev, "--dry", f"{L.REC}/dscale10k/dry/UE_s0.A.dry.json", "--selfcheck", sc_path,
            "--union-release", f"{L3}/merged/v9_labels_union.npz", "--tenk-v9", L.TENK_V9, "--template", f"{SCR}/tmpl.json", "--pair-argv", f"{L3}/runs/T9_s0/argv.json", "--readout-token", "causal_g1x",
            "--corpus-join", L.CORPUS_JOIN, "--union-join", f"{L3}/merged/join_union.npz", "--eval-ids", L.EVAL_IDS, "--holdout-manifest", L.CORPUS_MANIFEST, "--digest-json"] + dig
    assert "/dry_" in gate_dir
    rc = M.main(args)
    ck = json.load(open(f"{gate_dir}/checks.json")) if os.path.isfile(f"{gate_dir}/checks.json") else {}
    return rc, ck


def table(ck, arm="BHD_s0"):
    return {c: bool((ck.get(c) or {}).get("pass")) for c in M.required_checks(arm, "B")}


def failing(ck):
    return sorted(k for k, v in table(ck).items() if not v)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "green"
    ev = prepare_common()
    argv = f"{SCR}/argv_BHD_s0.json"
    res, ok = {}, True
    if mode == "green":
        scp = scenario("green", synth_selfcheck())
        rc, ck = mint(argv, TREE, scp, f"{SCR}/dry_green", ev)
        t = table(ck)
        res["green"] = {"rc": rc, "failing_checks": failing(ck), "n_required": len(t), "C-BHD-PINS": t.get("C-BHD-PINS"), "G-EVAL/G-CKPT/G-SUITE": [t.get(k) for k in ("G-EVAL", "G-CKPT", "G-SUITE")]}
        ok = failing(ck) == ["C-MD5", "C-MERGE"] and rc == 1
    else:
        def lever_off(sc):
            sc["levers"].update(along_head="off")
            return sc

        def groups_changed(sc):
            sc["levers"]["params"]["S"] += 1
            return sc
        cases = {
            "t9_argv_under_bhd_name": dict(argv=f"{SCR}/argv_T9_under_bhd.json", scp=scenario("m01", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "head_off": dict(argv=f"{SCR}/argv_head_off.json", scp=scenario("m02", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "head_missing": dict(argv=f"{SCR}/argv_head_missing.json", scp=scenario("m03", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "dose_0.1": dict(argv=f"{SCR}/argv_dose01.json", scp=scenario("m04", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "label_missing": dict(argv=f"{SCR}/argv_label_missing.json", scp=scenario("m05", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "label_cache_flag_added": dict(argv=f"{SCR}/argv_label_cache.json", scp=scenario("m06", synth_selfcheck()), expect=("C-ARGV", "C-BHD-PINS")),
            "tree_recov_as_root": dict(argv=argv, root=TREE_OTHER, scp=scenario("m07", synth_selfcheck()), expect=("C-BHD-PINS",)),
            "probe_identity_bar_bad": dict(argv=argv, scp=scenario("m08", synth_selfcheck(widen=True)), expect=("C-BHD-PINS",)),
            "probe_missing": dict(argv=argv, scp=scenario("m09", {k: v for k, v in synth_selfcheck().items() if k != "along_head_probe"}), expect=("C-BHD-PINS",)),
            "along_head_lever_off": dict(argv=argv, scp=scenario("m10", lever_off(synth_selfcheck())), expect=("C-BHD-PINS",)),
            "c5_record_absent": dict(argv=argv, scp=scenario("m11", synth_selfcheck(), with_c5=False), expect=("C-BHD-PINS",)),
            "c5_zero_at_tick3": dict(argv=argv, scp=scenario("m12", synth_selfcheck(), c5_edit=lambda c: c["probe"]["replaced_by_tick"].update({"3": 0})), expect=("C-BHD-PINS",)),
            "c5_bound_to_another_selfcheck": dict(argv=argv, scp=scenario("m13", synth_selfcheck(), bind_to="ee" * 32), expect=("C-BHD-PINS",)),
            "t9_groups_changed": dict(argv=argv, scp=scenario("m14", groups_changed(synth_selfcheck())), expect=("C-BHD-PINS",)),
        }
        for k, c in cases.items():
            rc, ck = mint(c["argv"], c.get("root", TREE), c["scp"], f"{SCR}/dry_mut_{k}", ev)
            f = failing(ck)
            res[k] = {"rc": rc, "failing": f}
            ok = ok and rc != 0 and all(x in f for x in c["expect"])
    print(json.dumps(res, indent=1))
    print("ZZ DRY PLUMBING BHD", mode, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    if len(sys.argv) > 2 and sys.argv[2] == "clean":
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(SCR) for f in fn)
        shutil.rmtree(SCR, ignore_errors=True)
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {sz} B (dry_mint_plumbing_bhd own scratch)\n")
    sys.exit(rc)
