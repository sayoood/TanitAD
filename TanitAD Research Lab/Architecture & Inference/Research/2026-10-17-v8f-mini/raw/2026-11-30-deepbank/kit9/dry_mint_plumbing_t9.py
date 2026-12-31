"""dry_mint_plumbing_t9.py -- exercises the T9 checker's real `mint` path end to end on SYNTHETIC T9 evidence (no GPU, no real mint: every gate dir is a /dry_ scratch folder, no token is written because C-MERGE
cannot pass without --merge-record), so a plumbing defect shows now and not at the go.
NOT a record of the arm: the selfcheck is T6_s0's real selfcheck edited to look like a speed_v1 one (the pair is T8_s0's argv of record), the C5 record is synthetic (bound to that selfcheck's sha256). Everything else is real: the argv (rendered
from T8_s0's argv of record), the pair, the bank, the data files, the tree_recov tree (manifest, trainer), the UE evidence, the dry record, the join, the mask, and G-EVAL / G-CKPT / G-SUITE (kit9/t9_evidence.py REUSING kit7's
records on the identical tree).
Modes:  green   : every required check passes except C-MERGE and C-MD5 (no --merge-record, as the chain's dry mint)
        mutants : T6's argv and T8's argv (dose 0.1) under the T9 name / tree_db as root / a cache flag / eligibility widened / C5 with 0 replaced rows at tick 3 / no C5 record / a C5 record bound to another selfcheck: each mint must
                  REFUSE (rc 1) naming C-ARGV and / or C-T9-PINS.
Prints a JSON table and `ZZ DRY PLUMBING T9 <mode> PASS|FAIL`.  Own scratch (C:/Users/Admin/t9kit_tmp/dry_plumbing) is deleted when called with `clean`, by literal path, logged."""
import copy, glob, hashlib, importlib.util, json, os, shutil, subprocess, sys, time

KIT9 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
TREE = "C:/Users/Admin/deepbank/tree_recov"
TREE_DB = "C:/Users/Admin/deepbank/tree_db"
SCR = "C:/Users/Admin/t9kit_tmp/dry_plumbing"
sys.dont_write_bytecode = True
for p in (KIT9, KIT2, L3KIT, TREE + "/stack", TREE + "/stack/scripts", TREE):
    sys.path.insert(0, p)
os.environ["DS10K_TMP"] = KIT2 + "/tmp_cmerge"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import l3_chk as L  # noqa: E402
import t9_argv as TA  # noqa: E402

spec = importlib.util.spec_from_file_location("chk_t9_dry", KIT9 + "/dscale10k_check_t9.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
os.makedirs(SCR, exist_ok=True)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def synth_selfcheck(widen=False):
    sc = copy.deepcopy(json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json")))
    sc["levers"]["dagger"].update({"dagger_label": "speed_v1", "dagger_label_cache": None})
    ne = 1948062
    sc["info"]["dagger"]["speed_label"] = {"label": "speed_v1", "n_labelled": 700000, "n_emitted": 900000, "n_eligible": ne, "n_eligible_after": ne + (1000 if widen else 0)}
    sc["dagger_probe"]["rl_label_rows_changed"] = 33
    return sc


def scenario(name, sc, c5_edit=None, with_c5=True, bind_to=None):
    """writes <SCR>/<name>/selfcheck.json (+ c5_t9.json beside it) and returns the selfcheck path"""
    d = f"{SCR}/{name}"
    os.makedirs(d, exist_ok=True)
    scp = f"{d}/selfcheck.json"
    json.dump(sc, open(scp, "w"))
    if with_c5:
        c5 = {"schema": "t9-c5-v1", "arm": "T9_s0", "label": "speed_v1", "selfcheck_sha256": bind_to or sha(scp), "selfcheck_ok": True, "pass": True,
              "probe": {"steps": 200, "p": 1.0, "replaced_by_tick": {"1": 1500, "2": 1400, "3": 1300}, "draws_by_tick": {"1": 2000, "2": 2000, "3": 2000}},
              "consistency": {"sum_replaced_by_tick": 4200, "sum_n_label_replaced": 4200}}
        if c5_edit:
            c5_edit(c5)
        json.dump(c5, open(f"{d}/c5_t9.json", "w"))
    return scp


def prepare_common():
    ue = f"{L.REC}/dscale10k/gate/evidence_UE_s0.json"
    ev = f"{SCR}/evidence.json"
    r = subprocess.run([PY, "-I", KIT9 + "/t9_evidence.py", "--arm", "T9_s0", "--tree", TREE, "--ue-evidence", ue, "--out", ev], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr                       # the REAL reuse of G-EVAL / G-CKPT / G-SUITE
    json.dump({"argv": L.mapped_base(L3)}, open(f"{SCR}/base.json", "w"))
    json.dump({"argv": L.mapped_u_template(0, L3)}, open(f"{SCR}/tmpl.json", "w"))
    json.dump({"argv": TA.render("T9_s0")}, open(f"{SCR}/argv_T9_s0.json", "w"))
    json.dump({"argv": json.load(open(f"{L3}/runs/T6_s0/argv.json"))["argv"]}, open(f"{SCR}/argv_T6_under_t9.json", "w"))
    t8 = json.load(open(f"{L3}/runs/T8_s0/argv.json"))["argv"]                          # T8's argv of record (dose 0.1) under the T9 name: only --out differs from a real T9 argv except the dose
    t8 = list(t8); t8[t8.index("--out") + 1] = TA.out_path("T9_s0")
    json.dump({"argv": t8}, open(f"{SCR}/argv_T8dose_under_t9.json", "w"))
    json.dump({"argv": TA.render("T9_s0") + ["--dagger-label-cache", "C:/Users/Admin/deepbank/recov_cache/s0_speed_v1.npz"]}, open(f"{SCR}/argv_cache.json", "w"))
    return ev


def mint(argv_path, root, sc_path, gate_dir, ev):
    dig = sorted(glob.glob(f"{root}/stack/tanitad/data/*_clip_digests.json"))
    args = ["mint", "--arm", "T9_s0", "--stage", "B", "--argv", argv_path, "--root", root, "--commit", "TREE_RECOV@4097a89e+speed_v1_T9", "--gate-dir", gate_dir, "--py", sys.executable, "--gpu", "0",
            "--base-argv", f"{SCR}/base.json", "--evidence", ev, "--dry", f"{L.REC}/dscale10k/dry/UE_s0.A.dry.json", "--selfcheck", sc_path,
            "--union-release", f"{L3}/merged/v9_labels_union.npz", "--tenk-v9", L.TENK_V9, "--template", f"{SCR}/tmpl.json", "--pair-argv", f"{L3}/runs/T8_s0/argv.json", "--readout-token", "causal_g1x",
            "--corpus-join", L.CORPUS_JOIN, "--union-join", f"{L3}/merged/join_union.npz", "--eval-ids", L.EVAL_IDS, "--holdout-manifest", L.CORPUS_MANIFEST, "--digest-json"] + dig
    assert "/dry_" in gate_dir
    rc = M.main(args)
    ck = json.load(open(f"{gate_dir}/checks.json")) if os.path.isfile(f"{gate_dir}/checks.json") else {}
    return rc, ck


def table(ck, arm="T9_s0"):
    return {c: bool((ck.get(c) or {}).get("pass")) for c in M.required_checks(arm, "B")}


def failing(ck):
    return sorted(k for k, v in table(ck).items() if not v)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "green"
    ev = prepare_common()
    argv = f"{SCR}/argv_T9_s0.json"
    res, ok = {}, True
    if mode == "green":
        scp = scenario("green", synth_selfcheck())
        rc, ck = mint(argv, TREE, scp, f"{SCR}/dry_green", ev)
        t = table(ck)
        res["green"] = {"rc": rc, "failing_checks": failing(ck), "n_required": len(t), "C-T9-PINS": t.get("C-T9-PINS")}
        ok = failing(ck) == ["C-MD5", "C-MERGE"] and rc == 1
    else:
        cases = {
            "t6_argv_under_t9_name": dict(argv=f"{SCR}/argv_T6_under_t9.json", scp=scenario("m1", synth_selfcheck()), expect=("C-ARGV", "C-T9-PINS")),
            "t8_dose_0.1_under_t9_name": dict(argv=f"{SCR}/argv_T8dose_under_t9.json", scp=scenario("m0", synth_selfcheck()), expect=("C-ARGV", "C-T9-PINS")),
            "tree_db_as_root": dict(argv=argv, root=TREE_DB, scp=scenario("m2", synth_selfcheck()), expect=("C-T9-PINS",)),
            "cache_flag_added": dict(argv=f"{SCR}/argv_cache.json", scp=scenario("m3", synth_selfcheck()), expect=("C-ARGV", "C-T9-PINS")),
            "eligibility_widened": dict(argv=argv, scp=scenario("m4", synth_selfcheck(widen=True)), expect=("C-T9-PINS",)),
            "c5_zero_at_tick3": dict(argv=argv, scp=scenario("m5", synth_selfcheck(), c5_edit=lambda c: c["probe"]["replaced_by_tick"].update({"3": 0})), expect=("C-T9-PINS",)),
            "c5_record_absent": dict(argv=argv, scp=scenario("m6", synth_selfcheck(), with_c5=False), expect=("C-T9-PINS",)),
            "c5_bound_to_another_selfcheck": dict(argv=argv, scp=scenario("m7", synth_selfcheck(), bind_to="ee" * 32), expect=("C-T9-PINS",)),
        }
        for k, c in cases.items():
            rc, ck = mint(c["argv"], c.get("root", TREE), c["scp"], f"{SCR}/dry_mut_{k}", ev)
            f = failing(ck)
            res[k] = {"rc": rc, "failing": f}
            ok = ok and rc != 0 and all(x in f for x in c["expect"])
    print(json.dumps(res, indent=1))
    print("ZZ DRY PLUMBING T9", mode, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    if len(sys.argv) > 2 and sys.argv[2] == "clean":
        sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(SCR) for f in fn)
        shutil.rmtree(SCR, ignore_errors=True)
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {SCR} {sz} B (dry_mint_plumbing_t9 own scratch)\n")
    sys.exit(rc)
