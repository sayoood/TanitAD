"""bsm_roll.py -- PREREG_L2_BSM: the CPU rollouts of the B-s read.  Port of next_recov/bhd/bhd_roll.py.
  T9r (control): REUSED from the B-hd read, NEVER rolled here: next_recov/bhd/out/t1/I10T9r_* (frozen by next_recov/bs/T9R_CONTROL_MANIFEST.json); its argv.txt files are the argv reference (C5).  T9r is rendered here only as the reference of the blind T9r rollouts (ckpt T9).
  BSM  (arm)             : BSM_sK's checkpoint (lever3/runs/BSM_sK/train/ckpt_last.pt) with T9r's argv (read from the argv.txt on disk), only checkpoint, tag and out / log paths changed (C5).
  BSM x {fresh RR50E1, aged RR50E1P30} x seeds 0, 1 = 4 rollouts.  Folder names I10<KIND>_<FORM>_s<k>, KIND in {T9r, BSM, T9rcam, T9roff, BSMcam, BSMoff}.
  blind (conditional, only after M-CLEARS): aged P30, BSM and T9r, both seeds: camera-frozen `--scene logged` -> `frozen`; band-off `--limit causal` -> `off`; exactly that one flag value differs.
The dose read's T9 argv is reconstructed from T6's banked argv + next_recov/dose/ARGV_DIFF.json (its recorded `ours` tokens; each recorded `t6` token is checked against the banked argv first).
usage: python -I bsm_roll.py --diff | --dry [ARM AGE] | BSM_sK AGE [--smoke N] | --blind-cmd KIND MODE SEED"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BSM_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"
RUNS = "C:/Users/Admin/lever3/runs"
READ_TREE = DB + "/read_tree_l2b"
T6_T1 = DB + "/read/out/t1"
T9R_T1 = NR + "/bhd/out/t1"                                    # the reused control: its argv.txt files are read, nothing is written there
DOSE_DIFF = NR + "/dose/ARGV_DIFF.json"
OUT = HERE + "/out"
T1 = OUT + "/t1"
os.environ["L3_OUT"] = OUT
sys.path.insert(0, L3READ)
import l3_read_common as C  # noqa: E402

ARMS = ("T9r_s0", "T9r_s1", "BSM_s0", "BSM_s1")
C.ARMS = ARMS
C.TREE = READ_TREE
import l3_roll as R  # noqa: E402

R.HERE, R.OUT = HERE, OUT
CKPT_RUN = {"T9r": "T9", "BSM": "BSM"}                       # T9r (blind reference only) is T9's checkpoint


def ckpt_of(arm):
    kind, k = arm.split("_s")
    return f"{RUNS}/{CKPT_RUN[kind]}_s{k}/train/ckpt_last.pt"


R.ckpt_of = ckpt_of
FORM = R.FORM                                     # {"fresh": "RR50E1", "aged": "RR50E1P30"}
PATH_FLAGS = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")
OK_T9R_VS_DOSE = ("--tag", "--tree") + PATH_FLAGS             # T9r vs the dose read's T9 argv: the checkpoint must be EQUAL
OK_BSM_VS_T9R = ("--ckpt", "--tag") + PATH_FLAGS              # BSM vs T9r: the tree must be EQUAL
OK_BSM_VS_DOSE = ("--ckpt", "--tag", "--tree") + PATH_FLAGS
MODES = {"cam": ("--scene", "logged", "frozen"), "off": ("--limit", "causal", "off")}
BLIND_KINDS = {"BSM": ("BSMcam", "BSMoff"), "T9r": ("T9rcam", "T9roff")}
F_FLOOR_GIB = 2.0


def run_key(kind, age, k):
    return f"I10{kind}_{FORM[age]}_s{k}"


def out_of(kind, age, k, root=None):
    return f"{root or T1}/{run_key(kind, age, k)}"


def t6_banked_argv(age, k):
    f = f"{T6_T1}/I10T6_{FORM[age]}_s{k}/argv.txt"
    return [ln.rstrip("\n") for ln in open(f, encoding="utf-8") if ln.strip()]


def set_flag(argv, flag, value):
    a = list(argv)
    i = a.index(flag)
    a[i + 1] = value
    return a


def dose_t9_argv(age, k, dose_diff=None):
    """the argv of the dose read's T9 rollout of seed k and form: T6's banked argv with the dose ARGV_DIFF.json tokens applied.  Refuses if a recorded T6 token is not the banked one."""
    d = dose_diff if dose_diff is not None else json.load(open(DOSE_DIFF, encoding="utf-8"))
    row = d["rollouts"][f"T9_s{k}|{age}"]
    a = t6_banked_argv(age, k)
    assert row["PASS"] and len(a) == row["n_tokens"], (age, k, len(a), row["n_tokens"])
    for df in row["diffs_vs_T6_banked_argv"]:
        assert a[df["pos"]] == df["t6"], f"dose diff pos {df['pos']}: banked {a[df['pos']]!r} != recorded t6 {df['t6']!r}"
        a[df["pos"]] = df["ours"]
    return a


def primary_argv(arm, age, out=None):
    """the rollout argv: lever 3's renderer, the read tree = read_tree_l2b (C.TREE), the arm's checkpoint"""
    return R.render(arm, age, out=out)


# ------------------------------------------------------------------------------------ the argv rule
def diff_tokens(ours, ref, ok_flags, tail_ok=(), mode_flag=None):
    """token by token; only the flags in ok_flags may differ.  mode_flag = (flag, from_value, to_value): that flag MUST read to_value in ours (from_value in ref) and may differ.  -> (diffs, violations)"""
    viol, diffs = [], []
    n_ref = len(ref)
    body = list(ours)
    if tail_ok:
        if list(ours[n_ref:]) != list(tail_ok):
            viol.append(f"tail {list(ours[n_ref:])} != allowed {list(tail_ok)}")
        body = list(ours[:n_ref])
    elif len(ours) != n_ref:
        viol.append(f"token count {len(ours)} != {n_ref}")
    flag = None
    for i, (o, t) in enumerate(zip(body, ref)):
        flag = body[i - 1] if i > 0 and body[i - 1].startswith("--") else None
        if mode_flag and flag == mode_flag[0]:
            if t != mode_flag[1] or o != mode_flag[2]:
                viol.append(f"mode flag {flag}: ours {o!r} / ref {t!r}, required {mode_flag[2]!r} / {mode_flag[1]!r}")
            if o != t:
                diffs.append({"pos": i, "flag": flag, "ours": o, "ref": t, "ok": o == mode_flag[2] and t == mode_flag[1], "role": "the one mode flag"})
            continue
        if o == t:
            continue
        ok = flag in ok_flags
        diffs.append({"pos": i, "flag": flag, "ours": o, "ref": t, "ok": bool(ok)})
        if not ok:
            viol.append(f"pos {i} flag {flag}: {o} vs {t}")
    if "--tree" not in body or body[body.index("--tree") + 1] != READ_TREE:
        viol.append(f"--tree is not {READ_TREE}")
    return diffs, viol


def seed_of(arm):
    return int(arm.split("_s")[1])


def t9r_disk_argv(age, k, t1_root=None):
    """the argv.txt the reused T9r rollout of seed k and form actually ran with (next_recov/bhd/out/t1)"""
    return read_argv_file(f"{t1_root or T9R_T1}/{run_key('T9r', age, k)}/argv.txt")


def diff_primary(arm, age, argv=None, t9r_ref=None):
    """T9r (rendered, the blind reference) vs the dose read's T9 argv (ckpt equal); BSM vs the reused T9r argv ON DISK of the same seed and form (ckpt, tag, paths) and vs the dose T9 argv (+ tree).  All must pass."""
    k = seed_of(arm)
    ours = argv or primary_argv(arm, age)
    dose = dose_t9_argv(age, k)
    if arm.startswith("T9r"):
        diffs, viol = diff_tokens(ours, dose, OK_T9R_VS_DOSE)
        return {"arm": arm, "age": age, "n_tokens": len(ours), "diffs_vs_dose_T9_argv": diffs, "violations": viol, "PASS": not viol}
    t9r = t9r_ref if t9r_ref is not None else t9r_disk_argv(age, k)
    d1, v1 = diff_tokens(ours, t9r, OK_BSM_VS_T9R)
    d2, v2 = diff_tokens(ours, dose, OK_BSM_VS_DOSE)
    return {"arm": arm, "age": age, "n_tokens": len(ours), "diffs_vs_T9r_argv": d1, "diffs_vs_dose_T9_argv": d2, "violations": v1 + [f"vs dose T9: {x}" for x in v2], "PASS": not (v1 or v2)}


def blind_name(kind, mode):
    return {("BSM", "cam"): "BSMcam", ("BSM", "off"): "BSMoff", ("T9r", "cam"): "T9rcam", ("T9r", "off"): "T9roff"}[(kind, mode)]


def reference_primary(kind, k):
    return primary_argv(f"{kind}_s{k}", "aged")


def blind_argv(kind, mode, k):
    """the arm's primary aged argv with ONE flag value changed and the tag / out / log paths renamed to the blind folder"""
    flag, frm, to = MODES[mode]
    a = reference_primary(kind, k)
    nm = blind_name(kind, mode)
    out = out_of(nm, "aged", k)
    assert a[a.index(flag) + 1] == frm, (flag, a[a.index(flag) + 1])
    a = set_flag(a, flag, to)
    a = set_flag(a, "--tag", f"{run_key(nm, 'aged', k)}_m10_causal_heads")
    a = set_flag(a, "--out-dir", out)
    a = set_flag(a, "--dump-ticks", out + "/ticks")
    a = set_flag(a, "--readout-log", out + "/ticks/readout_log_replay.json")
    a = set_flag(a, "--rule-log", out + "/ticks/rule_log_replay.npz")
    return a


def diff_blind(kind, mode, k, argv=None):
    ref = reference_primary(kind, k)
    ours = argv or blind_argv(kind, mode, k)
    diffs, viol = diff_tokens(ours, ref, ("--tag",) + PATH_FLAGS, mode_flag=MODES[mode])
    return {"kind": kind, "mode": mode, "seed": k, "n_tokens": len(ours), "diffs_vs_own_primary_argv": diffs, "violations": viol, "PASS": not viol}


def verify(blind=True):
    res = {f"{a}|{g}": diff_primary(a, g) for a in ARMS for g in R.AGES}
    if blind:
        for kind in ("BSM", "T9r"):
            for mode in ("cam", "off"):
                for k in (0, 1):
                    res[f"blind:{kind}:{mode}:s{k}"] = diff_blind(kind, mode, k)
    return res


# ------------------------------------------------------------------------------------ on-disk argv (C5, from the files the rollouts actually ran)
def read_argv_file(path):
    return [ln.rstrip("\n") for ln in open(path, encoding="utf-8") if ln.strip()]


def c5_from_disk(t1_root=T1, t9r_root=None):
    """C5 recomputed from the argv.txt files on disk: BSM (this folder) vs the REUSED T9r (next_recov/bhd/out/t1; same seed and form) allowed ckpt, tag, paths; T9r vs the dose T9 argv allowed tag, tree, paths.  A missing file is a failure."""
    rows, ok = {}, True
    for k in (0, 1):
        for age in ("aged", "fresh"):
            fb, ft = f"{t1_root}/{run_key('BSM', age, k)}/argv.txt", f"{t9r_root or T9R_T1}/{run_key('T9r', age, k)}/argv.txt"
            try:
                b, t = read_argv_file(fb), read_argv_file(ft)
                d, v = diff_tokens(b, t, OK_BSM_VS_T9R)
                d2, v2 = diff_tokens(t, dose_t9_argv(age, k), OK_T9R_VS_DOSE)
                rows[f"{age}_s{k}"] = {"BSM_vs_T9r_diffs": d, "T9r_vs_dose_T9_diffs": d2, "violations": v + [f"T9r vs dose: {x}" for x in v2], "PASS": not (v or v2)}
            except Exception as e:  # noqa: BLE001
                rows[f"{age}_s{k}"] = {"PASS": False, "violations": [repr(e)[:300]]}
            ok &= rows[f"{age}_s{k}"]["PASS"]
    return {"pass": bool(ok), "rollouts": rows}


# ------------------------------------------------------------------------------------ running
def env():
    return R.env()


def free_f_gib(path=HERE):
    import shutil
    return shutil.disk_usage(path).free / 2**30


def run_primary(arm, age, smoke=0):
    """lever 3's run_one with the memory floor left to the driver; F: must have >= 3 GB free (marker STOP_F_DISK_LOW)"""
    import glob
    import subprocess
    import time
    if arm.startswith("T9r"):
        raise SystemExit("REFUSED: T9r is the B-hd read's control, reused in place (next_recov/bhd/out/t1, frozen by T9R_CONTROL_MANIFEST.json); this driver never rolls it")
    bad = R.check_form_inputs()
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    C.require_inputs()
    ck = R.ckpt_of(arm)
    if not os.path.isfile(ck):
        raise SystemExit(f"REFUSED: checkpoint missing {ck}")
    if free_f_gib() < F_FLOOR_GIB:
        raise SystemExit(f"STOP_F_DISK_LOW: F: free {free_f_gib():.2f} GiB < {F_FLOOR_GIB}")
    out = R.out_dir(arm, age, smoke=bool(smoke))
    if os.path.exists(out + "/T1_DONE") and not smoke:
        print("skip (done)", out)
        return 0
    argv = R.render(arm, age, out=out, nwin=smoke)
    if not smoke:
        d = diff_primary(arm, age, argv)
        if not d["PASS"]:
            raise SystemExit("REFUSED: argv violates the B-s argv rule: " + "; ".join(d["violations"]))
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(HERE + "/tmp", exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(argv) + "\n")
    t = time.time()
    with open(out + "/t1.log", "a", encoding="utf-8") as lf:
        rc = subprocess.run(argv, env=env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8").returncode
    name = R.run_name(arm, age)
    nd = len(glob.glob(f"{out}/dump_{name}_m10_causal_heads/ep*.npz"))
    want = len(json.load(open(C.INPUTS["grid_p30"][0] if age == "aged" else C.INPUTS["eval_grid"][0]))["order"]) if not smoke else None
    print(f"{arm} {age} rc {rc} dump_files {nd} wall_s {round(time.time() - t, 1)}")
    if rc != 0 or (want is not None and nd != want):
        raise SystemExit(f"ROLLOUT FAILED rc {rc} dump_files {nd} expected {want}")
    if not smoke:
        open(out + "/T1_DONE", "w").write("ok\n")
    return 0


def blind_cmd(kind, mode, k):
    """offset_replay.py with the blind argv written to <out>/argv.txt: one run yields the dump AND the record"""
    a = blind_argv(kind, mode, k)
    d = diff_blind(kind, mode, k, a)
    if not d["PASS"]:
        raise SystemExit("REFUSED: blind argv: " + "; ".join(d["violations"]))
    out = a[a.index("--out-dir") + 1]
    nm = blind_name(kind, mode)
    rec = f"{HERE}/replay/REC_{nm}_s{k}.npz"
    return a, out, rec, [C.PY, "-I", NR + "/offset_replay.py", out + "/argv.txt", out, rec]


def write_blind_argv(kind, mode, k):
    a, out, rec, cmd = blind_cmd(kind, mode, k)
    if free_f_gib() < F_FLOOR_GIB:
        raise SystemExit(f"STOP_F_DISK_LOW: F: free {free_f_gib():.2f} GiB < {F_FLOOR_GIB}")
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(os.path.dirname(rec), exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
    return out, rec, cmd


def main():
    a = sys.argv[1:]
    if a[:1] == ["--diff"]:
        res = verify()
        ok = all(v["PASS"] for v in res.values())
        json.dump({"note": "T9r argv vs the dose read's T9 argv (checkpoint equal; allowed: tag, --tree -> read_tree_l2b, out / log paths); BSM argv vs T9r's of the same seed and form (allowed: checkpoint, tag, out / log paths) and vs the dose T9 argv (+ tree); "
                           "blind argvs vs the arm's own primary argv (exactly one mode flag value)",
                   "all_pass": ok, "n_runs": len(res), "rollouts": res}, open(HERE + "/ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", ok, "n", len(res))
        for k, v in res.items():
            if not v["PASS"]:
                print("FAIL", k, v["violations"][:3])
        return 0 if ok else 1
    if a[:1] == ["--dry"]:
        for ar, ag in ([(a[1], a[2])] if len(a) >= 3 else [(x, y) for x in ARMS for y in R.AGES]):
            print(f"## {ar} {ag}\n" + " ".join(primary_argv(ar, ag)))
        return 0
    if a[:1] == ["--blind-cmd"]:
        print(" ".join(blind_cmd(a[1], a[2], int(a[3]))[3]))
        return 0
    if len(a) >= 2 and a[0] in ARMS and a[1] in R.AGES:
        smoke = int(a[a.index("--smoke") + 1]) if "--smoke" in a else 0
        return run_primary(a[0], a[1], smoke)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
