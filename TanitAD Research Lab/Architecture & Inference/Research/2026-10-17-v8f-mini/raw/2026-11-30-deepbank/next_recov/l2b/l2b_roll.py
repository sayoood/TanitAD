"""l2b_roll.py -- PREREG_L2_B + AM1: the CPU rollouts of the L2B read.
  primary  : L2B_s0 / L2B_s1 x {fresh RR50E1, aged RR50E1P30}: lever 3's l3_roll.render with the checkpoint C:/Users/Admin/lever3/runs/L2B_sK/train/ckpt_last.pt and --tree read_tree_l2b.
  C1       : T6_s0's banked aged argv through read_tree_l2b (head off), --max-windows 64 (the tool's evenly spaced subset), compared to T6_s0's banked dump.
  blind    : aged P30 only, BOTH arms (L2B, T6) x both seeds x two modes (AM1): camera-frozen = the arm's primary argv with `--scene logged` -> `--scene frozen`; band-off = `--limit causal` -> `--limit off`.
             Exactly that one flag value differs (plus the tag and the out / log paths).  A blind run goes through next_recov/offset_replay.py (same wrapper, same argv, plus the record of the own and the logged
             track): under a blind mode the PRE-ROLL ITSELF changes (the wrapper passes the scene / limit mode to the pre-roll rollout), so the own pose at the aged state is the blind run's own and the
             reference track of the along / cross read must come from its record, not from the primary's replay.  One run yields the dump AND the record.
Argv rule (PREREG 3): each L2B rollout's argv equals T6's banked argv of the same seed and form except the checkpoint, the tag, the out / log / dump paths and --tree (-> read_tree_l2b).  Refused otherwise (ARGV_DIFF.json).
Dump folder names: I10<KIND>_<FORM>_s<k> with KIND in {L2B, T6c1, L2Bcam, L2Boff, T6cam, T6off}; the tool's tag is I10<KIND>_<FORM>_s<k>_m10_causal_heads.
usage: python -I l2b_roll.py --diff | --dry | ARM AGE [--smoke N] | --c1 | --blind KIND MODE SEED"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"
RUNS = "C:/Users/Admin/lever3/runs"
READ_TREE = DB + "/read_tree_l2b"
T6_T1 = DB + "/read/out/t1"
OUT = HERE + "/out"
T1 = OUT + "/t1"
os.environ["L3_OUT"] = OUT
sys.path.insert(0, L3READ)
import l3_read_common as C  # noqa: E402

ARMS = ("L2B_s0", "L2B_s1")
C.ARMS = ARMS
C.TREE = READ_TREE
import l3_roll as R  # noqa: E402

R.HERE, R.OUT = HERE, OUT
R.ckpt_of = lambda arm: f"{RUNS}/{arm}/train/ckpt_last.pt"
FORM = R.FORM                                     # {"fresh": "RR50E1", "aged": "RR50E1P30"}
PATH_FLAGS = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")
OK_FLAGS = ("--ckpt", "--tag", "--tree") + PATH_FLAGS
MODES = {"cam": ("--scene", "logged", "frozen"), "off": ("--limit", "causal", "off")}
BLIND_KINDS = {"L2B": ("L2Bcam", "L2Boff"), "T6": ("T6cam", "T6off")}
C1_N_WINDOWS = 64


def run_key(kind, age, k):
    return f"I10{kind}_{FORM[age]}_s{k}"


def out_of(kind, age, k, root=None):
    return f"{root or T1}/{run_key(kind, age, k)}"


def banked_argv(age, k):
    """T6's banked argv of the same seed and form (the argv that produced the banked dump)"""
    f = f"{T6_T1}/I10T6_{FORM[age]}_s{k}/argv.txt"
    return [ln.rstrip("\n") for ln in open(f, encoding="utf-8") if ln.strip()]


def set_flag(argv, flag, value):
    a = list(argv)
    i = a.index(flag)
    a[i + 1] = value
    return a


def primary_argv(arm, age, out=None):
    """the L2B rollout argv: lever 3's renderer, the read tree swapped for read_tree_l2b (C.TREE), the arm's checkpoint"""
    return R.render(arm, age, out=out)


# ------------------------------------------------------------------------------------ the argv rule
def diff_tokens(ours, ref, ok_flags=OK_FLAGS, tail_ok=(), mode_flag=None):
    """token by token.  only the flags in ok_flags may differ; `tail_ok` = extra tokens ours may carry after ref's last token (the C1 --max-windows pair).
    mode_flag = (flag, from_value, to_value): that flag MUST read to_value in ours (and from_value in ref) and may differ.  -> (diffs, violations)"""
    viol, diffs = [], []
    n_ref = len(ref)
    body = list(ours)
    if tail_ok:
        if list(ours[n_ref:]) != list(tail_ok):
            viol.append(f"tail {list(ours[n_ref:])} != allowed {list(tail_ok)}")
        body = list(ours[:n_ref])
    elif len(ours) != n_ref:
        viol.append(f"token count {len(ours)} != {n_ref}")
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
    if flag_tree_bad(body):
        viol.append(f"--tree is not {READ_TREE}")
    return diffs, viol


def flag_tree_bad(a):
    if "--tree" not in a:
        return True
    return a[a.index("--tree") + 1] != READ_TREE


def diff_primary(arm, age, argv=None):
    k = int(arm.split("_s")[1])
    ours = argv or primary_argv(arm, age)
    diffs, viol = diff_tokens(ours, banked_argv(age, k))
    return {"arm": arm, "age": age, "n_tokens": len(ours), "diffs_vs_T6_banked_argv": diffs, "violations": viol, "PASS": not viol}


def blind_name(kind, mode):
    return {("L2B", "cam"): "L2Bcam", ("L2B", "off"): "L2Boff", ("T6", "cam"): "T6cam", ("T6", "off"): "T6off"}[(kind, mode)]


def reference_primary(kind, k):
    """the arm's own primary aged argv: L2B -> the rendered one; T6 -> T6's banked argv with --tree -> read_tree_l2b (the same tree every new rollout runs under)"""
    if kind == "L2B":
        return primary_argv(f"L2B_s{k}", "aged")
    return set_flag(banked_argv("aged", k), "--tree", READ_TREE)


def blind_argv(kind, mode, k):
    """the arm's primary aged argv with ONE flag value changed (AM1) and the tag / out / log paths renamed to the blind folder.  The two log paths carry the names offset_replay.py rewrites them to."""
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
    if kind == "T6":
        pass                                                           # the T6 checkpoint is the banked argv's own
    return a


def diff_blind(kind, mode, k, argv=None):
    ref = reference_primary(kind, k)
    ours = argv or blind_argv(kind, mode, k)
    diffs, viol = diff_tokens(ours, ref, mode_flag=MODES[mode])
    return {"kind": kind, "mode": mode, "seed": k, "n_tokens": len(ours), "diffs_vs_own_primary_argv": diffs, "violations": viol, "PASS": not viol}


def c1_argv():
    """C1: T6_s0's banked aged argv through read_tree_l2b (head off, the T6 checkpoint), the tool's --max-windows 64; out under l2b/c1"""
    a = set_flag(banked_argv("aged", 0), "--tree", READ_TREE)
    out = HERE + "/c1/" + run_key("T6c1", "aged", 0)
    a = set_flag(a, "--tag", f"{run_key('T6c1', 'aged', 0)}_m10_causal_heads")
    a = set_flag(a, "--out-dir", out)
    a = set_flag(a, "--dump-ticks", out + "/ticks")
    a = set_flag(a, "--readout-log", out + "/ticks/readout_log_c1.json")
    a = set_flag(a, "--rule-log", out + "/ticks/rule_log_c1.npz")
    return a + ["--max-windows", str(C1_N_WINDOWS)]


def diff_c1(argv=None):
    ours = argv or c1_argv()
    diffs, viol = diff_tokens(ours, banked_argv("aged", 0), tail_ok=("--max-windows", str(C1_N_WINDOWS)))
    return {"n_tokens": len(ours), "diffs_vs_T6_s0_banked_argv": diffs, "violations": viol, "PASS": not viol}


def verify():
    res = {f"{a}|{g}": diff_primary(a, g) for a in ARMS for g in R.AGES}
    for kind in ("L2B", "T6"):
        for mode in ("cam", "off"):
            for k in (0, 1):
                res[f"blind:{kind}:{mode}:s{k}"] = diff_blind(kind, mode, k)
    res["c1:T6_s0"] = diff_c1()
    return res


# ------------------------------------------------------------------------------------ running
def env():
    return R.env()


def run_primary(arm, age, smoke=0):
    """lever 3's run_one, except the memory floor is the driver's (run_one hard-codes 12 GB; the L2B driver's START is 11 GiB and the driver is the gate): everything else is run_one's"""
    import glob
    import subprocess
    import time
    bad = R.check_form_inputs()
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    C.require_inputs()
    ck = R.ckpt_of(arm)
    if not os.path.isfile(ck):
        raise SystemExit(f"REFUSED: checkpoint missing {ck}")
    out = R.out_dir(arm, age, smoke=bool(smoke))
    if os.path.exists(out + "/T1_DONE") and not smoke:
        print("skip (done)", out)
        return 0
    argv = R.render(arm, age, out=out, nwin=smoke)
    if not smoke:
        d = diff_primary(arm, age, argv)
        if not d["PASS"]:
            raise SystemExit("REFUSED: argv differs from T6's banked argv beyond ckpt / tag / paths / tree: " + "; ".join(d["violations"]))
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


def run_c1():
    """the C1 rollout (read_tree_l2b, T6_s0's checkpoint, 64 windows); the comparison itself is l2b_read.c1_compare"""
    import subprocess
    bad = R.check_form_inputs()
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    C.require_inputs()
    argv = c1_argv()
    d = diff_c1(argv)
    if not d["PASS"]:
        raise SystemExit("REFUSED: C1 argv: " + "; ".join(d["violations"]))
    out = argv[argv.index("--out-dir") + 1]
    if os.path.exists(out + "/T1_DONE"):
        print("skip (done)", out)
        return 0
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(HERE + "/tmp", exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(argv) + "\n")
    with open(out + "/t1.log", "a", encoding="utf-8") as lf:
        rc = subprocess.run(argv, env=env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8").returncode
    print("C1 rollout rc", rc)
    if rc != 0:
        raise SystemExit(f"C1 ROLLOUT FAILED rc {rc}")
    open(out + "/T1_DONE", "w").write("ok\n")
    return 0


def blind_cmd(kind, mode, k):
    """the command that makes one blind dump AND its record: offset_replay.py with the blind argv written to <out>/argv.txt (the dump lands in <out>/dump_<tag>/)"""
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
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(os.path.dirname(rec), exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
    return out, rec, cmd


def main():
    a = sys.argv[1:]
    if a[:1] == ["--diff"]:
        res = verify()
        ok = all(v["PASS"] for v in res.values())
        json.dump({"note": "argv of each L2B rollout vs T6's banked argv of the same seed and form (token by token; allowed: ckpt, tag, out / log / dump paths, --tree); blind argvs vs the arm's own primary argv (exactly one mode flag value); C1 vs T6_s0's banked argv (+ --max-windows 64)",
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
    if a[:1] == ["--c1"]:
        return run_c1()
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
