#!/usr/bin/env python3
"""Seed-replicate launch-gate tests (CPU, no data).  Prints ZZTEST_PASS.

  R1 ARGV DIFF: C0r2 vs C0, S1E1 vs S1E, S1Z1 vs S1Z, S1ZSM1 vs S1ZSM differ in the VALUE of --seed and of --out and in nothing else (lambda included: the parent's measured weight is carried over)
  R2 the legal argv of each replicate passes its profile; the parent's own argv, a replicate with the parent's seed, any other seed, a lane flag, a missing lambda, a calibrate flag: refused
  R3 FINGERPRINTS: refe_s1z_p6 (5c3bff457aa3bf1e) and refe_scorer1p6 (e74d64617f514d35) unmoved, the old profile key sets unchanged, the two new profiles stable (no function / address in them)
  R4 refusals: an unknown arm (rep_argv, the pod script, the chain); a replicate whose seed equals its parent's (the table, rep_argv, the gate, the pod script) -- each refused
  R5 the scripts: bash -n on every script; rep_pod.sh MODE=argv equals launch_gate.rep_argv AND the parent's pod script with --seed/--out swapped; the chain reuses the existing wait functions, has no
     calibrate stage, no human gate, no lane, pauses nothing; the pause script resumes P7 on every path after the stop
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json  # noqa: E402
import torch  # noqa: E402,F401
import gate_token as GT  # noqa: E402
import launch_gate as L  # noqa: E402

PC, PZ, PM = L.PROFILES["refe_rep_p6"], L.PROFILES["refe_rep_s1z_p6"], L.PROFILES["refe_rep_s1zsm_p6"]
SHA = {L.SCORER1P6_CKPT: L.SCORER1P6_CKPT_SHA256}
for _root in (L.SCORER1P6_ROOT, L.S1Z_ROOT, L.S1ZSM_ROOT):
    for _k, _f in (("--navtest-logs", _root + "/navtest_ids/navtest_logs.json"), ("--navtest-tokens", _root + "/navtest_ids/navtest_tokens.txt.gz")):
        SHA[_f] = L.SCORER1_NAVTEST_SHA256[_k]


def fake_sha(path):
    if path in SHA:
        return SHA[path]
    raise FileNotFoundError(path)


L.sha256_of_file = fake_sha
PROF_OF = {"C0r2": PC, "S1E1": PC, "S1Z1": PZ, "S1ZSM1": PM}
WP, WZ = 0.37, 0.41                                       # stand-ins for the parents' measured lambdas
WM = 0.43                                                 # stand-in for S1ZSM's measured speed-neutral lambda_z
W_OF = {"C0": None, "C0r2": None, "S1E": WP, "S1E1": WP, "S1Z": WZ, "S1Z1": WZ, "S1ZSM": WM, "S1ZSM1": WM}
PARENT_ARGV = {"C0": lambda: L.scorer1p6_argv("C0"), "S1E": lambda: L.scorer1p6_argv("S1E", WP), "S1Z": lambda: L.s1z_argv("S1Z", twin_w=WZ),
              "S1ZSM": lambda: L.s1zsm_argv("S1ZSM", twin_w=WM)}


def refusals(argv, prof):
    return L.profile_refusals(prof, argv)


def has(rs, needle):
    return any(needle in r for r in rs)


def swap(argv, flag, *vals):
    out, i, done = [], 0, False
    while i < len(argv):
        if argv[i] == flag:
            out += [flag] + list(vals)
            done = True
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                i += 1
            continue
        out.append(argv[i])
        i += 1
    return out if done else out + [flag] + list(vals)


def drop(argv, flag):
    out, i = [], 0
    while i < len(argv):
        if argv[i] == flag:
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                i += 1
            continue
        out.append(argv[i])
        i += 1
    return out


def pairs(toks):
    return sorted((f, tuple(v)) for f, v in GT.flag_pairs(list(toks)))


def differing_flags(a, b):
    da, db = {}, {}
    for f, v in GT.flag_pairs(list(a)):
        da.setdefault(f, []).append(tuple(v))
    for f, v in GT.flag_pairs(list(b)):
        db.setdefault(f, []).append(tuple(v))
    return {f for f in set(da) | set(db) if da.get(f) != db.get(f)}


# ---- R1 the argv diff
PARENT_OF = {"C0r2": "C0", "S1E1": "S1E", "S1Z1": "S1Z", "S1ZSM1": "S1ZSM"}
for arm, parent in PARENT_OF.items():
    ra, pa = L.rep_argv(arm, W_OF[arm]), PARENT_ARGV[parent]()
    assert len(ra) == len(pa), (arm, len(ra), len(pa))
    assert differing_flags(ra, pa) == {"--seed", "--out"}, (arm, differing_flags(ra, pa))
    d = [(i, x, y) for i, (x, y) in enumerate(zip(ra, pa)) if x != y]
    assert len(d) == 2 and {pa[i - 1] for i, _, _ in d} == {"--seed", "--out"}, (arm, d)               # exactly two tokens differ, by position: the VALUES of --seed and --out
    assert ra[ra.index("--seed") + 1] == str(L.REP_ARMS[arm]["seed"]) and pa[pa.index("--seed") + 1] == "0"
    assert ra[ra.index("--out") + 1] == L.REP_ROOT + "/" + arm.lower() and L.REP_ROOT != L.SCORER1P6_ROOT != L.S1Z_ROOT
    assert ra[:ra.index("--out")].count("--seed") == 1
    assert "--max-updates" in ra and ra[ra.index("--max-updates") + 1] == "400"                        # the same 400 updates as the parent
    assert ra[ra.index("--navtest-logs") + 1] == pa[pa.index("--navtest-logs") + 1] and ra[ra.index("--ckpt") + 1] == L.SCORER1P6_CKPT, "navtest lists and checkpoint are the parent's"
    # without the lambda: still the same two-value diff
    pin = L.scorer1p6_argv(parent) if parent in ("C0", "S1E") else L.s1zsm_argv(parent) if parent == "S1ZSM" else L.s1z_argv(parent)               # the pin without lambda
    assert differing_flags(L.rep_argv(arm), pin) == {"--seed", "--out"}
assert "--twin-speed-neutral" in L.rep_argv("S1ZSM1", WM) and "--twin-speed-neutral" not in L.rep_argv("S1Z1", WZ), "S1ZSM1 keeps the lever, S1Z1 does not have it"
assert L.rep_argv("S1ZSM1", WM)[L.rep_argv("S1ZSM1", WM).index("--twin-w") + 1] == str(WM) and L.REP_ARMS["S1ZSM1"]["seed"] == 1 and L.S1ZSM_ARM_SEED["S1ZSM"] == 0
assert L.S1ZSM_SN_SPEC == {"dv": 0.15, "seed": 20261107} and "--twin-speed-neutral" in L.PROFILES["refe_rep_s1zsm_p6"]["required_flags"] and L.PROFILES["refe_rep_s1zsm_p6"]["sn_spec"] == L.S1ZSM_SN_SPEC     # the generator seed is NOT a flag: it cannot differ
print("R1 ok (the four replicates differ from their parents in --seed and --out only)")

# ---- R2 legal / refused argvs
for arm in L.REP_ARMS:
    A, P = L.rep_argv(arm, W_OF[arm]), PROF_OF[arm]
    assert refusals(A, P) == [], (arm, refusals(A, P))
    assert any(a in P["arm_seed"] for a in [arm]) and P["arm_seed"][arm] == L.REP_ARMS[arm]["seed"]
    par = PARENT_ARGV[PARENT_OF[arm]]()
    assert refusals(par, P), (arm, "the parent's own argv (parent out dir) must be refused by the replicate profile")
    same = swap(A, "--seed", "0")
    rs = refusals(same, P)
    assert has(rs, "--seed") and has(rs, "parent"), (arm, rs)                                      # the parent's seed on the replicate's out dir: refused, naming the parent
    assert has(refusals(swap(A, "--seed", "7"), P), "requires --seed"), arm
    assert has(refusals(A + ["--lane-head"], P), "--lane-head") and has(refusals(A + ["--pair-calibrate"], P), "pair-calibrate")
    assert refusals(swap(A, "--out", L.REP_ROOT + "/other"), P), arm
    SHA[L.SCORER1P6_CKPT] = "0" * 64
    assert has(refusals(A, P), "registered P6 checkpoint"), arm
    SHA[L.SCORER1P6_CKPT] = L.SCORER1P6_CKPT_SHA256
    assert refusals(A, P) == []
assert has(refusals(drop(L.rep_argv("S1E1", WP), "--pair-w"), PC), "--pair-w") and has(refusals(drop(L.rep_argv("S1Z1", WZ), "--twin-w"), PZ), "--twin-w")
assert has(refusals(L.rep_argv("C0r2") + ["--pair-w", "0.3"], PC), "control"), "C0r2 is a control: no --pair-* flag"
assert refusals(drop(L.rep_argv("S1Z1", WZ), "--twin-topk"), PZ) and refusals(swap(L.rep_argv("S1Z1", WZ), "--twin-heads", "NC,DAC"), PZ)
assert refusals(swap(L.rep_argv("S1E1", WP), "--pair-heads", "NC,DAC,TTC"), PC), "S1E1 keeps S1E's heads"
assert refusals(L.rep_argv("C0r2", None) + ["--twin-w", "0.1"], PC), "a stray lever on the control is refused by the pin"
# the replicate arms are not arms of the parents' profiles (their out dirs are the parents' only)
assert refusals(L.rep_argv("S1E1", WP), L.PROFILES["refe_scorer1p6"]) and refusals(L.rep_argv("S1Z1", WZ), L.PROFILES["refe_s1z_p6"])
assert has(refusals(drop(L.rep_argv("S1ZSM1", WM), "--twin-w"), PM), "--twin-w")
nosn = drop(L.rep_argv("S1ZSM1", WM), "--twin-speed-neutral")
assert has(refusals(nosn, PM), "--twin-speed-neutral"), "an S1ZSM1 argv without the lever is S1Z1 and is refused"
assert refusals(L.rep_argv("S1ZSM1", WM), PZ) and refusals(L.rep_argv("S1Z1", WZ), PM), "the S1Z and S1ZSM replicate profiles do not accept each other's argv"
assert refusals(L.rep_argv("S1ZSM1", WM), L.PROFILES["refe_s1zsm_p6"]) and refusals(L.rep_argv("S1ZSM1", WM), PC)
assert refusals(drop(L.rep_argv("S1ZSM1", WM), "--twin-topk"), PM) and refusals(swap(L.rep_argv("S1ZSM1", WM), "--twin-heads", "NC,DAC"), PM)
print("R2 ok")


# ---- R3 fingerprints
def fp(n):
    return hashlib.sha256(repr(sorted(L.PROFILES[n].items())).encode()).hexdigest()


assert fp("refe_s1z_p6").startswith("5c3bff457aa3bf1e"), fp("refe_s1z_p6")[:16]
assert fp("refe_s1zsm_p6").startswith("86380fbb786daa75") and fp("refe_rep_p6").startswith("dd348f44c9638f1a") and fp("refe_rep_s1z_p6").startswith("2356afd4efeeb52a"), "S1ZSM and the two older replicate profiles unmoved"
assert fp("refe_scorer1p6").startswith("e74d64617f514d35"), fp("refe_scorer1p6")[:16]
for n in ("refe_rep_p6", "refe_rep_s1z_p6", "refe_rep_s1zsm_p6"):
    r = repr(sorted(L.PROFILES[n].items()))
    assert fp(n) == fp(n) and "function" not in r and "0x" not in r, n
assert len({fp(n) for n in ("refe_rep_p6", "refe_rep_s1z_p6", "refe_rep_s1zsm_p6", "refe_s1zsm_p6")}) == 4 and fp("refe_rep_p6") != fp("refe_rep_s1z_p6") != fp("refe_s1z_p6") and fp("refe_rep_p6") != fp("refe_scorer1p6")
assert len(L.PROFILES) == 82 and len(set(L.PROFILES) - {"refe_ss_s0red", "refe_ss_s1", "refe_l2p_s0red", "refe_l2p_s1", "refe_l2pbce_s0red", "refe_ssbce_s0red", "refe_l2bce_s0red", "refe_l2bce_s1", "refe_l2bcelr_s0red", "refe_field_p7", "refe_field_p7_ctrl", "refe_field_p7_ctrl_s1", "refe_field_p7_s1", "refe_p5c", "refe_p5c_c0", "refe_p5c_c0r", "refe_rep_p6", "refe_rep_s1z_p6", "refe_s1zsm_p6", "refe_rep_s1zsm_p6", "refe_dose_s1z_p6", "refe_div_p6", "refe_vdac_p6", "refe_scorerft_t", "refe_scorerft_c", "refe_scorerft_t_s1", "refe_scorerft_c_s1", "refe_scorerft_p", "refe_scorerft_p_s1", "refe_p5c_c1r", "refe_safehead_s0", "refe_safehead_s1", "refe_safehead_red", "refe_shmlp_s0", "refe_shmlp_s1", "refe_shmlp_red", "refe_ephead_s0", "refe_ephead_s1", "refe_ephead_red", "refe_ds_sh_s0", "refe_ds_sh_s1", "refe_ds_sh_red", "refe_ds_ep_s0", "refe_ds_ep_s1", "refe_ds_ep_red", "refe_vdt_s0", "refe_vdt_s1", "refe_vdt_shuf", "refe_vagt_f0", "refe_vagt_f8", "refe_vagt_f8_s1", "refe_vagt_f8_shuf", "refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep", "refe_l2_s0", "refe_l2_s1", "refe_l2_red", "refe_l2_s0red", "refe_level3_s0", "refe_level3_s1", "refe_level3_red", "refe_level3_s0red"}) == 19, len(L.PROFILES)          # S1ZSM (PREREG_S1ZSM_P6) added refe_s1zsm_p6  # + the 4 SCORER-FT profiles (PREREG_SCORER_FT, PI 2026-11-20)  # + refe_p5c_c1r (C1's seed-1 replicate, PI go 2026-11-20)  # + the 3 SAFE-HEAD profiles (PREREG_SAFEHEAD, 2026-11-27)  # + the 6 L2-NEXT profiles (PREREG_SHMLP, PREREG_EPHEAD, 2026-11-27)  # + the 6 DATA-SCALE profiles (PREREG_DATASCALE, 2026-11-28)  # + the 3 VDT profiles (PREREG_VDAC_TRK B1, 2026-11-28)  # + the 4 VAGT-TRK profiles (PREREG_VAGT_TRK, 2026-11-29)  # + the 3 VAGT-FORECAST profiles (PREREG_VAGT_FORECAST, 2026-12-01)  # + the 4 LEVEL 2 profiles (PREREG_LEVEL2, 2026-12-02)  # + the 4 LEVEL 3 profiles (refe_level3_*, 2026-12-03)  # + the 2 REFe-BCE profiles (refe_l2pbce_s0red, refe_ssbce_s0red; PREREG_REFE_BCE, 2026-12-12)
assert PC["suite"][-1] == {"script": "test_rep_gate.py", "token": "ZZTEST_PASS"} and PZ["suite"][-1] == PC["suite"][-1] == PM["suite"][-1] and PC["suite"][:-1] == L.SCORER1P6_SUITE and PZ["suite"][:-1] == L.S1Z_SUITE and PM["suite"][:-1] == L.S1ZSM_SUITE
for k in ("data_pin", "data_expect", "ckpt_sha256", "navtest_sha256", "required_flags", "recipe", "forbidden_flags"):
    assert PC[k] == L.PROFILES["refe_scorer1p6"][k] and PZ[k] == L.PROFILES["refe_s1z_p6"][k], k
for k in ("data_pin", "data_expect", "ckpt_sha256", "navtest_sha256", "required_flags", "recipe", "forbidden_flags", "twin_spec", "sn_spec"):
    assert PM[k] == L.PROFILES["refe_s1zsm_p6"][k], k      # data pin, checkpoint, navtest lists = the parents'
print("R3 ok (refe_s1z_p6 = %s..., refe_scorer1p6 = %s..., refe_s1zsm_p6 = %s..., rep_p6 = %s..., rep_s1z_p6 = %s..., NEW rep_s1zsm_p6 = %s...)" % (fp("refe_s1z_p6")[:16], fp("refe_scorer1p6")[:16], fp("refe_s1zsm_p6")[:16], fp("refe_rep_p6")[:16], fp("refe_rep_s1z_p6")[:16], fp("refe_rep_s1zsm_p6")[:16]))

# ---- R4 refusals
for bad in ("C0", "C0r", "S1E", "S1Z", "S1", "C0r3", "", "c0r2", "S1ZSM", "S1ZSM2", "s1zsm1"):
    try:
        L.rep_argv(bad)
    except KeyError:
        pass
    else:
        raise AssertionError("an unknown arm %r was accepted" % bad)
assert L.rep_arm_refusals({k: dict(v) for k, v in L.REP_ARMS.items()}) == []
for arm in L.REP_ARMS:
    t = {arm: dict(L.REP_ARMS[arm], seed=0)}
    assert has(L.rep_arm_refusals(t), "equals its parent") and has(L.rep_arm_refusals(t), "floor of 0.0"), arm
assert has(L.rep_arm_refusals({"X": {"parent": "C0", "family": "p6", "seed": 1}, "C0r2": {"parent": "nope", "family": "p6", "seed": 2}}), "not an arm")
assert has(L.rep_arm_refusals({"C0r": {"parent": "C0", "family": "p6", "seed": 5}}), "registered parent arm")
assert has(L.rep_arm_refusals({"Q": {"parent": "C0", "family": "p6", "seed": "1"}}), "not an int")
saved = dict(L.REP_ARMS["S1E1"])
L.REP_ARMS["S1E1"]["seed"] = 0
try:
    L.rep_argv("S1E1", WP)
except ValueError as e:
    assert "equals its parent" in str(e)
else:
    raise AssertionError("rep_argv built a replicate with its parent's seed")
finally:
    L.REP_ARMS["S1E1"].update(saved)
assert L.rep_argv("S1E1", WP)[L.rep_argv("S1E1", WP).index("--seed") + 1] == "1"
print("R4 ok")

# ---- R5 the scripts
bash = None
for cand in ("C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/usr/bin/bash.exe"):
    if os.path.exists(cand):
        bash = cand
        break
bash = bash or shutil.which("bash")
pod, chain, pause = (os.path.join(HERE, n) for n in ("rep_pod.sh", "rep_chain.sh", "rep_pause_p7.sh"))
chain_z, chain_old = os.path.join(HERE, "s1z_chain.sh"), os.path.join(HERE, "scorer1p6_chain.sh")
for f in (pod, chain, pause, chain_z, chain_old):
    assert os.path.exists(f), f
    assert b"\r" not in open(f, "rb").read(), "LF only: " + f
    assert os.path.basename(f).split(".")[0].lower() not in ("aux", "con", "prn", "nul"), f
ctext = open(chain, "rb").read().decode("utf-8")
joined = "\n".join(ln for ln in ctext.split("\n") if not ln.lstrip().startswith("#"))
assert "STAGE0_READING" not in joined and "P6_SPEED_READING" not in joined and "lane" not in joined.lower(), "no human gate, no lane"
assert "refe-plan-p6" not in joined and "refe-plan-p7" not in joined and "refe-plan-scorer1p6" not in joined and "refe-plan-s1z" not in joined and "refe-plan-s1zsm" not in joined, "own package dir only"
assert "$DATA/refe_rep" in joined and 'ROOT=$DATA/refe_rep' in joined and "--profile $PROFILE" in joined and "PROFILE=refe_rep_p6" in joined and "PROFILE=refe_rep_s1z_p6" in joined and "PROFILE=refe_rep_s1zsm_p6" in joined
assert "--pair-calibrate" not in joined and "MODE=calibrate" not in joined and "calibrate_s1" in joined, "no calibrate stage; only the parent's lambda is READ"
assert '--prefix "rep/$LA"' in joined and "ZZREP_CHAIN_DONE" in joined and "adb5aafd4fb8abdfd1a53d9cc5ff865a89bd20f9008c701cf5d308dac595abed" in ctext and "8c7b6b697b94ccf1a4781a727ed28c10ed8b11878c33eeb2d016a507b36efa69" in ctext and L.S1ZSM_CARD_SHA256 in ctext
assert not re.search(r"\bkill -|SIGSTOP|SIGCONT|pkill|taskkill|ZZP7|P7_PAUSE|pause_p7|resume_p7|lane_pause|lane_restart|refe_p7/", joined), "the chain neither pauses nor resumes P7 (it only READS the P7 chain lock)"
assert "--max-updates" not in joined and "--seed" not in joined, "the chain builds no argv of its own: rep_pod.sh does"
assert L.S1Z_CARD_SHA256 in ctext and L.SCORER1P6_CARD_SHA256 in ctext and L.SCORER1P6_CKPT_SHA256 in ctext
for g in ("nobalance epbalance droploss", "noradius notopk droploss", "noband nosnbalance droploss noradius notopk", "GATEK=G16", "GATEK=G18"):
    assert g in joined, g
assert "gate_is $OUT/mutate_$MUT.log $GATEK ok false" in joined
assert '[ "$ARMN" = "S1ZSM1" ] && { MUTS="noband nosnbalance droploss noradius notopk"; GATEK=G18; }' in joined and "refe_s1zsm" in re.search(r"others_hold\(\) \{.*?^\}", joined, re.S | re.M).group(0)
assert 'd.get("speed_neutral") is True and d.get("sn_dv")==0.15 and d.get("sn_balance") is True and d.get("sn_seed")==20261107' in joined, "the chain refuses a lambda_z that was not measured speed-neutral"
assert "speed_neutral\") is True for r in rows" in joined and "kept_F" in joined and "out_of_band" in joined, "the run check reads the speed-neutral facts"
assert "S1ZSM_WS=$WS" in open(pod, encoding="utf-8").read(), "rep_pod.sh points the parent script's workspace override at the sandbox too"


def fn_body(text, name):
    m1 = re.search(r"^%s\(\) \{.*$" % re.escape(name), text, re.M)
    if m1 and "; }" in m1.group(0):
        return m1.group(0)
    m = re.search(r"^%s\(\) \{.*?^\}" % re.escape(name), text, re.S | re.M)
    assert m, name
    return m.group(0)


zt, old_text = open(chain_z, "rb").read().decode("utf-8"), open(chain_old, "rb").read().decode("utf-8")
norm = lambda t: t.replace("S1Z_", "REP_")          # noqa: E731
for name in ("gpu_busy", "lock_held", "wait_clear"):
    assert norm(fn_body(zt, name)) == fn_body(ctext, name), name                           # the wait for no chain lock and an idle GPU is the existing function, byte for byte
assert norm(fn_body(zt, "others_hold")).replace("refe_p7 refe_scorer1p6; do", "refe_p7 refe_scorer1p6 refe_s1z refe_s1zsm; do") == fn_body(ctext, "others_hold"), "others_hold differs by exactly the two added locks"
for name in ("gate_is", "stage_done", "stage_mark", "tree_sha"):
    assert fn_body(zt, name).replace("S1Z_", "REP_") == fn_body(ctext, name) or name == "gate_is" and fn_body(old_text, name) == fn_body(ctext, name), name
ptext = open(pause, "rb").read().decode("utf-8")
assert "trap 'resume_p7' EXIT" in ptext and "HOLD_P7" in ptext and "rep_chain.sh" in ptext and 'for A in $ARMS' in ptext and "P7_RESUMED" in ptext and "STOPPED=1" in ptext
assert ptext.index("STOPPED=1") < ptext.index("kill -TERM $CHAIN") < ptext.index("for A in $ARMS") < ptext.rindex("resume_p7"), "P7 is marked stopped before it is killed; the arms run between; the resume closes the script"
assert ptext.count("exit 1") >= 3 and "PAUSE_STOPPED_EARLY" in ptext

if bash:
    for sh in (pod, chain, pause):
        r = subprocess.run([bash, "-n", sh], capture_output=True, encoding="utf-8")
        assert r.returncode == 0, (sh, r.stderr[:300])

    def run_pod(arm, ws, script=pod, mode="argv", extra=None):
        env = dict(os.environ, ARM=arm, MODE=mode, REP_WS=ws)
        env.update(extra or {})
        return subprocess.run([bash, script], env=env, capture_output=True, encoding="utf-8")

    # no calibrate file: the pin without lambda, exactly rep_argv(arm).  The workspace is an EMPTY temp dir, never /workspace: on the pod /workspace holds the
    # parents' real calibrate files, so this case read a lambda there and failed G-SUITE (MEASURED 2026-11-10 04:58Z, S1E1 --pair-w 0.10810585693683655).
    with tempfile.TemporaryDirectory(dir=os.environ.get("SCORER1_TMP") or None) as td0:
        ws0 = td0.replace(chr(92), "/")
        for arm in L.REP_ARMS:
            r = run_pod(arm, ws0)
            assert r.returncode == 0, (arm, r.stderr[:300])
            out = [t.replace(ws0, "/workspace") for t in r.stdout.strip().split()]
            assert pairs(out) == pairs(L.rep_argv(arm)), (arm, set(pairs(out)) ^ set(pairs(L.rep_argv(arm))))
    with tempfile.TemporaryDirectory(dir=os.environ.get("SCORER1_TMP") or None) as td:
        wsx = td.replace(chr(92), "/")
        SNPW = {"twin_w": WM, "speed_neutral": True, "sn_dv": 0.15, "sn_balance": True, "sn_seed": 20261107, "lever": "twin"}      # what scorer_finetune --pair-calibrate --twin-speed-neutral writes
        for rel, pw in (("data/refe_scorer1p6/calibrate_s1e", {"pair_w": WP}), ("data/refe_s1z/calibrate_s1z", {"twin_w": WZ}), ("data/refe_s1zsm/calibrate_s1zsm", SNPW)):
            os.makedirs(os.path.join(td, rel))
            json.dump(pw, open(os.path.join(td, rel, "pair_weight.json"), "w"))
        for arm, parent in PARENT_OF.items():
            r = run_pod(arm, wsx)
            assert r.returncode == 0, (arm, r.stderr[:300])
            out = [t.replace(wsx, "/workspace") for t in r.stdout.strip().split()]
            assert pairs(out) == pairs(L.rep_argv(arm, W_OF[arm])), (arm, set(pairs(out)) ^ set(pairs(L.rep_argv(arm, W_OF[arm]))))
            ppod = os.path.join(HERE, "s1zsm_pod.sh" if parent == "S1ZSM" else "s1z_pod.sh" if parent == "S1Z" else "scorer1p6_pod.sh")
            pr = subprocess.run([bash, ppod], env=dict(os.environ, ARM=parent, MODE="argv", SCORER1P6_WS=wsx, S1Z_WS=wsx, S1ZSM_WS=wsx), capture_output=True, encoding="utf-8")
            assert pr.returncode == 0, pr.stderr[:300]
            pout = [t.replace(wsx, "/workspace") for t in pr.stdout.strip().split()]
            assert differing_flags(out, pout) == {"--seed", "--out"}, (arm, differing_flags(out, pout))      # the pod scripts' own output: the seed and the out dir only
            if W_OF[arm] is not None:
                assert out[out.index("--pair-w" if parent == "S1E" else "--twin-w") + 1] == str(W_OF[arm])
            if parent == "S1ZSM":
                assert "--twin-speed-neutral" in out and out[out.index("--seed") + 1] == "1" and "--twin-speed-neutral" in pout and pout[pout.index("--seed") + 1] == "0"
        # the pair / twin replicate of an UNCALIBRATED parent is refused (rc 3) in every mode but argv
        with tempfile.TemporaryDirectory(dir=os.environ.get("SCORER1_TMP") or None) as td2:
            r = run_pod("S1E1", td2.replace(chr(92), "/"), mode="preflight")
            assert r.returncode == 3 and "pair-w" in r.stderr, (r.returncode, r.stderr[:200])
            r = run_pod("S1Z1", td2.replace(chr(92), "/"), mode="run")
            assert r.returncode == 3 and "twin-w" in r.stderr, (r.returncode, r.stderr[:200])
            r = run_pod("S1ZSM1", td2.replace(chr(92), "/"), mode="run")
            assert r.returncode == 3 and "twin-w" in r.stderr and "speed-neutral" in r.stderr, (r.returncode, r.stderr[:200])
        # S1ZSM1 with S1Z's lambda (a pair_weight.json that is NOT speed-neutral, or whose band / balancing / seed differ) is refused by the parent script (rc 4) -> rep_pod fails (rc 2), argv mode included
        for i, pw in enumerate(({"twin_w": WZ}, dict(SNPW, speed_neutral=False), dict(SNPW, sn_dv=0.2), dict(SNPW, sn_balance=False), dict(SNPW, sn_seed=1))):
            with tempfile.TemporaryDirectory(dir=os.environ.get("SCORER1_TMP") or None) as td3:
                os.makedirs(os.path.join(td3, "data/refe_s1zsm/calibrate_s1zsm"))
                json.dump(pw, open(os.path.join(td3, "data/refe_s1zsm/calibrate_s1zsm/pair_weight.json"), "w"))
                for mode_ in ("argv", "run"):
                    r = run_pod("S1ZSM1", td3.replace(chr(92), "/"), mode=mode_)
                    assert r.returncode == 2 and "REFUSED" in r.stderr and not r.stdout.strip(), (i, mode_, r.returncode, r.stderr[:200], r.stdout[:100])
        # RED arm: a copy of the pod script whose S1E1 seed equals S1E's is refused
        os.makedirs(os.path.join(td, "red"))
        for n in ("rep_pod.sh", "scorer1p6_pod.sh", "s1z_pod.sh"):
            shutil.copyfile(os.path.join(HERE, n), os.path.join(td, "red", n))
        txt = open(os.path.join(td, "red", "rep_pod.sh"), encoding="utf-8", newline="").read()
        assert "S1E1) PARENT=S1E; SEED=1;" in txt
        open(os.path.join(td, "red", "rep_pod.sh"), "w", encoding="utf-8", newline="").write(txt.replace("S1E1) PARENT=S1E; SEED=1;", "S1E1) PARENT=S1E; SEED=0;"))
        r = run_pod("S1E1", wsx, script=os.path.join(td, "red", "rep_pod.sh"))
        assert r.returncode == 2 and "equals its parent" in r.stderr, (r.returncode, r.stderr[:200])
        r = run_pod("S1E1", wsx, script=os.path.join(td, "red", "rep_pod.sh"), mode="run")
        assert r.returncode == 2
    for bad in ("C0", "C0r", "S1E", "S1Z", "", "c0r2", "S1ZSM", "s1zsm1"):
        r = run_pod(bad, "/workspace")
        assert r.returncode == 2 and "unknown ARM" in r.stderr, (bad, r.returncode, r.stderr[:200])
        r = subprocess.run([bash, chain] + ([bad] if bad else []), env=dict(os.environ, REP_WS="/nonexistent_ws"), capture_output=True, encoding="utf-8")
        assert r.returncode == 2 and "REFUSED" in r.stdout and "unknown arm" in r.stdout, (bad, r.returncode, r.stdout[:200])
    # a mutation the arm's parent does not have is refused (a calibrated sandbox, so the lambda check passes first)
    td_ok = tempfile.mkdtemp(dir=os.environ.get("SCORER1_TMP") or None).replace(chr(92), "/")
    for rel, pw in (("data/refe_scorer1p6/calibrate_s1e", {"pair_w": WP}), ("data/refe_s1z/calibrate_s1z", {"twin_w": WZ}), ("data/refe_s1zsm/calibrate_s1zsm", SNPW)):
        os.makedirs(os.path.join(td_ok, rel))
        json.dump(pw, open(os.path.join(td_ok, rel, "pair_weight.json"), "w"))
    for arm_, mode_ in (("C0r2", "mutate_droploss"), ("S1E1", "mutate_noradius"), ("S1Z1", "mutate_nobalance"), ("S1Z1", "mutate_noband"), ("S1ZSM1", "mutate_nobalance"), ("S1ZSM1", "mutate_epbalance")):
        r = run_pod(arm_, "/workspace", mode=mode_, extra={"REP_WS": td_ok})
        assert r.returncode == 2 and "has no mutation" in r.stderr, (arm_, mode_, r.returncode, r.stderr[:200])
    # S1ZSM1's mutants are the parent's own five, each a distinct env var named in the parent's script (the pod script and the chain agree)
    ptxt = open(pod, encoding="utf-8").read()
    ztxt = open(os.path.join(HERE, "s1zsm_pod.sh"), encoding="utf-8").read()
    for mut, env in (("noband", "REFE_TWIN_MUTATE_NOBAND"), ("nosnbalance", "REFE_TWIN_MUTATE_NOSNBALANCE"), ("droploss", "REFE_TWIN_MUTATE_DROP_LOSS"), ("noradius", "REFE_TWIN_MUTATE_NORADIUS"), ("notopk", "REFE_TWIN_MUTATE_NOTOPK")):
        assert "S1ZSM1:mutate_%s) MENV=%s ;;" % (mut, env) in ptxt and "mutate_%s) %s=1" % (mut, env) in ztxt, mut
    print("R5 ok")
else:
    print("R5 SKIPPED (no bash)")
print("ZZTEST_PASS")
