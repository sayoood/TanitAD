#!/usr/bin/env python3
"""Gate tests for vagt_gate.py on a TINY fixture (tiny random trunk, a 6-log slice of the real label store, SYNTHETIC frames).  Plain script (tanitad venv):

    CUDA_VISIBLE_DEVICES=-1 python test_vagt_gate.py [--only base|hyg|dvb|live|eval|ckpt|suite|refusals|trainer] [--scratch <dir>]

For every check: the unmutated fixture must PASS, and every deliberate-regression arm must make ITS check FAIL.  Prints PASS/FAIL lines, a summary, and
ZZVAGT_GATE_PASS only when every line passed.  Scratch dir is created under --scratch (default vagt/tmp/gfx) and left for the caller to delete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import vagt_paths  # noqa: E402

vagt_paths.ensure_paths()
import gate_checks as C  # noqa: E402
import vagt_gate as VG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="")
ap.add_argument("--scratch", default=str(HERE.parent.parent / "tmp" / "gfx"))
ARGS = ap.parse_args()
RESULTS = []
REAL_STORE = Path("E:/Projects/TanitAD-artifacts/agentlab/label_store")
HC40_TXT = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
POOL_TXT = "E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt"
TINY = {"width": 32, "depth": 2, "heads": 2, "img_h": 32, "img_w": 64, "n_cameras": 2, "cameras": ["CAM_F0", "CAM_L0"], "lora_rank": 4, "reg_heads": 2}


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fixture(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    import vagt_labels as VL
    real = [x.strip() for x in open(HC40_TXT).read().split() if x.strip()]
    pool = [x.strip() for x in open(POOL_TXT).read().split() if x.strip()]
    all_logs = sorted(p.name[:-4] for p in REAL_STORE.glob("*.npz"))
    hc = [l for l in all_logs if l in real][:2]
    inc = [l for l in all_logs if l in pool and l not in real][:3]
    extra = [l for l in all_logs if l not in real and l not in inc][:1]
    store = root / "store"
    store.mkdir(exist_ok=True)
    for lg in hc + inc + extra:
        shutil.copyfile(REAL_STORE / f"{lg}.npz", store / f"{lg}.npz")
    os.environ["VAGT_LABEL_STORE"] = str(store)
    os.environ["VAGT_TEST_MODEL_CFG"] = json.dumps(TINY)
    VL.read_log.cache_clear()
    hc_txt, inc_txt = root / "hc.txt", root / "inc.txt"
    hc_txt.write_text("\n".join(sorted(hc + ["2099.01.01.00.00.00_veh-00_00000_00001"] * 0)) + "\n", encoding="utf-8")
    inc_txt.write_text("\n".join(sorted(inc)) + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(HERE.parent / "make_smoke_fixture.py"), str(root / "fx")], capture_output=True, text=True, encoding="utf-8", env=dict(os.environ))
    fx = json.loads(r.stdout.strip().splitlines()[-1])
    pool_keys = sum(len(VL.log_tokens(l)) for l in inc)
    return {"root": root, "store": store, "hc": hc, "inc": inc, "hc_txt": hc_txt, "inc_txt": inc_txt, "hc_sha": sha(hc_txt), "inc_sha": sha(inc_txt), "fx": fx, "pool_keys": pool_keys}


def prof_for(F, fut, suite=()):
    P = VG.profiles(ckpt_sha256=F["fx"]["ckpt_sha256"], exclude_sha256=F["hc_sha"], hc40_logs=len(F["hc"]), include_sha256=F["inc_sha"], include_logs=len(F["inc"]), pool_keys=F["pool_keys"],
                    frame_index_sha256=F["fx"]["frame_index_sha256"], suite=list(suite), smoke_extra=["--vagt-smoke-synth-frames", "--vagt-smoke-pool", "hc40"])[VG.PROFILE_NAME[fut]]
    P["required_flags"] = {**P["required_flags"], "--vagt-batch": "2", "--vagt-max-updates": "3", "--vagt-workers": "0", "--vagt-warmup": "1"}
    return P


def argv_for(F, fut, out):
    P = prof_for(F, fut)
    rf = P["required_flags"]
    a = []
    paths = {"--vagt-ckpt": F["fx"]["ckpt"], "--vagt-labels": str(F["store"]), "--vagt-exclude-logs": str(F["hc_txt"]), "--vagt-include-logs": str(F["inc_txt"]), "--vagt-frames": str(F["root"] / "none"),
             "--vagt-frame-index": F["fx"]["frame_index"], "--vagt-calib": "", "--vagt-out": str(out)}
    for k, v in {**paths, **{k: v for k, v in rf.items() if v is not None}}.items():
        a += [k, v]
    return a


def run_arm(F, fut, checks, arm=None, tag=None, suite=None, suite_entries=()):
    out = F["root"] / f"out_{tag or arm or 'base'}_{fut}"
    shutil.rmtree(out, ignore_errors=True)
    P = prof_for(F, fut, suite_entries)
    ev = {}
    env_arm = arm if arm and arm.startswith("VAGT_MUTATE_") else None
    old = {k: os.environ.pop(k, None) for k in ("TANITAD_GATE_ARM",)}
    try:
        argv = argv_for(F, fut, out / "run")
        VG.run_checks(P, argv, None, out, want=list(checks), emit=lambda e: ev.__setitem__(e["check"], e), arm=arm, rehearsal=True, data={}, suite=suite)
    finally:
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v
    return ev


def status(ev, c):
    return ev.get(c, {}).get("status"), "; ".join(ev.get(c, {}).get("reasons", []))[:300]


def must(F, fut, chk, arm, **kw):
    ev = run_arm(F, fut, [chk], arm=arm, **kw)
    st, why = status(ev, chk)
    check(f"{chk} arm {arm} (f{fut}) -> FAIL", st == "FAIL", f"{st}: {why[:160]}")


def main():
    only = ARGS.only
    F = fixture(Path(ARGS.scratch))
    print(f"fixture: pool logs {len(F['inc'])} keys {F['pool_keys']}, hc40 logs {len(F['hc'])}", flush=True)
    want = lambda s: not only or only == s
    if want("base"):
        for fut in (0, 8):
            ev = run_arm(F, fut, ["G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT"], tag="base")
            for c in ("G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT"):
                st, why = status(ev, c)
                check(f"BASE f{fut} {c} PASSES on the unmutated fixture", st == "PASS", f"{st}: {why}")
    if want("hyg"):
        for arm in ("vagt_hyg_cfg_guard_removed", "vagt_hyg_undeclared_read"):
            must(F, 0, "G-HYG", arm)
    if want("dvb"):
        for arm in ("vagt_dvb_new_flag", "vagt_dvb_lr_drift", "vagt_dvb_epochs_drift", "vagt_dvb_include_ignored", "VAGT_MUTATE_NOEXCLUDE", "vagt_dvb_index_key_dropped", "vagt_dvb_index_sha_unbound",
                    "vagt_dvb_weight_drift"):
            must(F, 0, "G-DVB", arm)
        must(F, 8, "G-DVB", "vagt_dvb_fut_dropped")
    if want("live"):
        for arm in ("vagt_live_head_detached", "VAGT_MUTATE_TRUNK_LEAK", "VAGT_MUTATE_TRUNK_DRIFT"):
            must(F, 0, "G-LIVE", arm)
        must(F, 8, "G-LIVE", "vagt_live_head_detached")
    if want("eval"):
        must(F, 0, "G-EVAL", "VAGT_MUTATE_CTX_TAP")
    if want("ckpt"):
        must(F, 0, "G-CKPT", "vagt_ckpt_head_dropped")
    if want("suite"):
        ev = run_arm(F, 0, ["G-SUITE"], tag="suite_base", suite_entries=[{"raw": [sys.executable, "-c", "print('ZZOK')"], "token": "ZZOK"}])
        st, why = status(ev, "G-SUITE")
        check("G-SUITE base (a passing suite) PASSES", st == "PASS", f"{st}: {why}")
        ev = run_arm(F, 0, ["G-SUITE"], arm="suite_failing_test", suite_entries=[{"raw": [sys.executable, "-c", "print('ZZOK')"], "token": "ZZOK"}])
        check("G-SUITE arm suite_failing_test -> FAIL", status(ev, "G-SUITE")[0] == "FAIL")
    if want("refusals"):
        import gate_token as GT
        P = prof_for(F, 0)
        argv = argv_for(F, 0, F["root"] / "fresh_out")
        check("REFUSALS base argv: none", VG.refusals(P, argv) == [], str(VG.refusals(P, argv))[:200])
        drop = [x for i, x in enumerate(argv)]
        k = drop.index("--vagt-lr")
        a2 = drop[:k] + drop[k + 2:]
        check("REFUSALS a missing recipe lever (--vagt-lr) is refused", any("does not NAME --vagt-lr" in r for r in VG.refusals(P, a2)))
        check("REFUSALS an extra control flag (--vagt-smoke-steps) is refused", any("--vagt-smoke-steps" in r for r in VG.refusals(P, argv + ["--vagt-smoke-steps", "3"])))
        k = argv.index("--vagt-w-fut")
        a3 = list(argv)
        a3[k + 1] = "0.5"
        check("REFUSALS fut-steps 0 with a nonzero w-fut is refused (weight on an unbuilt head)", any("untrained-head class" in r for r in VG.refusals(P, a3)))
        P8 = prof_for(F, 8)
        a4 = argv_for(F, 8, F["root"] / "fresh_out2")
        k = a4.index("--vagt-w-fut")
        a4[k + 1] = "0.0"
        check("REFUSALS fut-steps 8 with w-fut 0 is refused (an untrained future head)", any("untrained-head class" in r or "PINS" in r for r in VG.refusals(P8, a4)))
        check("REFUSALS profile_name_for_argv routes by --vagt-fut-steps", VG.profile_name_for_argv(argv) == "refe_vagt_f0" and VG.profile_name_for_argv(argv_for(F, 8, "x")) == "refe_vagt_f8")
        check("PROFILES are mintable False (no card: proposed values)", not P["mintable"] and not P8["mintable"])
    if want("trainer"):
        # the trainer's own production refusals (no gate token / a regression switch set)
        argv = argv_for(F, 0, F["root"] / "prod_out")
        env = {k: v for k, v in os.environ.items() if k not in ("TANITAD_VAGT_GATE_TOKEN", "VAGT_TEST_MODEL_CFG")}
        r = subprocess.run([sys.executable, str(HERE.parent / "vagt_train.py"), *argv], capture_output=True, text=True, encoding="utf-8", env=env)
        check("TRAINER production launch without a gate token is REFUSED", r.returncode != 0 and "no launch-gate token" in (r.stderr + r.stdout), (r.stderr or r.stdout)[-160:])
        r = subprocess.run([sys.executable, str(HERE.parent / "vagt_train.py"), *argv], capture_output=True, text=True, encoding="utf-8", env=dict(env, VAGT_MUTATE_TRUNK_LEAK="1"))
        check("TRAINER production launch under a regression switch is REFUSED", r.returncode != 0 and "deliberate-regression switch" in (r.stderr + r.stdout))
        a5 = [x for x in argv]
        k = a5.index("--vagt-w-fut")
        a5[k + 1] = "0.5"
        r = subprocess.run([sys.executable, str(HERE.parent / "vagt_train.py"), *a5], capture_output=True, text=True, encoding="utf-8", env=env)
        check("TRAINER fut-steps 0 with w-fut 0.5 is REFUSED before the token", r.returncode != 0 and "not built" in (r.stderr + r.stdout))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"SUMMARY: {len(RESULTS) - n_fail} passed, {n_fail} failed, {len(RESULTS)} lines")
    if not n_fail and not only:
        print("ZZVAGT_GATE_PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
