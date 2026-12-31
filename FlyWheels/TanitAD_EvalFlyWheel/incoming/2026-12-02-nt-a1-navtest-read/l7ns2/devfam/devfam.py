#!/usr/bin/env python3
"""devfam.py -- dev-box four-families step of the L7-NS-2 read (beside item, never deciding). CPU only.
For each seed: l7ns0_mkseam.py (picks -> seam) then paired_families_navsim.py (D rewritten into a COPY to the taniteval tree).
  devfam.py --picks-dir <read out dir> --out-dir <dir> [--seeds s0,s1] [--smoke-rebase-sel | --control-own]
Inputs per seed s0/s1: merged fan fans/sample[_s1]/fan_R8_LEGAL[_s1].npz, merged seam (merge_seams.py; made here if absent), picks_train0_<sd>.npz.
--smoke-rebase-sel: picks from ANOTHER device's fans: pick_idx kept, sel_idx replaced by this fan's (smoke only; mkseam otherwise refuses with sel_idx_differs).
--control-own: picks := this fan's own sel_idx (identity control; every family delta must be exactly 0)."""
import argparse, os, subprocess, sys, time, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
W = "C:/Users/Admin/l7ns2_work"
def need(p, tag="ZZREFUSE_missing_input"):
    if not os.path.exists(p): print(f"{tag} {p}"); sys.exit(9)
def run(cmd, log):
    t = time.time(); env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return r.returncode, time.time() - t
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="s0,s1"); ap.add_argument("--fans-dir", default=f"{W}/fans")
    ap.add_argument("--inputs", default=f"{W}/sample/inputs/navtrain_sample_inputs.json.gz")
    ap.add_argument("--tree", default=f"{W}/gpu/lgs_tree")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--name", default="l7ns2"); ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--smoke-rebase-sel", action="store_true"); ap.add_argument("--control-own", action="store_true")
    a = ap.parse_args(argv)
    bridge = f"{a.tree}/taniteval/taniteval/bench/navsim/bridge.py"
    for p in (a.inputs, bridge, f"{a.tree}/taniteval/adapters/navsim.py", f"{HERE}/l7ns0_mkseam.py", f"{HERE}/fan_headroom.py", f"{HERE}/paired_families_navsim.py"): need(p)
    os.makedirs(a.out_dir, exist_ok=True)
    src = open(f"{HERE}/paired_families_navsim.py", encoding="utf-8").read()
    new, n = re.subn(r"(?m)^D = .*$", f"D = '{a.tree}'", src)
    if n != 1: print("ZZFAIL_families_root_rewrite"); return 20
    fampy = f"{a.out_dir}/paired_families_navsim.devfam.py"; open(fampy, "w", encoding="utf-8").write(new)
    rc_all = 0
    for sd in a.seeds.split(","):
        suf = "" if sd == "s0" else "_s1"; arm = "R8_LEGAL" + suf
        fan = f"{a.fans_dir}/sample{suf}/fan_{arm}.npz"; need(fan)
        seam = f"{a.fans_dir}/sample{suf}/seam_{arm}.npz"
        if not os.path.exists(seam):
            rc, _ = run([a.py, f"{HERE}/merge_seams.py", "--chunks-dir", f"{a.fans_dir}/sample{suf}_chunks", "--fan", fan, "--suffix", suf, "--out", seam], f"{a.out_dir}/merge_{sd}.log")
            if rc: print(f"ZZREFUSE_merge_seams_failed_{sd} see {a.out_dir}/merge_{sd}.log"); return 10
        picks = f"{a.picks_dir}/picks_train0_{sd}.npz" if not a.control_own else ""
        if picks: need(picks)
        f = np.load(fan); tok = f["token"]
        if a.control_own:
            picks = f"{a.out_dir}/picks_control_own_{sd}.npz"; np.savez(picks, token=tok, pick_idx=f["sel_idx"], sel_idx=f["sel_idx"])
        elif a.smoke_rebase_sel:
            z = np.load(picks); m = dict(zip(map(str, z["token"]), z["pick_idx"]))
            if any(str(t) not in m for t in tok): print("ZZREFUSE_picks_missing_tokens"); return 10
            p2 = f"{a.out_dir}/picks_rebased_{sd}.npz"
            np.savez(p2, token=tok, pick_idx=np.asarray([m[str(t)] for t in tok]), sel_idx=f["sel_idx"]); picks = p2
        newseam = f"{a.out_dir}/seam_{a.name}_{arm}.npz"
        rc, t1 = run([a.py, f"{HERE}/l7ns0_mkseam.py", "--fan", fan, "--own-seam", seam, "--picks", picks, "--bridge-py", bridge, "--out", newseam], f"{a.out_dir}/mkseam_{sd}.log")
        if "ZZL7NS0SEAM " not in open(f"{a.out_dir}/mkseam_{sd}.log", encoding="utf-8", errors="replace").read():
            print(f"ZZFAIL_mkseam_{sd} rc={rc} see {a.out_dir}/mkseam_{sd}.log"); return 11
        out = f"{a.out_dir}/families_{a.name}_minus_own_{sd}.json"
        lab = f"L7-NS-2 re-ranker pick minus own, train seed 0, {sd} (DEV-BOX navtrain sample fans; a pilot, not a navtest number)"
        rc, t2 = run([a.py, fampy, "--inputs", a.inputs, "--seam-a", seam, "--seam-b", newseam, "--name-a", f"OWN_{sd}", "--name-b", f"{a.name.upper()}_{sd}", "--label", lab, "--n-boot", str(a.n_boot), "--out", out], f"{a.out_dir}/families_{sd}.log")
        print(f"ZZDEVFAM {sd} mkseam_s={t1:.1f} families_s={t2:.1f} rc={rc} out={out}")
        if rc: print(f"ZZFAMILIES_FAILED_{sd}"); rc_all = 12
    print("ZZDEVFAM_DONE"); return rc_all
if __name__ == "__main__": sys.exit(main())
