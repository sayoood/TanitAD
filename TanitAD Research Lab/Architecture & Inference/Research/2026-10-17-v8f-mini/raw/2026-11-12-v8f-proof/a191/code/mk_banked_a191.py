#!/usr/bin/env python3
"""mk_banked_a191.py -- DEV BOX, numpy only. Builds BANKED_PLANS_A191.npz, the banked tick-0 plans of the four checkpoints on the 2,399 eval-141 windows, for control 1 of card ADD191.

Source: the per-episode dumps (`ol` = the plan of tick 0 of the T1-kin run, `ws` = window step t0, `clip_index`) of the banked family runs, which ran the SAME inference settings this kit uses
(--nav deadreckon --scene logged --schedule periodic --limit causal, tick 0 = held ages 0 / 0, logged state). For RH_s0 and RH_s1 the per-tick files (`tau` of tick 0) are read too and must equal `ol` exactly.
Writes one array pair per arm: key `<arm>.ci`, `<arm>.t0`, `<arm>.plan` [n, 30, 2], plus `<arm>.src` (source folder name and sha256 of every episode file, one text).  python -I mk_banked_a191.py OUT.npz"""
import glob, hashlib, json, os, sys
import numpy as np

SRC = {"RH_s0": "F:/TanitAD-scratch/v8proof/rhacc10k/pull/H_R0A_s0/dump_H_R0A_s0_m10_causal_heads",
       "RH_s1": "F:/TanitAD-scratch/v8proof/rhacc10k/pull/H_R0A_s1/dump_H_R0A_s1_m10_causal_heads",
       "C0R1Bb_s0": "C:/Users/Admin/v8proof_reads_a188/fam/pull/AC_C0R1Bb_s0/dump_AC_C0R1Bb_s0_m10_causal_heads",
       "C0R0Bb_s0": "C:/Users/Admin/v8proof_reads_a185b2/fam/pull/AC_C0R0Bb_s0/dump_AC_C0R0Bb_s0_m10_causal_heads"}
TICKS = {"RH_s0": "F:/TanitAD-scratch/v8proof/rhacc10k/pull/H_R0A_s0/ticks/ticks_H_R0A_s0_m10_causal_heads.npz",
         "RH_s1": "F:/TanitAD-scratch/v8proof/rhacc10k/pull/H_R0A_s1/ticks/ticks_H_R0A_s1_m10_causal_heads.npz"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(out):
    o, info = {}, {}
    for arm, d in SRC.items():
        files = sorted(glob.glob(d + "/ep*.npz"))
        assert len(files) == 141, (arm, len(files))
        ci, t0, pl, shas = [], [], [], []
        for f in files:
            z = np.load(f)
            ci.append(z["clip_index"]); t0.append(z["ws"]); pl.append(z["ol"]); shas.append(sha(f)[:16])
        ci, t0, pl = np.concatenate(ci), np.concatenate(t0), np.concatenate(pl)
        assert len(ci) == 2399 and pl.shape == (2399, 30, 2), pl.shape
        o[f"{arm}.ci"], o[f"{arm}.t0"], o[f"{arm}.plan"] = ci.astype(np.int32), t0.astype(np.int32), pl.astype(np.float64)
        info[arm] = {"source": os.path.basename(os.path.dirname(d)), "episode_files": len(files), "sha256_16_of_files": hashlib.sha256("".join(shas).encode()).hexdigest()}
        if arm in TICKS:
            z = np.load(TICKS[arm], allow_pickle=True)
            m = z["tick"] == 0
            key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"][m], z["t0"][m]))}
            tau = z["tau"][m]
            diff = max(float(np.abs(tau[key[(int(c), int(t))]] - pl[k]).max()) for k, (c, t) in enumerate(zip(ci, t0)))
            info[arm]["tick0_tau_vs_ol_max_abs"] = diff
            assert diff == 0.0, (arm, diff)
    o["info_json"] = np.array(json.dumps(info, indent=1))
    np.savez(out, **o)
    print(json.dumps(info, indent=1)); print("sha256", sha(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
