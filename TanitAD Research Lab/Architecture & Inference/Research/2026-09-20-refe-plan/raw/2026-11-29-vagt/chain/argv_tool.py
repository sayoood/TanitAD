#!/usr/bin/env python3
"""The registered argv of the three VAGT-TRK heads (card PREREG_VAGT_TRK.md section 3, 4, 13; vagt_gate.py ARMS / REGISTERED).

  argv_tool.py gen                      (re)write chain/argv/<arm>.json
  argv_tool.py str <arm>                print the argv as ONE line (what the chain passes to launch_gate --args and to the trainer: the same string, so the token binds it)
  argv_tool.py check [--arm A ...]      cross-check every argv JSON against vagt_gate.profiles() + vagt_gate.refusals() (needs TANITAD_REFE_PKG / TANITAD_STACK, run it from the
                                        interpreter that runs the gate; the vagt_gate module is imported from $VAGT_DIR, default vagt/build)
The paths below are the RUN paths of the real chain (F:/vagt_run); the token binds this exact argv, so they are literal, not templated."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ART = "E:/Projects/TanitAD-artifacts"
RUN = "F:/vagt_run"
C1 = "F:/safehead_cache/ckpt/C1/model_final.pt"
SHA = {"ckpt": "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4", "hc40": "d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9",
       "pool": "228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1", "fidx": "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674"}
# arm -> (profile, seed, derange) ; fut-steps 8 for all three (card section 3)
ARMS = {"s0": ("refe_vagt_f8", 0, 0), "s1": ("refe_vagt_f8_s1", 1, 0), "shuf": ("refe_vagt_f8_shuf", 0, 1)}


def argv_for(arm):
    prof, seed, der = ARMS[arm]
    return ["--vagt-ckpt", C1, "--vagt-ckpt-sha256", SHA["ckpt"],
            "--vagt-labels", ART + "/agentlab/label_store",
            "--vagt-exclude-logs", RUN + "/inputs/HC40.txt", "--vagt-exclude-sha256", SHA["hc40"],
            "--vagt-include-logs", RUN + "/inputs/POOL50_logs.txt", "--vagt-include-sha256", SHA["pool"],
            "--vagt-frames", "F:/vdactrk_frames", "--vagt-frame-index", "F:/vdactrk_meta/frame_index_564.json", "--vagt-frame-index-sha256", SHA["fidx"],
            "--vagt-calib", "F:/vdactrk_meta/calib_table_564.json", "--vagt-out", RUN + "/train_" + arm,
            "--vagt-seed", str(seed), "--vagt-max-updates", "5000", "--vagt-batch", "8", "--vagt-accum", "1", "--vagt-epochs", "2", "--vagt-lr", "0.0002", "--vagt-warmup", "50",
            "--vagt-ctx-dim", "256", "--vagt-width", "256", "--vagt-heads", "8", "--vagt-depth", "2", "--vagt-queries", "64",
            "--vagt-fut-steps", "8", "--vagt-fut-source", "obs",
            "--vagt-w-exist", "1.0", "--vagt-w-cls", "1.0", "--vagt-w-box", "0.2", "--vagt-w-yaw", "1.0", "--vagt-w-vel", "0.1", "--vagt-w-fut", "0.1",
            "--vagt-label-derange", str(der), "--vagt-backbone", "vitl16", "--vagt-workers", "3"]


def load(arm):
    return json.load(open(HERE + "/argv/%s.json" % arm, encoding="utf-8"))


def gen():
    os.makedirs(HERE + "/argv", exist_ok=True)
    for arm, (prof, seed, der) in ARMS.items():
        d = {"arm": arm, "profile": prof, "fut_steps": 8, "seed": seed, "label_derange": der, "card": "vagt/card/PREREG_VAGT_TRK.md sha256 3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145 (section 3, 4, 13)",
             "argv": argv_for(arm)}
        with open(HERE + "/argv/%s.json" % arm, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
        print("wrote argv/%s.json (%d tokens)" % (arm, len(d["argv"])))


def check(arms):
    sys.path.insert(0, os.environ.get("VAGT_DIR", ART + "/vagt/build"))
    import vagt_gate as VG
    P = VG.profiles()
    bad = 0
    for arm in arms:
        d = load(arm)
        prof_name, argv = d["profile"], d["argv"]
        errs = []
        if prof_name not in P:
            errs.append("profile %s not in vagt_gate.profiles()" % prof_name)
        else:
            if VG.profile_name_for_argv(argv) != prof_name:
                errs.append("profile_name_for_argv routes to %s" % VG.profile_name_for_argv(argv))
            errs += VG.refusals(P[prof_name], argv)          # exact flag set, pinned values, missing/duplicate flags, fut-steps vs w-fut
            if ARMS[arm][0] != prof_name:
                errs.append("arm/profile table mismatch")
        # the card's own numbers (section 3 table / section 4): independent of vagt_gate
        g = {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}
        want = {"--vagt-fut-steps": "8", "--vagt-seed": str(ARMS[arm][1]), "--vagt-label-derange": str(ARMS[arm][2]), "--vagt-max-updates": "5000", "--vagt-ckpt-sha256": SHA["ckpt"],
                "--vagt-exclude-sha256": SHA["hc40"], "--vagt-include-sha256": SHA["pool"], "--vagt-frame-index-sha256": SHA["fidx"], "--vagt-out": RUN + "/train_" + arm}
        for k, v in want.items():
            if g.get(k) != v:
                errs.append("card: %s is %r, want %r" % (k, g.get(k), v))
        if errs:
            bad += 1
        print("%-5s %-18s %s" % (arm, prof_name, "OK" if not errs else "FAIL"))
        for e in errs:
            print("   -", e[:300])
    print("ZZVAGT_ARGV_" + ("OK" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "gen":
        gen()
    elif c == "str":
        print(" ".join(load(sys.argv[2])["argv"]))
    elif c == "check":
        a = [sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--arm"] or list(ARMS)
        sys.exit(check(a))
    else:
        sys.exit(__doc__)
