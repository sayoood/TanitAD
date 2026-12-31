#!/usr/bin/env python3
"""The registered argv of the three VAGT-FORECAST heads (card PREREG_VAGT_FORECAST.md sec 3, 6, 13 + ERRATUM_1/2; vagt_gate.ARMS_HF / REGISTERED / HF_KEYS_SHA256 at 53750965).

  fcst_argv_tool.py gen                 (re)write chain/argv/<arm>.json  (argv + a `levers` table: flag, value, SOURCE)
  fcst_argv_tool.py str <arm>           the argv as ONE line (what the chain passes to launch_gate --args and to the trainer: the same string, so the token binds it)
  fcst_argv_tool.py workers <arm>       the --vagt-workers value
  fcst_argv_tool.py check [--arm A ...] cross-check every argv JSON against vagt_gate.profiles() + vagt_gate.refusals() of $VAGT_DIR (the EXPORTED refe dir) and the card's own numbers
The paths are the RUN paths of the real chain (F:/vagt_fcst_run); the token binds this exact argv, so they are literal, not templated.
Every lever's source is one of: GATE-PIN (vagt_gate.REGISTERED / required_flags: refused if it differs), ARMS_HF (the arm's registered tuple), CARD (the frozen card section), PATH (a data/output flag).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
ART = "E:/Projects/TanitAD-artifacts"
RUN = "F:/vagt_fcst_run"
C1 = "F:/safehead_cache/ckpt/C1/model_final.pt"
SHA = {"ckpt": "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4", "hc40": "d37db6af79d65e180b3bb33fc94eb24b1ec7dde16e7eaca5e019ccf02bcc71b9",
       "pool": "228af37cf052f4387e11e741138c5c09cb8eb9d2fb91f0c2184008a26da9caa1", "fidx": "eddf32845a6136abb7628e3d65ca6fb673933f13be11c797074ddf9c9b73d674",
       "hfkeys": "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9"}
CARD = ("vagt/forecast/PREREG_VAGT_FORECAST.md sha256 12f583f7f1726a490e579a3171f5b55efb306274335bb7a1612d4125eb61aecc + ERRATUM_1 f3b563ec... + ERRATUM_2 c6bf3617...")
# arm -> (profile, seed, derange, hist_frames, hist_mode, hist_ego)   (= vagt_gate.ARMS_HF)
ARMS = {"s0": ("refe_vagt_hf8", 0, 0, 3, "true", 1), "s1": ("refe_vagt_hf8_s1", 1, 0, 3, "true", 1), "rep": ("refe_vagt_hf8_rep", 0, 0, 3, "repeat", 1)}


def levers_for(arm):
    prof, seed, der, hf, hm, he = ARMS[arm]
    P, G, A = "PATH", "GATE-PIN (vagt_gate.REGISTERED, refused if it differs)", "ARMS_HF (arm tuple)"
    return [("--vagt-ckpt", C1, P + " C1 trunk; sha pinned next"), ("--vagt-ckpt-sha256", SHA["ckpt"], G),
            ("--vagt-labels", ART + "/agentlab/label_store", P + " (as VAGT; the HC40 pickle store is read by hist_frames for the 27 no-DB logs)"),
            ("--vagt-exclude-logs", RUN + "/inputs/HC40.txt", P + " staged from vdactrk HC40.txt by the chain, sha-checked"), ("--vagt-exclude-sha256", SHA["hc40"], G),
            ("--vagt-include-logs", RUN + "/inputs/POOL50_logs.txt", P + " staged from vdactrk POOL50_logs.txt, sha-checked"), ("--vagt-include-sha256", SHA["pool"], G),
            ("--vagt-frames", "F:/vdactrk_frames", P + " POOL50 frame store (history slots read from the same store; predecessors are fetched key frames, card sec 0 item 5)"),
            ("--vagt-frame-index", "F:/vdactrk_meta/frame_index_564.json", P), ("--vagt-frame-index-sha256", SHA["fidx"], G),
            ("--vagt-calib", "F:/vdactrk_meta/calib_table_564.json", P + " (named; C1 meta per_sample_calib decides whether it is read)"),
            ("--vagt-out", RUN + "/train_" + arm, P + " (output; must be empty)"),
            ("--vagt-seed", str(seed), A + " card sec 3: seed"), ("--vagt-max-updates", "5000", G + "; the epoch cap binds first: 1,946 x 2 = 3,892 updates (ERRATUM_2 sec 1.3)"),
            ("--vagt-batch", "8", G), ("--vagt-accum", "1", G), ("--vagt-epochs", "2", G), ("--vagt-lr", "0.0002", G), ("--vagt-warmup", "50", G),
            ("--vagt-ctx-dim", "256", G), ("--vagt-width", "256", G), ("--vagt-heads", "8", G), ("--vagt-depth", "2", G), ("--vagt-queries", "64", G),
            ("--vagt-fut-steps", "8", A), ("--vagt-fut-source", "obs", G),
            ("--vagt-w-exist", "1.0", G), ("--vagt-w-cls", "1.0", G), ("--vagt-w-box", "0.2", G), ("--vagt-w-yaw", "1.0", G), ("--vagt-w-vel", "0.1", G),
            ("--vagt-w-fut", "0.1", "HF req (vagt_gate.profiles: w_fut 0.1)"),
            ("--vagt-label-derange", str(der), A + " (0: no label derangement in any HF arm)"), ("--vagt-backbone", "vitl16", G),
            ("--vagt-workers", "1", G + " (DataLoader workers; 'free' in G-DVB; HF required_flags pin 1 (MM 2026-12-02, hf_mint_workers1.patch): 566 MB batches, 3 workers ~18 GB commit ESTIMATED vs ~12.6 GB at 1)"),
            ("--vagt-hist-frames", str(hf), A + " card sec 3"), ("--vagt-hist-mode", hm, A + " card sec 3 (rep arm: repeat)"), ("--vagt-hist-ego", str(he), A + " card sec 6 (1 in every arm)"),
            ("--vagt-hist-keys", RUN + "/inputs/HF_POOL_KEYS.txt", P + " staged from the exported refe/HF_POOL_KEYS.txt, sha-checked"),
            ("--vagt-hist-keys-sha256", SHA["hfkeys"], G + " (= HF_KEYS_SHA256)")]


def argv_for(arm):
    out = []
    for f, v, _ in levers_for(arm):
        out += [f, v]
    return out


def load(arm):
    return json.load(open(HERE + "/argv/%s.json" % arm, encoding="utf-8"))


def gen():
    os.makedirs(HERE + "/argv", exist_ok=True)
    for arm, (prof, seed, der, hf, hm, he) in ARMS.items():
        d = {"arm": arm, "profile": prof, "seed": seed, "label_derange": der, "hist_frames": hf, "hist_mode": hm, "hist_ego": he, "card": CARD,
             "levers": [{"flag": f, "value": v, "source": s} for f, v, s in levers_for(arm)], "argv": argv_for(arm)}
        with open(HERE + "/argv/%s.json" % arm, "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
        print("wrote argv/%s.json (%d tokens)" % (arm, len(d["argv"])))


def check(arms):
    sys.path.insert(0, os.environ["VAGT_DIR"])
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
            errs += VG.refusals(P[prof_name], argv)
            if ARMS[arm][0] != prof_name:
                errs.append("arm/profile table mismatch")
            if P[prof_name].get("mintable") is not True:
                errs.append("profile %s is not mintable in the exported gate" % prof_name)
        g = {argv[i]: argv[i + 1] for i in range(0, len(argv), 2)}
        if len(g) * 2 != len(argv):
            errs.append("duplicate flag in the argv")
        prof, seed, der, hf, hm, he = ARMS[arm]
        want = {"--vagt-fut-steps": "8", "--vagt-seed": str(seed), "--vagt-label-derange": str(der), "--vagt-max-updates": "5000", "--vagt-ckpt-sha256": SHA["ckpt"],
                "--vagt-exclude-sha256": SHA["hc40"], "--vagt-include-sha256": SHA["pool"], "--vagt-frame-index-sha256": SHA["fidx"], "--vagt-out": RUN + "/train_" + arm,
                "--vagt-hist-frames": "3", "--vagt-hist-mode": hm, "--vagt-hist-ego": "1", "--vagt-hist-keys-sha256": SHA["hfkeys"], "--vagt-w-fut": "0.1",
                "--vagt-epochs": "2", "--vagt-batch": "8"}
        for k, v in want.items():
            if g.get(k) != v:
                errs.append("card: %s is %r, want %r" % (k, g.get(k), v))
        # the three arms differ in ONE lever each (card sec 3): s1 = seed, rep = hist-mode
        if arm != "s0":
            a0s = load("s0")["argv"]
            a0 = {k: v for k, v in zip(a0s[::2], a0s[1::2])}
            diff = sorted(k for k in g if a0.get(k) != g[k] and k != "--vagt-out")
            if diff != (["--vagt-seed"] if arm == "s1" else ["--vagt-hist-mode"]):
                errs.append("arm %s differs from s0 in %s (card sec 3: exactly one lever)" % (arm, diff))
        if errs:
            bad += 1
        print("%-4s %-18s %s" % (arm, prof_name, "OK" if not errs else "FAIL"))
        for e in errs:
            print("   -", e[:300])
    print("ZZFCST_ARGV_" + ("OK" if not bad else "FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "gen":
        gen()
    elif c == "str":
        print(" ".join(load(sys.argv[2])["argv"]))
    elif c == "workers":
        a = load(sys.argv[2])["argv"]
        print(a[a.index("--vagt-workers") + 1])
    elif c == "check":
        a = [sys.argv[i + 1] for i, x in enumerate(sys.argv) if x == "--arm"] or list(ARMS)
        sys.exit(check(a))
    else:
        sys.exit(__doc__)
