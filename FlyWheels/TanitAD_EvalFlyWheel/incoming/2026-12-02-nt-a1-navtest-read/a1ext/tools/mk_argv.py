"""Derive the two A1-extension argv records from A1's banked argv (stack/ops/runs.d/nt-a1-s0.argv.json @ a444631a)."""
import json, hashlib, sys
src, outdir = sys.argv[1], sys.argv[2]
rec = json.load(open(src, encoding="utf-8"))
base = rec["argv"]
bsha = hashlib.sha256(json.dumps(base).encode()).hexdigest()
assert bsha == rec["argv_sha256"], (bsha, rec["argv_sha256"])
STEPS = 24956
def setv(argv, flag, val):
    out, i, n = list(argv), 0, 0
    while i < len(out):
        if out[i] == flag:
            out[i + 1] = str(val); n += 1; i += 1
        i += 1
    assert n == 1, (flag, n)
    return out
def mk(name, out_dir, snaps, gsat, why):
    a = setv(base, "--steps", STEPS)
    a = setv(a, "--out", out_dir)
    a = setv(a, "--snapshot-steps", snaps)
    a = setv(a, "--grad-share-at", gsat)
    edits = [{"flag": "--steps", "was": "12478", "now": str(STEPS)},
             {"flag": "--out", "was": "/home/nvidia/r8ns/nt/runs/nt-a1-s0", "now": out_dir},
             {"flag": "--snapshot-steps", "was": "0,1560,3120,6239,9359,12478", "now": snaps},
             {"flag": "--grad-share-at", "was": "1000,6250,12450", "now": gsat}]
    r = {"run": name, "status": "PREP -- NOT MINTED, NOT GATED, NOT LAUNCHED; needs the PI's choice, a gate profile "
         "(see launch_gate_a1ext.patch) and a PASS token bound to this argv", "argv": a,
         "argv_sha256": hashlib.sha256(json.dumps(a).encode()).hexdigest(),
         "gate_argv_sha256": hashlib.sha256(json.dumps(a, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
         "base": {"run": "nt-a1-s0", "argv_sha256": bsha, "path": "stack/ops/runs.d/nt-a1-s0.argv.json (origin/agent/arch-inf-20260803 a444631a)"},
         "edits": edits, "edit_reasons": why, "tool": "mk_argv.py (a1ext prep)"}
    json.dump(r, open(f"{outdir}/{name}.argv.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print(name, r["argv_sha256"][:16], len(a))
EXT_SNAPS = "15598,18717,21837,24956"        # 2.5 / 3 / 3.5 / 4 epochs (x 6,239), the PREREG's 0.25-epoch grid continued
mk("a1ext_continue", "/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0", EXT_SNAPS, "18700,24950",
   {"--steps": "4 epochs = 24,956 steps. Resume point = A1's ckpt.pt at step 12,478 staged into --out (NOT in-place: a finished run's model_ema.pt would be overwritten)",
    "--snapshot-steps": "only the NEW steps (step 0 is fresh-start only; 12,478 already exists in nt-a1-s0)",
    "--grad-share-at": "the two K7 readings that fall after the resume point (18,717 / 24,956 -> nearest multiples of 50)"})
mk("a1ext_fresh", "/home/nvidia/r8ns/nt/runs/nt-a1x-fresh-s0", "0,1560,3120,6239,9359,12478," + EXT_SNAPS, "1000,6250,12450,18700,24950",
   {"--steps": "4 epochs = 24,956 steps, fresh from theta_DEC, seed 0 (same as A1)",
    "--snapshot-steps": "A1's registered 6 + the 4 extra epoch-grid steps",
    "--grad-share-at": "A1's three K7 readings + 18,700 / 24,950"})
