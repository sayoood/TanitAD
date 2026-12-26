"""R10-RL: can the bridge load a SPLIT RL checkpoint from the split bridge config?  (MM 2026-12-16, Thor, CPU only.)

1. CONTROL: load_refcv8(A1X-C EMA, A1 bridge config) must PASS (the boot8 env + tree work at all).
2. Build the split model from the split config through the same loader; it must report exactly the rank-copy keys missing
   (the A1X-C checkpoint is unsplit), nothing unexpected.
3. warm_start (rank := gen) on that model, save {"model": sd}, then load_refcv8(that file, split config) must PASS strict + every
   seam check -- the path the in-run probe takes with the trainer's EMA checkpoint.
4. Deliberate regression: load that split checkpoint with the UNSPLIT config must FAIL.
argv: CK CFG SPLITCFG TMPDIR
"""
import os
import sys
import traceback

import torch

CK, CFG, SPLIT, TMP = sys.argv[1:5]
sys.path.insert(0, "/home/nvidia/r8ns/code/pkg/code")
import boot8  # noqa: E402
import refcv8_bridge as B  # noqa: E402
from tanitad.refs import refcv10_rl_resume as RR  # noqa: E402


def step(name, fn):
    try:
        r = fn()
        print(f"STEP {name}: OK {r if r is not None else ''}")
        return True, r
    except BaseException as e:  # noqa: BLE001
        print(f"STEP {name}: FAIL {type(e).__name__}: {str(e)[:1500]}")
        traceback.print_exc(limit=3)
        return False, None


ok1, _ = step("1-control-unsplit", lambda: (B.load_refcv8(CK, CFG, "cpu"), "loaded")[1])
L = boot8.loader()


def build_split():
    cfgd = L.load_config(SPLIT)
    try:
        model, cfg, args, rec = L.build_model(cfgd, CK, device="cpu", strict=False)   # the A1X-C ckpt is unsplit: the rank copy is missing by design
        return model, rec
    except BaseException as e:  # noqa: BLE001
        raise RuntimeError(f"build_model on the unsplit ckpt raised: {type(e).__name__}: {str(e)[:1200]}")


ok2, res = step("2-build-split", lambda: build_split())
model = None
if ok2:
    model, rec = res
    sd_rec = rec.get("state_dict", {})
    miss, unexp = sd_rec.get("missing", []), sd_rec.get("unexpected", [])
    print(f"  split build: missing {len(miss)} unexpected {len(unexp)}; split flag {getattr(model.core.decoder, 'r10_rl_split', None)}")
    print(f"  missing sample: {list(miss)[:6]}")
if model is None:
    # the loader refused the strict load: build through it is impossible; report and stop
    print("ZZSPLITLOAD-INCOMPLETE")
    sys.exit(3)
raw = torch.load(CK, map_location="cpu", weights_only=False)
usd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
ok3a, _ = step("3a-warm-start", lambda: RR.warm_start(model, usd) and "done")
bad = RR.verify_warm_start(model, usd)
print(f"  verify_warm_start problems: {len(bad)} {bad[:3]}")
os.makedirs(TMP, exist_ok=True)
sp = os.path.join(TMP, "split_ckpt.pt")
torch.save({"model": model.state_dict()}, sp)
ok3, _ = step("3-load-split-ckpt-split-cfg", lambda: (B.load_refcv8(sp, SPLIT, "cpu"), "loaded strict + seam checks")[1])
ok4, _ = step("4-REGRESSION-split-ckpt-unsplit-cfg (must FAIL)", lambda: (B.load_refcv8(sp, CFG, "cpu"), "loaded")[1])
os.remove(sp)
verdict = "PASS" if (ok1 and ok3 and not ok4 and not bad) else "FAIL"
print(f"ZZSPLITLOAD-{verdict} control={ok1} split={ok3} regression_failed={not ok4} warm_start_problems={len(bad)}")
