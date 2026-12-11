"""r10wps_provider.py -- the trainer-bound PROVIDER of `r10wps_calibrate.py` (PREREG_R10WPS sec. 2 / R10W-CALIBRATION).

    python stack/scripts/r10wps_calibrate.py --provider r10wps_provider:provide --ckpt <A1 step-12,478 ckpt.pt> --argv-json stack/ops/runs.d/nt-r10wps-s0.argv.json --out <record.json>

THE ANALOGUE OF `r10bev_provider.py`, built from its pieces (`set_flag`, `flag_value`, `sha256_file`, `_batch_summary`, `_model_vs_ckpt`, `_Done`): the REAL `refc_v3_train.main` runs on the
minted R10-WPS argv, so the model, the warm restart (`refcv10_wps_resume.warm_resume`), the data (V3Dataset + the R10-WPS label join + the resumable sampler) and the loss
(`compute_losses_v3`) are the trainer's OWN code. `compute_losses_v3` is wrapped; on the FIRST training-mode call made from `train()` itself the wrapper takes the model, the batch
and the call kwargs, pulls N-1 further batches with the trainer's own `next_train_batch`, and ends `train()` with a private exception: NO optimiser step is ever taken, so all N
batches are read at the checkpoint's theta.

ARGV DEPARTURES (and only these; all stamped into the provenance; ALL IN MEMORY -- the minted argv file is never written, asserted by the tests):
  `--w-r10-wps`  PENDING-CALIBRATION -> 1.0 (the fixed reading weight);
  the P4 controller flags `--r10-dose-*` REMOVED if present (every controller OFF; the model must carry none);
  `--r10-wps-labels` / `--r10-wps-labels-md5` -> the env `R10WPS_LABELS` / `R10WPS_LABELS_MD5` WHEN SET (the label store is being rebuilt: the path and md5 are PARAMETERS, and they
  override the minted values; a `@@FILL` marker with no env is refused);
  `--out` -> a scratch dir holding a COPY of the checkpoint as `ckpt.pt` (the trainer's own resume then restores step, RNG, data position and warm-restarts the heads).
Any OTHER `@@FILL` or `PENDING` token is refused.

REFUSES: an argv that is not an R10-WPS argv; a built model whose checkpoint tensors differ from the checkpoint; new keys other than the head's; a trainer step other than the
checkpoint's; a model carrying a dose controller; fewer batches than asked.
Env: `R10WPS_CAL_WORKDIR` (scratch parent; default `<out>.work`), `R10WPS_CAL_KEEP=1` (keep the scratch dir; default DELETED), `R10WPS_COMMIT`, `R10WPS_LABELS`, `R10WPS_LABELS_MD5`.
The trainer-bound path has NOT been run on real data (the lever needs `--v2-cache`, the 10 cm map GT, the rig extrinsics and the store: none exist on the dev box).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10bev_provider as BP  # noqa: E402  (the sealed R10-BEV provider's helpers, unchanged)
from r10wps_calibrate import CTL_ATTRS, GROUP, N_READINGS, PENDING, WEIGHT_ATTR, W_FIXED, Provider  # noqa: E402

TAG = "[r10wps-provider]"
FLAG_ON, FLAG_W, FLAG_OUT = "--r10-wps", "--w-r10-wps", "--out"
FLAG_LABELS, FLAG_MD5 = "--r10-wps-labels", "--r10-wps-labels-md5"
CTL_FLAGS = ("--r10-dose-terms", "--r10-dose-band", "--r10-dose-every", "--r10-dose-w-hi", "--r10-dose-damping")
NEW_PREFIX = "_perception.r10_wps."                   # the ONLY keys the warm restart may add (refcv10_wps.KEY_PREFIX)
MUTATE = os.environ.get("R10WPS_PROV_MUTATE", "")     # test-only: "no_resume" | "drop_weight" | "keep_ctl" | "write_argv"
REQUIRE_LEVER = True                                  # False ONLY in tests/test_r10wps_calibrate.py (tiny lever-less smoke argv)

set_flag, flag_value, sha256_file, _find, _is_flag = BP.set_flag, BP.flag_value, BP.sha256_file, BP._find, BP._is_flag
_Done = BP._Done


def _die(msg: str):
    raise SystemExit(f"{TAG} {msg}")


def trainer_argv(doc_argv: list, *, out_dir: str, env: dict | None = None) -> tuple:
    """-> (argv, departures): the minted argv with ONLY the departures in the module docstring (a NEW list; `doc_argv` is never touched)."""
    env = os.environ if env is None else env
    argv, dep = list(doc_argv), {}
    if not REQUIRE_LEVER:
        stray = [t for t in argv if "@@FILL" in t or PENDING in t]
        if stray:
            _die(f"unresolved placeholder token(s) left in the argv: {stray[:4]}")
        dep[FLAG_OUT] = f"{flag_value(doc_argv, FLAG_OUT)} -> {out_dir} (TEST seam: no R10-WPS lever required)"
        return set_flag(argv, FLAG_OUT, str(out_dir)), dep
    if _find(argv, FLAG_ON) < 0:
        _die(f"the argv carries no {FLAG_ON}: not an R10-WPS argv")
    for flag, key in ((FLAG_LABELS, "R10WPS_LABELS"), (FLAG_MD5, "R10WPS_LABELS_MD5")):
        v = flag_value(argv, flag)
        if v is None:
            _die(f"the argv carries no {flag}")
        if env.get(key):
            argv = set_flag(argv, flag, env[key])
            dep[flag] = f"{v} -> ${key}"
        elif v.startswith("@@FILL"):
            _die(f"{flag} is still {v!r}: set the environment variable {key} (the label store path / md5 built for this run)")
    was = flag_value(argv, FLAG_W)
    if was is None:
        _die(f"the argv carries no {FLAG_W}")
    if MUTATE != "drop_weight":
        argv = set_flag(argv, FLAG_W, repr(W_FIXED))
        dep[FLAG_W] = f"{was} -> {W_FIXED!r} (the fixed reading weight)"
    gone = [f for f in CTL_FLAGS if _find(argv, f) >= 0]
    if MUTATE != "keep_ctl":
        for f in gone:
            argv = set_flag(argv, f, None)
        dep["controller flags"] = ("REMOVED: " + ", ".join(gone)) if gone else "none present (controller OFF in the minted argv)"
    stray = [t for t in argv if "@@FILL" in t or PENDING in t]
    if stray and MUTATE != "keep_ctl":
        _die(f"unresolved placeholder token(s) left in the argv: {stray[:4]}")
    dep[FLAG_OUT] = f"{flag_value(doc_argv, FLAG_OUT)} -> {out_dir} (scratch holding a COPY of the checkpoint as ckpt.pt)"
    return set_flag(argv, FLAG_OUT, str(out_dir)), dep


def _census(model, ckpt_path) -> dict:
    info = BP._model_vs_ckpt(model, ckpt_path)
    info["added_only_head"] = all(k.startswith(NEW_PREFIX) for k in info["added"])
    return info


def capture(T, argv: list, ckpt_path, *, n_batches: int, expect_step) -> dict:
    """Run the REAL `T.main(argv)` and end it at its first training-mode `compute_losses_v3` call from `train()`; see the module docstring."""
    import torch
    cap: dict = {}
    orig = T.compute_losses_v3

    def wrapped(model, batch, device, *a, **kw):
        fr = sys._getframe(1)
        if not model.training or "model" in cap or fr.f_code.co_name != "train":
            return orig(model, batch, device, *a, **kw)
        loc = fr.f_locals
        need = ("it", "dl", "_train_sampler", "_dpos", "step")
        miss = [k for k in need if k not in loc]
        if miss:
            _die(f"train() no longer has the local(s) {miss} at its loss call (refc_v3_train.py:{fr.f_lineno}): the batch pull must be re-pointed")
        step = int(loc["step"])
        if expect_step is not None and step != int(expect_step):
            _die(f"the trainer's step is {step}, the checkpoint's is {expect_step}: the resume did not restore the step")
        held = [a_ for a_ in CTL_ATTRS if getattr(model, a_, None) is not None]
        if held:
            _die(f"the built model carries a dose controller ({held}): the calibration reads with every controller OFF")
        info = _census(model, ckpt_path)
        if info["missing_in_built"] or info["differing"] or not info["added_only_head"]:
            _die(f"the built model is NOT the checkpoint's state + the head: missing {info['missing_in_built'][:3]}, differing {info['differing'][:3]}, "
                 f"added {info['added'][:3]}: the warm restart did not load the checkpoint")
        batches, it = [batch], loc["it"]
        for _ in range(int(n_batches) - 1):
            it, b = T.next_train_batch(it, loc["dl"], loc["_train_sampler"], loc["_dpos"])
            batches.append(b)
        kw2 = dict(kw)
        kw2["log_metrics"] = False                           # the trainer's own replay closures call it this way
        cap.update(model=model, batches=batches, call_kwargs=kw2, device=str(device), step=step, census=info, caller_line=int(fr.f_lineno),
                   w_in_force=float(getattr(model, WEIGHT_ATTR, float("nan"))), orig=orig)
        raise _Done()

    orig_compile = torch.compile
    T.compute_losses_v3 = wrapped
    if not torch.cuda.is_available():                         # a CPU host cannot build the `--trunk-compile` backbone: an identity
        torch.compile = lambda fn=None, *a, **k: fn if fn is not None else (lambda g: g)
    try:
        try:
            T.main(list(argv))
        except _Done:
            pass
    finally:
        T.compute_losses_v3 = orig
        torch.compile = orig_compile
    if "model" not in cap:
        _die("train() ended without a training-mode compute_losses_v3 call from train() itself")
    return cap


def _commit() -> str:
    c = os.environ.get("R10WPS_COMMIT")
    if c:
        return c
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", timeout=20).stdout.strip() or "unknown"
    except Exception:                                          # noqa: BLE001
        return "unknown"


def provide(args) -> Provider:
    """`--provider r10wps_provider:provide`: -> the driver's `Provider` (args = the driver's parsed namespace: ckpt, argv_json, out, n_readings)."""
    import torch
    t0 = time.time()
    n = int(getattr(args, "n_readings", N_READINGS) or N_READINGS)
    ck, ajson = Path(args.ckpt), Path(args.argv_json)
    if not ck.is_file():
        _die(f"--ckpt {ck} is not a file")
    raw = ajson.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc.get("argv"), list) or not all(isinstance(t, str) for t in doc["argv"]):
        _die(f"{ajson}: no argv list")
    st = torch.load(str(ck), map_location="cpu", weights_only=False, mmap=True)
    ck_step = st.get("step") if isinstance(st, dict) else None
    if not isinstance(st, dict) or not isinstance(st.get("model"), dict):
        _die(f"{ck}: no {{'model': state_dict}}")
    if ck_step is None:
        _die(f"{ck} stores no 'step': cannot prove it is the resume point")
    del st
    wd = Path(os.environ.get("R10WPS_CAL_WORKDIR") or (str(args.out) + ".work"))
    run_dir = wd / ("run_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if MUTATE != "no_resume":
            shutil.copyfile(ck, run_dir / "ckpt.pt")           # the trainer's own resume reads <out>/ckpt.pt
        argv, dep = trainer_argv(doc["argv"], out_dir=str(run_dir))
        if MUTATE == "write_argv":                             # deliberate regression: the weight lands in the minted argv on disk
            ajson.write_text(json.dumps({**doc, "argv": argv}), encoding="utf-8")
        import refc_v3_train as T
        cap = capture(T, argv, ck, n_batches=n, expect_step=int(ck_step))
    finally:
        if os.environ.get("R10WPS_CAL_KEEP") != "1":
            shutil.rmtree(str(run_dir), ignore_errors=True)    # own scratch (the ckpt copy): re-creatable from --ckpt
    model, orig, kw, device = cap["model"], cap["orig"], cap["call_kwargs"], cap["device"]
    groups = T._gshare.param_groups(model, {GROUP: T._gshare.GROUP_PREFIXES[GROUP]})
    if not groups.get(GROUP):
        _die(f"the built model has no trainable parameter in the {GROUP!r} group")

    def _mk(b):
        return lambda: orig(model, b, device, **kw)

    meta = {"provider": "r10wps_provider/1", "ckpt_sha256": sha256_file(ck), "ckpt_step": int(ck_step), "trainer_step": cap["step"],
            "argv_json_sha256": hashlib.sha256(raw).hexdigest(), "commit": _commit(), "departures": dep, "trainer_argv": argv,
            "w_in_force": cap["w_in_force"], "model_vs_ckpt": {k: (v if not isinstance(v, list) else v[:8]) for k, v in cap["census"].items()},
            "device": device, "n_batches": len(cap["batches"]), "batch_ids": [BP._batch_summary(b) for b in cap["batches"]], "caller_line_in_train": cap["caller_line"],
            "group": GROUP, "n_group_params": len(groups[GROUP]), "elapsed_build_s": round(time.time() - t0, 1)}
    return Provider(model=model, groups=groups, traj_weight=float(T.TRAJ_WEIGHT), run_losses=[_mk(b) for b in cap["batches"]], meta=meta)
