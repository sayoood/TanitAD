#!/usr/bin/env python3
"""r10_reach -- MM RULING D8(c): REACHABILITY of the arm's inference lever, checked on the model the read will actually roll, BEFORE any roll.

    python r10_reach.py --arm r10scr --pkg-code $C/pkg/code --ckpt <ema.pt> --config <arm config.json> --expect-tree $R10TREE --out r10_reach.json [--device cpu]

"Rollable and trained are different claims; the lever being IMPORTABLE is not the lever being BUILT in the model that is rolled" (CLAUDE.md, the reachability class).
Builds the model exactly as the bridge does -- ``refcv8_bridge.load_refcv8(ckpt, config, device, "auto")`` from ``--pkg-code`` -- then asserts, per arm:

R10-SCR (code at launch commit 3ef9b2a9; line numbers are THAT commit):
  tree_is_arm_tree     the imported ``tanitad`` lives under --expect-tree/stack (D8 b: the arm's tree, not fb47a583)
  config_declares      config.json[r10_scorer] says built (``refcv10_scorer.declared_stamp``: "built": true)
  heads_built          ``model.core.decoder.r10_scr`` exists (``refcv10_scorer.attach``, refcv10_scorer.py:153) with parameters, and the state_dict carries ``core.decoder.r10_scr.*``
  eval_mode            ``model.training`` is False (the pick differs only in eval)
  decoder_emits        the decoder module source emits ``out['r10_term_logits']`` from the heads (refc.py:3911-3916, :4060)
  selector_wired       the model module source calls ``_r10s.selection_override(out, blended, self.training)`` right before ``e9_rank`` (refc_v3.py:2763)
  selector_reads_heads FUNCTIONAL: ``selection_override`` in eval mode returns ``selection_score(r10_term_logits)`` (NOT ``blended``) and exports ``r10_sel_score``;
                       in training mode it returns ``blended`` UNCHANGED (the same object) -- the rank key IS the heads' NAVSIM aggregate (PREREG_R10SCR line 14).
  eval_override_used   (D8e; only when the loader's argv_remap record is passed, i.e. ``load_refcv8``'s 4th return ``rec["argv_remap"]``) ``--agent-join`` and ``--join3d`` are remapped with
                       ``"source": "recorded override"`` and ``overrides_file`` is ``$R8_BATTERY_CODE/refcv8_eval_remap_devbox.json`` (the per-arm battery dir, pod/r10_batt_install.sh).
R10-WPS (``check_wps``, launch commit 36e701ca): the heads are TRAINING-ONLY, so there is no inference selector; it checks tree, config, heads built (count + params vs config), eval mode, the tap's training gate and the override (see its docstring).
Any other arm: FAIL (``no_lever_check_defined``): a lever with no check is not reachable by this tool (R10-BEV refuses until the MM adds its check).
Writes JSON ``{"verdict": "PASS"|"FAIL", "checks": [...]}`` (indent 1, so the pod greps ``"verdict": "PASS"``); exit 0 PASS, 3 FAIL, 2 bad usage. A build that RAISES is a FAIL with the text.
"""
import argparse
import inspect
import json
import os
import re
import sys
import traceback

SCHEMA = "r10_reach-1"
SCR_WIRE_MODEL = re.compile(r"_r10s\.selection_override\(\s*out\s*,\s*blended\s*,\s*self\.training\s*\)")
SCR_WIRE_DEC = re.compile(r"out\[\s*['\"]r10_term_logits['\"]\s*\]\s*=\s*_r10_logits")
SCR_HEAD_PREFIX = "core.decoder.r10_scr."
OVERRIDE_JSON = "refcv8_eval_remap_devbox.json"
SCR_OVERRIDE_FLAGS = ("--agent-join", "--join3d")        # the two flags the pod's kit refused on (2026-12-10); both must come from the recorded override
ENV_NAMES = ("R8_BATTERY_CODE", "REFCV6_REMAP_OVERRIDES", "REFCV7_REMAP_OVERRIDES")
_NOT_GIVEN = object()


def chk(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def _src_of(obj, text=None):
    """Source text of the modules defining ``obj``'s class and its bases (a subclass in another module still reaches the base's forward); injectable for tests."""
    if text is not None:
        return text
    import importlib
    seen, parts = set(), []
    for cls in type(obj).__mro__:
        m = cls.__module__
        if m in seen or m == "builtins" or m.startswith("torch"):
            continue
        seen.add(m)
        parts.append(inspect.getsource(importlib.import_module(m)))
    return "\n".join(parts)


def _norm(p):
    # realpath, not abspath: r8_repoint records Path(__file__).resolve(), so on the pod the loader names the battery json as
    # /workspace/r8ns/code/... while R8_BATTERY_CODE says /home/nvidia/r8ns/code/... (a symlink to the same dir). MEASURED 2026-12-10: abspath
    # failed the check on the correct file; realpath compares the files, and the default battery dir still resolves elsewhere and fails.
    return os.path.normcase(os.path.realpath(str(p))).replace("\\", "/") if p else ""


def check_override(argv_remap, battery_code, flags=SCR_OVERRIDE_FLAGS):
    """D8e: the loader's own record says the arm's recorded eval override was used, and that it is the json of the per-arm battery dir."""
    rem = (argv_remap or {}).get("remapped", {}) if isinstance(argv_remap, dict) else {}
    srcs = {f: (rem.get(f) or {}).get("source") for f in flags}
    ovf = (argv_remap or {}).get("overrides_file") if isinstance(argv_remap, dict) else None
    want = _norm(os.path.join(battery_code, OVERRIDE_JSON)) if battery_code else ""
    ok = all(s == "recorded override" for s in srcs.values()) and bool(want) and _norm(ovf) == want
    return chk("eval_override_used", ok, f"sources={json.dumps(srcs)}, overrides_file={ovf!r}, want {want!r}")


def check_scr(model, cfg_json=None, expect_tree=None, scorer=None, model_src=None, dec_src=None, tanitad_file=None, argv_remap=_NOT_GIVEN, battery_code=None):
    """The R10-SCR lever checks on a BUILT model. ``model_src`` / ``dec_src`` / ``scorer`` / ``tanitad_file`` are injectable (tests); defaults come from the live objects."""
    out = []
    if expect_tree is not None:
        tf = (tanitad_file or "").replace("\\", "/")
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        out.append(chk("tree_is_arm_tree", tf.startswith(want), f"tanitad at {tf!r}, want under {want!r}"))
    st = (cfg_json or {}).get("r10_scorer")
    out.append(chk("config_declares", isinstance(st, dict) and st.get("built") is True, f"config.json[r10_scorer]={'absent' if st is None else json.dumps(st)[:160]}"))
    core = getattr(model, "core", None)
    dec = getattr(core, "decoder", None)
    heads = getattr(dec, "r10_scr", None)
    n_params = int(sum(p.numel() for p in heads.parameters())) if heads is not None else 0
    keys = [k for k in model.state_dict() if k.startswith(SCR_HEAD_PREFIX)] if hasattr(model, "state_dict") else []
    out.append(chk("heads_built", heads is not None and n_params > 0 and len(keys) > 0, f"core.decoder.r10_scr {'absent' if heads is None else 'present'}, n_params={n_params}, state_dict keys={len(keys)}"))
    out.append(chk("eval_mode", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    try:
        dsrc = _src_of(dec, dec_src) if (dec is not None or dec_src is not None) else ""
    except Exception as e:  # source not retrievable
        dsrc = ""
        out.append(chk("decoder_source", False, f"cannot read the decoder module source: {e}"))
    out.append(chk("decoder_emits", bool(SCR_WIRE_DEC.search(dsrc)), "decoder module source emits out['r10_term_logits'] = _r10_logits" if SCR_WIRE_DEC.search(dsrc) else "no `out['r10_term_logits'] = _r10_logits` in the decoder module source"))
    try:
        msrc = _src_of(model, model_src)
    except Exception as e:
        msrc = ""
        out.append(chk("model_source", False, f"cannot read the model module source: {e}"))
    out.append(chk("selector_wired", bool(SCR_WIRE_MODEL.search(msrc)), "model module source calls _r10s.selection_override(out, blended, self.training)" if SCR_WIRE_MODEL.search(msrc) else "no `_r10s.selection_override(out, blended, self.training)` in the model module source"))
    out.append(_selector_functional(scorer))
    if argv_remap is not _NOT_GIVEN:
        out.append(check_override(argv_remap, battery_code))
    return out


WPS_HEAD_PREFIX = "_perception.r10_wps."
WPS_TAP_GATE = re.compile(r"self\._wps_tap\s+is\s+not\s+None\s+and\s+self\.training")


def check_wps(model, cfg_json=None, expect_tree=None, sampler_src=None, tanitad_file=None, argv_remap=_NOT_GIVEN, battery_code=None):
    """The R10-WPS checks on a BUILT model. There is NO inference selector to check, and that is established from source at launch commit 36e701ca (line numbers are THAT commit):
    the heads are TRAINING ONLY -- ``refcv10_wps.py:14-15`` ("called by `loss_term` and nowhere else, so every eval forward is the OFF forward bit for bit"; ``stamp`` :381 records
    ``"training_only": "called by loss_term only; never by RefCV3Model.forward"``), the tap that feeds them fires only in training (``refc_bev_coupling.py:256``
    ``if self._wps_tap is not None and self.training``), and no ``refc.py`` / ``refc_v3.py`` line reads ``r10_wps`` (``git grep r10_wps 36e701ca -- stack/tanitad`` hits only refcv10_wps*,
    refc_bev_coupling, the dose wire / grad_share, the loader's dose stub and the perc rig). The sealed card says the same (PREREG_R10WPS.md:16-17: the sampled BEV is what changes, through the
    gradient; inference inputs gain nothing). So the lever can only be CARRIED by the trained weights, and what a read can verify on the built model is that they are the arm's:
      tree_is_arm_tree     the imported ``tanitad`` lives under --expect-tree/stack
      config_declares      config.json[r10_wps] built (``refcv10_wps.stamp``: "built": true) and ``n_heads`` / ``n_params`` recorded
      heads_built          ``model._perception.r10_wps`` exists with parameters, its state_dict carries ``_perception.r10_wps.*`` (KEY_PREFIX, refcv10_wps.py:47), and head count / parameter
                           count equal config's ``n_heads`` / ``n_params`` (a checkpoint strict-loaded into a model with fewer heads would already have raised in the build)
      eval_mode            ``model.training`` is False
      tap_gated_on_training  the sampler module source keeps the ``self._wps_tap is not None and self.training`` gate (so an eval forward never taps)
      eval_override_used   as for R10-SCR (``check_override``; only when the loader's argv_remap record is passed)"""
    out = []
    if expect_tree is not None:
        tf = (tanitad_file or "").replace("\\", "/")
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        out.append(chk("tree_is_arm_tree", tf.startswith(want), f"tanitad at {tf!r}, want under {want!r}"))
    st = (cfg_json or {}).get("r10_wps")
    c_heads = st.get("n_heads") if isinstance(st, dict) else None
    c_par = st.get("n_params") if isinstance(st, dict) else None
    out.append(chk("config_declares", isinstance(st, dict) and st.get("built") is True and isinstance(c_heads, int) and c_heads > 0 and isinstance(c_par, int) and c_par > 0,
                   f"config.json[r10_wps]={'absent' if st is None else json.dumps({k: st.get(k) for k in ('built', 'n_heads', 'n_params')} if isinstance(st, dict) else st)[:160]}"))
    heads = getattr(getattr(model, "_perception", None), "r10_wps", None)
    n_heads = len(heads) if heads is not None and hasattr(heads, "__len__") else 0
    n_params = int(sum(p.numel() for p in heads.parameters())) if heads is not None else 0
    keys = [k for k in model.state_dict() if k.startswith(WPS_HEAD_PREFIX)] if hasattr(model, "state_dict") else []
    out.append(chk("heads_built", heads is not None and n_params > 0 and len(keys) > 0 and n_heads == c_heads and n_params == c_par,
                   f"_perception.r10_wps {'absent' if heads is None else 'present'}, n_heads={n_heads} (config {c_heads}), n_params={n_params} (config {c_par}), state_dict keys={len(keys)}"))
    out.append(chk("eval_mode", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    try:
        ssrc = sampler_src if sampler_src is not None else _wps_sampler_src(model)
    except Exception as e:
        ssrc = ""
        out.append(chk("sampler_source", False, f"cannot read the sampler module source: {e}"))
    out.append(chk("tap_gated_on_training", bool(WPS_TAP_GATE.search(ssrc)), "sampler source taps only in training (`self._wps_tap is not None and self.training`)" if WPS_TAP_GATE.search(ssrc) else "no `self._wps_tap is not None and self.training` gate in the sampler module source"))
    if argv_remap is not _NOT_GIVEN:
        out.append(check_override(argv_remap, battery_code))
    return out


def _wps_sampler_src(model):
    import importlib
    dec = getattr(getattr(model, "core", None), "decoder", None)
    for ly in getattr(dec, "layers", []):
        s = getattr(ly, "bev_wp", None)
        if s is not None:
            return inspect.getsource(importlib.import_module(type(s).__module__))
    raise LookupError("no decoder layer carries a bev_wp sampler")


def _selector_functional(scorer=None):
    try:
        import torch
        if scorer is None:
            import importlib
            scorer = importlib.import_module("tanitad.refs.refcv10_scorer")
        g = torch.Generator().manual_seed(0)
        lg = torch.randn(3, 6, 5, generator=g)
        blended = torch.randn(3, 6, generator=g)
        o_eval, o_train = {"r10_term_logits": lg}, {"r10_term_logits": lg}
        r_eval = scorer.selection_override(o_eval, blended, False)
        r_train = scorer.selection_override(o_train, blended, True)
        want = scorer.selection_score(lg).to(blended.dtype)
        ok_eval = (r_eval is not blended) and bool(torch.allclose(r_eval, want)) and "r10_sel_score" in o_eval
        ok_train = (r_train is blended) and "r10_sel_score" in o_train
        no_lg = scorer.selection_override({}, blended, False) is blended
        return chk("selector_reads_heads", ok_eval and ok_train and no_lg, f"eval returns heads' score={ok_eval}, train returns blended unchanged={ok_train}, no heads -> identity={no_lg}")
    except BaseException as e:  # noqa: BLE001 -- a SystemExit from the scorer is a FAIL, not a crash
        return chk("selector_reads_heads", False, f"{type(e).__name__}: {e}")


CHECKS = {"r10scr": check_scr, "r10wps": check_wps}


def evaluate(arm, model, cfg_json, expect_tree, **kw):
    fn = CHECKS.get(arm)
    if fn is None:
        return [chk("no_lever_check_defined", False, f"{arm}: this tool defines no reachability check (the MM adds one with the arm's launch commit)")]
    return fn(model, cfg_json, expect_tree, **kw)


def verdict_of(checks):
    return "PASS" if checks and all(c["ok"] for c in checks) else "FAIL"


def run(a):
    cfg_json = json.load(open(a.config, encoding="utf-8"))
    rec = {"schema": SCHEMA, "arm": a.arm, "env_before_build": {k: os.environ.get(k) for k in ENV_NAMES}, "ckpt": os.path.abspath(a.ckpt), "config": os.path.abspath(a.config), "expect_tree": a.expect_tree}
    try:
        sys.path.insert(0, a.pkg_code)
        import refcv8_bridge as RB
        model, _cfg, _args, _rec, _meta = RB.load_refcv8(a.ckpt, a.config, a.device, "auto")
        import tanitad
        rec["tanitad_file"] = os.path.abspath(tanitad.__file__)
        rec["env_after_build"] = {k: os.environ.get(k) for k in ENV_NAMES}          # r8_repoint.configure_env() has run by now (it forces REFCV7_REMAP_OVERRIDES)
        kw = {}
        if isinstance(_rec, dict) and isinstance(_rec.get("argv_remap"), dict):     # the loader's remap record IS reachable from load_refcv8's 4th return
            rec["argv_remap"] = _rec["argv_remap"]
            rec["eval_override_reachable"] = True
            kw = dict(argv_remap=_rec["argv_remap"], battery_code=os.environ.get("R8_BATTERY_CODE"))
        else:
            rec["eval_override_reachable"] = False                                  # recorded plainly; no check is invented
        checks = evaluate(a.arm, model, cfg_json, a.expect_tree, tanitad_file=tanitad.__file__, **kw)
    except BaseException as e:  # noqa: BLE001 -- the build itself failing (e.g. strict-load unexpected keys) is the lever being unreachable
        checks = [chk("model_build", False, f"{type(e).__name__}: {str(e)[:600]}")]
        rec["traceback_tail"] = traceback.format_exc()[-1500:]
    rec["checks"] = checks
    rec["verdict"] = verdict_of(checks)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")
    print("ZZR10REACH_" + rec["verdict"], json.dumps([(c["name"], c["ok"]) for c in checks]))
    return 0 if rec["verdict"] == "PASS" else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--pkg-code", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--expect-tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
