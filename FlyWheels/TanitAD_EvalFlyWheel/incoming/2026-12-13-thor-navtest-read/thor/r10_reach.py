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
R10-S3 (``check_s3h`` / ``check_s3f``, opt-in arms r10s3h / r10s3f; PREREG_R10S3.md DRAFT sec. 6.3 C-REACH): the TGP head, ``r10_goal_mod`` and ``r10_goal_sel`` are BUILT (== the config stamp), the decoder / model sources
carry the goal path, the eval selector READS the prediction in H, and in F the feed is the const no-goal row and ``--uplink-grad on`` is named (the arm's own config). A1's config FAILS it. See ``check_s3``.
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


TGP_PREFIXES = ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.")      # refcv10_tgp.KEY_PREFIXES
S3_WIRE_DEC_MOD = re.compile(r"self\.r10_goal_mod\(\s*i\s*,\s*q\s*,")                                       # refc.py:2789 (tip bc588869), the per-layer modulation
S3_WIRE_DEC_SEL = re.compile(r"self\.r10_goal_sel\(\s*x\[\s*:\s*,\s*:\s*,\s*int\(\s*_g10\[\s*[\"']slot[\"']\s*\]\s*\)\s*\]\s*,\s*_g10\[\s*[\"']feed[\"']\s*\]\s*\)")   # refc.py:3945, the selection term
S3_WIRE_DEC_FEED = re.compile(r"self\._r10_goal\s*=\s*r8\[\s*[\"']tgp[\"']\s*\]")                            # refc.py:~3538, the decoder takes the feed off the r8 dict
S3_WIRE_MODEL_LIVE = re.compile(r"feed\s*=\s*_r10tgp\.resolve\(\s*self\s*,\s*mu\s*,\s*b_sc\s*\)")             # refc_v3.py:~2556, H: eval feeds the PREDICTION
S3_WIRE_MODEL_CONST = re.compile(r"_r10tgp\.apply_teacher\(\s*mu\s*,\s*b_sc\s*,\s*_r10tgp\.const_teacher\(")  # refc_v3.py:~2554, F: the no-goal row on every row
S3_WIRE_MODEL_FEED = re.compile(r"r8_feed\[\s*[\"']tgp[\"']\s*\]\s*=\s*\{\s*[\"']feed[\"']\s*:\s*feed\s*,\s*[\"']slot[\"']\s*:\s*self\._r10_fan_slot\(\)\s*\}")   # refc_v3.py:~2558
FEED_BY_LETTER = {"h": "live", "f": "const"}


def _argv_vals(cfg_json, flag):
    """Every value of ``flag`` in ``config.json["argv"]`` (``--flag V`` and ``--flag=V``)."""
    argv = (cfg_json or {}).get("argv")
    out = []
    if isinstance(argv, list):
        for i, t in enumerate(argv):
            t = str(t)
            if t == flag:
                out.append(str(argv[i + 1]) if i + 1 < len(argv) else None)
            elif t.startswith(flag + "="):
                out.append(t[len(flag) + 1:])
    return out


def _tgp_functional(tgp, feed):
    """FUNCTIONAL, on the real ``refcv10_tgp`` of the arm's tree: H -- an EVAL ``resolve`` returns the DETACHED prediction with ``valid`` 1 on every row, and a TRAINING ``resolve``
    with no teacher RAISES (never a silent prediction feed); F -- ``apply_teacher(mu, b, const_teacher(B))`` is the no-goal row (``valid`` 0, goal 0) on every row."""
    try:
        import torch
        if tgp is None:
            import importlib
            tgp = importlib.import_module("tanitad.refs.refcv10_tgp")
        g = torch.Generator().manual_seed(0)
        mu, b = torch.randn(3, 2, generator=g, requires_grad=True), torch.rand(3, 2, generator=g) + 0.5
        if feed == "live":
            class _M:                                    # the three attributes ``resolve`` reads
                training = False
            m = _M()
            setattr(m, tgp.TEACHER_ATTR, None)
            f = tgp.resolve(m, mu, b)
            ok_eval = bool(torch.equal(f.goal, mu.detach()) and not f.goal.requires_grad and torch.equal(f.valid, torch.ones(3)))
            m.training = True
            try:
                tgp.resolve(m, mu, b)
                raised = False
            except RuntimeError:
                raised = True
            return chk("goal_feed_functional", ok_eval and raised, f"eval resolve feeds the detached prediction, valid 1 on every row={ok_eval}; training resolve with no teacher raises={raised}")
        f = tgp.apply_teacher(mu, b, tgp.const_teacher(3))
        ok = bool(torch.equal(f.valid, torch.zeros(3)) and torch.equal(f.goal, torch.zeros(3, 2)))
        return chk("goal_feed_functional", ok, f"const feed is the no-goal row on every row (valid 0, goal 0)={ok}")
    except BaseException as e:  # noqa: BLE001
        return chk("goal_feed_functional", False, f"{type(e).__name__}: {e}")


# The trainer (stack/scripts/refc_v3_train.py, `"r10_l8": {"tgp": ..., "hier": ..., "str": ...}`) and the eval loader (stack/tanitad/eval/refcv7_loader.py) write the S3 build stamps
# NESTED under ONE config.json key.  There is no older writer with top-level r10_tgp / r10_hier keys (checked at tip 75810df8); a top-level read can only ever see "absent".
CFG_L8_KEY = "r10_l8"


def _l8_stamp(cfg_json, name):
    """``config.json["r10_l8"][name]`` (name: tgp / hier / str) or None."""
    blk = (cfg_json or {}).get(CFG_L8_KEY)
    return blk.get(name) if isinstance(blk, dict) else None


def check_s3(letter, model, cfg_json=None, expect_tree=None, decoder_src=None, model_src=None, tgp=None, tanitad_file=None, argv_remap=_NOT_GIVEN, battery_code=None):
    """R10S3-READKIT / card sec. 6.3 C-REACH, for ``letter`` h (R10-H, feed ``live``) or f (R10-F, feed ``const``) on a BUILT model. Line numbers are tip bc588869; the S3 launch commit is
    not pinned yet, so the regexes name the wiring, not the line:
      tree_is_arm_tree     the imported ``tanitad`` lives under --expect-tree/stack
      config_declares      ``config.json[r10_l8][tgp]`` is the build stamp (``refcv10_tgp.stamp``): ``built`` true, t_g, ``n_params_head`` / ``n_params_mod`` / ``n_layers_mod`` ints > 0
      feed_declared        the run's own argv names ``--r10-hier-feed`` ONCE and it is the arm's (live / const); a ``config.json[r10_l8][hier]`` stamp, if present, agrees
      uplink_declared      the run's own argv names ``--uplink-grad on`` once (Q10: named in BOTH arms; structurally inert in F)
      heads_built          ``model.r10_tgp`` (params == stamp), ``core.decoder.r10_goal_mod`` (params == stamp), ``core.decoder.r10_goal_sel`` exist, the state_dict carries the three
                           ``KEY_PREFIXES``, and the head's ``t_g`` is the stamp's
      built_feed_is_arms   ``model._r10_hier_feed`` == the arm's; const: ``_r10_hier_table`` loaded (md5 == argv ``--r10-hier-const-md5``); live: no table
      eval_mode            ``model.training`` is False
      goal_path_wired      the decoder module applies ``r10_goal_mod`` per layer AND the ``r10_goal_sel`` term AND takes the feed off ``r8["tgp"]``; the model module puts the feed
                           there (``r8_feed["tgp"] = {"feed": feed, "slot": ...}``) from ``resolve`` (live) / ``apply_teacher(..., const_teacher(...))`` (const)
      goal_feed_functional see ``_tgp_functional``: in H the eval selector READS the prediction; in F the feed is the no-goal row
      eval_override_used   as for R10-SCR (only when the loader's argv_remap record is passed)
    A1's config / model has none of this and FAILS config_declares, heads_built and goal_path_wired (the D8(c) pattern)."""
    feed = FEED_BY_LETTER[letter]
    out = []
    if expect_tree is not None:
        tf = (tanitad_file or "").replace("\\", "/")
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        out.append(chk("tree_is_arm_tree", tf.startswith(want), f"tanitad at {tf!r}, want under {want!r}"))
    st = _l8_stamp(cfg_json, "tgp")
    ints = [st.get(k) for k in ("n_params_head", "n_params_mod", "n_layers_mod")] if isinstance(st, dict) else []
    out.append(chk("config_declares", isinstance(st, dict) and st.get("built") is True and isinstance(st.get("t_g"), (int, float)) and len(ints) == 3
                   and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in ints),
                   f"config.json[r10_l8][tgp]={'absent' if st is None else json.dumps({k: st.get(k) for k in ('built', 't_g', 'n_params_head', 'n_params_mod', 'n_layers_mod')} if isinstance(st, dict) else st)[:200]}"))
    fa = _argv_vals(cfg_json, "--r10-hier-feed")
    hs = _l8_stamp(cfg_json, "hier")
    hs_feed = hs.get("feed") if isinstance(hs, dict) else None
    out.append(chk("feed_declared", fa == [feed] and (hs is None or hs_feed == feed), f"argv --r10-hier-feed={fa}, config.json[r10_l8][hier].feed={hs_feed!r}, want {feed!r}"))
    ua = _argv_vals(cfg_json, "--uplink-grad")
    out.append(chk("uplink_declared", ua == ["on"], f"argv --uplink-grad={ua}, want ['on'] (named in both arms, Q10)"))
    core = getattr(model, "core", None)
    dec = getattr(core, "decoder", None)
    head, mod, sel = getattr(model, "r10_tgp", None), getattr(dec, "r10_goal_mod", None), getattr(dec, "r10_goal_sel", None)
    npar = lambda m: int(sum(p.numel() for p in m.parameters())) if m is not None else 0   # noqa: E731
    keys = [k for k in model.state_dict() if k.startswith(TGP_PREFIXES)] if hasattr(model, "state_dict") else []
    have = {p: any(k.startswith(p) for k in keys) for p in TGP_PREFIXES}
    stamp_ok = isinstance(st, dict)
    out.append(chk("heads_built", head is not None and mod is not None and sel is not None and all(have.values()) and stamp_ok and npar(head) == st.get("n_params_head")
                   and npar(mod) == st.get("n_params_mod") and getattr(head, "t_g", None) == st.get("t_g"),
                   f"r10_tgp {'present' if head is not None else 'absent'} ({npar(head)} params, stamp {st.get('n_params_head') if stamp_ok else None}), r10_goal_mod {'present' if mod is not None else 'absent'} "
                   f"({npar(mod)}, stamp {st.get('n_params_mod') if stamp_ok else None}), r10_goal_sel {'present' if sel is not None else 'absent'}, state_dict prefixes {have}"))
    built = getattr(model, "_r10_hier_feed", None)
    tab = getattr(model, "_r10_hier_table", None)
    md5s = _argv_vals(cfg_json, "--r10-hier-const-md5")
    tab_ok = (tab is not None and md5s == [getattr(tab, "md5", None)]) if feed == "const" else tab is None
    out.append(chk("built_feed_is_arms", built == feed and tab_ok, f"model._r10_hier_feed={built!r} (want {feed!r}); const table {'loaded, md5 ' + str(getattr(tab, 'md5', None)) if tab is not None else 'absent'}; argv md5={md5s}"))
    out.append(chk("eval_mode", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    try:
        dsrc = _src_of(dec, decoder_src) if (dec is not None or decoder_src is not None) else ""
    except Exception as e:
        dsrc = ""
        out.append(chk("decoder_source", False, f"cannot read the decoder module source: {e}"))
    try:
        msrc = _src_of(model, model_src)
    except Exception as e:
        msrc = ""
        out.append(chk("model_source", False, f"cannot read the model module source: {e}"))
    wires = {"decoder applies r10_goal_mod per layer": bool(S3_WIRE_DEC_MOD.search(dsrc)), "decoder adds the r10_goal_sel term": bool(S3_WIRE_DEC_SEL.search(dsrc)),
             "decoder takes the feed off r8['tgp']": bool(S3_WIRE_DEC_FEED.search(dsrc)), "model puts the feed on r8['tgp']": bool(S3_WIRE_MODEL_FEED.search(msrc)),
             ("model resolves the feed (eval = prediction)" if feed == "live" else "model builds the const no-goal feed"): bool((S3_WIRE_MODEL_LIVE if feed == "live" else S3_WIRE_MODEL_CONST).search(msrc))}
    out.append(chk("goal_path_wired", all(wires.values()), json.dumps(wires)))
    out.append(_tgp_functional(tgp, feed))
    if argv_remap is not _NOT_GIVEN:
        out.append(check_override(argv_remap, battery_code))
    return out


def check_s3h(model, cfg_json=None, expect_tree=None, **kw):
    return check_s3("h", model, cfg_json, expect_tree, **kw)


def check_s3f(model, cfg_json=None, expect_tree=None, **kw):
    return check_s3("f", model, cfg_json, expect_tree, **kw)


CHECKS = {"r10scr": check_scr, "r10wps": check_wps, "r10s3h": check_s3h, "r10s3f": check_s3f}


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
