#!/usr/bin/env python3
"""r10_reach_thor -- the pod kit's r10_reach.py (UNCHANGED, same dir) plus the ONE check it lacked: R10-BEV ("Any other arm: FAIL no_lever_check_defined ... R10-BEV refuses until the MM adds its check").

    python r10_reach_thor.py --arm r10bev|r10wps|r10scr --pkg-code $P/code --ckpt <ema.pt> --config <arm config.json> --expect-tree $THOR_TREE --out r10_reach.json [--device cpu]

``check_bev`` is the WPS check's twin, established from source at R10-BEV's launch commit 3201be5c (line numbers are THAT commit; refcv10_bevsem.py): the head is TRAINING ONLY (docstring :20-21;
``loss_term`` returns None when ``head is None or not model.training`` :260, so every eval forward is the OFF forward bit for bit), so the lever can only be CARRIED by the trained weights and the
read verifies they are the arm's:
  tree_is_arm_tree  the imported ``tanitad`` lives under --expect-tree/stack            config_declares  config.json[r10_bev_sem] built:true with n_params recorded (``stamp`` :284)
  heads_built       ``model._perception.r10_bev_sem`` exists, its state_dict carries ``_perception.r10_bev_sem.*`` (KEY_PREFIX :44) and its parameter count equals config's n_params
  eval_mode         ``model.training`` is False       head_training_only  the head's module source keeps the ``not model.training`` gate in loss_term (an eval forward never calls the head)
  eval_override_used  as for R10-SCR / R10-WPS (only when the loader's argv_remap record is passed)
Writes the same JSON as r10_reach.py (exit 0 PASS, 3 FAIL). A build that RAISES is a FAIL with the text. Registered in r10_reach.CHECKS, so ``--arm r10scr|r10wps`` behave exactly as before.
"""
import inspect
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r10_reach as RR  # noqa: E402  (the pod kit's tool, byte-identical)

BEV_HEAD_PREFIX = "_perception.r10_bev_sem."
BEV_EVAL_GATE = re.compile(r"if\s+head\s+is\s+None\s+or\s+not\s+model\.training")


def _bev_module_src(head):
    import importlib
    return inspect.getsource(importlib.import_module(type(head).__module__))


def check_bev(model, cfg_json=None, expect_tree=None, module_src=None, tanitad_file=None, argv_remap=RR._NOT_GIVEN, battery_code=None):
    out = []
    if expect_tree is not None:
        tf = (tanitad_file or "").replace("\\", "/")
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        out.append(RR.chk("tree_is_arm_tree", tf.startswith(want), f"tanitad at {tf!r}, want under {want!r}"))
    st = (cfg_json or {}).get("r10_bev_sem")
    c_par = st.get("n_params") if isinstance(st, dict) else None
    out.append(RR.chk("config_declares", isinstance(st, dict) and st.get("built") is True and isinstance(c_par, int) and c_par > 0,
                      f"config.json[r10_bev_sem]={'absent' if st is None else json.dumps({k: st.get(k) for k in ('built', 'n_params')} if isinstance(st, dict) else st)[:160]}"))
    head = getattr(getattr(model, "_perception", None), "r10_bev_sem", None)
    n_params = int(sum(p.numel() for p in head.parameters())) if head is not None else 0
    keys = [k for k in model.state_dict() if k.startswith(BEV_HEAD_PREFIX)] if hasattr(model, "state_dict") else []
    out.append(RR.chk("heads_built", head is not None and n_params > 0 and len(keys) > 0 and n_params == c_par,
                      f"_perception.r10_bev_sem {'absent' if head is None else 'present'}, n_params={n_params} (config {c_par}), state_dict keys={len(keys)}"))
    out.append(RR.chk("eval_mode", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    try:
        src = module_src if module_src is not None else _bev_module_src(head)
    except Exception as e:  # noqa: BLE001
        src = ""
        out.append(RR.chk("head_module_source", False, f"cannot read the head module source: {e}"))
    out.append(RR.chk("head_training_only", bool(BEV_EVAL_GATE.search(src)), "loss_term keeps `if head is None or not model.training` (an eval forward never calls the head)" if BEV_EVAL_GATE.search(src) else "no `if head is None or not model.training` gate in the head's module source"))
    if argv_remap is not RR._NOT_GIVEN:
        out.append(RR.check_override(argv_remap, battery_code))
    return out


RR.CHECKS["r10bev"] = check_bev

if __name__ == "__main__":
    sys.exit(RR.main())
