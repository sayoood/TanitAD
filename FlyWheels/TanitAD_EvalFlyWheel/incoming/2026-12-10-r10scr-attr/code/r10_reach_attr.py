#!/usr/bin/env python3
"""r10_reach_attr -- REACHABILITY for the R10-SCR ATTRIBUTION read: the BUILT model, in eval, must rank by `blended` (A1X-C's key) when TANITAD_R10_EVAL_RANK=blended.

    python r10_reach_attr.py --pkg-code $C/pkg/code --ckpt <ema.pt> --config <arm config.json> --expect-tree $R10TREE --out r10_reach.json --out-attr r10_reach_attr.json [--device cpu]

Two verdict files, so the pod can refuse by the right name:
  --out       the arm read's OWN reach checks (code/r10_reach.py, arm r10scr, unchanged), evaluated with TANITAD_R10_EVAL_RANK REMOVED from the environment: they prove
              the patched tree still carries the heads, the decoder emission, the selector wiring and that the DEFAULT mode ranks by the heads' score. -> ZZREFUSE_lever_unreachable.
  --out-attr  the new check `eval_rank_blended` -> ZZREFUSE_eval_rank_not_blended, run with the environment AS GIVEN:
      env_is_blended       TANITAD_R10_EVAL_RANK == "blended" in this process (and the scorer's own eval_rank_mode() agrees)
      model_eval           model.training is False
      scorer_is_attr_tree  the scorer module the model's forward calls (`<model module>._r10s`) lives under --expect-tree/stack and carries the switch
      stamp_says_blended   (only when the loader's record is passed) `rec["r10_scorer"]["eval_rank"] == "blended"` (declared_stamp, written by load_refcv8 in the env of the roll)
      ranks_by_blended     FUNCTIONAL, through the model module's own `_r10s.selection_override` and `e9_rank`: on a seeded SMOKE-SIZED batch of the built model's candidate count the
                           chosen index equals argmax(blended) on EVERY row, `r10_sel_score` is still exported, and it DIFFERS from argmax(r10_sel_score) on >= 1 row.
  DOCUMENTED LIMIT: the batch is synthetic (seeded logits / keys at the model's real fan size N), not a forward of the model on real frames: a real forward needs the NavSim
  inputs and a GPU. The selector function and its caller are the real, loaded ones; the full-model forward is covered by stack/tests/test_r10_scorer_eval_rank_switch.py (CPU rig).
Writes JSON ``{"verdict": "PASS"|"FAIL", "checks": [...]}`` (indent 1); exit 0 PASS, 3 FAIL.
"""
import argparse
import json
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "..", "2026-12-07-r10-arm-read", "code")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import r10_reach as RR  # noqa: E402

SCHEMA = "r10_reach_attr-1"
ENV = "TANITAD_R10_EVAL_RANK"
_NOT_GIVEN = object()
chk = RR.chk


def _scorer_of_model(model):
    """The scorer module the model's forward really calls: the `_r10s` global of the module that defines the model class (or a base class)."""
    for cls in type(model).__mro__:
        m = sys.modules.get(cls.__module__)
        if m is not None and hasattr(m, "_r10s"):
            return m, m._r10s
    return None, None


def check_eval_rank_blended(model, expect_tree=None, scorer=_NOT_GIVEN, model_mod=_NOT_GIVEN, loader_stamp=_NOT_GIVEN, n_cand=None, max_seeds=64):
    import torch
    out = []
    env = os.environ.get(ENV)
    if scorer is _NOT_GIVEN or model_mod is _NOT_GIVEN:
        model_mod, scorer = _scorer_of_model(model)
    try:
        mode = scorer.eval_rank_mode() if scorer is not None else f"<no scorer>"
    except Exception as e:  # noqa: BLE001 -- a raising mode reader (bad value, or an unpatched module without it) is a FAIL, not a crash
        mode = f"{type(e).__name__}: {e}"
    out.append(chk("env_is_blended", env == "blended" and mode == "blended", f"{ENV}={env!r}; scorer.eval_rank_mode()={mode!r}"))
    out.append(chk("model_eval", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    sf = (getattr(scorer, "__file__", "") or "").replace("\\", "/")
    if expect_tree is not None:
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        has_switch = bool(scorer is not None and hasattr(scorer, "EVAL_RANK_ENV") and getattr(scorer, "EVAL_RANK_ENV", None) == ENV)
        out.append(chk("scorer_is_attr_tree", sf.startswith(want) and has_switch, f"the model's `_r10s` is {sf!r}, want under {want!r} and carrying EVAL_RANK_ENV={ENV}"))
    if loader_stamp is not _NOT_GIVEN:
        st = (loader_stamp or {}).get("eval_rank") if isinstance(loader_stamp, dict) else None
        out.append(chk("stamp_says_blended", st == "blended", f"loader rec['r10_scorer']['eval_rank']={st!r}"))
    out.append(_functional(scorer, model_mod, n_cand))
    return out


def _functional(scorer, model_mod, n_cand=None, max_seeds=64):
    import torch
    try:
        n = int(n_cand or 52)
        e9 = getattr(model_mod, "e9_rank", None)
        if scorer is None or e9 is None:
            return chk("ranks_by_blended", False, "no scorer / e9_rank on the model's module")
        for seed in range(max_seeds):                     # find a smoke-sized batch on which the two keys DISAGREE (else the check proves nothing)
            g = torch.Generator().manual_seed(seed)
            lg = torch.randn(8, n, 5, generator=g)
            blended = torch.randn(8, n, generator=g)
            heads_pick = scorer.selection_score(lg).argmax(1)
            if bool((heads_pick != blended.argmax(1)).any()):
                break
        else:
            return chk("ranks_by_blended", False, f"no batch with disagreeing keys in {max_seeds} seeds (documented reason would be needed)")
        o = {"r10_term_logits": lg}
        key = scorer.selection_override(o, blended, False)
        rank, _ = e9(key, o)
        chosen = rank.argmax(1)
        same_obj = key is blended
        ok = bool((chosen == blended.argmax(1)).all()) and same_obj and ("r10_sel_score" in o) and bool((chosen != o["r10_sel_score"].argmax(1)).any())
        return chk("ranks_by_blended", ok, f"seed {seed}: chosen==argmax(blended) on {int((chosen == blended.argmax(1)).sum())}/8 rows, key is blended={same_obj}, "
                                           f"r10_sel_score exported={'r10_sel_score' in o}, rows where the heads' argmax differs={int((chosen != scorer.selection_score(lg).argmax(1)).sum())}")
    except BaseException as e:  # noqa: BLE001
        return chk("ranks_by_blended", False, f"{type(e).__name__}: {e}")


def _verdict(checks):
    return RR.verdict_of(checks)


def _write(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")


def run(a):
    cfg_json = json.load(open(a.config, encoding="utf-8"))
    base = {"schema": SCHEMA, "arm": "r10scr", "env_rank_at_start": os.environ.get(ENV), "ckpt": os.path.abspath(a.ckpt), "config": os.path.abspath(a.config), "expect_tree": a.expect_tree}
    rec_b, rec_a = dict(base, part="arm_read_checks_default_mode"), dict(base, part="eval_rank_blended")
    try:
        sys.path.insert(0, a.pkg_code)
        import refcv8_bridge as RB
        model, _cfg, _args, _rec, _meta = RB.load_refcv8(a.ckpt, a.config, a.device, "auto")
        import tanitad
        kw = {}
        if isinstance(_rec, dict) and isinstance(_rec.get("argv_remap"), dict):
            kw = dict(argv_remap=_rec["argv_remap"], battery_code=os.environ.get("R8_BATTERY_CODE"))
        saved = os.environ.pop(ENV, None)
        try:                                              # the arm read's own checks speak about the DEFAULT mode (heads): evaluate them with the variable removed
            checks_b = RR.evaluate("r10scr", model, cfg_json, a.expect_tree, tanitad_file=tanitad.__file__, **kw)
        finally:
            if saved is not None:
                os.environ[ENV] = saved
        stamp = _rec.get("r10_scorer") if isinstance(_rec, dict) else None
        n_cand = None
        try:
            n_cand = int(model.core.decoder.r8_cfg.n_total) if hasattr(model.core.decoder.r8_cfg, "n_total") else None
        except Exception:  # noqa: BLE001
            n_cand = None
        checks_a = check_eval_rank_blended(model, a.expect_tree, loader_stamp=stamp if stamp is not None else _NOT_GIVEN, n_cand=n_cand)
    except BaseException as e:  # noqa: BLE001
        checks_b = [chk("model_build", False, f"{type(e).__name__}: {str(e)[:600]}")]
        checks_a = [chk("model_build", False, "the model did not build (see the arm read checks)")]
        rec_b["traceback_tail"] = traceback.format_exc()[-1500:]
    rec_b["checks"], rec_b["verdict"] = checks_b, _verdict(checks_b)
    rec_a["checks"], rec_a["verdict"] = checks_a, _verdict(checks_a)
    _write(a.out, rec_b)
    _write(a.out_attr, rec_a)
    print("ZZR10REACH_" + rec_b["verdict"], "ZZR10REACHATTR_" + rec_a["verdict"], json.dumps([(c["name"], c["ok"]) for c in checks_b + checks_a]))
    return 0 if rec_b["verdict"] == "PASS" and rec_a["verdict"] == "PASS" else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("pkg-code", "ckpt", "config", "expect-tree", "out", "out-attr"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--device", default="cpu")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
