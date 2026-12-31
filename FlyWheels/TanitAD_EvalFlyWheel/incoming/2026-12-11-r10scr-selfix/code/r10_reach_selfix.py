#!/usr/bin/env python3
"""r10_reach_selfix -- REACHABILITY for the R10-SCR-SELFIX read: the BUILT model, in eval, must rank by the arm's key when TANITAD_R10_EVAL_RANK=<veto|ep_geom>.

    python r10_reach_selfix.py --mode veto|ep_geom --pkg-code $C/pkg/code --ckpt <ema.pt> --config <arm config.json> --expect-tree $R10TREE
                               --out r10_reach.json --out-selfix r10_reach_selfix.json [--navsim-threshold-json progress_threshold.json] [--device cpu]

Two verdict files (so the pod can refuse by the right name):
  --out         the arm read's OWN reach checks (code/r10_reach.py, arm r10scr, unchanged), evaluated with TANITAD_R10_EVAL_RANK REMOVED: heads built, decoder emission,
                selector wiring, the DEFAULT mode ranks by the heads' score.                                                   -> ZZREFUSE_lever_unreachable
  --out-selfix  the new checks, run with the environment AS GIVEN:                                                                  -> ZZREFUSE_eval_rank_not_<mode>
      env_is_<mode>         TANITAD_R10_EVAL_RANK == mode in this process AND the scorer's own eval_rank_mode() agrees
      model_eval            model.training is False
      scorer_is_selfix_tree the scorer module the model's forward calls (`<model module>._r10s`) lives under --expect-tree/stack, lists BOTH selector-fix modes in EVAL_RANKS
                            and carries VETO_P == 0.5 and EP_GEOM_FLOOR_M
      stamp_says_<mode>     (only when the loader's record is passed) `rec["r10_scorer"]["eval_rank"] == mode`
      ranks_by_<mode>       FUNCTIONAL, through the model module's own `_r10s.selection_override` and `e9_rank`, on a seeded batch of the built model's candidate count with a random
                            `reach_keep`: the chosen index equals an INDEPENDENT recomputation of the mode's key (veto: argmax of blended over e9-survivors & NC/DAC pass, fallback to
                            blended; ep_geom: heads' aggregate with EP = path length / fan max, no call into the scorer's helpers) on EVERY row, `r10_sel_score` is still exported, and the
                            choice DIFFERS from argmax(blended) on >= 1 row (else the batch proves nothing and the check FAILS).
      floor_matches_quote   (ep_geom only, when --navsim-threshold-json is passed) the scorer's EP_GEOM_FLOOR_M equals the value the pod quoted from navsim's source.
  DOCUMENTED LIMIT: the batch is synthetic (seeded logits / fan at the model's real fan size N), not a forward of the model on real frames (needs NavSim inputs + a GPU). The selector
  function and its caller are the real, loaded ones; the full-model forward is covered by stack/tests/test_r10_scorer_eval_rank_switch.py (CPU rig).
Writes JSON ``{"verdict": "PASS"|"FAIL", "checks": [...]}`` (indent 1); exit 0 PASS, 3 FAIL.
"""
import argparse
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "..", "2026-12-07-r10-arm-read", "code")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import r10_reach as RR  # noqa: E402

SCHEMA = "r10_reach_selfix-1"
ENV = "TANITAD_R10_EVAL_RANK"
MODES = ("veto", "ep_geom")
_NOT_GIVEN = object()
chk = RR.chk


def _scorer_of_model(model):
    """The scorer module the model's forward really calls: the `_r10s` global of the module that defines the model class (or a base class)."""
    for cls in type(model).__mro__:
        m = sys.modules.get(cls.__module__)
        if m is not None and hasattr(m, "_r10s"):
            return m, m._r10s
    return None, None


def _np_path_len(fan_b):
    out = []
    for cand in fan_b.tolist():
        prev, tot = (0.0, 0.0), 0.0
        for x, y in cand:
            tot += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
        out.append(tot)
    return out


def check_eval_rank(mode, model, expect_tree=None, scorer=_NOT_GIVEN, model_mod=_NOT_GIVEN, loader_stamp=_NOT_GIVEN, n_cand=None, quote=_NOT_GIVEN):
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    out = []
    env = os.environ.get(ENV)
    if scorer is _NOT_GIVEN or model_mod is _NOT_GIVEN:
        model_mod, scorer = _scorer_of_model(model)
    try:
        got = scorer.eval_rank_mode() if scorer is not None else "<no scorer>"
    except Exception as e:  # noqa: BLE001 -- a raising mode reader (bad value, or a scorer without the modes) is a FAIL, not a crash
        got = f"{type(e).__name__}: {e}"
    out.append(chk(f"env_is_{mode}", env == mode and got == mode, f"{ENV}={env!r}; scorer.eval_rank_mode()={got!r}"))
    out.append(chk("model_eval", getattr(model, "training", True) is False, f"model.training={getattr(model, 'training', None)}"))
    sf = (getattr(scorer, "__file__", "") or "").replace("\\", "/")
    if expect_tree is not None:
        want = expect_tree.replace("\\", "/").rstrip("/") + "/stack/"
        ranks = tuple(getattr(scorer, "EVAL_RANKS", ()))
        has = bool(scorer is not None and getattr(scorer, "EVAL_RANK_ENV", None) == ENV and all(m in ranks for m in MODES)
                   and getattr(scorer, "VETO_P", None) == 0.5 and isinstance(getattr(scorer, "EP_GEOM_FLOOR_M", None), (int, float)))
        out.append(chk("scorer_is_selfix_tree", sf.startswith(want) and has, f"the model's `_r10s` is {sf!r}, want under {want!r} with EVAL_RANKS carrying {MODES}, VETO_P 0.5 and EP_GEOM_FLOOR_M"))
    if loader_stamp is not _NOT_GIVEN:
        st = (loader_stamp or {}).get("eval_rank") if isinstance(loader_stamp, dict) else None
        out.append(chk(f"stamp_says_{mode}", st == mode, f"loader rec['r10_scorer']['eval_rank']={st!r}"))
    out.append(_functional(mode, scorer, model_mod, n_cand))
    if mode == "ep_geom" and quote is not _NOT_GIVEN:
        qv = (quote or {}).get("value_m") if isinstance(quote, dict) else None
        cv = getattr(scorer, "EP_GEOM_FLOOR_M", None)
        out.append(chk("floor_matches_quote", qv is not None and cv is not None and abs(float(qv) - float(cv)) < 1e-9,
                       f"scorer EP_GEOM_FLOOR_M={cv!r}; navsim progress_distance_threshold quoted on the pod={qv!r} ({(quote or {}).get('where') if isinstance(quote, dict) else None})"))
    return out


def _functional(mode, scorer, model_mod, n_cand=None, max_seeds=64):
    import torch
    name = f"ranks_by_{mode}"
    try:
        n = int(n_cand or 52)
        e9 = getattr(model_mod, "e9_rank", None)
        if scorer is None or e9 is None:
            return chk(name, False, "no scorer / e9_rank on the model's module")
        for seed in range(max_seeds):                     # find a batch on which the mode's pick and `blended`'s DISAGREE (else the check proves nothing)
            g = torch.Generator().manual_seed(seed)
            B = 8
            lg = torch.randn(B, n, 5, generator=g) * 2.0
            blended = torch.randn(B, n, generator=g)
            fan = torch.cumsum(torch.rand(B, n, 8, 2, generator=g) * torch.tensor([6.0, 1.0]), dim=2)      # forward-moving fans, lengths spread over [~0, ~50] m
            reach = torch.rand(B, n, generator=g) > 0.2
            reach[:, 0] = True
            out = {"r10_term_logits": lg, "anchor_traj": fan, "reach_keep": reach}
            blended_pick = e9(blended, {"reach_keep": reach})[0].argmax(1)
            surv = torch.isfinite(e9(blended, {"reach_keep": reach})[0])
            if mode == "veto":
                p = torch.sigmoid(lg)
                ok = (p[..., 0] >= 0.5) & (p[..., 1] >= 0.5)
                keep = surv & ok
                exp = torch.where(keep.any(1), blended.masked_fill(~keep, float("-inf")).argmax(1), blended.masked_fill(~surv, float("-inf")).argmax(1))
            else:
                keys = []
                for b in range(B):
                    L = _np_path_len(fan[b])
                    mx = max(L)
                    fl = float(getattr(scorer, "EP_GEOM_FLOOR_M", 5.0))
                    ep = [1.0] * n if mx < fl else [x / mx for x in L]
                    pb = torch.sigmoid(lg[b])
                    keys.append([math.log(float(pb[i, 0] * pb[i, 1] * (5 * pb[i, 2] + 5 * ep[i] + 2 * pb[i, 3]) / 12.0) + 1e-6) for i in range(n)])
                key_exp = torch.tensor(keys, dtype=torch.float32)
                exp = key_exp.masked_fill(~surv, float("-inf")).argmax(1)
            if bool((exp != blended_pick).any()):
                break
        else:
            return chk(name, False, f"no batch on which the {mode} pick and blended's disagree in {max_seeds} seeds (the check would prove nothing)")
        key = scorer.selection_override(out, blended, False)
        rank, _ = e9(key, out)
        chosen = rank.argmax(1)
        ok_all = bool((chosen == exp).all())
        return chk(name, ok_all and ("r10_sel_score" in out) and bool((chosen != blended_pick).any()),
                   f"seed {seed}: chosen==independent {mode} argmax on {int((chosen == exp).sum())}/{B} rows, r10_sel_score exported={'r10_sel_score' in out}, "
                   f"rows where the choice differs from blended's={int((chosen != blended_pick).sum())}")
    except BaseException as e:  # noqa: BLE001
        return chk(name, False, f"{type(e).__name__}: {e}")


def _verdict(checks):
    return RR.verdict_of(checks)


def _write(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
        fh.write("\n")


def run(a):
    cfg_json = json.load(open(a.config, encoding="utf-8"))
    quote = json.load(open(a.navsim_threshold_json, encoding="utf-8")) if a.navsim_threshold_json and os.path.exists(a.navsim_threshold_json) else _NOT_GIVEN
    base = {"schema": SCHEMA, "arm": "r10scr", "mode": a.mode, "env_rank_at_start": os.environ.get(ENV), "ckpt": os.path.abspath(a.ckpt), "config": os.path.abspath(a.config),
            "expect_tree": a.expect_tree}
    rec_b, rec_a = dict(base, part="arm_read_checks_default_mode"), dict(base, part=f"eval_rank_{a.mode}")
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
        checks_a = check_eval_rank(a.mode, model, a.expect_tree, loader_stamp=stamp if stamp is not None else _NOT_GIVEN, n_cand=n_cand, quote=quote)
    except BaseException as e:  # noqa: BLE001
        checks_b = [chk("model_build", False, f"{type(e).__name__}: {str(e)[:600]}")]
        checks_a = [chk("model_build", False, "the model did not build (see the arm read checks)")]
        rec_b["traceback_tail"] = traceback.format_exc()[-1500:]
    rec_b["checks"], rec_b["verdict"] = checks_b, _verdict(checks_b)
    rec_a["checks"], rec_a["verdict"] = checks_a, _verdict(checks_a)
    _write(a.out, rec_b)
    _write(a.out_selfix, rec_a)
    print("ZZR10REACH_" + rec_b["verdict"], "ZZR10REACHSELFIX_" + rec_a["verdict"], json.dumps([(c["name"], c["ok"]) for c in checks_b + checks_a]))
    return 0 if rec_b["verdict"] == "PASS" and rec_a["verdict"] == "PASS" else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=MODES)
    for k in ("pkg-code", "ckpt", "config", "expect-tree", "out", "out-selfix"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--navsim-threshold-json", default="")
    ap.add_argument("--device", default="cpu")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
