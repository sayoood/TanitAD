#!/usr/bin/env python3
"""ZG, the post-train zero-gradient gate for a FORECAST head (PREREG_VAGT_FORECAST.md sec 6 ZG).  CLAUDE.md: Adam allocates state lazily, so a registered parameter with NO optimiser
state never received a gradient.

Reads <train_dir>/vagt_head.pt (forecast_train.save: {"format": "vagt_forecast_head/1", "head": state_dict, "opt": AdamW state_dict, "update", "meta"}) and requires:
  * everything `vagt/chain/vagt_zerograd.check` requires of the parent head (IMPORTED, not copied): every optimiser parameter has state, finite and non-zero exp_avg / exp_avg_sq, the optimiser
    holds EXACTLY the head's parameters (total numel == the head's), the future head is covered;
  * the sec 6 additions, attributed BY NAME (the names come from a head rebuilt from meta.head_config, whose `named_parameters()` order is the optimiser's):
      - `e_time` AND `W_ego` (w_ego.weight, w_ego.bias; when the head was built with hist_ego 1) each carry Adam state with a NON-ZERO exp_avg;
      - EVERY head parameter (the originals too) carries state with a non-zero exp_avg;
      - NO TRUNK parameter is in the optimiser: the optimiser's parameter count and numel equal the rebuilt head's, each state tensor has its parameter's shape, and the checkpoint carries no tensor
        outside the head's own names;
      - the head carries the history levers its meta says (hist_frames 3 -> e_time [3, ctx_dim]; hist_ego 1 -> w_ego).
  zg_forecast.py --train-dir DIR --out report.json      rc 0 PASS, rc 1 FAIL (the report names every offender)
  zg_forecast.py --selftest                              deliberate regressions: a healthy forecast head PASSES; a checkpoint with W_ego's state removed FAILS (the card's regression arm);
                                                         e_time's state removed FAILS; W_ego with an exactly-0 gradient FAILS; a trunk-like extra parameter in the groups FAILS; a trunk tensor in
                                                         the checkpoint FAILS; a parent-format checkpoint is refused
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
CHAIN = str(HERE.parents[1] / "chain")               # vagt/chain, imported READ-ONLY (vagt_zerograd)
if CHAIN not in sys.path:
    sys.path.insert(0, CHAIN)

import forecast_head as FH  # noqa: E402  (also puts vagt/build on sys.path)
import torch  # noqa: E402
import vagt_zerograd as Z  # noqa: E402  (parent ZG: check())

FORMAT = "vagt_forecast_head/1"
HEAD_PARAMS_PARENT = Z.HEAD_PARAMS                    # {0: 2390797, 8: 2396965} at the registered head width


def rebuild(head_config: dict) -> FH.ForecastHead:
    return FH.build_forecast_head(FH.ForecastConfig(**head_config))


def expected_head_params(head_config: dict) -> int:
    """the numel the optimiser must hold: the REBUILT head's own count (the registered table is checked by the launch gate's G-DVB; here the checkpoint must be self-consistent with its meta)."""
    return sum(p.numel() for p in rebuild(head_config).parameters())


def check(ckpt: dict) -> dict:
    meta = ckpt.get("meta", {})
    hc = meta.get("head_config")
    if ckpt.get("format") != FORMAT or not hc:
        return {"PASS": False, "reasons": [f"unexpected checkpoint format {ckpt.get('format')!r} / no meta.head_config (a parent vagt_head/1 checkpoint is not a forecast head)"]}
    head = rebuild(hc)
    names = [n for n, _ in head.named_parameters()]
    shapes = {n: tuple(p.shape) for n, p in head.named_parameters()}
    n_head = sum(p.numel() for p in head.parameters())
    base = Z.check(ckpt, n_head, require_fut=int(hc.get("fut_steps", 0)) > 0)     # the parent's generic ZG, imported
    reasons = []
    if not base["PASS"]:
        reasons.append("the parent ZG (vagt_zerograd.check) FAILS: " + json.dumps({k: base[k] for k in ("no_state", "zero_exp_avg_sq", "zero_exp_avg", "nonfinite", "numel_with_state", "expected_numel", "fut_ok")}))
    opt = ckpt["opt"]
    ids = [i for g in opt["param_groups"] for i in g["params"]]
    st = opt["state"]
    per = {}
    if len(ids) != len(names):
        reasons.append(f"the optimiser holds {len(ids)} parameters, the head rebuilt from meta has {len(names)}: a parameter is missing from, or a TRUNK parameter is in, the optimiser")
    else:
        for n, i in zip(names, ids):
            s = st.get(i)
            if s is None:
                per[n] = {"state": False}
                continue
            ea, es = s["exp_avg"], s["exp_avg_sq"]
            per[n] = {"state": True, "shape_ok": tuple(ea.shape) == shapes[n], "finite": bool(torch.isfinite(ea).all() and torch.isfinite(es).all()),
                      "exp_avg_abs_sum": float(ea.abs().sum()), "exp_avg_sq_max": float(es.max())}
        for n, r in per.items():
            if not r["state"]:
                reasons.append(f"{n}: NO Adam state (it never received a gradient)")
            elif not r["shape_ok"]:
                reasons.append(f"{n}: the optimiser's state shape is not the head parameter's (a foreign parameter is in the groups)")
            elif not r["finite"]:
                reasons.append(f"{n}: non-finite Adam state")
            elif not r["exp_avg_abs_sum"] > 0.0:
                reasons.append(f"{n}: exp_avg is identically 0 (state exists but the gradient was exactly 0)")
    want = {n for n in names if n == "e_time" or n.startswith("w_ego")}
    if hc.get("hist_frames") and "e_time" not in names:
        reasons.append("meta says hist_frames > 0 but the head has no e_time")
    if hc.get("hist_ego") and not any(n.startswith("w_ego") for n in names):
        reasons.append("meta says hist_ego 1 but the head has no W_ego")
    for n in sorted(want):
        r = per.get(n)
        if r is None or not (r.get("state") and r.get("exp_avg_abs_sum", 0.0) > 0.0):
            reasons.append(f"history parameter {n}: no non-zero exp_avg (ZG)")
    keys = set(ckpt["head"])
    extra = sorted(keys - set(FH_state_keys(head)))
    if extra:
        reasons.append(f"the checkpoint carries tensor(s) outside the head's own names (a trunk parameter?): {extra[:4]}")
    hs = FH_state_keys(head)
    missing = sorted(set(hs) - keys)
    if missing:
        reasons.append(f"the checkpoint lacks head tensor(s): {missing[:4]}")
    return {"PASS": not reasons, "reasons": reasons, "n_params": len(ids), "head_numel": n_head, "history_params": {n: per.get(n) for n in sorted(want)}, "update": ckpt.get("update"),
            "hist": meta.get("hist"), "parent_zg_pass": base["PASS"], "per_param": per}


def FH_state_keys(head) -> list:
    return list(head.state_dict().keys())


# ------------------------------------------------------------------------------------------------ self-test (deliberate regressions)
def _tiny_cfg(ego=1, fut=8):
    return {"ctx_dim": 32, "width": 32, "heads": 4, "depth": 2, "n_queries": 8, "fut_steps": fut, "seed": 1, "hist_frames": 3, "hist_ego": ego}


def _train(kind: str):
    """a real 3-step training of a tiny forecast head through the real loss; `kind` plants one defect."""
    import dataclasses

    import agent_head as AH
    torch.manual_seed(0)
    cfg = FH.ForecastConfig(**_tiny_cfg())
    head = FH.build_forecast_head(cfg)
    params = list(head.parameters())
    extra = torch.nn.Parameter(torch.randn(7)) if kind == "trunk_param" else None
    opt = torch.optim.AdamW(params + ([extra] if extra is not None else []), lr=1e-2)
    g = torch.Generator().manual_seed(3)
    B, A = 4, 5
    tg = {"box": torch.cat([torch.rand(B, A, 1, generator=g) * 90 - 25, torch.rand(B, A, 1, generator=g) * 50 - 25, torch.rand(B, A, 2, generator=g) * 3 + 1], -1), "yaw": torch.rand(B, A, generator=g) * 6 - 3,
          "cls": torch.randint(0, 4, (B, A), generator=g), "valid": torch.ones(B, A, dtype=torch.bool), "vel": torch.randn(B, A, 2, generator=g) * 3,
          "fut": torch.randn(B, A, 8, 3, generator=g), "fmask": torch.rand(B, A, 8, generator=g) > 0.3}
    for _ in range(3):
        opt.zero_grad()
        ctx, ego = torch.randn(B, 3, 6, 32), torch.randn(B, 3, 3)
        if kind == "ego_zero_grad":
            ego = ego * 0.0                                     # W_ego's weight gradient is exactly 0 (input 0); its bias still moves -> the weight tensor of exp_avg == 0
        L = AH.vagt_loss(head(ctx, ego), tg)
        loss = L["total"]
        if extra is not None:
            loss = loss + (extra ** 2).sum()
        loss.backward()
        if kind == "ego_zero_grad":
            head.w_ego.bias.grad = torch.zeros_like(head.w_ego.bias)
        opt.step()
    ck = {"format": FORMAT, "head": head.state_dict(), "opt": opt.state_dict(), "update": 3, "meta": {"head_config": dataclasses.asdict(cfg), "hist": {"frames": 3, "mode": "true", "ego": 1}}}
    if kind == "trunk_tensor":
        ck["head"] = {**ck["head"], "trunk.scene_proj.weight": torch.zeros(4, 4)}
    names = [n for n, _ in head.named_parameters()]
    return ck, names


def _drop_state(ck, names, prefix):
    ids = [i for gp in ck["opt"]["param_groups"] for i in gp["params"]]
    for n, i in zip(names, ids):
        if n == prefix or n.startswith(prefix):
            ck["opt"]["state"].pop(i, None)
    return ck


def selftest() -> int:
    good_ck, names = _train("good")
    good = check(good_ck)
    arms = {}
    ck, _ = _train("good")
    arms["W_ego state removed (the card's regression arm)"] = check(_drop_state(ck, names, "w_ego"))
    ck, _ = _train("good")
    arms["e_time state removed"] = check(_drop_state(ck, names, "e_time"))
    ck, _ = _train("good")
    arms["an ORIGINAL parameter's state removed (fut.weight)"] = check(_drop_state(ck, names, "fut.weight"))
    ck, _ = _train("ego_zero_grad")
    arms["W_ego weight gradient exactly 0"] = check(ck)
    ck, _ = _train("trunk_param")
    arms["a trunk-like parameter in the optimiser groups"] = check(ck)
    ck, _ = _train("trunk_tensor")
    arms["a trunk tensor in the checkpoint"] = check(ck)
    ck, _ = _train("good")
    ck["format"] = "vagt_head/1"
    arms["a parent-format checkpoint"] = check(ck)
    print("selftest healthy PASS=%s reasons=%s" % (good["PASS"], good["reasons"]))
    for k, v in arms.items():
        print("selftest regression [%s] PASS=%s -> %s" % (k, v["PASS"], (v["reasons"] or ["-"])[0][:110]))
    ok = good["PASS"] and all(not v["PASS"] for v in arms.values()) and all(v["reasons"] for v in arms.values())
    print("ZZFORECASTZG_SELFTEST_" + ("PASS" if ok else "BROKEN"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.train_dir:
        ap.error("--train-dir is required (or --selftest)")
    ck = torch.load(a.train_dir.rstrip("/\\") + "/vagt_head.pt", map_location="cpu", weights_only=False)
    r = check(ck)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print("ZZFORECASTZG %s params %s history %s reasons %s" % ("PASS" if r["PASS"] else "FAIL", r.get("n_params"), {k: (v or {}).get("exp_avg_abs_sum") for k, v in r.get("history_params", {}).items()}, r["reasons"]))
    return 0 if r["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
