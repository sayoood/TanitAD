#!/usr/bin/env python3
"""Post-training zero-gradient gate for a VDAC-TRK head (CLAUDE.md: Adam allocates state lazily, so a registered parameter with NO optimizer state never got a gradient).

Reads <train_dir>/aux_drv.pt (vdt_train.save: {"head": state_dict, "opt": AdamW state_dict, ...}) and requires, for EVERY parameter of the optimiser's groups:
  (1) an optimizer-state entry exists, (2) exp_avg and exp_avg_sq are finite, (3) exp_avg_sq is not identically zero (a gradient reached it at least once),
and that the groups cover exactly HEAD_PARAMS scalars (vdt_gate.HEAD_PARAMS = 2,440,450) = every trainable scalar of the head.
  vdt_zerograd.py --train-dir DIR --out report.json      rc 0 PASS, rc 1 FAIL (the report names every offender)
  vdt_zerograd.py --selftest                              deliberate regressions (a param with no state; a param whose exp_avg_sq is zero) must FAIL, a healthy one must PASS
This is the same instrument class as probe_zerograd3.py (reads untrained parameters from the optimizer state), restricted to the one head."""
import argparse
import json
import sys

HEAD_PARAMS = 2440450


def check(ckpt: dict, head_params=HEAD_PARAMS) -> dict:
    import torch
    opt = ckpt["opt"]
    ids = [i for g in opt["param_groups"] for i in g["params"]]
    st = opt["state"]
    no_state, zero_sq, nonfinite, total, per = [], [], [], 0, []
    for i in ids:
        s = st.get(i)
        if s is None:
            no_state.append(i)
            continue
        ea, es = s["exp_avg"], s["exp_avg_sq"]
        total += int(es.numel())
        fin = bool(torch.isfinite(ea).all() and torch.isfinite(es).all())
        mx = float(es.max())
        per.append({"idx": i, "numel": int(es.numel()), "exp_avg_abs_sum": float(ea.abs().sum()), "exp_avg_sq_max": mx})
        if not fin:
            nonfinite.append(i)
        if mx == 0.0:
            zero_sq.append(i)
    # a param with no state has no numel here: count it from the head's own state_dict only when the totals disagree
    head_numel = sum(int(v.numel()) for v in ckpt["head"].values() if v.dtype.is_floating_point)
    ok = not no_state and not zero_sq and not nonfinite and total == head_params
    return {"n_params": len(ids), "n_with_state": len(ids) - len(no_state), "no_state": no_state, "zero_exp_avg_sq": zero_sq, "nonfinite": nonfinite,
            "numel_with_state": total, "expected_numel": head_params, "head_state_dict_float_numel": head_numel, "update": ckpt.get("update"), "PASS": ok, "per_param": per}


def selftest() -> int:
    import torch
    ps = [torch.nn.Parameter(torch.randn(4, 3)), torch.nn.Parameter(torch.randn(5)), torch.nn.Parameter(torch.randn(2))]
    n = sum(p.numel() for p in ps)

    def run(kind):
        opt = torch.optim.AdamW(ps, lr=1e-2)
        for _ in range(3):
            opt.zero_grad()
            loss = (ps[0] ** 2).sum() + (ps[1] ** 2).sum()
            if kind != "nostate":
                loss = loss + (ps[2] ** 2).sum() * (0.0 if kind == "zerograd" else 1.0)     # zerograd: a gradient of exact zeros -> state exists, exp_avg_sq == 0
            loss.backward()
            opt.step()
        return check({"head": {"a": ps[0].data, "b": ps[1].data, "c": ps[2].data}, "opt": opt.state_dict(), "update": 3}, head_params=n)
    good, nost, zg = run("good"), run("nostate"), run("zerograd")
    print("selftest healthy PASS=%s | no-state arm PASS=%s no_state=%s | zero-grad arm PASS=%s zero=%s" % (good["PASS"], nost["PASS"], nost["no_state"], zg["PASS"], zg["zero_exp_avg_sq"]))
    ok = good["PASS"] and not nost["PASS"] and nost["no_state"] and not zg["PASS"] and zg["zero_exp_avg_sq"]
    print("ZZVDTZG_SELFTEST_" + ("PASS" if ok else "BROKEN"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import torch
    ck = torch.load(a.train_dir.rstrip("/") + "/aux_drv.pt", map_location="cpu", weights_only=False)
    r = check(ck)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print("ZZVDTZG %s params %d with_state %d numel %d/%d no_state %s zero_exp_avg_sq %s nonfinite %s update %s" % (
        "PASS" if r["PASS"] else "FAIL", r["n_params"], r["n_with_state"], r["numel_with_state"], r["expected_numel"], r["no_state"], r["zero_exp_avg_sq"], r["nonfinite"], r["update"]))
    return 0 if r["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
