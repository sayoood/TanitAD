#!/usr/bin/env python3
"""Post-training zero-gradient gate for a VAGT head (card section 5 ZG; adapted from vdactrk/chain/vdt_zerograd.py).  CLAUDE.md: Adam allocates state lazily, so a
registered parameter with NO optimizer state never received a gradient.

Reads <train_dir>/vagt_head.pt (vagt_train.save: {"format": "vagt_head/1", "head": state_dict, "opt": AdamW state_dict, "update", "meta"}) and requires:
  (1) EVERY parameter of the optimiser's groups has a state entry;
  (2) exp_avg and exp_avg_sq are finite;
  (3) exp_avg is not identically zero AND exp_avg_sq is not identically zero (a gradient reached it) -- the card's "non-zero exp_avg", incl. the future head (fut.weight / fut.bias);
  (4) the optimiser holds EXACTLY the head: total numel == HEAD_PARAMS[fut_steps] (2,396,965 at f8; vagt_gate.HEAD_PARAMS).  The head is the only module the trainer hands to
      the optimiser, so a trunk parameter in the groups would break the count; and the checkpoint carries no trunk tensor at all (no key outside the head's own names);
  (5) the future head is present: some parameter named fut.* exists in the head state_dict and is covered by (1)-(3) (names map by index when the float state_dict aligns
      with the optimiser's parameter order, else the check falls back to numel and reports names as UNALIGNED).
  vagt_zerograd.py --train-dir DIR --out report.json [--fut-steps 8]     rc 0 PASS, rc 1 FAIL (the report names every offender)
  vagt_zerograd.py --selftest        deliberate regressions: a healthy head PASSES; a head whose fut state is removed FAILS; a fut whose gradient is exactly 0 FAILS; a trunk-like
                                     extra parameter in the groups FAILS the numel check
"""
import argparse
import json
import sys

HEAD_PARAMS = {0: 2390797, 8: 2396965}     # vagt_gate.HEAD_PARAMS (MEASURED by the build; BUILD_REPORT.md)


def check(ckpt: dict, head_params: int, require_fut: bool = True) -> dict:
    import torch
    opt = ckpt["opt"]
    ids = [i for g in opt["param_groups"] for i in g["params"]]
    st = opt["state"]
    sd = ckpt["head"]
    names = [k for k, v in sd.items() if v.dtype.is_floating_point]
    aligned = len(names) == len(ids)
    no_state, zero_sq, zero_ea, nonfinite, total, per = [], [], [], [], 0, []
    numel_by_idx = {}
    for pos, i in enumerate(ids):
        s = st.get(i)
        nm = names[pos] if aligned else "idx%d" % i
        if s is None:
            no_state.append(nm)
            continue
        ea, es = s["exp_avg"], s["exp_avg_sq"]
        total += int(es.numel())
        numel_by_idx[nm] = int(es.numel())
        if not bool(torch.isfinite(ea).all() and torch.isfinite(es).all()):
            nonfinite.append(nm)
        if float(es.max()) == 0.0:
            zero_sq.append(nm)
        if float(ea.abs().max()) == 0.0:
            zero_ea.append(nm)
        per.append({"name": nm, "numel": int(es.numel()), "exp_avg_abs_sum": float(ea.abs().sum()), "exp_avg_sq_max": float(es.max())})
    head_numel = sum(int(v.numel()) for v in sd.values() if v.dtype.is_floating_point)
    fut_names = [k for k in sd if k.split(".")[0] == "fut"]
    fut_ok = (not require_fut) or (bool(fut_names) and aligned and all(n in numel_by_idx and n not in zero_sq and n not in zero_ea for n in fut_names))
    ok = (not no_state and not zero_sq and not zero_ea and not nonfinite and total == head_params and head_numel == head_params and fut_ok
          and len(ids) == len(set(ids)))
    return {"n_params": len(ids), "n_with_state": len(ids) - len(no_state), "no_state": no_state, "zero_exp_avg_sq": zero_sq, "zero_exp_avg": zero_ea, "nonfinite": nonfinite,
            "numel_with_state": total, "expected_numel": head_params, "head_state_dict_float_numel": head_numel, "names_aligned": aligned, "fut_params": fut_names, "fut_ok": fut_ok,
            "update": ckpt.get("update"), "PASS": ok, "per_param": per}


def selftest() -> int:
    import torch
    torch.manual_seed(0)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(4, 3)
            self.fut = torch.nn.Linear(3, 6)

        def forward(self, x):
            return self.a(x), self.fut(self.a(x))
    n = sum(p.numel() for p in Head().parameters())

    def run(kind):
        h = Head()
        params = list(h.parameters()) + ([torch.nn.Parameter(torch.randn(7))] if kind == "extra" else [])
        opt = torch.optim.AdamW(params, lr=1e-2)
        for _ in range(3):
            opt.zero_grad()
            y, f = h(torch.randn(5, 4))
            loss = (y ** 2).sum()
            if kind != "nostate_fut":
                loss = loss + (f ** 2).sum() * (0.0 if kind == "zero_fut" else 1.0)     # zero_fut: state exists, gradient exactly 0
            if kind == "extra":
                loss = loss + (params[-1] ** 2).sum()
            loss.backward()
            opt.step()
        if kind == "nostate_fut":
            # the fut head never got a gradient -> AdamW allocates no state for it (as a trainer whose future term was never wired)
            pass
        return check({"head": h.state_dict(), "opt": opt.state_dict(), "update": 3}, head_params=n)
    good, nos, zer, ext = run("good"), run("nostate_fut"), run("zero_fut"), run("extra")
    print("selftest healthy PASS=%s | fut-state-removed PASS=%s no_state=%s | fut-zero-grad PASS=%s zero_sq=%s zero_ea=%s | extra-param PASS=%s numel %s/%s" % (
        good["PASS"], nos["PASS"], nos["no_state"], zer["PASS"], zer["zero_exp_avg_sq"], zer["zero_exp_avg"], ext["PASS"], ext["numel_with_state"], ext["expected_numel"]))
    ok = good["PASS"] and not nos["PASS"] and nos["no_state"] and not zer["PASS"] and zer["zero_exp_avg_sq"] and not ext["PASS"]
    print("ZZVAGTZG_SELFTEST_" + ("PASS" if ok else "BROKEN"))
    return 0 if ok else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir")
    ap.add_argument("--out")
    ap.add_argument("--fut-steps", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import torch
    ck = torch.load(a.train_dir.rstrip("/") + "/vagt_head.pt", map_location="cpu", weights_only=False)
    if ck.get("format") != "vagt_head/1":
        print("ZZVAGTZG FAIL unexpected checkpoint format %r" % (ck.get("format"),))
        return 1
    r = check(ck, HEAD_PARAMS[a.fut_steps], require_fut=a.fut_steps > 0)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print("ZZVAGTZG %s params %d with_state %d numel %d/%d no_state %s zero_exp_avg_sq %s zero_exp_avg %s nonfinite %s fut_ok %s aligned %s update %s" % (
        "PASS" if r["PASS"] else "FAIL", r["n_params"], r["n_with_state"], r["numel_with_state"], r["expected_numel"], r["no_state"], r["zero_exp_avg_sq"], r["zero_exp_avg"], r["nonfinite"],
        r["fut_ok"], r["names_aligned"], r["update"]))
    return 0 if r["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
