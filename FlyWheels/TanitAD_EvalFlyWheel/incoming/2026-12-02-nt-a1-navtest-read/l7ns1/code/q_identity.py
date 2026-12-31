#!/usr/bin/env python3
"""q_identity -- L7-NS-1 control Q1 / Q1-MUT (PREREG_L7NS1_QRERANK.md sec. 4).

  python q_identity.py --ckpt ckpt_ema_12478.pt --q-s0 q_R8_LEGAL.npz --q-s1 q_R8_LEGAL_s1.npz --out Q1.json [--form strict|pre_graft] [--tol 1e-5]

Loads ONLY the confidence-head weights from A1's checkpoint state dict (CPU), applies them to the dumped ``q`` and compares:
  * Q1 strict   (the prereg's wording): head(q) vs the dumped ``refined_logits``  -- max abs <= tol on EVERY token;
  * Q1 pre_graft (what the head can reproduce by itself): head(q) vs the dumped ``conf_pre`` (the head's own output in the roll).
``refined_logits = conf_pre + graft terms`` (``_apply_grafts``, refc.py:3728), so strict can only pass where the grafts add exactly 0 (or the seam clamp is off and terms are
absent).  The gating form is ``--form`` (default strict = the sealed wording); both are always reported, plus the graft delta, so a strict FAIL with a pre_graft PASS is visible as
exactly what it is (the prereg named the head loosely; see BUILD_NOTES.md).  Q1-MUT: q rows permuted within each token (fixed rng) must FAIL the gating form.

Head key: the LAST ``...cascade.conf_heads.<i>.{weight,bias}`` of the state dict (A1 builds F3, so refined_logits is scored by the cascade's last head, NOT ``conf_head`` which
scores the 117-anchor classifier pass; refc.py:2844 vs :2910).  ``--head-prefix`` forces an exact prefix; more than one candidate prefix without it REFUSES.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np

TOL = 1e-5
MUT_FRAC = 0.95
KEY_RE = re.compile(r"^(?P<pre>.*cascade\.conf_heads\.)(?P<i>\d+)\.(?P<leaf>weight|bias)$")


class Q1Refused(RuntimeError):
    pass


def pick_head(sd: dict, prefix: str = "") -> tuple:
    """-> (weight [1,d] float32 ndarray, bias [1] float32 ndarray, key prefix used).  The last cascade confidence head, or ``prefix`` + {weight,bias}."""
    if prefix:
        wk, bk = prefix + "weight", prefix + "bias"
        if wk not in sd or bk not in sd:
            raise Q1Refused(f"--head-prefix {prefix!r}: {wk} / {bk} not in the state dict")
        return _np(sd[wk]), _np(sd[bk]), prefix
    cands = {}
    for k in sd:
        m = KEY_RE.match(k)
        if m:
            cands.setdefault(m.group("pre"), {}).setdefault(int(m.group("i")), set()).add(m.group("leaf"))
    if not cands:
        raise Q1Refused("no '...cascade.conf_heads.<i>.weight' key in the state dict (A1 builds --f3-per-layer; pass --head-prefix explicitly to test another head)")
    if len(cands) > 1:
        raise Q1Refused(f"{len(cands)} different cascade prefixes in the state dict ({sorted(cands)}): pass --head-prefix")
    pre, idx = next(iter(cands.items()))
    last = max(idx)
    if idx[last] != {"weight", "bias"}:
        raise Q1Refused(f"cascade head {last} lacks weight/bias: {idx[last]}")
    if sorted(idx) != list(range(last + 1)):
        raise Q1Refused(f"cascade head indices {sorted(idx)} are not contiguous 0..{last}")
    pfx = f"{pre}{last}."
    return _np(sd[pfx + "weight"]), _np(sd[pfx + "bias"]), pfx


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _np(t) -> np.ndarray:
    if hasattr(t, "detach"):
        t = t.detach().cpu().float().numpy()
    return np.asarray(t, np.float32)


def load_head(ckpt_path: str, prefix: str = "") -> tuple:
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
        sd = ck["model"]                                       # refcv6_loader.py:349-351: ck["model"] is what the bridge strict-loads
    elif isinstance(ck, dict) and any(isinstance(v, torch.Tensor) for v in ck.values()):
        sd = ck
    else:
        raise Q1Refused(f"checkpoint has no 'model' state dict (keys: {sorted(ck)[:10] if isinstance(ck, dict) else type(ck)})")
    return pick_head(sd, prefix)


def apply_head(q: np.ndarray, w: np.ndarray, b: np.ndarray, chunk: int = 128) -> np.ndarray:
    """q [U,149,d] float32 -> logits [U,149] float32 = nn.functional.linear(q, w, b).squeeze(-1) on CPU (the same op the model used)."""
    import torch
    wt, bt = torch.from_numpy(np.ascontiguousarray(w, np.float32)), torch.from_numpy(np.ascontiguousarray(b, np.float32))
    out = []
    with torch.no_grad():
        for i in range(0, len(q), chunk):
            out.append(torch.nn.functional.linear(torch.from_numpy(np.ascontiguousarray(q[i:i + chunk], np.float32)), wt, bt).squeeze(-1).numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, q.shape[1]), np.float32)


def permute_rows(q: np.ndarray, seed: int = 0) -> np.ndarray:
    """Q1-MUT: the candidate rows of every token permuted among themselves (a fresh permutation per token that moves at least one row)."""
    rng = np.random.RandomState(seed)
    out = np.empty_like(q)
    n = q.shape[1]
    for i in range(len(q)):
        p = rng.permutation(n)
        while n > 1 and (p == np.arange(n)).all():
            p = rng.permutation(n)
        out[i] = q[i][p]
    return out


def compare(pred: np.ndarray, ref: np.ndarray, tol: float) -> dict:
    per_tok = np.abs(pred.astype(np.float64) - ref.astype(np.float64)).max(1)
    return {"max_abs": float(per_tok.max()) if len(per_tok) else None, "n_tokens": int(len(per_tok)), "n_tokens_within_tol": int((per_tok <= tol).sum()),
            "frac_tokens_over_tol": float((per_tok > tol).mean()) if len(per_tok) else None, "pass": bool(len(per_tok) > 0 and (per_tok <= tol).all())}


def q1_seed(q: np.ndarray, refined: np.ndarray, conf_pre: np.ndarray, w, b, *, form: str, tol: float, expect_n: int | None, mut_seed: int = 0) -> dict:
    """Q1 + Q1-MUT for ONE inference seed's dump.  ``form``: 'strict' (vs refined_logits) | 'pre_graft' (vs conf_pre) -- the gating comparison."""
    if form not in ("strict", "pre_graft"):
        raise Q1Refused(f"form {form!r}")
    if w.shape != (1, q.shape[2]) or b.shape != (1,):
        raise Q1Refused(f"head weight {w.shape} / bias {b.shape} do not fit q's d = {q.shape[2]}")
    pred = apply_head(q, w, b)
    strict, pre = compare(pred, refined, tol), compare(pred, conf_pre, tol)
    gate = strict if form == "strict" else pre
    ref_gate = refined if form == "strict" else conf_pre
    mut = compare(apply_head(permute_rows(q, mut_seed), w, b), ref_gate, tol)
    graft = np.abs(refined.astype(np.float64) - conf_pre.astype(np.float64))
    mut_pass = (not mut["pass"]) and (mut["frac_tokens_over_tol"] is not None and mut["frac_tokens_over_tol"] >= MUT_FRAC)
    n_ok = expect_n is None or len(q) == expect_n
    return {"n_tokens": int(len(q)), "expected_n": expect_n, "n_tokens_as_expected": bool(n_ok), "d": int(q.shape[2]), "tol": tol, "gating_form": form,
            "Q1_strict_vs_refined_logits": strict, "Q1_pre_graft_vs_conf_pre": pre,
            "graft_delta_refined_minus_conf_pre": {"max_abs": float(graft.max()) if graft.size else None, "n_tokens_nonzero": int((graft.max(1) > 0).sum()),
                                                   "n_tokens": int(len(graft))},
            "Q1_pass": bool(gate["pass"] and n_ok),
            "Q1_MUT": dict(mut, must_fail=True, rule=f"gating comparison must FAIL and >= {MUT_FRAC} of tokens exceed tol", pass_=bool(mut_pass)),
            "Q1_MUT_pass": bool(mut_pass), "pass": bool(gate["pass"] and n_ok and mut_pass)}


def run(args) -> dict:
    w, b, pfx = load_head(args.ckpt, args.head_prefix)
    res = {"ckpt": args.ckpt, "head_key_prefix": pfx, "head_weight_shape": list(w.shape), "form": args.form, "tol": args.tol, "seeds": {}}
    for sd, path in (("s0", args.q_s0), ("s1", args.q_s1)):
        if not path:
            continue                                           # smoke: one seed
        z = np.load(path, allow_pickle=False)
        if "synthetic" in z.files:
            raise Q1Refused(f"{path} is SYNTHETIC test data")
        for k in ("q", "refined_logits", "conf_pre"):
            if k not in z.files:
                raise Q1Refused(f"{path} has no {k!r}")
        res["seeds"][sd] = q1_seed(z["q"], z["refined_logits"], z["conf_pre"], w, b, form=args.form, tol=args.tol, expect_n=(args.expect_n or None))
        res["seeds"][sd]["file"] = path
        res["seeds"][sd]["file_sha256"] = _sha256(path)
    res["pass"] = bool(all(v["pass"] for v in res["seeds"].values()))
    res["Q1_pass"] = bool(all(v["Q1_pass"] for v in res["seeds"].values()))
    res["Q1_MUT_pass"] = bool(all(v["Q1_MUT_pass"] for v in res["seeds"].values()))
    res["Q1_pre_graft_pass_all_seeds"] = bool(all(v["Q1_pre_graft_vs_conf_pre"]["pass"] for v in res["seeds"].values()))
    res["Q1_strict_pass_all_seeds"] = bool(all(v["Q1_strict_vs_refined_logits"]["pass"] for v in res["seeds"].values()))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("ckpt", "q-s0", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--q-s1", default="", help="omit in the smoke (one seed); the full read needs both")
    ap.add_argument("--form", default="pre_graft", choices=["strict", "pre_graft"])   # MM: PREREG_L7NS1 AMENDMENT-1 gates on pre_graft
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--head-prefix", default="")
    ap.add_argument("--expect-n", type=int, default=2089, help="0 = do not check the token count (smoke on 20 tokens)")
    a = ap.parse_args(argv)
    try:
        res = run(a)
    except Q1Refused as e:
        res = {"pass": False, "refused": str(e)}
        print("ZZQ1_REFUSED " + str(e), flush=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("ZZQ1 " + json.dumps({"pass": res["pass"], "form": a.form, "strict_all": res.get("Q1_strict_pass_all_seeds"),
                                "pre_graft_all": res.get("Q1_pre_graft_pass_all_seeds"), "mut": res.get("Q1_MUT_pass")}), flush=True)
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
