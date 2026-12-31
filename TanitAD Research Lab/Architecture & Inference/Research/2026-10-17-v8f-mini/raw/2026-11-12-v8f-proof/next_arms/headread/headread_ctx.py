#!/usr/bin/env python3
"""headread_ctx.py -- ADD177 section 8 Q3: the head's own read with the context of the imagined-state rollouts as an ARGUMENT. NEW file beside headread.py (sha256 be63218e..., unedited).
The instrument, rule, contrast, controls (a)-(d), the 47 near clips / 967 rows, the clip-cluster bootstrap (B 2,000, wua_a1.boot_w) and every number are headread.py's: this file imports
headread as a module and changes exactly one thing, the `context` handed to the pinned `st.rollout` inside wua_extract.rollouts (which hard-codes context=1). With --ctx 1 the extraction and the
read are the banked headread.py's (identity control, test_headread_ctx.py: states and HEADREAD_<RUN>.json cells/controls reproduce next_arms/headread/out/AXRK_s*/). --ctx 3 is the training form
(the predictor's context, hjepa.py:454): step h of the free run conditions on the last min(h + 1, 3) states. Names nothing; decides nothing (T0, MEASURED).

  python headread_ctx.py {extract|read|all} RUN [--ctx N] [--out DIR]     RUN = AXRK_s0|AXRK_s1|AXRK4_s0|AXRK4_s1|AXC1_s0|AXC1_s1 (also AX1_*)
Default out: next_arms/headread/out_ctx<N>/ . Output HEADREAD_<RUN>.json carries "context" and "ctx_tool_sha256" beside headread's own fields."""
import hashlib, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headread as H
import numpy as np
import torch

H.PSEUDO.setdefault("AXC1_s0", 9015)
H.PSEUDO.setdefault("AXC1_s1", 9016)
HEADREAD_SHA = "be63218e5aadc516a7d1859bb667cc42fdeed5914d3350fdd74ebcbcd50800c7"


def make_rollouts(WX, ctx):
    """wua_extract.rollouts, line for line, with context=ctx in place of the literal 1 (the only difference; a test asserts bit-equality at ctx 1 on real states)."""
    @torch.no_grad()
    def rollouts(wm, z1, act_raw, t):
        st = wm.stack
        T = z1.shape[0]
        out = {}
        hi = min(T - 1, t + 60)
        for cond, (da, dy) in WX.OFFS.items():
            a = act_raw[t:hi].clone()
            a[:, 0] += da
            a[:, 1] += dy
            a_sc = wm.scale_actions(a)
            zseq = z1[t:hi + 1][None]
            enc = st.encode(zseq, a_sc[None]) if hi - t >= 4 else None
            for lv, ks in WX.KS.items():
                kmax = max(k for k in ks if t + k * WX.STRIDE[lv] <= T - 1) if any(t + k * WX.STRIDE[lv] <= T - 1 for k in ks) else 0
                if kmax == 0 or (lv > 1 and enc is None):
                    for k in ks:
                        out[(cond, lv, k)] = None
                    continue
                if lv == 1:
                    acts = a_sc[:kmax][None]
                    z0 = z1[t][None]
                else:
                    acts = enc.act[lv - 1][:, :kmax]
                    z0 = enc.z[lv - 1][:, 0]
                    if acts.shape[1] < kmax:
                        kmax = acts.shape[1]
                        acts = acts[:, :kmax]
                roll = st.rollout(lv, z0, acts, context=ctx)[0]
                for k in ks:
                    out[(cond, lv, k)] = roll[k - 1].float().numpy() if k <= kmax else None
        return out
    return rollouts


def install(ctx):
    """pre-import the pinned wua_extract (pins checked first, as headread.extract does) and swap its rollouts; headread.extract looks `WX.rollouts` up at call time."""
    H.check_pins()
    sys.path.insert(0, H.WUA)
    import wua_extract as WX
    WX.rollouts = make_rollouts(WX, int(ctx))
    return WX


def main(argv):
    cmd, run = argv[0], argv[1]
    ctx = 3
    out = None
    i = 2
    while i < len(argv):
        if argv[i] == "--ctx":
            ctx = int(argv[i + 1]); i += 2
        elif argv[i] == "--out":
            out = argv[i + 1]; i += 2
        else:
            raise SystemExit("unknown argument " + argv[i])
    assert ctx in (1, 2, 3), "context must be 1..3 (the predictor's context is 3)"
    assert H.sha(os.path.join(HERE, "headread.py")) == HEADREAD_SHA, "headread.py changed"
    H.OUT = out or os.path.join(HERE, "out_ctx%d" % ctx)
    install(ctx)
    if cmd in ("extract", "all"):
        H.extract(run)
    if cmd in ("read", "all"):
        H.read(run)
        p = "%s/%s/HEADREAD_%s.json" % (H.OUT, run, run)
        r = json.load(open(p))
        r["context"] = ctx
        r["instrument_ctx"] = "headread_ctx.py (headread.py imported unedited; only the rollout context differs)"
        r["ctx_tool_sha256"] = H.sha(os.path.abspath(__file__))
        r["headread_py_sha256"] = HEADREAD_SHA
        json.dump(r, open(p, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
