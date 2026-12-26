#!/usr/bin/env python3
"""agent_oracle -- E-P2: replace A1's LEARNED agent-head output by ground-truth agent boxes at t0, inside an otherwise UNCHANGED run_bridge8 roll.

    python agent_oracle.py <pkg_code_dir> --oracle on|off|shuffle|empty --gt-npz <gt_agents.npz> -- <run_bridge8 argv ...>

Same wrapper pattern as gate_knockout.py / fan_dump.py (the banked bridge is imported unedited; three MODULE ATTRIBUTES of refcv8_bridge are patched):
  * load_refcv8 -- ORIGINAL first (strict load, G-DVB, premises), then ``model.core.agent_head`` is replaced by ``OracleHead`` which WRAPS the
                   learned head: it always runs the learned head on the same fmap (same RNG use, same dtype/device template), then, per mode,
                   returns the learned slots (off = identity control), GT slots (on), GT slots of ANOTHER token (shuffle = wrong-token control),
                   or GT slots with every row padded (empty = no agents at all).  Everything downstream (AgentTokenEmbed, soft presence scaling,
                   decoder cross-attention, scene path / BEV) is A1's own, untouched.
  * scene_seed  -- remembers (token, seed) for the next forward;  * run_model8 -- sets the token on the head, calls the ORIGINAL, asserts the head fired once.
GT slots are built exactly as refc_agents.OracleAgentEmbed builds them (presence_logit +-20, one-hot class, rates as given); learned keys that the
oracle does not define (``raw``) are DROPPED so any consumer of them fails loudly on the first token rather than reading stale learned values.
Writes <out>/oracle_tokens_<mode>.jsonl (per-token n_gt, learned top presence) and <out>/oracle_record_<mode>.json.
"""
import json, os, sys, time
import numpy as np

MODES = ("off", "on", "shuffle", "empty", "on_p03")


class OracleRefused(RuntimeError):
    pass


def _val(argv, flag):
    return argv[argv.index(flag) + 1]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: agent_oracle.py <pkg_code_dir> --oracle MODE --gt-npz F -- <bridge argv>", file=sys.stderr); return 2
    cut = argv.index("--"); head, bargv = argv[:cut], argv[cut + 1:]
    code = head[0]; mode = _val(head, "--oracle"); gtp = _val(head, "--gt-npz"); out = _val(bargv, "--out")
    if mode not in MODES:
        print(f"ZZREFUSE_mode {mode!r}", file=sys.stderr); return 2
    sys.path.insert(0, code)
    import torch
    import refcv8_bridge as B
    import run_bridge8 as RB8
    from tanitad.refs import refc_agents as RA
    z = np.load(gtp, allow_pickle=False)
    gt_tok = [str(t) for t in z["tokens"]]; gpos = {t: i for i, t in enumerate(gt_tok)}
    G = {k: z[k] for k in ("box", "yaw", "cls", "valid", "rates", "rmask")}
    os.makedirs(out, exist_ok=True)
    tokf = open(os.path.join(out, f"oracle_tokens_{mode}.jsonl"), "a", encoding="utf-8")
    state = {"pending": None, "adapter": None, "n_tok": 0}

    class OracleHead(torch.nn.Module):
        def __init__(self, orig, agents_cfg):
            super().__init__()
            self.orig = orig; self.oracle = RA.OracleAgentEmbed(agents_cfg)
            self.tok = None; self.fires = 0; self.last = None
        def forward(self, fmap):
            learned = self.orig(fmap); self.fires += 1
            pres = torch.sigmoid(learned["presence_logit"].float())[0]
            self.last = {"learned_presence_top1": float(pres.max()), "learned_presence_gt_0.5": int((pres > 0.5).sum()),
                         "learned_presence_sum": float(pres.sum())}
            if mode == "off":
                return learned
            t = self.tok
            if mode == "shuffle":
                t = gt_tok[(gpos[t] + 7) % len(gt_tok)]
            u = gpos[t]
            ref = learned["box"]; dev, dt = ref.device, ref.dtype
            f = lambda a, d=dt: torch.as_tensor(a[u][None], device=dev).to(d)
            valid = torch.as_tensor(G["valid"][u][None], device=dev)
            if mode == "empty":
                valid = torch.zeros_like(valid)
            s = self.oracle(f(G["box"]), f(G["yaw"]), torch.as_tensor(G["cls"][u][None], device=dev), valid, f(G["rates"]))
            if mode == "on_p03":      # SENSITIVITY: GT boxes at presence 0.3 (= A1's own learned top-1 presence scale, MEASURED ~0.29-0.30 in the CPU wiring test)
                import math
                s["presence_logit"] = torch.where(valid, torch.full_like(s["presence_logit"], math.log(0.3 / 0.7)), s["presence_logit"])
            s = {k: (v.to(dt) if torch.is_floating_point(v) else v) for k, v in s.items()}
            self.last["n_gt_valid"] = int(valid.sum())
            return s

    orig_load, orig_seed, orig_run = B.load_refcv8, B.scene_seed, B.run_model8

    def load_w(ckpt, config, device="cpu", precision="auto"):
        o = orig_load(ckpt, config, device, precision)
        model = o[0]
        core = model.core
        if getattr(core, "agent_head", None) is None or bool(getattr(core.cfg.agents, "oracle", False)):
            raise OracleRefused("model has no LEARNED agent head to replace (agent_head None or already oracle)")
        ad = OracleHead(core.agent_head, core.cfg.agents)
        core.agent_head = ad
        state["adapter"] = ad
        return o

    def seed_w(arm_seed, tok):
        s = orig_seed(arm_seed, tok); state["pending"] = (tok, s); return s

    def run_w(model, rows_u8, decl, nav, vmax, hist, grid, valid, steps, seed, device, r8_nav=None):
        p = state["pending"]
        if p is None or p[1] != seed:
            raise OracleRefused(f"run_model8 seed {seed} does not pair with scene_seed {p}")
        tok = p[0]; ad = state["adapter"]
        if ad is None:
            raise OracleRefused("loader wrapper never ran")
        if tok not in gpos:
            raise OracleRefused(f"token {tok} has no GT-agent row")
        ad.tok = tok; ad.fires = 0
        res = orig_run(model, rows_u8, decl, nav, vmax, hist, grid, valid, steps, seed, device, r8_nav)
        if ad.fires != 1:
            raise OracleRefused(f"agent head fired {ad.fires} times for one forward (expected 1): hook unreachable or doubled")
        tokf.write(json.dumps({"token": tok, **ad.last}) + "\n"); tokf.flush()
        state["n_tok"] += 1; state["pending"] = None
        return res

    B.load_refcv8, B.scene_seed, B.run_model8 = load_w, seed_w, run_w
    t0 = time.time()
    rc = RB8.main(bargv)
    rec = {"mode": mode, "gt_npz": gtp, "n_tokens_forwarded_this_launch": state["n_tok"], "rc": rc, "wall_s": round(time.time() - t0, 1),
           "bridge_argv": bargv, "tool": "agent_oracle.py"}
    json.dump(rec, open(os.path.join(out, f"oracle_record_{mode}.json"), "w"), indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
