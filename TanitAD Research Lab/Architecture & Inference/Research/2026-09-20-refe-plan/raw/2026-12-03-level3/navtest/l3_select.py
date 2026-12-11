#!/usr/bin/env python3
"""LEVEL 3 navtest seam launcher (PREREG_LEVEL3.md 4.2; AMENDMENT_1 sec 3/4).  Adapted from level2/navtest/l2_select.py (copied; level2/ untouched).  Patches `REFePlanner` IN-PROCESS, then runs the next script UNCHANGED:

    python l3_select.py --pkg <PK> --dump <l3_dump.npz> --model s0=<runs/l3_seed0/ckpt/stepNNNNN.pt>::s0 [--model s1=<...>::s1] --scorer-precision fp32 --tf32 on|off [--path-check-every 50]
           -- <PK>/refe/ego_yaw.py --table <yaw table> -- refe_navtest_seam.py <seam args>

Per token (frames decoded ONCE by the harness; `infer` gets the image once): C1's own forward (`orig_infer`, k_ship = C1's pick) regenerates the 64x20x3 proposals; then
  * `id`  = a copy of C1's OWN three scorer modules on the SAME scoring context the planner received (pre-hook on score_dec[0]) -> the identity control (CTRL-ID / CTRL-ID-X)
  * each `--model LABEL=CKPT::ARM`: the FULL-pool Level 3 model `<ARM>/full` (l3_train.Member): its private LoRA adapters are BOUND onto C1's trunk, the trunk runs on THE SAME image
    (l3_train.trunk_ctx, fp32, no_grad), the adapters are unbound (a `finally`), and the model's own scorer scores C1's 64 proposals on that context.  One trunk pass per model per token.
  * CTRL-PATH (sampled, every token whose sha1 % N == 0, a function of the TOKEN so chunking cannot change it): a Member holding C1's OWN adapters goes through the same bind/trunk_ctx/unbind path;
    its ctx must equal the captured context and its pick C1's pick.
The SEAM ROW stays C1's own pick, so seam / proposals npz are comparable bit for bit with the banked C1 seam (CTRL-DET).  The trunk is fp32 only (setting b); --tf32 is RECORDED (flags read back).
Every model cache is cleared before the first forward (AMENDMENT 3).  C1's trunk state sha256 is taken before the first forward and after the last (CTRL-FROZEN: the swap restores C1 exactly).
Dump: token, k_ship, score_planner [N,64,6], props20 [N,64,20,3], logits_<label> [N,64,6], k_<label> (labels: id, s0, s1), pc_* (CTRL-PATH rows); meta (JSON).
Exit code: the wrapped script's (2 refusal).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

C = NC.C


class State:
    def __init__(self, a):
        self.a, self.recs, self.order, self.n_calls, self.t0 = a, {}, [], 0, time.time()
        self.meta: dict = {}
        self.pc: list = []


def parse_scorer(s: str):
    if "=" not in s or "::" not in s:
        raise SystemExit(f"REFUSED: --model {s!r} is not LABEL=CKPT_FILE::ARM")
    label, rest = s.split("=", 1)
    ck, arm = rest.rsplit("::", 1)
    if label in ("id", "planner") or not label.isidentifier():
        raise SystemExit(f"REFUSED: scorer label {label!r} is reserved or not an identifier")
    return label, ck, arm


def step_of(path: str) -> int:
    b = os.path.basename(path)
    if not (b.startswith("step") and b.endswith(".pt")):
        raise SystemExit(f"REFUSED: {path} is not a stepNNNNN.pt checkpoint")
    return int(b[4:-3])


def path_check_token(tok: str, every: int) -> bool:
    return every > 0 and int(hashlib.sha1(str(tok).encode()).hexdigest(), 16) % every == 0


def install(a, st: State, PL, load_member=None):
    """Patch PL.REFePlanner.  `load_member(model, ckpt, arm, step, device)` -> (bank, Member) is injectable for tests (default: NC.l3_bank_and_member)."""
    import torch
    import l3_train as L3
    load_member = load_member or NC.l3_bank_and_member
    orig_init, orig_infer = PL.REFePlanner.__init__, PL.REFePlanner.infer
    specs = [parse_scorer(s) for s in a.model]
    if len({s[0] for s in specs}) != len(specs):
        raise SystemExit("REFUSED: duplicate model labels")
    if a.trunk_precision != "fp32":
        raise SystemExit("REFUSED: the navtest trunk runs fp32 (setting b); the C1 identity forward is the planner's fp32")
    skip_swap = getattr(a, "_regress", None) == "skip_adapter_swap"          # DELIBERATE REGRESSION (tests only): the trunk pass runs with C1's adapters

    def init(self, *ar, **kw):
        if ar:
            raise RuntimeError("L3: REFePlanner must be constructed with keyword arguments")
        orig_init(self, **kw)
        self._l3_cap = {}
        self.model.score_dec[0].register_forward_pre_hook(lambda mod, args: self._l3_cap.__setitem__("sctx", args[1]))
        cfg = self.model.cfg
        if (cfg.n_proposals, cfg.horizon_steps, cfg.traj_dim) != (NC.N_PROP, 20, 3):
            raise RuntimeError(f"L3 is registered for (64, 20, 3) proposals, model config says {(cfg.n_proposals, cfg.horizon_steps, cfg.traj_dim)}")
        if getattr(self, "rule", "navsim_v1") != "navsim_v1" or getattr(self, "select", "best") != "best":
            raise RuntimeError("L3 is registered for rule navsim_v1 / select best")
        dev = next(self.model.parameters()).device
        st.meta["_model"] = self.model
        st.meta["trunk_state_sha256_before"] = NC.C.state_sha256(self.model)
        self._l3_id = NC.C.ScorerCopy(self.model)                              # a copy of C1's OWN modules: the identity arm
        self._l3_id.mods.to(dev)
        self._l3_id.eval()
        self._l3_members, self._l3_bank = {}, None
        for label, ck, arm in specs:
            bank, mb = load_member(self.model, ck, arm, step_of(ck), dev)
            mb.sc.mods.to(dev)
            mb.sc.eval()
            self._l3_members[label], self._l3_bank = mb, bank
        self._l3_c1m = L3.fresh_member(self.model, L3.Bank(self.model), False, dev) if specs else None        # C1's own adapters through the same bind path (CTRL-PATH)
        if self._l3_c1m is not None:
            self._l3_c1m.sc.eval()
        st.meta.update(models={l: {"ckpt": ck, "arm": arm, "step": step_of(ck), "ckpt_sha256": NC.sha256_file(ck)} for l, ck, arm in specs},
                       caches_cleared_before_first_forward=int(NC.C.clear_model_caches(self.model)), scorer_precision=a.scorer_precision, trunk_precision=a.trunk_precision, device=str(dev),
                       path_check_every=a.path_check_every, regress=getattr(a, "_regress", None))
        try:
            st.meta["tf32_read_back"] = NC.C.read_tf32()
        except Exception:  # noqa: BLE001
            st.meta["tf32_read_back"] = None
        print(f"L3: models {sorted(self._l3_members)} + id loaded on {dev}; caches cleared {st.meta['caches_cleared_before_first_forward']}", flush=True)

    def trunk_pass(self, mb, img_d, calib):
        """bind -> fp32 trunk on the SAME image -> unbind (always) -> ctx float32."""
        with torch.no_grad():
            if not skip_swap:
                mb.bind()
            try:
                ctx = L3.trunk_ctx(self.model, img_d, calib, False)
            finally:
                if not skip_swap:
                    mb.unbind()
        return ctx.float()

    def infer(self, ego, img):
        self._l3_cap.clear()
        traj, score, k_ship = orig_infer(self, ego, img)                       # C1's ONE forward + its own pick
        if "sctx" not in self._l3_cap:
            raise RuntimeError("L3: the scoring context was not captured")
        if tuple(traj.shape) != (NC.N_PROP, 20, 3) or tuple(score.shape) != (NC.N_PROP, NC.N_OUT):
            raise RuntimeError(f"L3: need the COMPLETE set (64,20,3) and scores (64,6), got {tuple(traj.shape)} / {tuple(score.shape)}")
        sc_ = getattr(self, "_scenario", None)
        tok = getattr(sc_, "_initial_lidar_token", None)
        if tok is None:
            raise RuntimeError("L3: no token on planner._scenario")
        sctx = self._l3_cap["sctx"]
        td = traj.detach()
        rec = {"k_ship": int(k_ship), "score_planner": score.detach().float().cpu().numpy().astype(np.float32), "props20": td.float().cpu().numpy().astype(np.float32)}
        z = NC.scorer_logits(self._l3_id, td, sctx, a.scorer_precision)
        rec["logits_id"], rec["k_id"] = z, int(NC.picks_from_logits(z[None])[0])
        if self._l3_members:
            dev = td.device
            img_d = img.to(dev)
            calib = self._calib_for(self._log_hint) if getattr(self, "per_sample_calib", False) else None       # exactly planner.infer's calib
            for label, mb in self._l3_members.items():
                ctx = trunk_pass(self, mb, img_d, calib)
                z = NC.scorer_logits(mb.sc, td, ctx, a.scorer_precision)
                rec["logits_" + label], rec["k_" + label] = z, int(NC.picks_from_logits(z[None])[0])
            if path_check_token(tok, a.path_check_every):
                ctx = trunk_pass(self, self._l3_c1m, img_d, calib)
                zc = NC.scorer_logits(self._l3_c1m.sc, td, ctx, a.scorer_precision)
                st.pc.append({"token": str(tok), "max_abs_dctx": float((ctx - sctx.float()).abs().max()), "max_abs_dlogit": float(np.abs(zc - z_planner_ref(rec)).max()),
                              "pick_equal": bool(int(NC.picks_from_logits(zc[None])[0]) == int(k_ship))})
        if tok not in st.recs:
            st.order.append(tok)
        st.recs[tok] = rec
        st.n_calls += 1
        if st.n_calls % 200 == 0:
            n = len(st.recs)
            print(f"    L3 {n} tokens: id_pick_match {sum(r['k_id'] == r['k_ship'] for r in st.recs.values())}/{n}, {time.time() - st.t0:.0f} s", flush=True)
        return traj, score, int(k_ship)                                        # the seam row stays C1's own pick

    def z_planner_ref(rec):
        return rec["logits_id"]

    PL.REFePlanner.__init__ = init
    PL.REFePlanner.infer = infer


def write_dump(a, st: State, code: dict, rc):
    toks = [t for t in st.order if t in st.recs]
    n = len(toks)
    if n == 0:
        print("ZZL3NAV 0 (no token reached infer)", flush=True)
        return {"n": 0}
    R = [st.recs[t] for t in toks]
    out = {"token": np.array(toks)}
    out["k_ship"] = np.array([r["k_ship"] for r in R], np.int64)
    for k in R[0]:
        if k.startswith("k_") and k != "k_ship":
            out[k] = np.array([r[k] for r in R], np.int64)
        elif k.startswith("logits_") or k in ("score_planner", "props20"):
            out[k] = np.stack([r[k] for r in R])
    for k_ in ("pc_token", "pc_max_abs_dctx", "pc_max_abs_dlogit", "pc_pick_equal"):
        key = k_[3:]
        out[k_] = np.array([r[key] for r in st.pc]) if st.pc else np.array([], dtype=(str if key == "token" else (bool if key == "pick_equal" else np.float64)))
    if st.meta.get("_model") is not None:
        st.meta["trunk_state_sha256_after"] = NC.C.state_sha256(st.meta["_model"])
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    meta = {"n": n, "id_pick_match": int((out["k_id"] == out["k_ship"]).sum()), "wrapped_rc": rc, "code": code, "argv": sys.argv, "cuda_max_mem_mb": gpu, "seconds": round(time.time() - st.t0, 1),
            "path_check": {"n": len(st.pc), "all_pick_equal": bool(all(r["pick_equal"] for r in st.pc)), "max_abs_dctx": float(max([r["max_abs_dctx"] for r in st.pc] or [0.0])),
            "max_abs_dlogit": float(max([r["max_abs_dlogit"] for r in st.pc] or [0.0]))}, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **{k: v for k, v in st.meta.items() if not k.startswith("_")}}
    out["meta"] = np.array(json.dumps(meta, default=str))
    os.makedirs(os.path.dirname(os.path.abspath(a.dump)), exist_ok=True)
    tmp = a.dump + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, a.dump)
    print(f"ZZL3NAV {n} id_pick_match={meta['id_pick_match']}/{n} cuda_max_mem_mb={gpu} seconds={meta['seconds']}", flush=True)
    return meta


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print(__doc__)
        return 2
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", action="append", default=[], help="LABEL=<stepNNNNN.pt>::ARM  (the full-pool Level 3 model ARM/full of that checkpoint); repeatable")
    ap.add_argument("--trunk-precision", default="fp32")
    ap.add_argument("--path-check-every", type=int, default=50)
    ap.add_argument("--scorer-precision", choices=("fp32", "bf16"), required=True)
    ap.add_argument("--tf32", choices=C.TF32_MODES, required=True, help="RECORDED only: the seam runs under the banked process's torch defaults (CTRL-DET); the flags are read back into the dump meta")
    a = ap.parse_args(argv[:i])
    script, rest = argv[i + 1], argv[i + 2:]
    if os.path.exists(a.dump):
        print(f"REFUSING: {a.dump} exists (move it aside; a dump is never overwritten)")
        return 2
    sys.path.insert(0, os.path.join(a.pkg, "refe"))
    import planner as PL
    code = {os.path.basename(p): NC.sha256_file(p) for p in (os.path.join(HERE, "l3_select.py"), os.path.join(HERE, "l3_nav_common.py"), str(NC.BUILD / "l2_common.py"), str(NC.BUILD / "l3_train.py"),
                                                              os.path.join(a.pkg, "refe", "planner.py"), os.path.join(a.pkg, "refe", "model.py"), os.path.join(a.pkg, "eval", "refe_navtest_seam.py"))}
    print(f"L3 launcher: dump {a.dump}; code {json.dumps(code)}", flush=True)
    st = State(a)
    st.meta["tf32_declared"] = a.tf32
    install(a, st, PL)
    sys.argv = [script] + rest
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        write_dump(a, st, code, rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
