#!/usr/bin/env python3
"""SSPOOL navtest seam launcher (PREREG_SSPOOL.md 4.3), ADAPTED from level2/navtest/ssp_select.py (generic over scorer LABELs: id, ss_s0, ss_s1, l2p_s0, l2p_s1, l2_s0, l2_s1).  Patches `REFePlanner` IN-PROCESS (the ens_select.py / ego_yaw.py pattern), then runs the next script UNCHANGED:

    python ssp_select.py --pkg <PK> --dump <l2_dump.npz> --scorer s0=<ckpt step file>::s0 --scorer s1=<ckpt step file>::s1 --scorer-precision fp32 --tf32 on|off
          -- <PK>/refe/ego_yaw.py --table <yaw table> -- refe_navtest_seam.py <seam args>

ONE C1 forward per navtest token (the planner's own `infer`, k_ship = C1's pick) regenerates the 64 planned proposals.  In the same pass, on the SAME 20-pose set and the SAME scoring context the
planner's scoring decoder received (forward pre-hook on score_dec[0]):
  * `id`  = a copy of C1's OWN three scorer modules   -> the identity control (must reproduce the banked pick on every token)
  * each `--scorer LABEL=CKPT::ARM`: the FULL-pool model `<ARM>/full` of an SS / L2p / Level 2 checkpoint (the step each arm's cv_select chose)
The SEAM ROW stays C1's own pick (k_ship), so the seam npz / proposals npz this pass writes are comparable bit for bit with the banked C1 seam (CTRL-DET).  The arms' picks go to the dump; their
seams are built offline from the dump (ssp_nav_arms.py): the executed plan IS proposals[k] (MEASURED on the banked seam: poses == proposals[pick], max 0.0).
The torch numeric flags are NOT changed (CTRL-DET needs the banked process's defaults); they are read back into the dump meta.  Every model cache is cleared before the first forward (AMENDMENT 3).
Dump: token, k_ship, score_planner [N,64,6], props20 [N,64,20,3], logits_<label> [N,64,6], k_<label>; meta (JSON): code sha256, argv, scorer files + sha256, precision, tf32 flags, caches cleared, GPU memory.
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
import ssp_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

C = NC.C


class State:
    def __init__(self, a):
        self.a, self.recs, self.order, self.n_calls, self.t0 = a, {}, [], 0, time.time()
        self.meta: dict = {}


def parse_scorer(s: str):
    if "=" not in s or "::" not in s:
        raise SystemExit(f"REFUSED: --scorer {s!r} is not LABEL=CKPT_FILE::ARM")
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


def install(a, st: State, PL, load_scorer=None):
    """Patch PL.REFePlanner.  `load_scorer(model, ckpt, arm, step)` is injectable for tests (default: the checkpoint reader)."""
    import torch
    load_scorer = load_scorer or NC.load_full_scorer
    orig_init, orig_infer = PL.REFePlanner.__init__, PL.REFePlanner.infer
    specs = [parse_scorer(s) for s in a.scorer]
    if len({s[0] for s in specs}) != len(specs):
        raise SystemExit("REFUSED: duplicate scorer labels")

    def init(self, *ar, **kw):
        if ar:
            raise RuntimeError("L2: REFePlanner must be constructed with keyword arguments")
        orig_init(self, **kw)
        self._l2_cap = {}
        self.model.score_dec[0].register_forward_pre_hook(lambda mod, args: self._l2_cap.__setitem__("sctx", args[1]))
        cfg = self.model.cfg
        if (cfg.n_proposals, cfg.horizon_steps, cfg.traj_dim) != (NC.N_PROP, 20, 3):
            raise RuntimeError(f"L2 is registered for (64, 20, 3) proposals, model config says {(cfg.n_proposals, cfg.horizon_steps, cfg.traj_dim)}")
        if getattr(self, "rule", "navsim_v1") != "navsim_v1" or getattr(self, "select", "best") != "best":
            raise RuntimeError("L2 is registered for rule navsim_v1 / select best")
        dev = next(self.model.parameters()).device
        self._l2_scorers = {"id": C.ScorerCopy(self.model)}                    # a copy of C1's OWN modules (deep copy): the identity arm
        for label, ck, arm in specs:
            self._l2_scorers[label] = load_scorer(self.model, ck, arm, step_of(ck))
        for sc in self._l2_scorers.values():
            sc.mods.to(dev)
            sc.eval()
        st.meta.update(scorers={l: {"ckpt": ck, "arm": arm, "step": step_of(ck), "ckpt_sha256": NC.sha256_file(ck)} for l, ck, arm in specs},
                       caches_cleared_before_first_forward=int(C.clear_model_caches(self.model)), scorer_precision=a.scorer_precision, device=str(dev))
        try:
            st.meta["tf32_read_back"] = C.read_tf32()
        except Exception:  # noqa: BLE001
            st.meta["tf32_read_back"] = None
        print(f"L2: scorers {sorted(self._l2_scorers)} loaded on {dev}; caches cleared {st.meta['caches_cleared_before_first_forward']}", flush=True)

    def infer(self, ego, img):
        self._l2_cap.clear()
        traj, score, k_ship = orig_infer(self, ego, img)                       # C1's ONE forward + its own pick
        if "sctx" not in self._l2_cap:
            raise RuntimeError("L2: the scoring context was not captured")
        if tuple(traj.shape) != (NC.N_PROP, 20, 3) or tuple(score.shape) != (NC.N_PROP, NC.N_OUT):
            raise RuntimeError(f"L2: need the COMPLETE set (64,20,3) and scores (64,6), got {tuple(traj.shape)} / {tuple(score.shape)}")
        sctx = self._l2_cap["sctx"]
        rec = {"k_ship": int(k_ship), "score_planner": score.detach().float().cpu().numpy().astype(np.float32),
               "props20": traj.detach().float().cpu().numpy().astype(np.float32)}
        for label, sc in self._l2_scorers.items():
            z = NC.scorer_logits(sc, traj.detach(), sctx, a.scorer_precision)
            rec["logits_" + label], rec["k_" + label] = z, int(NC.picks_from_logits(z[None])[0])
        sc_ = getattr(self, "_scenario", None)
        tok = getattr(sc_, "_initial_lidar_token", None)
        if tok is None:
            raise RuntimeError("L2: no token on planner._scenario")
        if tok not in st.recs:
            st.order.append(tok)
        st.recs[tok] = rec
        st.n_calls += 1
        if st.n_calls % 500 == 0:
            n = len(st.recs)
            print(f"    L2 {n} tokens: id_pick_match {sum(r['k_id'] == r['k_ship'] for r in st.recs.values())}/{n}, {time.time() - st.t0:.0f} s", flush=True)
        return traj, score, int(k_ship)                                        # the seam row stays C1's own pick

    PL.REFePlanner.__init__ = init
    PL.REFePlanner.infer = infer


def write_dump(a, st: State, code: dict, rc):
    toks = [t for t in st.order if t in st.recs]
    n = len(toks)
    if n == 0:
        print("ZZSSNAV 0 (no token reached infer)", flush=True)
        return {"n": 0}
    R = [st.recs[t] for t in toks]
    out = {"token": np.array(toks)}
    out["k_ship"] = np.array([r["k_ship"] for r in R], np.int64)
    for k in R[0]:
        if k.startswith("k_") and k != "k_ship":
            out[k] = np.array([r[k] for r in R], np.int64)
        elif k.startswith("logits_") or k in ("score_planner", "props20"):
            out[k] = np.stack([r[k] for r in R])
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    meta = {"n": n, "id_pick_match": int((out["k_id"] == out["k_ship"]).sum()), "wrapped_rc": rc, "code": code, "argv": sys.argv, "cuda_max_mem_mb": gpu, "seconds": round(time.time() - st.t0, 1),
            "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **st.meta}
    out["meta"] = np.array(json.dumps(meta, default=str))
    os.makedirs(os.path.dirname(os.path.abspath(a.dump)), exist_ok=True)
    tmp = a.dump + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, a.dump)
    print(f"ZZSSNAV {n} id_pick_match={meta['id_pick_match']}/{n} cuda_max_mem_mb={gpu} seconds={meta['seconds']}", flush=True)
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
    ap.add_argument("--scorer", action="append", default=[], help="LABEL=<stepNNNNN.pt>::ARM  (the full-pool model ARM/full of that checkpoint); repeatable")
    ap.add_argument("--scorer-precision", choices=("fp32", "bf16"), required=True)
    ap.add_argument("--tf32", choices=C.TF32_MODES, required=True, help="RECORDED only: the seam runs under the banked process's torch defaults (CTRL-DET); the flags are read back into the dump meta")
    a = ap.parse_args(argv[:i])
    script, rest = argv[i + 1], argv[i + 2:]
    if os.path.exists(a.dump):
        print(f"REFUSING: {a.dump} exists (move it aside; a dump is never overwritten)")
        return 2
    sys.path.insert(0, os.path.join(a.pkg, "refe"))
    import planner as PL
    code = {os.path.basename(p): NC.sha256_file(p) for p in (os.path.join(HERE, "ssp_select.py"), os.path.join(HERE, "ssp_nav_common.py"), str(NC.BUILD / "l2_common.py"),
                                                              os.path.join(a.pkg, "refe", "planner.py"), os.path.join(a.pkg, "refe", "model.py"), os.path.join(a.pkg, "eval", "refe_navtest_seam.py"))}
    print(f"L2 launcher: dump {a.dump}; code {json.dumps(code)}", flush=True)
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
