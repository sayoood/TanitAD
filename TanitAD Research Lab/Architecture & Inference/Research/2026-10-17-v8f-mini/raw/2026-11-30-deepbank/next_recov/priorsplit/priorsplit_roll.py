"""priorsplit_roll.py -- the read-only re-roll of a T6 aged rollout that recomputes the prior and O's residual at every tick (PREREG_PRIORSPLIT controls C2, C3, C4; method (b) of the brief).
Nothing in any tree or in any sha-pinned tool is edited.  The rollout is the banked one: the argv is lever 3's l3_roll.render() for (T6_sK, aged) -- the argv whose diff against the box-2 argv of record PASSES --
run by the same wrapper (v8f_t1_eval_reader_rule_rzgfhq.py) around the same pinned tool (v8f_t1_eval.py 61e140ed), CPU.  What this adds, all in THIS process and none of it changing any output:
  * a forward hook on `model.head_o` that stores O's raw coefficients of the call (and, in a SECOND call on the same batch under a flag, replaces them by zeros);
  * a wrapper of the tool's TickRecorder.__call__ (run after the recorder, so the recorder's rows are untouched) that, per (window, tick), recomputes
        P_direct = model.prior(p10f[:, -1], base)                      (the prior, straight from the model's frozen P10 on the tick's own inputs)
        res_O30  = (basis . (coef * res_scale_m))[:, 1::2]             (O's residual on the 30 knots, from the stored coefficients, independently of traj30)
        tau_zero = forward_infer(batch).traj30 with head_o's output forced to 0   (the plan the model issues if O's residual coefficients are zero)
    and writes them to <out>/ps_extra.npz row for row with the tool's own ticks file (ci, t0, tick are stored for the alignment check).
usage:  python -I priorsplit_roll.py T6_s0 [--nwin 60 | --first 64] --out DIR      (parent: builds the argv, checks the inputs, starts the child, waits)
        python priorsplit_roll.py --child OUT -- WRAPPER ARGS...    (child: not run by hand; started without -I because the wrapper's tree needs PYTHONPATH)"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def child(out, wrapper, rest):
    import numpy as np
    import torch
    sys.path.insert(0, os.path.dirname(wrapper))
    import tanitad.models.v8f_mini as M  # the tree's, from PYTHONPATH (the wrapper asserts the same)
    orig_fi = M.V8FMini.forward_infer
    ST = {"coef": None, "model": None, "zero": False}

    def head_hook(mod, inp, outp):
        if ST["zero"]:
            return torch.zeros_like(outp)
        ST["coef"] = outp.detach().clone()
        return None

    def fi(self, batch):
        if not getattr(self, "_ps_hooked", False):
            self.head_o.register_forward_hook(head_hook)
            self._ps_hooked = True
        ST["model"] = self
        return orig_fi(self, batch)

    M.V8FMini.forward_infer = fi
    import v8f_t1_eval_reader_rule_rzgfhq as WR
    EX = {k: [] for k in ("ci", "t0", "tick", "P_direct", "res_O30", "tau_zero")}
    orig_lp = WR.W.load_pinned

    def lp(tree):
        T, path = orig_lp(tree)
        first = int(os.environ.get("PS_FIRST", "0"))
        if first:                       # dev only: the FIRST N windows of the grid, so every chunk of 32 has the banked run's composition (a window subset only; no computation is changed)
            og = T.D.eval_grid_windows
            T.D.eval_grid_windows = lambda *a, **k: og(*a, **k)[:first]
        orig_call = T.TickRecorder.__call__

        def call(self, n, batch, plan, states):
            r = orig_call(self, n, batch, plan, states)          # the recorder first: its rows are exactly the unhooked run's
            model = ST["model"]
            with torch.no_grad():
                pd = model.prior(batch["p10f"][:, -1].float(), batch["base"].float())
                cfg = model.cfg
                coef = ST["coef"].float().reshape(-1, 2, cfg.nb) * cfg.res_scale_m
                res30 = torch.einsum("tk,bck->btc", model.basis, coef)[:, 1::2]
                ST["zero"] = True
                try:
                    tz = orig_fi(model, batch)["traj30"]
                finally:
                    ST["zero"] = False
            for b, st in enumerate(states):
                EX["ci"].append(int(st.ci)); EX["t0"].append(int(st.t0)); EX["tick"].append(int(n))
                EX["P_direct"].append(pd[b].float().cpu().numpy()); EX["res_O30"].append(res30[b].float().cpu().numpy()); EX["tau_zero"].append(tz[b].float().cpu().numpy())
            return r

        T.TickRecorder.__call__ = call
        return T, path

    WR.W.load_pinned = lp
    rc = 1
    try:
        rc = WR.main(list(rest))
    finally:
        if EX["ci"]:
            np.savez(out + "/ps_extra.npz", **{k: np.asarray(v) for k, v in EX.items()})
    return int(rc or 0)


def launch(arm, out, nwin=0, wait=True, first=0):
    """parent: build the banked argv (l3_roll.render), re-hash the inputs as l3_roll.run_one does, start the child.  Returns (rc, wall_s)."""
    sys.path.insert(0, DB + "/read")
    import db_common as D  # noqa: E402  (lever 3's read package, read-only; sets C.ARMS = (T6_s0, T6_s1))
    import l3_roll as R  # noqa: E402
    R.HERE = D.HERE
    bad = R.check_form_inputs()
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    D.C.require_inputs()
    if not os.path.isfile(R.ckpt_of(arm)):
        raise SystemExit("REFUSED: checkpoint missing " + R.ckpt_of(arm))
    d = R.diff(arm, "aged")          # the banked recipe (default out paths of the banked run) against the box-2 argv of record
    if not d["PASS"]:
        raise SystemExit("REFUSED: argv differs from the box-2 argv of record: " + "; ".join(d["violations"]))
    argv = R.render(arm, "aged", out=out, nwin=nwin)     # the same recipe, only the output folder is ours
    std = R.render(arm, "aged")
    so = R.out_dir(arm, "aged")
    if [t.replace(out, so) for t in argv[:len(std)]] != std:
        raise SystemExit("REFUSED: the re-roll argv differs from the banked argv beyond the output folder")
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(HERE + "/tmp", exist_ok=True)
    env = R.env()
    env["TMP"] = env["TEMP"] = HERE + "/tmp"
    if first:
        env["PS_FIRST"] = str(int(first))
    cmd = [argv[0], HERE + "/priorsplit_roll.py", "--child", out, "--"] + argv[1:]
    open(out + "/argv_child.txt", "w", encoding="utf-8").write("\n".join(cmd) + "\n")
    t = time.time()
    with open(out + "/ps_roll.log", "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8")
        rc = p.wait() if wait else None
    return rc, round(time.time() - t, 1)


def main():
    a = sys.argv[1:]
    if a and a[0] == "--child":
        out = a[1]
        i = a.index("--")
        return child(out, a[i + 1], a[i + 2:])
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("T6_s0", "T6_s1"))
    ap.add_argument("--nwin", type=int, default=0)
    ap.add_argument("--first", type=int, default=0, help="dev: the first N windows of the grid (chunks of the banked composition)")
    ap.add_argument("--out", required=True)
    n = ap.parse_args(a)
    rc, w = launch(n.arm, n.out, n.nwin, first=n.first)
    print("rc", rc, "wall_s", w)
    return rc


if __name__ == "__main__":
    sys.exit(main())
