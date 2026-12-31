"""a5t1_mask.py -- card ADD160 part A: the camera-token mask seam around the study wrapper (which wraps the pinned T1-kin tool). Neither is edited.

  python a5t1_mask.py --mask {M0,ML,MC} --cells CELLS_A5T1.npz --cellmean cellmean.npy --inner .../v8f_t1_eval_reader_rule_rzgfh.py \
         --mask-log LOG.json  <the wrapper's own argv: --tree ... run ...>
  python a5t1_mask.py selftest

The ONLY replacement: the pinned module's ``build_item`` (looked up by ``rollout`` at call time) by a function that calls the original and then,
for arm ML / MC, sets the LEAD / CONTROL cells of every MASKABLE history frame (``ok[ci, f]``) of ``it["feats"]`` (a copy) to the cell's mean
token. M0 runs the same code with an empty cell list. The log counts items, frames and cells masked, and the touched windows (ci, t0).
"""
import argparse, hashlib, importlib.util, json, os, sys
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def arg_value(argv, flag):
    for i, x in enumerate(argv):
        if x == flag and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def mask_feats(feats, idc, ok, sel, fill):
    """feats [F, 40, D] (not modified), idc [F] frame indices, ok [T] bool, sel [T, 40] bool, fill [40, D] -> (new feats or the same object, frames, cells)."""
    m = sel[idc] & ok[idc][:, None]
    if not m.any():
        return feats, 0, 0
    f = np.array(feats, copy=True)
    r, c = np.nonzero(m)
    f[r, c] = fill[c].astype(f.dtype)
    return f, int(m.any(1).sum()), int(m.sum())


def install(T, mode, ok, ml, mc, fill, LOG):
    ob = T.build_item
    sel_all = {"M0": np.zeros_like(ml), "ML": ml, "MC": mc}[mode]

    def build_item(ds, proxy, st, tick, a_t, a_s, scene, limit, stats=None):
        it = ob(ds, proxy, st, tick, a_t, a_s, scene, limit, stats)
        idc = np.clip(np.arange(st.j - ds.hmax + 1, st.j + 1), 0, st.T - 1)
        if np.asarray(it["feats"]).shape[0] != len(idc):
            raise SystemExit("REFUSED: feats carry %d frames, the history has %d" % (np.asarray(it["feats"]).shape[0], len(idc)))
        LOG["items"] += 1
        if ok[st.ci][idc].any():
            LOG["touched"].add((int(st.ci), int(st.t0)))
        new, nf, nc = mask_feats(it["feats"], idc, ok[st.ci], sel_all[st.ci], fill)
        if nc:
            it["feats"] = new
            LOG["items_masked"] += 1
            LOG["frames_masked"] += nf
            LOG["cells_masked"] += nc
        return it

    T.build_item = build_item
    return ob


def run(argv):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--mask", choices=("M0", "ML", "MC"), required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--cellmean", required=True)
    ap.add_argument("--inner", required=True)
    ap.add_argument("--mask-log", required=True)
    mine, rest = ap.parse_known_args(argv)
    C = np.load(mine.cells, allow_pickle=False)
    ok, ml, mc, clips = C["ok"], C["ml"], C["mc"], [str(c) for c in C["clip"]]
    fill = np.load(mine.cellmean)
    join = arg_value(rest, "--eval-join")
    Jc = [str(c) for c in np.load(join, allow_pickle=True)["clip"]]
    if Jc != clips:
        raise SystemExit("REFUSED: the cell table's clip order differs from the eval join's")
    spec = importlib.util.spec_from_file_location("a5t1_inner_wrapper", mine.inner)
    inner = importlib.util.module_from_spec(spec)
    sys.modules["a5t1_inner_wrapper"] = inner
    spec.loader.exec_module(inner)
    LOG = {"mask": mine.mask, "items": 0, "items_masked": 0, "frames_masked": 0, "cells_masked": 0, "touched": set(),
           "cells": mine.cells, "cells_sha256": sha(mine.cells), "cellmean_sha256": sha(mine.cellmean), "inner": mine.inner,
           "inner_sha256": sha(mine.inner), "seam_sha256": sha(os.path.abspath(__file__)), "argv": argv}
    orig_lp = inner.W.load_pinned
    held = {}

    def load_pinned(tree):
        T, path = orig_lp(tree)
        if "T" not in held:
            held["T"], held["ob"] = T, install(T, mine.mask, ok, ml, mc, fill, LOG)
        return T, path

    inner.W.load_pinned = load_pinned
    try:
        rc = inner.main(rest)
    finally:
        inner.W.load_pinned = orig_lp
        if "T" in held:
            held["T"].build_item = held["ob"]
        out = dict(LOG)
        out["touched"] = sorted([list(x) for x in LOG["touched"]])
        out["n_touched"] = len(LOG["touched"])
        os.makedirs(os.path.dirname(os.path.abspath(mine.mask_log)), exist_ok=True)
        json.dump(out, open(mine.mask_log, "w"), indent=1)
    return rc


def selftest():
    rng = np.random.default_rng(0)
    T_, F, D = 20, 16, 8
    clipfeats = rng.standard_normal((T_, 40, D)).astype(np.float16)
    keep = clipfeats.copy()
    ok = np.zeros(T_, bool); ok[[3, 5, 6]] = True
    sel = np.zeros((T_, 40), bool); sel[3, [1, 2]] = True; sel[5, [10]] = True; sel[6, [11, 12, 13]] = True; sel[7, [0]] = True   # frame 7 not ok
    fill = rng.standard_normal((40, D)).astype(np.float16)
    idc = np.clip(np.arange(6 - F + 1, 7), 0, T_ - 1)
    feats = clipfeats[idc]
    # empty list: the same values bit for bit
    new, nf, nc = mask_feats(feats, idc, ok, np.zeros_like(sel), fill)
    assert new is feats and nf == 0 and nc == 0
    new, nf, nc = mask_feats(feats, idc, ok, sel, fill)
    assert nf == 3 and nc == 6, (nf, nc)
    diff = (new != feats).any(-1)
    want = np.zeros_like(diff)
    for i, g in enumerate(idc):
        if ok[g]:
            want[i] = sel[g]
    assert (diff == want).all(), "changed cells differ from the selection"
    r, c = np.nonzero(want)
    assert (new[r, c] == fill[c]).all(), "masked cells do not carry the fill"
    assert (new[~want] == feats[~want]).all()
    assert (clipfeats == keep).all(), "the shared clip array was modified"
    # frame 7 (not ok) is never masked even though it has a selection
    idc7 = np.clip(np.arange(7 - F + 1, 8), 0, T_ - 1)
    n7, _, _ = mask_feats(clipfeats[idc7], idc7, ok, sel, fill)
    assert (n7[-1] == clipfeats[7]).all()
    print("SELFTEST-PASS kA3: empty list identical; 3 frames / 6 cells masked exactly; fill exact; shared array unchanged; non-maskable frame untouched")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        sys.exit(selftest())
    sys.exit(run(sys.argv[1:]))
