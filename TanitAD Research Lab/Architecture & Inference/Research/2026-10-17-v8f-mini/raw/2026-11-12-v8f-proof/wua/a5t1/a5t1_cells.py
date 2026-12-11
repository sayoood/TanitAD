"""a5t1_cells.py -- card ADD160 part A: the per-frame LEAD / CONTROL cell table of eval-141 (dev box, CPU, numpy only).

  python -I a5t1_cells.py --out C:/Users/Admin/wua_work/a5t1/CELLS_A5T1.npz

For every clip of the join (J order, so the clip index equals the rollout's st.ci) and every cache frame f, frame f is MASKABLE when
wua_a5.frame_cells (imported unedited) on the agent line of raw frame 2f returns reason 'ok'; then ml[c, f] / mc[c, f] hold its LEAD / CONTROL
cells (40 bools, row-major). Clips without extrinsics, frames without an agent line or without both sets are not maskable (counted by reason).
"""
import argparse, hashlib, json, lzma, os, sys
import numpy as np

A5 = "F:/TanitAD-scratch/v8proof/wua/a5"
sys.path.insert(0, A5)
import wua_a5 as W  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    J = np.load(f"{W.PINS}/join_eval141.npz", allow_pickle=True)
    clips = [str(c) for c in J["clip"]]
    nfr = [int(n) for n in J["n"]]
    T = max(nfr)
    ext = json.load(open(W.EXTR))
    AG = {}
    with lzma.open(W.AGENTS, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            AG[(r["clip_id"], int(r["frame"]))] = r["agents"]
    NC = len(clips)
    ok = np.zeros((NC, T), bool)
    ml = np.zeros((NC, T, W.NR * W.NC), bool)
    mc = np.zeros((NC, T, W.NR * W.NC), bool)
    why = {}
    for ci, clip in enumerate(clips):
        if clip not in ext:
            why["no_extrinsics"] = why.get("no_extrinsics", 0) + nfr[ci]
            continue
        q = ext[clip]
        R, tc = W.rot_c2v(q), np.array([q["x"], q["y"], q["z"]])
        for f in range(nfr[ci]):
            ag = AG.get((clip, 2 * f))
            if ag is None:
                why["no_agent_line"] = why.get("no_agent_line", 0) + 1
                continue
            L, C, rs = W.frame_cells(ag, R, tc)
            if rs != "ok":
                why[rs] = why.get(rs, 0) + 1
                continue
            ok[ci, f] = True
            ml[ci, f] = W.mask_of(L)
            mc[ci, f] = W.mask_of(C)
    assert not (ml & mc).any(), "a CONTROL cell equals a LEAD cell"
    assert (ml.sum(-1) == mc.sum(-1))[ok].all(), "CONTROL block size differs from the LEAD set"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, ok=ok, ml=ml, mc=mc, clip=np.array(clips), n=np.array(nfr))
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    info = {"out": a.out, "sha256": h, "n_clips": NC, "frames": int(sum(nfr)), "maskable": int(ok.sum()), "not_maskable": why,
            "clips_with_a_maskable_frame": int(ok.any(1).sum()), "mean_lead_cells": float(ml.sum(-1)[ok].mean()),
            "mean_ctrl_cells": float(mc.sum(-1)[ok].mean()), "a5_sha256": W.sha(f"{A5}/wua_a5.py"), "tool_sha256": W.sha(os.path.abspath(__file__))}
    json.dump(info, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
