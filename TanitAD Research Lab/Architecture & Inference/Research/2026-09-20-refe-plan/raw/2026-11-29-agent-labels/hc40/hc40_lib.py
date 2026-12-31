"""hc40_lib.py -- agent labels from an OpenScene/NAVSIM pickle, same dict schema as agentlab/build/label_lib.build_token.

Convention (identical to label_lib; NAVSIM v1.1 navsim_scenario_utils.py:89-123 and dataclasses.py:388-396):
  * a pickle frame's `anns` hold ego-local boxes (x,y,z,l,w,h,yaw in the frame's own ego axes; gt_velocity_3d in the same axes).
  * NAVSIM rebuilds global with the 2-D heading only: global = R(yaw_ego) * local + ego_xy, where yaw_ego is the pyquaternion
    yaw of ego2global_rotation (label_lib.quat_yaw). We do the same, then express every future observation in the t0 ego frame.
  * the future comes from the pickle's OWN 2 Hz frame sequence (frames i0+1 .. i0+10 of the SAME scene), exactly what the scorer's
    metric cache uses; it never reads their timestamps. `seq_uniform` (new field, bool per token) is True iff all ten successor
    frames exist in the same scene and every one lies within 25 ms of its k*0.5 s slot.
  * label_lib's sc_view / to_ego / wrap are imported, not re-implemented.
"""
from __future__ import annotations
import os, sys, pickle, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build'))
import label_lib as L

warnings.filterwarnings('ignore', category=DeprecationWarning)
NF, NX, XR, YR, STEP_US, TOL_US = L.NF, L.NX, L.XR, L.YR, L.STEP_US, L.TOL_US


class PklSeq:
    """Compact per-log view of an OpenScene pickle (drops cams etc.). Frames are kept in pickle order."""

    def __init__(self, path):
        with open(path, 'rb') as fh:
            frames = pickle.load(fh)
        n = len(frames)
        self.tok = [f['token'] for f in frames]
        self.idx = {t: i for i, t in enumerate(self.tok)}
        if len(self.idx) != n:
            raise ValueError('duplicate frame tokens in ' + path)
        self.ts = np.array([f['timestamp'] for f in frames], np.int64)
        self.scene = [f['scene_token'] for f in frames]
        self.fidx = np.array([f['frame_idx'] for f in frames], np.int64)
        t = np.array([f['ego2global_translation'] for f in frames], np.float64)
        q = np.array([f['ego2global_rotation'] for f in frames], np.float64)   # w x y z
        self.ex, self.ey = t[:, 0], t[:, 1]
        self.eyaw = L.quat_yaw(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
        self.fr = []
        for i, f in enumerate(frames):
            a = f['anns']
            names = [str(s) for s in a['gt_names']]
            bad = [s for s in set(names) if s not in L.CLS]
            if bad:
                raise ValueError('unknown class names %s in %s' % (bad, path))
            ey = self.eyaw[i]; co, si = np.cos(ey), np.sin(ey)
            d = {}
            gb = np.asarray(a['gt_boxes'], np.float64).reshape(-1, 7); gv = np.asarray(a['gt_velocity_3d'], np.float64).reshape(-1, 3)
            for k, tt in enumerate(a['track_tokens']):
                key = int.from_bytes(bytes.fromhex(tt), 'little')
                x, y, z, l, w, h, yaw = gb[k]; vx, vy = gv[k, 0], gv[k, 1]
                loc = (x, y, yaw, vx, vy)
                glob = (co * x - si * y + self.ex[i], si * x + co * y + self.ey[i], L.wrap(yaw + ey), co * vx - si * vy, si * vx + co * vy)
                d[key] = (L.CLS[names[k]], loc, glob, (l, w, h))
            self.fr.append(d)
        del frames

    def __len__(self):
        return len(self.tok)

    def future_idx(self, i0, n=NX):
        """frame indices of i0+1..i0+n in the same scene (-1 beyond the scene), and the uniformity flag."""
        out = []; uni = True
        for k in range(1, n + 1):
            j = i0 + k
            if j < len(self) and self.scene[j] == self.scene[i0]:
                out.append(j)
                if abs(int(self.ts[j]) - int(self.ts[i0]) - k * STEP_US) > TOL_US:
                    uni = False
            else:
                out.append(-1); uni = False
        return out, uni


def build_token(seq, token_hex, lag=0, clip=True):
    """Same dict as label_lib.build_token plus `seq_uniform`. lag = shift of t0 by that many 2 Hz frames (regression arm)."""
    i0 = min(seq.idx[token_hex] + lag, len(seq) - 1)
    ex, ey, ey_ = seq.ex[i0], seq.ey[i0], seq.eyaw[i0]
    f0 = seq.fr[i0]
    fidx, uni = seq.future_idx(i0, NX)
    ego_fut = np.zeros((NF, 3), np.float32); ego_m = np.zeros(NF, bool)
    for k in range(NF):
        j = fidx[k]
        if j >= 0:
            x, y = L.to_ego(seq.ex[j], seq.ey[j], ex, ey, ey_)
            ego_fut[k] = (x, y, L.wrap(seq.eyaw[j] - ey_)); ego_m[k] = True
    tr, cls, box, trk_future, fm, scf, scm, nobs = [], [], [], [], [], [], [], []
    futs = [seq.fr[j] if j >= 0 else None for j in fidx]
    for t, (c, loc, glob, lwh) in f0.items():
        if clip and (abs(loc[0]) > XR or abs(loc[1]) > YR):
            continue
        tr.append(t); cls.append(c)
        box.append((loc[0], loc[1], loc[2], lwh[0], lwh[1], lwh[2], loc[3], loc[4]))
        fut = np.zeros((NF, 3), np.float64); m = np.zeros(NF, bool)
        ok = [0]; ov = [(loc[0], loc[1], loc[2])]
        for k, f in enumerate(futs):
            if f is not None and t in f:
                g = f[t][2]
                a, b = L.to_ego(g[0], g[1], ex, ey, ey_)
                v = (a, b, L.wrap(g[2] - ey_))
                ok.append(k + 1); ov.append(v)
                if k < NF:
                    fut[k] = v; m[k] = True
        sf, sp = L.sc_view(ok, np.array(ov, np.float64))
        trk_future.append(fut); fm.append(m); scf.append(sf); scm.append(sp); nobs.append(len(ok))
    n = len(tr)
    return dict(
        track=np.array(tr, np.uint64), cls=np.array(cls, np.int8), box=np.array(box, np.float32).reshape(n, 8),
        fut=np.array(trk_future, np.float32).reshape(n, NF, 3), fmask=np.array(fm, bool).reshape(n, NF),
        sc_fut=np.array(scf, np.float32).reshape(n, NF, 3), sc_mask=np.array(scm, bool).reshape(n, NF),
        n_obs=np.array(nobs, np.int8), ego_fut=ego_fut, ego_fmask=ego_m, seq_uniform=bool(uni))


def build_log(seq, tokens_hex, lag=0):
    parts = [build_token(seq, th, lag) for th in tokens_hex]
    off = np.zeros(len(parts) + 1, np.int64)
    off[1:] = np.cumsum([len(p['track']) for p in parts])
    cat = lambda k: np.concatenate([p[k] for p in parts], 0) if parts else np.zeros(0)
    return dict(
        tokens=np.array(tokens_hex), obj_off=off,
        track=cat('track'), cls=cat('cls'), box=cat('box'), fut=cat('fut'), fmask=cat('fmask'),
        sc_fut=cat('sc_fut'), sc_mask=cat('sc_mask'), n_obs=cat('n_obs'),
        ego_fut=np.stack([p['ego_fut'] for p in parts]), ego_fmask=np.stack([p['ego_fmask'] for p in parts]),
        seq_uniform=np.array([p['seq_uniform'] for p in parts], bool))
