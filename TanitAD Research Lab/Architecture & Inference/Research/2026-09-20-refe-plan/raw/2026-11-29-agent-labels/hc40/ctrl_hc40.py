"""C-HC40: pickle-built agent labels (hc40_lib) vs the DB-built agent label store, on the HC40 logs that HAVE a DB (13 logs).

PRE-COMMITTED PASS RULE (written before the first run, 2026-11-29):
  Token set = the tokens the DB store holds for each of the 13 logs (every one must exist in the pickle; else FAIL).
  Per token, matching objects by track id:
   (a) t0: the SET of track ids is identical, cls identical, and for every object |box - box_db| <= 1e-5 on all 8 fields
       (x,y,length,width,height,vx,vy in m or m/s; yaw as the wrapped angle difference in rad), compared on the float32 arrays
       that are actually stored.                                                              [ALL tokens]
   (b) on tokens with seq_uniform == True (all ten successor 2 Hz frames in the scene, each within 25 ms of its k*0.5 s slot):
       fmask, sc_mask, n_obs, ego_fmask identical; fut, sc_fut, ego_fut within 1e-3 (m; yaw wrapped, rad) where the mask is set.
   (c) tokens with seq_uniform == False are COUNTED AND REPORTED SEPARATELY (the DB store follows true time there, so a
       difference is expected); they are not in the pass rule.
  PASS(lag 0) iff zero violations of (a) on all tokens and of (b) on uniform tokens, tokens compared == store tokens of the 13 logs.
  REGRESSION ARM lag 1 (t0 shifted by one 2 Hz frame in the pickle) is run through the SAME rule and must FAIL
  (violations > 0); if it passes, the control is blind and C-HC40 is void.
  Overall C-HC40 PASS iff lag 0 PASS and lag 1 FAIL.
Usage: ctrl_hc40.py   (writes ctrl_hc40.json next to this file)
"""
from __future__ import annotations
import os, sys, glob, json, time, ctypes
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hc40_lib as H
L = H.L

try:  # BelowNormal priority
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass

STORE = 'E:/Projects/TanitAD-artifacts/agentlab/label_store/'
PKL = 'F:/vdactrk_trk_hc40/navsim_logs/trainval/'
T0TOL, FTOL = 1e-5, 1e-3


def angdiff(a, b):
    return np.abs(np.arctan2(np.sin(a.astype(np.float64) - b), np.cos(a.astype(np.float64) - b)))


def cmp_arm(seq, z, lag):
    """returns stat dict for one log and one arm"""
    toks = [str(t) for t in z['tokens']]
    off = z['obj_off']
    mine = {th: H.build_token(seq, th, lag=lag) for th in toks}
    s = dict(tokens=len(toks), uniform=0, nonuniform=0, objs=0, set_mismatch_tokens=0, cls_bad=0, t0_over=0, t0_max=0.0,
             u_viol_tokens=0, u_fut_over=0, u_fut_max=0.0, u_mask_bad=0, u_nobs_bad=0, u_ego_over=0, u_ego_max=0.0,
             nu_tokens_set_mismatch=0, nu_tokens_with_diff=0, nu_fut_max=0.0, nu_mask_bad=0, t0_viol_tokens=0)
    for n, th in enumerate(toks):
        m = mine[th]; a, b = int(off[n]), int(off[n + 1])
        dbk = z['track'][a:b]
        uni = m['seq_uniform']
        s['uniform' if uni else 'nonuniform'] += 1
        s['objs'] += len(dbk)
        t0_ok = True
        if set(dbk.tolist()) != set(m['track'].tolist()) or len(dbk) != len(m['track']):
            s['set_mismatch_tokens'] += 1
            t0_ok = False
            if not uni:
                s['nu_tokens_set_mismatch'] += 1
            if uni:
                s['u_viol_tokens'] += 1
            s['t0_viol_tokens'] += 1
            continue
        pos = {int(t): i for i, t in enumerate(m['track'])}
        pm = np.array([pos[int(t)] for t in dbk], np.int64)
        cb = z['cls'][a:b] != m['cls'][pm]
        s['cls_bad'] += int(cb.sum())
        d = np.abs(z['box'][a:b].astype(np.float64) - m['box'][pm].astype(np.float64))
        d[:, 2] = angdiff(z['box'][a:b][:, 2], m['box'][pm][:, 2].astype(np.float64))
        mx = float(d.max()) if d.size else 0.0
        s['t0_max'] = max(s['t0_max'], mx)
        over = int((d > T0TOL).any(1).sum())
        s['t0_over'] += over
        if over or cb.any():
            s['t0_viol_tokens'] += 1
        viol = bool(over or cb.any())
        # futures
        def fdiff(key, mkey):
            mk_db, mk_m = z[mkey][a:b], m[mkey][pm]
            badmask = int((mk_db != mk_m).sum())
            both = mk_db & mk_m
            dd = np.abs(z[key][a:b].astype(np.float64) - m[key][pm].astype(np.float64))
            dd[..., 2] = angdiff(z[key][a:b][..., 2], m[key][pm][..., 2].astype(np.float64))
            dd = np.where(both[..., None], dd, 0.0)
            return badmask, dd
        bm1, d1 = fdiff('fut', 'fmask'); bm2, d2 = fdiff('sc_fut', 'sc_mask')
        fmx = float(max(d1.max() if d1.size else 0, d2.max() if d2.size else 0))
        de = np.abs(z['ego_fut'][n].astype(np.float64) - m['ego_fut'].astype(np.float64)); de[:, 2] = angdiff(z['ego_fut'][n][:, 2], m['ego_fut'][:, 2].astype(np.float64))
        de = np.where(z['ego_fmask'][n][:, None] & m['ego_fmask'][:, None], de, 0.0)
        emask_bad = int((z['ego_fmask'][n] != m['ego_fmask']).sum())
        nobs_bad = int((z['n_obs'][a:b] != m['n_obs'][pm]).sum())
        if uni:
            s['u_mask_bad'] += bm1 + bm2 + emask_bad
            s['u_nobs_bad'] += nobs_bad
            s['u_fut_over'] += int((d1 > FTOL).any(-1).sum() + (d2 > FTOL).any(-1).sum())
            s['u_fut_max'] = max(s['u_fut_max'], fmx)
            s['u_ego_over'] += int((de > FTOL).any(1).sum()); s['u_ego_max'] = max(s['u_ego_max'], float(de.max()))
            if viol or bm1 or bm2 or emask_bad or nobs_bad or fmx > FTOL or de.max() > FTOL:
                s['u_viol_tokens'] += 1
        else:
            s['nu_fut_max'] = max(s['nu_fut_max'], fmx); s['nu_mask_bad'] += bm1 + bm2
            if bm1 or bm2 or fmx > FTOL or nobs_bad:
                s['nu_tokens_with_diff'] += 1
    return s


def merge(rows):
    out = {}
    for r in rows:
        for k, v in r.items():
            if k == 'log':
                continue
            out[k] = max(out.get(k, 0), v) if k.endswith('_max') else out.get(k, 0) + v
    return out


def passed(s, ntok):
    return (s['tokens'] == ntok and s['t0_viol_tokens'] == 0 and s['u_viol_tokens'] == 0 and s['u_fut_over'] == 0
            and s['u_mask_bad'] == 0 and s['u_nobs_bad'] == 0 and s['u_ego_over'] == 0)


if __name__ == '__main__':
    logs = sorted(os.path.basename(p)[:-4] for p in glob.glob(PKL + '*.pkl'))
    logs = [l for l in logs if os.path.exists(STORE + l + '.npz')]
    print('logs with DB store', len(logs), flush=True)
    arms = {0: [], 1: []}
    for lg in logs:
        t0 = time.time()
        seq = H.PklSeq(PKL + lg + '.pkl')
        z = dict(np.load(STORE + lg + '.npz'))
        miss = [t for t in z['tokens'] if str(t) not in seq.idx]
        if miss:
            raise SystemExit('FAIL: %d store tokens of %s not in the pickle' % (len(miss), lg))
        for lag in (0, 1):
            r = cmp_arm(seq, z, lag); r['log'] = lg; arms[lag].append(r)
        print(lg, 'tokens', arms[0][-1]['tokens'], 'uni', arms[0][-1]['uniform'], 'lag0 t0_viol', arms[0][-1]['t0_viol_tokens'],
              'u_viol', arms[0][-1]['u_viol_tokens'], 's', round(time.time() - t0, 1), flush=True)
        del seq, z
    res = {}
    for lag in (0, 1):
        m = merge(arms[lag]); m['logs'] = len(logs)
        m['PASS_RULE'] = bool(passed(m, m['tokens']))
        res['lag%d' % lag] = m
    res['C-HC40_PASS'] = bool(res['lag0']['PASS_RULE'] and not res['lag1']['PASS_RULE'])
    res['per_log_lag0'] = arms[0]
    json.dump(res, open(os.path.join(HERE, 'ctrl_hc40.json'), 'w', encoding='utf-8'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_log_lag0'}))
