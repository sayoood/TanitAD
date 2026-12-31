"""Write agentlab/MANIFEST.json and LABELS_REPORT.md from the store + control JSONs."""
from __future__ import annotations
import sys, os, json, hashlib, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L

A = 'E:/Projects/TanitAD-artifacts/agentlab'
B = A + '/build'
fi = json.load(open('F:/vdactrk_meta/frame_index_564.json', encoding='utf-8'))['logs']
man = {'schema': 'agentlab-label-store/1', 'frame_index': 'F:/vdactrk_meta/frame_index_564.json', 'logs': {}}
tot_tok = 0; tot_obj = 0; tot_bytes = 0; cls_tot = np.zeros(7, np.int64); problems = []
obs_valid = np.zeros(L.NF, np.int64); n_obj_all = 0; single = 0
for p in sorted(glob.glob(A + '/label_store/*.npz')):
    lg = os.path.basename(p)[:-4]
    z = np.load(p)
    toks = [str(t) for t in z['tokens']]
    if set(toks) != set(fi[lg].keys()):
        problems.append('token set differs for ' + lg)
    cc = np.bincount(z['cls'].astype(int), minlength=7)
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    man['logs'][lg] = dict(sha256=h, bytes=os.path.getsize(p), tokens=len(toks), objects=int(len(z['track'])),
                           objects_per_class={L.CLS_NAMES[i]: int(cc[i]) for i in range(7)})
    tot_tok += len(toks); tot_obj += len(z['track']); tot_bytes += os.path.getsize(p); cls_tot += cc
    obs_valid += z['fmask'].sum(0); n_obj_all += len(z['track']); single += int((z['n_obs'] == 1).sum())
man['totals'] = dict(logs=len(man['logs']), tokens=tot_tok, objects=int(tot_obj), bytes=tot_bytes,
                     objects_per_class={L.CLS_NAMES[i]: int(cls_tot[i]) for i in range(7)})
open(A + '/MANIFEST.json', 'w', encoding='utf-8').write(json.dumps(man, indent=1))


def J(n):
    try:
        return json.load(open(B + '/' + n, encoding='utf-8'))
    except Exception:
        return None


cp0, cp1, co0, co1 = J('ctrl_pkl_lag0.json'), J('ctrl_pkl_lag1.json'), J('ctrl_obs_lag0.json'), J('ctrl_obs_lag1.json')
verdict = bool(cp0 and cp0['PASS'] and co0 and co0['PASS'] and cp1 and not cp1['PASS'] and co1 and not co1['PASS'] and not problems)
r = []
r.append('# Agent label store - report (REFe, 2026-11-29)\n')
r.append('Store: `E:/Projects/TanitAD-artifacts/agentlab/label_store/<log>.npz`, %d logs, %d tokens, %d objects, %.1f MB. Manifest: `agentlab/MANIFEST.json`.\n' % (len(man['logs']), tot_tok, tot_obj, tot_bytes / 1e6))
r.append('**Overall control verdict: %s** (evidence class for every number below: MEASURED, artifacts in `agentlab/build/ctrl_*.json`).\n' % ('ALL PASS' if verdict else 'FAILED - STORE VOID, see below'))
if problems:
    r.append('Problems: ' + '; '.join(problems) + '\n')
r.append('## Convention (from source)\n')
r.append('- NAVSIM `navsim/planning/scenario_builder/navsim_scenario_utils.py:89-123` (`gt_boxes_oriented_box`): box (x,y,heading) is ego-local, global = R(rear_axle.heading) * local + rear_axle.xy. Lines 42-86: velocity is the absolute velocity rotated into the same axes.')
r.append('- `navsim/common/dataclasses.py:388-396` (`_build_ego_status`): ego pose = nuPlan ego_pose x,y and `Quaternion.yaw_pitch_roll[0]` => origin rear axle, x forward, y left.')
r.append('- Two findings from the controls (both MEASURED): (1) the OpenScene pickle (and thus the scorer) transforms with the FULL 3-D ego pose, `local = R3(q)^-1 (p - e3)`; a yaw-only transform is off by up to 0.14 m. (2) the ego heading is pyquaternion `yaw_pitch_roll[0]` = atan2(2(wz-xy), 1-2(y^2+z^2)), NOT atan2(2(wz+xy),..); the difference reaches 1.7e-3 rad on a pitched ego. The store uses exactly NAVSIM\'s forms.\n')
r.append('## Store layout (per log npz; objects flattened, `obj_off[n_tokens+1]` indexes them)\n')
r.append('`tokens` (hex), `obj_off`, `track` (uint64 = int.from_bytes(track_token_bytes,"little"); hex = `int(x).to_bytes(8,"little").hex()` equals the pickle/NAVSIM track token), `cls` (0 vehicle,1 pedestrian,2 bicycle,3 traffic_cone,4 barrier,5 czone_sign,6 generic_object), `box[N,8]` = x,y,yaw,length,width,height,vx,vy at t0 in the t0 ego frame, `fut[N,8,3]`+`fmask[N,8]` = GT-observed x,y,yaw at +0.5..+4.0 s (t0 ego frame; timestamp-nearest within 25 ms), `sc_fut[N,8,3]`+`sc_mask[N,8]` = what the NAVSIM scorer actually holds (below), `n_obs[N]` = number of observed 2 Hz frames in 0..5 s, `ego_fut[n_tokens,8,3]`+`ego_fmask`. Objects: all tracked, |x|<=80, |y|<=40 at t0.\n')
r.append('**Scorer quirk (MEASURED, C-OBS):** `_interpolate_gt_observation` freezes a track observed in only ONE 2 Hz frame at that pose for ALL steps, and linearly interpolates across gaps. `sc_fut/sc_mask` reproduce this exactly; `fmask` stays pure GT-observed. For a scorer-aligned target use `sc_*`; for observed ground truth use `fut/fmask`. Objects with n_obs==1: %d of %d (%.2f %%).\n' % (single, n_obj_all, 100.0 * single / max(1, n_obj_all)))
r.append('GT-observed validity per step (+0.5..+4.0 s): ' + ', '.join('%.3f' % (v / max(1, n_obj_all)) for v in obs_valid) + '\n')
r.append('## Controls\n')


def fmt(n, c):
    return '`' + n + '`: ' + (json.dumps(c) if c else 'NOT RUN') + '\n'


r.append('### C-PKL (t0 objects vs OpenScene pickle `anns`, 13 HC40 logs with DB)\n')
r.append(fmt('lag 0 (the store)', cp0)); r.append(fmt('lag 1 (regression arm, must FAIL)', cp1))
r.append('### C-OBS (future agent boxes vs navtest metric-cache observation, Hausdorff distance of box polygons, m)\n')
r.append(fmt('lag 0 (the store)', co0)); r.append(fmt('lag 1 (regression arm, must FAIL)', co1))
r.append('Notes: navtest DBs are local (136 of 138 navtest logs have a DB under `splits/test`); the 564-log frame index contains NO navtest log, so C-OBS builds labels for sampled navtest tokens with the same code (`label_lib.build_token`) rather than reading the store. C-PKL uses clip=False so every pickle object is matchable; the store clips at |x|<=80,|y|<=40.\n')
open(A + '/LABELS_REPORT.md', 'w', encoding='utf-8').write('\n'.join(r))
open(A + '/FINALIZE_DONE', 'w', encoding='utf-8').write('verdict=%s\n' % ('PASS' if verdict else 'FAIL'))
print('verdict', verdict)
