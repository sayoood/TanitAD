"""MM 2026-12-03: is VAGT's CAL-NULL a perception limit or a velocity collapse?  HC40, all 40 logs, every dumped token with a label-store row.
Compares the head's decoded speed (|vel|, the same field HeadDump.agents passes to the checker) and its 4 s future displacement with the label store's
speed (store box cols 6:8, the training target, vagt_labels.py:71), on GT agents matched to a head agent (p > tau 0.9 = tau*_0) within 2 m.  Read-only."""
import json, os, sys
import numpy as np
ART = 'E:/Projects/TanitAD-artifacts/'
STORES = (ART + 'agentlab/hc40/label_store', ART + 'agentlab/label_store')
out = {'tool': 'vel_collapse_probe/1', 'tau': 0.9, 'match_r_m': 2.0, 'bev': [-32, 72, -32, 32], 'heads': {}}
for h in ('s0', 's1', 'shuf'):
    z = np.load(f'F:/vagt_run/dumps/hc40__{h}.npz')
    tok = [str(t) for t in z['token']]; logs = [str(l) for l in z['log']]
    gv, pv, pairs, fut4 = [], [], [], []
    ntok = 0
    for lg in sorted(set(logs)):
        p = next((f'{d}/{lg}.npz' for d in STORES if os.path.exists(f'{d}/{lg}.npz')), None)
        if p is None:
            continue
        S = np.load(p, allow_pickle=True)
        idx = {str(t): i for i, t in enumerate(S['tokens'])}
        for j in [j for j, l in enumerate(logs) if l == lg]:
            t = tok[j]
            if t not in idx:
                continue
            i = idx[t]; a, b = int(S['obj_off'][i]), int(S['obj_off'][i + 1])
            box = S['box'][a:b]
            inr = (box[:, 0] >= -32) & (box[:, 0] < 72) & (np.abs(box[:, 1]) < 32)
            g = box[inr]
            gv.extend(np.hypot(g[:, 6], g[:, 7]).tolist())
            pr = 1 / (1 + np.exp(-z['presence_logit'][j])); k = pr > 0.9
            pb, pvel = z['box'][j][k], z['vel'][j][k]
            pv.extend(np.hypot(pvel[:, 0], pvel[:, 1]).tolist())
            if 'fut' in z.files:
                fut4.extend(np.hypot(z['fut'][j][k][:, 7, 0], z['fut'][j][k][:, 7, 1]).tolist())
            for gg in g:
                if len(pb) == 0:
                    break
                dd = np.hypot(pb[:, 0] - gg[0], pb[:, 1] - gg[1]); m = int(dd.argmin())
                if dd[m] < 2.0:
                    pairs.append((float(np.hypot(gg[6], gg[7])), float(np.hypot(*pvel[m]))))
            ntok += 1
    gv, pv, pairs = np.array(gv), np.array(pv), np.array(pairs)
    mv = pairs[pairs[:, 0] > 3.0]
    pc = lambda x: [round(float(v), 4) for v in np.percentile(x, [50, 75, 90, 95, 99])] if len(x) else None
    out['heads'][h] = {'tokens': ntok, 'gt_agents_in_range': int(len(gv)), 'head_agents_p_gt_tau': int(len(pv)),
                       'gt_speed_pct_50_75_90_95_99': pc(gv), 'gt_frac_gt_1mps': round(float((gv > 1).mean()), 4),
                       'head_speed_pct_50_75_90_95_99': pc(pv), 'head_frac_gt_1mps': round(float((pv > 1).mean()), 4),
                       'head_fut_4s_disp_pct_50_75_90_95_99': pc(np.array(fut4)),
                       'matched_pairs': int(len(pairs)), 'matched_moving_gt_gt_3mps': int(len(mv)),
                       'on_moving_gt_speed_pct_50_90': [round(float(v), 3) for v in np.percentile(mv[:, 0], [50, 90])] if len(mv) else None,
                       'on_moving_head_speed_pct_50_90': [round(float(v), 3) for v in np.percentile(mv[:, 1], [50, 90])] if len(mv) else None}
    print(h, json.dumps(out['heads'][h]))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
