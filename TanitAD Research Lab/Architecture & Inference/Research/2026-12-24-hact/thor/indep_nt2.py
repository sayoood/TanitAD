"""Second program for the navtest read of Tf0: only the official scorer's rows, its own code, 20,000 draws of logs."""
import csv, json, sys, numpy as np
O2 = '/home/nvidia/hact/work_nt/official2/'; O1 = '/home/nvidia/hact/work_nt/official/'
def rows(p):
    r = {}
    for x in csv.DictReader(open(p, encoding='utf-8')):
        if len(x['token']) == 16 and x['valid'] == 'True':
            r[x['token']] = [float(x[k]) for k in ('score', 'no_at_fault_collisions', 'drivable_area_compliance', 'time_to_collision_within_bound', 'ego_progress', 'driving_direction_compliance')]
    return r
Z = np.load('/home/nvidia/hact/work_nt/pack_nts0.npz'); tok = [str(x) for x in Z['token']]; logs = Z['log'].astype(str)
A = lambda ps: np.mean([[rows_[t] for t in tok] for rows_ in map(rows, ps)], 0) * 100
F = A([O2 + 'Tf0_nts0.csv', O2 + 'Tf0_nts1.csv']); P = A([O1 + f'PL{a}_nts{b}.csv' for a in (0, 1) for b in (0, 1)]); C = A([O2 + 'Tf0c_nts0.csv', O2 + 'Tf0c_nts1.csv'])
u, g = np.unique(logs, return_inverse=True); n = np.bincount(g).astype(float); rng = np.random.default_rng(20261227)
W = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=20000).astype(float); N = W @ n
out = {'scenes': len(tok), 'logs': len(u), 'draws': 20000}
names = ('PDMS', 'NC', 'DAC', 'TTC', 'EP', 'direction')
for nm, X, Y in (('Tf0 - PL', F, P), ('careful - built-in', C, F)):
    out[nm] = {}
    for i, k in enumerate(names):
        d = X[:, i] - Y[:, i]; b = (W @ np.bincount(g, d)) / N; out[nm][k] = [round(float(v), 3) for v in (d.mean(), *np.percentile(b, [2.5, 97.5]))]
out['level Tf0'] = {k: round(float(F[:, i].mean()), 3) for i, k in enumerate(names)}
d = F[:, 0] - P[:, 0]; out['scenes, Tf0 against PL'] = {'over 50 points better': int((d > 50).sum()), 'over 50 points worse': int((d < -50).sum()), 'equal within 0.01': int((abs(d) < .01).sum())}
f = F; out['Tf0, points lost'] = {'score 0': float(round(100 * (f[:, 0] == 0).mean(), 3))}
print(json.dumps(out, indent=1))
