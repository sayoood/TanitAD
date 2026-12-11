import csv, sys, collections, hashlib
real = list(csv.DictReader(open(sys.argv[1], newline='', encoding='utf-8')))
ss = list(csv.DictReader(open(sys.argv[2], newline='', encoding='utf-8')))
rl = {}
for r in real: rl.setdefault(r['log'], set()).add(int(r['fold']))
assert all(len(v)==1 for v in rl.values())
rfold = {k: next(iter(v)) for k, v in rl.items()}
u = sorted(rfold); cvf = {lg: i % 5 for i, lg in enumerate(u)}
print('real tokens', len(real), 'logs', len(rfold), 'real folds == cv_folds(real logs):', cvf == rfold)
sl = {}
for r in ss: sl.setdefault(r['log'], set()).add(int(r['fold']))
assert all(len(v)==1 for v in sl.values())
sfold = {k: next(iter(v)) for k, v in sl.items()}
shared = set(sfold) & set(rfold); new = set(sfold) - set(rfold)
print('ss logs', len(sfold), 'shared', len(shared), 'new', len(new))
print('inherited folds equal:', all(sfold[l]==rfold[l] for l in shared))
nn = sorted(new); cvn = {lg: i % 5 for i, lg in enumerate(nn)}
print('new folds == cv_folds(new logs):', all(sfold[l]==cvn[l] for l in new))
un = sorted(set(sfold)|set(rfold)); cvu = {lg: i % 5 for i, lg in enumerate(un)}
moved = sum(1 for l in rfold if cvu[l] != rfold[l])
print('union-wide refold would move real logs:', moved, 'of', len(rfold), '; real tokens moved:', sum(1 for r in real if cvu[r['log']] != int(r['fold'])))
rt_sh = sum(1 for r in real if r['log'] in shared); print('real tokens in shared logs', rt_sh, 'not', len(real)-rt_sh, '; real logs not shared', len(set(rfold)-shared))
print('real oos tokens', sum(int(r['oos']) for r in real), 'oos in shared logs', sum(int(r['oos']) for r in real if r['log'] in shared))
print('real src', collections.Counter(r['src'] for r in real))
ss_sh = sum(1 for r in ss if r['log'] in shared); print('ss rows in shared logs', ss_sh, 'in new logs', len(ss)-ss_sh)
print('ss oos rows', sum(int(r['oos']) for r in ss), 'ss oos rows in shared logs', sum(int(r['oos']) for r in ss if r['log'] in shared))
fc = collections.Counter(int(r['fold']) for r in real); fs = collections.Counter(int(r['fold']) for r in ss)
print('real per fold', [fc[f] for f in range(5)], 'ss per fold', [fs[f] for f in range(5)], 'union', [fc[f]+fs[f] for f in range(5)])
print('real logs not shared:', sorted(set(rfold)-shared))
print('real tokens per src in shared', collections.Counter(r['src'] for r in real if r['log'] in shared))
print('dup tokens across pools', len({r['token'] for r in real} & {r['token'] for r in ss}))
print('ss token unique', len({r['token'] for r in ss})==len(ss))
