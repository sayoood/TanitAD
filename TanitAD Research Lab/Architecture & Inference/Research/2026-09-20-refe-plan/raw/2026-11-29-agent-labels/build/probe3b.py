import os, glob, json
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {}
for p in glob.glob(root + '/**/*.db', recursive=True):
    dbs[os.path.basename(p)[:-3]] = p.replace(chr(92), '/')
mc = 'F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest'
logs = os.listdir(mc)
print('navtest logs', len(logs))
inter = [l for l in logs if l in dbs]
print('with DB', len(inter), [dbs[l].split('splits/')[1].split('/')[0] for l in inter[:5]])
n = sum(len(os.listdir(mc + '/' + l + '/unknown')) for l in inter)
print('tokens', n)
fi = json.load(open('F:/vdactrk_meta/frame_index_564.json', encoding='utf-8'))['logs']
pk = [os.path.basename(p)[:-4] for p in glob.glob('F:/vdactrk_trk_hc40/navsim_logs/trainval/*.pkl')]
b = [l for l in pk if l in dbs]
print('pkl', len(pk), 'with db', len(b), 'in fi', sum(l in fi for l in b))
print('navtest logs in frame index', sum(l in fi for l in logs))
