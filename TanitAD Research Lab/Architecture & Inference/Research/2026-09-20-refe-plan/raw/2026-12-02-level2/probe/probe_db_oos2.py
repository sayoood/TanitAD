import os,json,re,csv
P='E:/Projects/TanitAD-artifacts/level2/probe/'
db=set(f[:-3] for f in os.listdir('E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits/trainval') if f.endswith('.db'))
res=json.load(open(P+'reserve_sessions.json')); reserve=set(x['log'] for s in res['sessions'] for x in s['logs'])
pool=set(x.strip() for x in open('E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt') if x.strip())
fi=json.load(open('F:/vdactrk_meta/frame_index_564.json'))['logs']
nav=set(m.group(1) for m in (re.match(r"\s*-\s*'(20\d\d[^']*)'",l) for l in open(P+'navtrain.yaml')) if m)
print('local trainval DBs',len(db))
print('POOL50 with local DB',len(pool&db),'tokens',sum(len(fi[l]) for l in pool&db),'; without',len(pool-db),'tokens',sum(len(fi[l]) for l in pool-db))
oos=reserve&pool
print('reserve_and_POOL50',len(oos),'tokens',sum(len(fi[l]) for l in oos),'with DB',len(oos&db),'tokens',sum(len(fi[l]) for l in oos&db))
print('navtrain',len(nav),'reserve in navtrain',len(reserve&nav),'POOL50 in navtrain',len(pool&nav),'HC40-ish 564 in navtrain',len(set(fi)&nav))
sft=set(x.strip() for x in open(P+'sft_heldout_logs.txt') if x.strip())
print('sft_heldout in reserve',len(sft&reserve))
print('reserve logs NOT in POOL50/HC40 (564):',len(reserve-set(fi)))
