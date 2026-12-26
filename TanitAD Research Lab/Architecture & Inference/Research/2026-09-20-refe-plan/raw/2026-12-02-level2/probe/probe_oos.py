# Level-2 feasibility probe: C1 in/out-of-sample status of POOL50 / HC40 / safehead_cache logs. Read-only, small RAM.
import json,csv,re
P='E:/Projects/TanitAD-artifacts/level2/probe/'
res=json.load(open(P+'reserve_sessions.json'))
print([k for k in res.keys()])
ses=res['sessions']
logs=[x['log'] for s in ses for x in s['logs']]
print('sessions',len(ses),'logs',len(logs))
reserve=set(logs)
if not reserve:
    print(str(res)[:1500])
nav=[l.strip().lstrip('- ').strip().strip("'") for l in open(P+'navtrain.yaml') if re.match(r"s*-s*'?20dd.",l)]
nav=set(nav); print('navtrain logs',len(nav))
sft=set(x.strip() for x in open(P+'sft_heldout_logs.txt') if x.strip()); print('sft_heldout',len(sft))
pool=set(x.strip() for x in open('E:/Projects/TanitAD-artifacts/vdactrk/POOL50_logs.txt') if x.strip())
hc=set(x.strip() for x in open('E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt') if x.strip())
fi=json.load(open('F:/vdactrk_meta/frame_index_564.json'))['logs']
par=set(r['log'] for r in csv.DictReader(open('F:/safehead_cache/index.csv')))
x150=set(r['log'] for r in csv.DictReader(open('F:/safehead_cache/x150/index.csv')))
def rep(n,s): print(f'{n}: {len(s)} logs; in navtrain {len(s&nav)}; in reserve(OOS) {len(s&reserve)}; in sft_heldout {len(s&sft)}')
rep('POOL50',pool);rep('HC40',hc);rep('frame_index_564',set(fi));rep('parent35',par);rep('x150',x150)
print('reserve in frame index logs',len(reserve&set(fi)),'tokens',sum(len(fi[l]) for l in reserve&set(fi)))
print('reserve in POOL50 tokens',sum(len(fi[l]) for l in reserve&pool))
print('reserve in safehead (parent+x150)',len(reserve&(par|x150)))
oos=reserve&set(fi)
print('OOS logs in frame index:',sorted(oos)[:5])
