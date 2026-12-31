import json,csv,numpy as np,collections
S={}
for k in ('pdm','recovery'):
  for r in range(5):
    h=json.load(open(f'h_{k}{r}.json')); S[(k,r)]=set(x.split('-')[0] for v in h.values() for x in v)
pd=[S[('pdm',r)] for r in range(5)]; rc=[S[('recovery',r)] for r in range(5)]
print('pdm round sizes',[len(s) for s in pd]); 
print('nested pdm',[pd[i+1]<=pd[i] for i in range(4)],'overlap01',len(pd[0]&pd[1]),'overlap04',len(pd[0]&pd[4]))
print('pdm union',len(set().union(*pd)),'recov union',len(set().union(*rc)),'recov & pdm',len(set().union(*rc)&set().union(*pd)))
print('rc nested',[rc[i+1]<=rc[i] for i in range(4)],'rc0&pdm0', len(rc[0]&pd[0]))
rows=list(csv.DictReader(open('E:/Projects/TanitAD-artifacts/datascale/run1/index_185_sealed.csv')))
print(len(rows),collections.Counter(r['split'] for r in rows))
def typ(cmd,v):
    g='STRAIGHT' if cmd[1]>.5 else ('TURN' if (cmd[0]>.5 or cmd[2]>.5) else 'UNK')
    b='STOP' if v<.5 else 'SLOW' if v<4 else 'MID' if v<9 else 'FAST'
    return g+'/'+b
bylog=collections.defaultdict(set)
for r in rows: bylog[r['file']].add(r['token'])
T={}
for f,toks in bylog.items():
    dp=f.replace('/out/','/dump/').replace('.npz','.dump.npz')
    z=np.load(dp,allow_pickle=False); tk=[str(t) for t in z['token']]; ix={t:i for i,t in enumerate(tk)}
    for t in toks:
        i=ix[t]; T[t]=typ(z['cmd'][i],float(z['ego'][i][6]))
print(len(T))
c=collections.Counter(T.values());print(sorted(c.items()))
U=set().union(*pd);R=set().union(*rc)
for name,tset in [('pdm_any',U),('pdm0',pd[0]),('rec0',rc[0]),('rec_any',R)]:
    print(name,{ty:'%.3f'%(sum(t in tset for t,v in T.items() if v==ty)/n) for ty,n in sorted(c.items())}, 'all %.3f'%(sum(t in tset for t in T)/len(T)))
tgt={'STRAIGHT/MID','TURN/MID','TURN/SLOW'}
print('target share of T0 %.3f'%(sum(c[t] for t in tgt)/len(T)))
for name,tset in [('pdm_any',U),('pdm0',pd[0]),('pdm4',pd[4]),('rec_any',R)]:
    inn=[t for t in T if t in tset]; print(name,'T0 tokens in set',len(inn),'target share %.3f'%(sum(T[t] in tgt for t in inn)/len(inn)))
print('=== per-round')
logof={}
for r in rows: logof[r['token']]=r['log']
tgtset=lambda t: T[t] in tgt
tot_s=0;tot_t=0
rng=np.random.default_rng(0)
logs=sorted(set(logof.values()))
byl=collections.defaultdict(list)
for t in T: byl[logof[t]].append(t)
for k,sets in (('pdm',pd),('rec',rc)):
    for r,s in enumerate(sets):
        inn=[t for t in T if t in s]; share=sum(tgtset(t) for t in inn)/len(inn)
        # estimated coverage of full set = len(s); cluster bootstrap of share
        bs=[]
        for _ in range(2000):
            pick=rng.choice(len(logs),len(logs)); a=b=0
            for i in pick:
                for t in byl[logs[i]]:
                    if t in s: a+=1; b+=tgtset(t)
            bs.append(b/a)
        lo,hi=np.percentile(bs,[2.5,97.5])
        print(k,r,'scenes',len(s),'T0 n',len(inn),'target share %.3f [%.3f,%.3f]'%(share,lo,hi),'est target scenes %d'%round(share*len(s)))
        if k=='pdm': tot_s+=len(s);tot_t+=share*len(s)
print('pdm all rounds',tot_s,'est target scenes',round(tot_t))
# per type counts est for pdm0
for ty in sorted(c):
    inn=[t for t in T if t in pd[0]]; print(ty,'share of pdm0 %.3f'%(sum(T[t]==ty for t in inn)/len(inn)))
