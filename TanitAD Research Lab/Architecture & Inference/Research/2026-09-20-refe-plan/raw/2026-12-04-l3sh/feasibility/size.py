import numpy as np,glob,csv,json
sp={}
for r in csv.DictReader(open('F:/TanitAD_safehead_tmp/adapted/index.csv')): sp[r['token']]=r['split']
rows=[]
for f in sorted(glob.glob('F:/safehead_cache/out/*.npz')):
    z=np.load(f,allow_pickle=True)
    lg=np.asarray(z['logits'],np.float32);p8=z['props8'];pk=z['pick'];pd=z['tr_pdms']
    sig=1/(1+np.exp(-lg))
    q=np.minimum(np.minimum(sig[...,0],sig[...,1]),sig[...,3])
    P=np.concatenate([np.zeros_like(p8[:,:,:1]),p8],2)[...,:2]
    arc=np.linalg.norm(np.diff(P,axis=2),axis=-1).sum(-1)
    for i in range(len(pk)):
        rows.append((str(z['log']),sp[str(z['token'][i])],q[i],arc[i],pd[i],int(pk[i])))
print(len(rows))
out={}
for sel in ['all','train','heldout']:
  R=[r for r in rows if sel=='all' or r[1]==sel]
  base=np.mean([r[4][r[5]] for r in R])*100
  res={'n':len(R),'n_logs':len({r[0] for r in R}),'c1_pick':float(base),'oracle':float(np.mean([r[4].max() for r in R])*100),'longest_all':float(np.mean([r[4][r[3].argmax()] for r in R])*100)}
  for tau in [0.5,0.7,0.8,0.9,0.95]:
    v=[];sw=0;emp=0
    for q,arc,pd,pk in [(r[2],r[3],r[4],r[5]) for r in R]:
        m=q>=tau
        if not m.any(): k=pk;emp+=1
        else: k=int(np.where(m,arc,-1).argmax())
        sw+=k!=pk;v.append(pd[k])
    res[str(tau)]={'pdms':float(np.mean(v)*100),'delta':float(np.mean(v)*100-base),'switch':sw/len(R),'empty':emp/len(R)}
  out[sel]=res;print(sel,json.dumps(res,indent=0))
json.dump(out,open('SIZING_navtrain_C1.json','w'),indent=1)
