import numpy as np, json, gzip, importlib.util, os, sys
W='C:/Users/Admin/l7ns2_work/'
spec=importlib.util.spec_from_file_location('ci','C:/Users/Admin/ep_work/ref/taniteval/ci.py'); ci=importlib.util.module_from_spec(spec); sys.modules['ci']=ci; spec.loader.exec_module(ci)
SUBS=['nc','dac','ep','ttc','c','pdms']
doc=json.load(gzip.open(W+'sample/inputs/navtrain_sample_inputs.json.gz','rt',encoding='utf-8'))
t2log={t:r['log_name'] for t,r in doc['tokens'].items()}
out={'artifact_fans':W+'fans/sample{,_s1}/fan_R8_LEGAL*.npz','artifact_scores':W+'scores_devsample_s{0,1}/','tier':'T1 open loop, NAVSIM v1.1 PDMS, non-reactive, navtrain selection sample (never navtest); oracle/veto use GT sub-scores = CEILING not capability','evidence':'MEASURED','seeds':{}}
def run(sd):
    P='C:/Users/Admin/ep_work/pod_pull/'; fan=np.load(P+('fan_R8_LEGAL.npz' if sd==0 else 'roll_fh12478/bridge/fan_R8_LEGAL_s1.npz'))
    toks=[str(t) for t in fan['token']]; n=len(toks)
    d=P+f'scores_s{sd}/'
    sub={s:np.stack([np.load(d+t+'.npz')[s].astype(np.float64) for t in toks]) for s in SUBS}
    logs=[t2log[t] for t in toks]
    sel=fan['sel_idx'].astype(int); ss=fan['sel_score'].astype(np.float64)
    ar=np.arange(n)
    # own-forced ranking: A1's own pick on top, remaining ordered by dumped (pre-graft) sel_score
    rank_own=ss.copy(); rank_own[ar,sel]=np.inf
    res={'n_tokens':n,'n_logs':len(set(logs)),'argmax_sel_score_eq_sel_idx':int((ss.argmax(1)==sel).sum())}
    pd=sub['pdms']; S_own=pd[ar,sel]; S_best=pd.max(1)
    res['H_x100']=float(np.mean(S_best-S_own)*100)
    def veto(mask_ok, rank):
        pick=sel.copy(); changed=0; none=0
        for i in range(n):
            ok=mask_ok[i]
            if ok.any():
                r=np.where(ok,rank[i],-np.inf); j=int(r.argmax())
            else: j=sel[i]; none+=1
            pick[i]=j
        return pick,none
    arms={}
    for name,cond in [('vetoGT',lambda i:(sub['nc']>0)&(sub['dac']>0)),('vetoGT_ttc',lambda i:(sub['nc']>0)&(sub['dac']>0)&(sub['ttc']>0)),('vetoDAC',lambda i:sub['dac']>0),('vetoNC',lambda i:sub['nc']>0)]:
        ok=cond(0)
        for rk,rank in [('ownforced',rank_own),('argmax_sel_score',ss)]:
            pick,none=veto(ok,rank)
            arms[f'{name}|{rk}']=(pick,none)
    def cmp(S,label):
        r=ci.paired_episode_cluster_bootstrap(S,S_own,logs,n_boot=10000,seed=20260927)
        return r
    r_best=cmp(S_best,'best'); res['S_best_minus_own']={k:(v*100 if isinstance(v,float) and k in('point','lo','hi','delta') else v) for k,v in r_best.items()}
    res['arms']={}
    for k,(pick,none) in arms.items():
        S=pd[ar,pick]; r=cmp(S,k)
        row={'delta_x100':{kk:(vv*100 if isinstance(vv,float) and kk in ('point','lo','hi','delta','a','b') else vv) for kk,vv in r.items()},
             'n_no_survivor_kept_own':none,'n_changed':int((pick!=sel).sum()),
             'subscore_means_pick':{s:float(sub[s][ar,pick].mean()) for s in SUBS},
             'subscore_delta_vs_own':{s:float((sub[s][ar,pick]-sub[s][ar,sel]).mean()) for s in SUBS}}
        res['arms'][k]=row
    res['own_subscore_means']={s:float(sub[s][ar,sel].mean()) for s in SUBS}
    res['best_subscore_means']={'pdms':float(S_best.mean())}
    # failure fractions
    f={}
    for nm,key in [('NC','nc'),('DAC','dac'),('TTC','ttc')]:
        fail=sub[key][ar,sel]==0
        passing=(sub[key]>0).any(1)
        f[nm]={'own_fails':float(fail.mean()),'own_fails_and_passing_candidate_exists':float((fail&passing).mean()),'n_own_fails':int(fail.sum())}
    anyf=((sub['nc'][ar,sel]==0)|(sub['dac'][ar,sel]==0)|(sub['ttc'][ar,sel]==0))
    allok=((sub['nc']>0)&(sub['dac']>0)&(sub['ttc']>0)).any(1)
    f['ANY_of_NC_DAC_TTC']={'own_fails':float(anyf.mean()),'own_fails_and_passing_candidate_exists':float((anyf&allok).mean())}
    res['own_fail_fractions']=f
    # value distribution check: are sub-scores binary?
    res['nc_values']=sorted(set(np.round(sub['nc'].ravel()[:200000],3).tolist()))[:10]
    res['ttc_values']=sorted(set(np.round(sub['ttc'].ravel()[:200000],3).tolist()))[:10]
    res['dac_values']=sorted(set(np.round(sub['dac'].ravel()[:200000],3).tolist()))[:10]
    return res
for sd in (0,1): out['seeds'][f's{sd}']=run(sd)
json.dump(out,open('C:/Users/Admin/ep_work/ep0.json','w'),indent=1,default=float)
for sd,r in out['seeds'].items():
    print(sd,r['n_tokens'],r['n_logs'],'H',r['H_x100'],r['S_best_minus_own'])
    for k,v in r['arms'].items(): print(' ',k,{a:round(b,3) if isinstance(b,float) else b for a,b in v['delta_x100'].items() if a in('point','lo','hi')},v['n_changed'],v['n_no_survivor_kept_own'])
    print(r['own_fail_fractions']); print(r['nc_values'],r['ttc_values'],r['dac_values'],r['argmax_sel_score_eq_sel_idx'])
