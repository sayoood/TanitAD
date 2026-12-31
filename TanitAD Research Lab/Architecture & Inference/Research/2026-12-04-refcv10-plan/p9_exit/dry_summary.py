import json,numpy as np,sys
sys.path.insert(0,'/workspace/p9vlm/code'); import p9vlm_lib as L
R=[json.loads(l) for l in open('/workspace/p9vlm/out/dry/results_main.jsonl')]
mass=np.array([r['mass4'] for r in R]); s=np.array([r['s'] for r in R]); ntok=np.array([r['n_tok'] for r in R])
ev={}
for r in R: ev.setdefault(r['ev'],{})[r['perm']]=L.probs_to_canonical(np.exp(r['letter_logp']),r['perm'])
calls={e:L.event_call([v[0],v[1]]) for e,v in ev.items() if len(v)==2}
out={'n_records':len(R),'mass_median':float(np.median(mass)),'mass_min':float(mass.min()),'s_median':float(np.median(s)),'s_mean':float(s.mean()),'s_max':float(s.max()),'n_tok_median':float(np.median(ntok)),
 'calls':{str(e):{'call':c[0],'side':c[1],'p_exit':round(c[2],4)} for e,c in calls.items()},'n_exit_calls':int(sum(c[0] for c in calls.values())),
 'peak_vram_mib_total_gpu':max(int(x) for x in open('/workspace/p9vlm/out/dry_vram.txt').read().split()) if True else None}
json.dump(out,open('/workspace/p9vlm/out/dry_summary.json','w'),indent=1); print(json.dumps({k:v for k,v in out.items() if k!='calls'}))
