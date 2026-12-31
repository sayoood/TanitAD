import json,numpy as np
out={'source':'Thor /home/nvidia/r8ns/nt/runs/{nt-a1-s0,nt-a1x-cont-s0}/metrics.jsonl (read-only cat), copies C:/Users/Admin/ep_work/m_*.jsonl','evidence':'MEASURED (training-time gradient norms, probe mode, autograd.grad on the same forward/step)','tier':'n/a (training diagnostic, not an eval)','arms':{}}
groups=['trunk','stem','stage_layer1','stage_layer2','stage_layer3','stage_layer4','fuse','heads']
def pre(g): return 'cd_' if g=='trunk' else f'cd_{g}_'
def stats(v):
    v=np.asarray([x for x in v if x==x and np.isfinite(x)],float)
    if len(v)==0: return None
    q=np.percentile(v,[25,50,75]); return {'n':int(len(v)),'q25':q[0],'median':q[1],'q75':q[2],'min':v.min(),'max':v.max()}
for r in ['nt-a1-s0','nt-a1x-cont-s0']:
    rows=[json.loads(l) for l in open(f'm_{r}.jsonl') if l.startswith('{')]
    cd=[x for x in rows if 'cd_gn_traj' in x and x.get('cd_cos') is not None]
    A={'n_cd_rows':len(cd),'step_range':[cd[0]['step'],cd[-1]['step']],'plan_side':sorted({x['cd_plan_side'] for x in cd}),'groups':{}}
    for g in groups:
        p=pre(g); gt=np.array([x.get(p+'gn_traj',np.nan) for x in cd],float); ga=np.array([x.get(p+'gn_aux',np.nan) for x in cd],float)
        ratio=ga/gt; cos=np.array([x.get(p+'cos',np.nan) for x in cd],float)
        share=gt/(gt+ga); share2=gt**2/(gt**2+ga**2)
        A['groups'][g]={'gn_aux_over_gn_traj':stats(ratio),'logged_ratio':stats([x.get(p+'ratio',np.nan) for x in cd]),'cos':stats(cos),'share_norm':stats(share),'share_sq':stats(share2),'gn_traj':stats(gt),'gn_aux':stats(ga)}
        if g=='trunk':
            # per-window medians for A1 (steps 1-4000, 4000-8000, 8000+)
            if r=='nt-a1-s0':
                st=np.array([x['step'] for x in cd]); A['trunk_share_by_step_window']={f'{a}-{b}':stats(share[(st>=a)&(st<b)]) for a,b in [(0,2000),(2000,6000),(6000,10000),(10000,13000)]}
    out['arms'][r]=A
json.dump(out,open('ep1.json','w'),indent=1,default=float)
for r,A in out['arms'].items():
    print(r,A['n_cd_rows'],A['step_range'],A['plan_side'])
    for g,d in A['groups'].items():
        print(f"  {g:13s} ratio med {d['gn_aux_over_gn_traj']['median']:.3g} [{d['gn_aux_over_gn_traj']['q25']:.3g},{d['gn_aux_over_gn_traj']['q75']:.3g}] cos med {d['cos']['median']:.3g} [{d['cos']['q25']:.3g},{d['cos']['q75']:.3g}] share med {d['share_norm']['median']*100:.3f}% [{d['share_norm']['q25']*100:.3f},{d['share_norm']['q75']*100:.3f}] sq {d['share_sq']['median']*100:.4f}%")
    if 'trunk_share_by_step_window' in A: print({k:(round(v['median']*100,3) if v else None) for k,v in A['trunk_share_by_step_window'].items()})
