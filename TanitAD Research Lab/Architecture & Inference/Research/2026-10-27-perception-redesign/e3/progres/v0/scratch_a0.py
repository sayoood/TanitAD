import sys; sys.path.insert(0,'C:/Users/Admin/pres_work/v0')
import v0_lib as L, numpy as np, glob
S=L.load_surface(L.S2_DUMP[0],"S2")
v0=S["v0"]; H=S["ha0_ext"]; 
# echo a0 from x(1.0s): euler, v clamp ignored: x(t)=sum_{i=1..n} v_i*0.1 with v_i=v0+a*i*0.1 (v updated before pos? test both)
def x_of(a,t,order):
    n=int(round(t/0.1)); 
    if order=='post': return sum((v0+a*i*0.1)*0.1 for i in range(1,n+1))
    return sum((v0+a*(i-1)*0.1)*0.1 for i in range(1,n+1))
for order in ('post','pre'):
    # linear in a: x = x(a=0)+a*c
    x0=x_of(0*v0,1.0,order); c=(x_of(np.ones_like(v0),1.0,order)-x0)
    a_echo=(H[:,1,0]-x0)/c
    print(order, "median |a_echo - a0_ego_t0|", np.median(np.abs(a_echo-S["ego_t0"][:,1])), np.percentile(np.abs(a_echo-S["ego_t0"][:,1]),90))
# provider a0 from ep_poses
d=L.S2_DUMP[0]; man=S["man"]; off=0; A=[]
for e in man["episodes"][:40]:
    f=f"ep{int(e['file_index']):03d}.npz"; dz=np.load(d/"decisions"/f); z=np.load(d/f); ep=dz['ep_poses']
    for k in (0,1,2):
        pass
    ws=z['ws']; 
    for kk in (5,6,7,8,9):
        pass
    A.append((ep,ws,dz['ego_t0'][:,1],z['v0']))
ep,ws,a_e,vv=A[0]
for sh in range(-3,6):
    a_prov=(ep[ws+sh,3]-ep[ws+sh-1,3])/0.1
    print(sh, np.abs(a_prov-a_e).mean(), np.abs(ep[ws+sh,3]-vv).mean())
print("---- echo a0 vs provider candidates")
x0=x_of(0*v0,1.0,'pre'); c=(x_of(np.ones_like(v0),1.0,'pre')-x0)
# per-episode first 40
off=0; aech=[]; 
n_tot=0
res={}
for e in man["episodes"][:40]:
    f=f"ep{int(e['file_index']):03d}.npz"; dz=np.load(d/"decisions"/f); z=np.load(d/f); ep=dz['ep_poses']; n=z['ws'].size
    vv=z['v0'].astype(float); Hh=z['ha0_ext'][:,1,0].astype(float)
    x0=np.array([sum((v+0*i)*0.1 for i in range(1,11)) for v in vv]); cc=np.array([sum(i*0.1*0.1 for i in range(0,10)) for v in vv])
    ae=(Hh-x0)/cc
    ws=z['ws']
    for sh in range(-2,5):
        ap=(ep[ws+sh,3]-ep[ws+sh-1,3])/0.1
        res.setdefault(sh,[]).append(np.abs(ap-ae))
    res.setdefault('ego',[]).append(np.abs(dz['ego_t0'][:,1]-ae))
for k,v in res.items(): v=np.concatenate(v); print(k, np.median(v), v.mean())
