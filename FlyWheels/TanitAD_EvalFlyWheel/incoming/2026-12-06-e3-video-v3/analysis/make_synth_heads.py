import numpy as np, sys
sys.path.insert(0,"C:/Users/Admin/e3video_work/v3/code")
from tanitad.models import map_banded as MB
z=dict(np.load("C:/Users/Admin/e3video_work/work/heads_r9/ep60/heads_ep060.npz")); n=len(z["ws"])
g=MB.band_geometry(100.,30.,20.); rng=np.random.default_rng(0)
for b,gg in enumerate(g):
    lg=np.full((n,10,gg.rows,gg.cols),-6.0,np.float16)
    ys=(np.arange(gg.cols)+0.5)*gg.cell-30.0               # y of each col centre (col 0 = -30)
    xs=gg.x0+(np.arange(gg.rows)+0.5)*gg.cell
    drv=(np.abs(ys[None,:])<5.0)&(xs[:,None]>=0)
    lg[:,0]=np.where(drv,6.0,-6.0)[None]
    lg[:,2]=np.where((np.abs(ys[None,:])>=5.0)&(np.abs(ys[None,:])<8.0),6.0,-6.0)[None]
    lg[:,3]=np.where(np.abs(ys[None,:]-0.0)<0.15,6.0,-6.0)[None]+0*xs[:,None]
    z[f"mapbanded_logits_{b}"]=lg
    z[f"mapbanded_unobs_{b}"]=np.broadcast_to(xs[:,None]>90,(gg.rows,gg.cols)).copy()[None].repeat(n,0)
np.savez_compressed("C:/Users/Admin/e3video_work/v3/work/synth/ep60/heads_ep060.npz",**z); print("ok",n)
