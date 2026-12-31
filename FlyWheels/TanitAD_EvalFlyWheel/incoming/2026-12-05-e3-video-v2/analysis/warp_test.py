"""Remark 2: does the BEV map panel scroll with the ego between snapshots? Measure the panel shift (px) of the warped drivable channel for consecutive raw frames within one hold, vs expected v*dt*px."""
import sys, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code")
import render_r9_video as R9, r9v_data as D9, r8v_data as D
ci=int(sys.argv[1]); B=D9.R9Bank(load_agents=False)
E=R9.Episode9(B,ci,f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}")
px=5.2; w,h=640,520; cx0,cy0=w/2,h-40.0
j=10; raw0=int(E.ws[j])+D.K
ims=[]
for a in range(0,5):
    img,ok=E._chan_rgb(j,raw0+a,px,w,h,cx0,cy0); ims.append(np.asarray(img).astype(np.float32).mean(2))
def shift(a,b):  # best vertical shift of b relative to a on the central column band
    A=a[:,250:390]-a[:,250:390].mean(); Bb=b[:,250:390]-b[:,250:390].mean(); best=None
    for s in range(-40,41):
        x=np.roll(Bb,s,axis=0); c=(A[60:480]*x[60:480]).sum()
        if best is None or c>best[1]: best=(s,c)
    return best[0]
v=E.raw_poses[raw0,3]
print("v0",v,"expected px/frame",v*0.1*px,"snapshot ws",E.ws[j])
for a in range(1,5): print("frame +%d vs +0: vertical shift px"%a, shift(ims[0],ims[a]), "expected", -(E.raw_poses[raw0+a,0]-E.raw_poses[raw0,0])*px if False else None)
print("pose x advance per frame", [float(np.hypot(*(E.raw_poses[raw0+a,:2]-E.raw_poses[raw0,:2]))) for a in range(5)])
