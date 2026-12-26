"""TanitAD's own copy, before and after the port, on the 2026-08-08 recording the studies used."""
import sys,json,numpy as np
S='WORK/'   # session work folder; oldtan/ = this repo at ae13afc
which=sys.argv[1]; sys.path.insert(0,'REPO/stack' if which=='new' else S+'oldtan/stack')
from types import SimpleNamespace as NS
from tanitad.data.trajrecon import pipeline as PL
from tanitad.data.trajrecon.io_sensorlogger import load_session
from tanitad.data.trajrecon.vehicle_frame import estimate_vehicle_frame
from tanitad.data.trajrecon.trajectory import estimate_trajectory
from tanitad.data.trajrecon.validate import holdout_validation
from tanitad.data.trajrecon.contract import session_poses
L,W=2.1,-0.35
s=load_session(S+'sens/0808'); vf=estimate_vehicle_frame(s)
cfg=dict(lever_long=L,lever_lat=W) if which=='new' else None
tr=estimate_trajectory(s,vf,cfg=cfg); a=NS(t_past=3.,t_future=5.,dt_out=.1,standstill_speed=.15,t_future_standstill=1.,mount_longitudinal=L,lateral_offset=W)
T=np.arange(tr.t[0]+3.1,tr.t[-1]-5.1,.1); E=[PL._ego_at(tr,t,a) for t in T]
np.savez(S+f'tan0808/{which}.npz',T=T,x=[e['x'] for e in E],y=[e['y'] for e in E],yaw=[e['yaw'] for e in E],v=[e['speed_ref'] for e in E],t=E[0]['t'],poses=session_poses(tr,T))
print(which,'accel tier',tr.meta['accel_tier']); print({k:v for k,v in holdout_validation(s,vf,k=5,cfg=cfg,enu=tr.enu).items() if k!='folds'})
