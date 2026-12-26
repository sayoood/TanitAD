"""Which frame does the old index seek return, against a straight decode? 2026-08-08 recording."""
import sys,glob,cv2,numpy as np; sys.path.insert(0,'REPO/stack')
from tanitad.data.trajrecon.timesync import probe_video
from tanitad.data.trajrecon.frames import FrameSource
p=glob.glob('WORK/vid0808/Camera/*.mp4')[0]; v=probe_video(p); N=len(v.pts); d=np.diff(v.pts)
print('frames',N,'interval ms min %.1f med %.1f max %.1f; longer than 1.2x median: %d'%(d.min()*1e3,np.median(d)*1e3,d.max()*1e3,(d>1.2*np.median(d)).sum()))
sm=lambda im:cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(160,90)).astype(np.float32)
c=cv2.VideoCapture(p); ref=[]
while True:
    ok,im=c.read()
    if not ok: break
    ref.append(sm(im))
ref=np.array(ref); print('decoded',len(ref)); who=lambda im,i:int(np.argmin([np.abs(ref[k]-im).mean() if 0<=k<len(ref) else 9e9 for k in range(i-40,i+41)]))+i-40
idx=np.linspace(60,min(N,len(ref))-60,40).astype(int); o=[];n=[]
for i in idx:
    c.set(cv2.CAP_PROP_POS_FRAMES,int(i)); o.append(who(sm(c.read()[1]),i)-i)
with FrameSource(v) as s:
    for i in idx: n.append(who(sm(s.get(int(i))),i)-i)
print('old seek: wrong %d of 40, offsets'%np.count_nonzero(o),sorted(set(o))); print('new seek: wrong %d of 40'%np.count_nonzero(n),sorted(set(n)))
