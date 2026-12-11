import sys, hashlib, json, os, glob, zipfile
sys.path.insert(0,'E:/Projects/TanitAD/stack'); os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from tanitad.data import alpamayo_records as AR
def sha12(c): return hashlib.sha256(c.encode()).hexdigest()[:12]
R='C:/Users/Admin/tanitad-data/physicalai/'
tr=set(map(str,np.load('E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz')['clip__sha12']))
ev=set(map(str,np.load('E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz')['clip__sha12']))
held=tr|ev
flat={os.path.basename(p)[:-8] for p in glob.glob(R+'labels/egomotion_alpamayo/*.parquet')}
zc=set()
for z in glob.glob(R+'labels/egomotion/*.zip'):
    zc|={n.split('.')[0] for n in zipfile.ZipFile(z).namelist() if n.endswith('.parquet')}
ego=flat|zc
cam={os.path.basename(p)[:-4] for p in glob.glob(R+'camera/camera_front_wide_120fov/*.mp4')}
r0={os.path.basename(p).split('.')[0] for p in glob.glob(R+'r0/camera_front_wide/*.mp4')}
cot=set(AR.available())
out=lambda s:{c for c in s if sha12(c) not in held}
pix=cam|r0
pe=out(pix)&ego
ci=pd.read_parquet(R+'clip_index.parquet')
mix=ci.loc[[c for c in pe if c in ci.index],'split'].value_counts().to_dict()
res={"membership":"sha256(clip_id)[:12], the v9 release digest; no clip ids in this file",
 "train4572":len(tr),"eval139":len(ev),
 "egomotion_flat":len(flat),"egomotion_flat_outside":len(out(flat)),"egomotion_zip":len(zc),"egomotion_union":len(ego),"egomotion_outside":len(out(ego)),
 "cot_records":len(cot),"cot_outside":len(out(cot)),"cot_outside_with_ego":len(out(cot)&ego),
 "camera_front_wide_mp4":len(cam),"camera_outside":len(out(cam)),"r0_front_wide_mp4":len(r0),"r0_outside":len(out(r0)),
 "pixel_and_ego_outside":len(pe),"pixel_ego_outside_with_cot":len(pe&cot),"pixel_ego_outside_split_mix":{k:int(v) for k,v in mix.items()},
 "ego_only_outside_no_pixels":len(out(ego)-pix),
 "ego_only_outside_split_mix":{k:int(v) for k,v in ci.loc[[c for c in out(ego)-pix if c in ci.index],'split'].value_counts().items()},
 "front_wide_bytes_local":61661055887,"front_wide_clips_local":4719,"front_wide_mb_per_clip_estimate":round(61661055887/4719/1e6,2),
 "download_needed_for_current_set":False,
 "pixel_ego_outside_list_sha256":hashlib.sha256("\n".join(sorted(sha12(c) for c in pe)).encode()).hexdigest()}
P="C:/Users/Admin/p9v2_work/repo/TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/p9_exit/exit_v2_eval_set_census.json"
json.dump(res,open(P,'w'),indent=1); print(json.dumps(res,indent=1))
json.dump({"ids":sorted(pe),"cot_ids":sorted(pe&cot)},open('_evalB_ids_LOCAL_ONLY.json','w'))
