import sys, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code")
import r9v_data as D9
from PIL import Image, ImageDraw
b = D9.R9Bank(load_agents=False)
fr, poses = b.frames(103)
print(fr.shape, poses[:3])
idx = [8,28,43,58,73,83,93,103,113,123,138,173]
tiles=[]
for i in idx:
    im = Image.fromarray(fr[min(i,len(fr)-1)]).resize((512,208))
    d=ImageDraw.Draw(im); d.rectangle((0,0,140,16),fill=(0,0,0)); d.text((3,2),f"raw{i} t={i/10:.1f}s v={poses[i,3]:.1f}",fill=(255,255,0)); tiles.append(im)
W=Image.new("RGB",(1024,208*6))
for k,t in enumerate(tiles): W.paste(t,((k%2)*512,(k//2)*208))
W.save("C:/Users/Admin/e3video_work/v2/stills/ep103_tl_contact.png")
# crops of the upper-centre (where signals sit) at full res for key frames
for i in (28,73,103,138):
    Image.fromarray(fr[i][:260,200:824]).save(f"C:/Users/Admin/e3video_work/v2/stills/ep103_raw{i}_top.png")
