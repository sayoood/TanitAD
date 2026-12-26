import sys, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code")
import r9v_data as D9
from PIL import Image
b = D9.R9Bank(load_agents=False); fr,_ = b.frames(103)
tiles=[]
for i,(y0,y1,x0,x1) in [(28,(150,250,380,700)),(58,(120,220,300,700)),(73,(150,250,200,600)),(83,(150,250,200,600)),(93,(150,250,250,650)),(103,(150,250,200,700))]:
    c=Image.fromarray(fr[i][y0:y1,x0:x1]); c=c.resize((c.width*2,c.height*2),Image.LANCZOS); tiles.append((i,c))
W=Image.new("RGB",(1280,200*6))
for k,(i,c) in enumerate(tiles): W.paste(c.crop((0,0,1280,200)),(0,k*200))
W.save("stills/ep103_light_zoom.png")
