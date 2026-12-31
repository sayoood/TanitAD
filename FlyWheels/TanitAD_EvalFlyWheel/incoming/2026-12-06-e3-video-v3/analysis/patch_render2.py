p="C:/Users/Admin/e3video_work/v3/code/render_r9_video.py"
s=open(p,encoding="utf-8").read()
a='''                a_ = P(fp)[2]
                dd.rectangle([a_[0] - 300, a_[1] + 2, a_[0] + 4, a_[1] + 15], fill=(0, 0, 0, 170))
                txt(dd, (a_[0] - 296, a_[1] + 3), "edge of the held prediction (rotated by the turn since the snapshot)", F_XS, (255, 130, 130))'''
b='''                dd.rectangle([2, h - 48, 470, h - 35], fill=(0, 0, 0, 190))
                txt(dd, (6, h - 47), "red outline: edge of the held prediction (rotated by the turn since the snapshot)", F_XS, (255, 130, 130))'''
assert a in s; s=s.replace(a,b)
a='"crop x 0-44 m, y +-15 m, 10 px/m; same scale as GT" if kind == "pred" else "only per-frame GT; same crop and scale as pred"'
b='"crop x 0-44 m, y +-15 m, 10 px/m" if kind == "pred" else "only per-frame GT; same crop + scale"'
assert a in s; s=s.replace(a,b)
open(p,"w",encoding="utf-8",newline="\n").write(s)
