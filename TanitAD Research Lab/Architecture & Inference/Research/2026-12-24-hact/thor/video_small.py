"""small.py part I CRF | small.py join OUT: the film at 1280 x 720 in parts side by side, small enough to send"""
import sys, av
from fractions import Fraction
P = "/home/nvidia/hact/video/"
if sys.argv[1] == "part":
    i = int(sys.argv[2])
    with av.open(P + "parts/%03d.mp4" % i) as g, av.open(P + "small/%03d.mp4" % i, "w") as f:
        v = f.add_stream("libx264", rate=30, options={"crf": sys.argv[3], "preset": "slow", "threads": "2", "tune": "animation"}); v.width, v.height, v.pix_fmt = 1280, 720, "yuv420p"; v.codec_context.color_primaries = v.codec_context.color_trc = v.codec_context.colorspace = 1; n = 0
        for x in g.decode(video=0):
            q = x.reformat(1280, 720, "yuv420p"); q.pts = n; q.time_base = Fraction(1, 30); n += 1
            for p in v.encode(q): f.mux(p)
        for p in v.encode(): f.mux(p)
else:
    s = open(P + "join.py").read().split("with av.open(out) as g")[0].replace("video/parts/%03d", "video/small/%03d"); sys.argv = ["join.py", "48", sys.argv[2], ""]; exec(s)
