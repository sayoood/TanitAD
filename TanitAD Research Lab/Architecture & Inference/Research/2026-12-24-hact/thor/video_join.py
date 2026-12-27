"""join.py N OUT.mp4 SMALL.mp4: the parts one after the other without encoding again, and a 1280 x 720 copy"""
import sys, av
from fractions import Fraction
N, out, small = int(sys.argv[1]), sys.argv[2], sys.argv[3]; P = "/home/nvidia/hact/video/parts/%03d.mp4"
import os, vid
S = vid.timeline(); n = [round(d * 30) for _, d, _ in S]; b = [sum(n[:i]) for i in range(len(n))]; H = [(b[i], S[i][2]) for i in range(len(S)) if S[i][2]]; END = sum(n)
CH = [{"id": i, "start": a, "end": H[i + 1][0] if i + 1 < len(H) else END, "time_base": Fraction(1, 30), "metadata": {"title": t}} for i, (a, t) in enumerate(H)]
with av.open(out, "w", options={"movflags": "+faststart"}) as f:
    f.set_chapters(CH)
    v = None; at = 0
    for i in range(N):
        with av.open(P % i) as g:
            s = g.streams.video[0]
            if v is None: v = f.add_stream_from_template(s)
            tb = Fraction(1, 30) / s.time_base; n = 0
            for p in g.demux(s):
                if p.dts is None: continue
                p.pts += int(at * tb); p.dts += int(at * tb); p.stream = v; f.mux(p); n += 1
            at += n
print("frames", at, "=", round(at / 30, 1), "s")
assert at == END
with av.open(out) as g, av.open(small, "w", options={"movflags": "+faststart"}) as f:
    f.set_chapters(CH)
    v = f.add_stream("libx264", rate=30, options={"crf": sys.argv[4] if len(sys.argv) > 4 else "25", "preset": "slow", "threads": "8"}); v.width, v.height, v.pix_fmt = 1280, 720, "yuv420p"; n = 0; v.codec_context.color_primaries = v.codec_context.color_trc = v.codec_context.colorspace = 1
    for x in g.decode(video=0):
        q = x.reformat(1280, 720, "yuv420p"); q.pts = n; q.time_base = Fraction(1, 30); n += 1
        for p in v.encode(q): f.mux(p)
    for p in v.encode(): f.mux(p)
print("small", n)
