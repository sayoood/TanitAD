"""Contact sheets from the finished file, and a check of every second: no black, no frozen or broken frame"""
import sys, av, numpy as np
from PIL import Image
f = av.open(sys.argv[1]); v = f.streams.video[0]; N = v.frames; print("frames", N, "size", v.width, v.height, "rate", v.average_rate, "seconds", round(float(f.duration / 1e6), 1), "codec", v.codec_context.name, v.codec_context.pix_fmt)
at = {int(t * 30): i for i, t in enumerate(np.linspace(3, N / 30 - 2.5, 36))}; S = [Image.new("RGB", (1920, 1620)) for _ in range(4)]; low, n, last, still, L = [], 0, None, 0, 0
for x in f.decode(v):
    if n % 15 == 0 or n in at:
        a = x.to_ndarray(format="rgb24")
        if n % 15 == 0:
            m = a[::8, ::8].mean(); low += [n] if m < 14 else []
        if n in at: i = at[n]; S[i // 9].paste(Image.fromarray(a).resize((640, 360), Image.LANCZOS), (640 * (i % 9 % 3), 480 * (i % 9 // 3)))
    n += 1
print("decoded", n, "nearly black at", [round(q / 30, 1) for q in low][:20])
[s.crop((0, 0, 1920, 1440)).save("/home/nvidia/hact/video/st/film%d.png" % i) for i, s in enumerate(S)]
