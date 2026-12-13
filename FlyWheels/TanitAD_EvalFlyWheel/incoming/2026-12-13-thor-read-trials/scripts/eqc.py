import numpy as np, sys
W = "F:/TanitAD-scratch/bevtrial/"; a, b = (np.load(W + x) for x in sys.argv[1:3])
for k in a.files: print(k[:20], f"{np.abs(a[k] - b[k]).max():.2e} m")
