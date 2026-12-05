import numpy as np,glob,sys
fs=sorted(glob.glob('F:/safehead_cache/out/*.npz'));print(len(fs))
d=np.load(fs[0],allow_pickle=True)
for k in d.files: print(k,d[k].shape,d[k].dtype)
n=0;tot=0
for f in fs:
    z=np.load(f,allow_pickle=True);n+=len(z['pick'])
print('tokens',n)
