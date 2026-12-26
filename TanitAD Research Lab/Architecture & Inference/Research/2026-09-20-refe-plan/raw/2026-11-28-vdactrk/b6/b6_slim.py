import os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import b6_lib as B, time
B.denv(); B.pk_paths()
t0=time.time()
for lg in B.read_hc40():
    B.load_slim(lg,B.META_HC40); print('slim',lg,round(time.time()-t0),flush=True)
print('SLIM_DONE')
