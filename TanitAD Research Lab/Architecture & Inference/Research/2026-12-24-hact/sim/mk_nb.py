import json,re
T=json.load(open('F:/TanitAD-scratch/hact/w7/tree.json')); L=[]
for e in T:
    m=re.search(r'synthetic_reaction_pdm_v1\.0-([01])/.*blobs_hist_(\d+)\.tar\.gz$',e['path'])
    if m and e['type']=='file': L.append([f"pdm{m[1]}_{int(m[2]):03d}",e['path'],e['lfs']['oid'],e['size']])
    m=re.search(r'synthetic_reaction_pdm_v1\.0-([01])/.*meta_datas\.tar\.gz$',e['path'])
    if m and e['type']=='file': L.append([f"pdm{m[1]}_meta",e['path'],e['lfs']['oid'],e['size']])
L.sort(); json.dump(L,open('F:/TanitAD-scratch/hact/w7/sim_list.json','w'),indent=0)
cut=open('F:/TanitAD-scratch/hact/w7/sim_cut.py',encoding='utf-8').read()
c1="""# 1. Your Google Drive: a window asks for permission. Choose the account with the 20 TB.
from google.colab import drive
drive.mount('/content/drive')
import os, shutil
OUT = '/content/drive/MyDrive/TanitAD_SimScale/front'; os.makedirs(OUT, exist_ok=True)
print('Drive total %.1f TB, free %.1f TB' % tuple(x / 1e12 for x in shutil.disk_usage('/content/drive/MyDrive')[::2]))"""
FROM=24  # all 122 archives are about 400 GB as front pictures; Thor has the ones before this already and comes up from here; the notebook comes down from the end, so that the two meet and nothing is fetched twice
P=[x for x in L if not x[0].endswith('meta')]; O=[x for x in P if x[0][3]=='0' and int(x[0][5:])>=FROM][::-1]+[x for x in P if x[0][3]=='1']
c3="LIST = "+json.dumps(O)
c4="""# 4. The copy: one archive after the other, the front pictures only. Safe to stop and run again: finished archives are skipped.
import subprocess, sys, time
W = '/content/w'; os.makedirs(W, exist_ok=True); bad = []; t0 = time.time(); new = 0
for name, path, sha, size in LIST:
    if os.path.exists(f'{OUT}/{name}.json') and os.path.exists(f'{OUT}/{name}.tar'): continue
    while shutil.disk_usage('/content').free < 20e9: print('waiting for Google Drive to catch up'); time.sleep(60)
    r = subprocess.run([sys.executable, '/content/sim_cut.py', 'https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/main/' + path, sha, str(size), W, name, '--jobs', '12'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else 'no answer', flush=True)
    if r.returncode: bad.append(name); continue
    shutil.copyfile(f'{W}/{name}.tar', f'{OUT}/{name}.tar.part'); assert os.path.getsize(f'{OUT}/{name}.tar.part') == os.path.getsize(f'{W}/{name}.tar')
    os.replace(f'{OUT}/{name}.tar.part', f'{OUT}/{name}.tar'); shutil.copyfile(f'{W}/{name}.json', f'{OUT}/{name}.json'); os.remove(f'{W}/{name}.tar'); new += 1
    print('   on Drive: %s, %d new, %.1f min each' % (name, new, (time.time() - t0) / 60 / new), flush=True)
drive.flush_and_unmount(); print('ZZSIM_ALL_DONE' if not bad else 'run this cell again for: ' + ' '.join(bad))"""
md="# SimScale front pictures to Google Drive\nCopies the first two parts of the public SimScale scenes from Hugging Face to `TanitAD_SimScale/front` on your Drive. Only the three front cameras are kept, about 350 GB in all. Nothing passes through your home line.\n\n**Runtime > Run all**, allow Drive access when asked, and leave the tab open. If it stops, run it again: it carries on where it stopped."
def cell(t,s):
    d={"cell_type":t,"metadata":{},"source":s.splitlines(True)}
    if t=="code": d.update(outputs=[],execution_count=None)
    return d
nb={"cells":[cell("markdown",md),cell("code",c1),cell("code","%%writefile /content/sim_cut.py\n"+cut),cell("code",c3),cell("code",c4)],"metadata":{"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":0}
json.dump(nb,open('F:/TanitAD-scratch/hact/w7/SimScale_to_Drive_v2.ipynb','w',encoding='utf-8'),indent=1)
for i,s in enumerate((c1,cut,c3,c4)): compile(s,f'cell{i}','exec')
r=O; print(len(r),'archives',round(sum(x[3] for x in r)/1e9),'GB; round 0',round(sum(x[3] for x in r if x[0][3]=='0')/1e9)); print([x for x in L if x[0].endswith('meta')]); print(r[0])
