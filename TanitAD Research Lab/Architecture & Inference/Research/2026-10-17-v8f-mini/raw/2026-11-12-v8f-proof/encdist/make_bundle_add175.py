"""make_bundle_add175.py -- builds C:/Users/Admin/wua_work/add175/encdist.tar (+ .md5) for box 2: code/ (encdist tools + src + ADD173's unedited read/rows tools), work/ (S2_SEL, TRAIN_ROWS, manifest, ROWS_POOL).
Dev box, CPU. Run after encdist_clips.py has written out/TRAIN_ROWS.npz. Does not ship."""
import hashlib, os, shutil, sys, tarfile
sys.dont_write_bytecode = True
H = "F:/TanitAD-scratch/v8proof/encdist"; W = "F:/TanitAD-scratch/v8proof/wua"; OUT = "C:/Users/Admin/wua_work/add175"
B = f"{OUT}/bundle"
shutil.rmtree(B, ignore_errors=True)
os.makedirs(f"{B}/code/add173"); os.makedirs(f"{B}/work")
for f in os.listdir(H):
    if f.endswith(".py"):
        shutil.copy(f"{H}/{f}", f"{B}/code/{f}")
shutil.copytree(f"{H}/src", f"{B}/code/src")
for src in (f"{W}/wua_a1.py", f"{W}/wua_a1_perm.py", f"{W}/add169/probe169.py", f"{W}/add171/train171.py", f"{W}/add173/train173.py", f"{W}/add173/s2/s2_box2.py"):
    shutil.copy(src, f"{B}/code/add173/{os.path.basename(src)}")
shutil.copy(f"{H}/ref/S2_SEL.npz", f"{B}/work/S2_SEL.npz"); shutil.copy(f"{H}/out/TRAIN_ROWS.npz", f"{B}/work/TRAIN_ROWS.npz")
shutil.copy("C:/Users/Admin/wua_work/train/inputs/manifest.jsonl", f"{B}/work/manifest.jsonl"); shutil.copy(f"{W}/add173/s2/b/work/ROWS_POOL.npz", f"{B}/work/ROWS_POOL.npz")
tar = f"{OUT}/encdist.tar"
with tarfile.open(tar, "w") as t:
    for d in ("code", "work"):
        t.add(f"{B}/{d}", arcname=d)
h = hashlib.md5(open(tar, "rb").read()).hexdigest(); open(tar + ".md5", "w").write(h)
print(h, os.path.getsize(tar))
