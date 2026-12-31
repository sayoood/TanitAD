"""make_bundle.py -- stage-2 box-2 bundle: s2.tar (+ .md5) and s2.cmd (CRLF) under s2/ship. Run after build173_s2.py passed."""
import hashlib, os, shutil, sys, tarfile
sys.dont_write_bytecode = True
S2 = "F:/TanitAD-scratch/v8proof/wua/add173/s2"
WUA = "F:/TanitAD-scratch/v8proof/wua"
B = f"{S2}/ship/b"
if os.path.exists(B):
    shutil.rmtree(B)
shutil.copytree(f"{S2}/b", B)
shutil.copy(f"{S2}/s2_box2.py", f"{B}/code/s2_box2.py")
os.remove(f"{B}/code/mid173_box2.py")
os.makedirs(f"{B}/refs/add164/EVAL-FAR/a1", exist_ok=True)
shutil.copy(f"{WUA}/add164/results/EVAL-FAR/a1/RESULT_A1_s0.json", f"{B}/refs/add164/EVAL-FAR/a1/RESULT_A1_s0.json")
shutil.copy(f"{WUA}/add169/results/RESULT_ADD169.json", f"{B}/refs/RESULT_ADD169.json")
shutil.copy(f"{WUA}/add171/results/ARM_FAR-DEP-8x20.json", f"{B}/refs/add171/ARM_FAR-DEP-8x20.json")
shutil.copy(f"{S2}/out/S2_SEL.npz", f"{B}/work/S2_SEL.npz"); shutil.copy(f"{S2}/out/S2_SEL.json", f"{B}/work/S2_SEL.json")
tar = f"{S2}/ship/s2.tar"
with tarfile.open(tar, "w") as t:
    for d in ("code", "pyt", "refs", "work"):
        t.add(f"{B}/{d}", arcname=d)
h = hashlib.md5(open(tar, "rb").read()).hexdigest()
open(f"{tar}.md5", "w").write(h)
cmd = ["@echo off", "setlocal EnableDelayedExpansion", "call D:\\tanitad\\env.cmd", "cd /d D:\\tanitad\\add173s2",
       "%RUNSAFE% \"%PY%\" -I D:\\tanitad\\add173s2\\code\\s2_box2.py", "set RC=!ERRORLEVEL!", "echo ZZRC !RC!"]
open(f"{S2}/ship/s2.cmd", "wb").write(("\r\n".join(cmd) + "\r\n").encode())
print(h, os.path.getsize(tar))
