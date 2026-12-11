import json, subprocess, sys, hashlib, os
MIR="C:/Users/Admin/tanitad-push"; TIP=subprocess.check_output(["git","-C",MIR,"rev-parse","origin/agent/arch-inf-20260803"]).decode().strip()
PK="TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"; ST="E:/Projects/TanitAD-artifacts/level3/landprep/stage"
mod=["launch_gate.py","test_div_gate.py","test_dose_gate.py","test_field_p7_profile.py","test_rep_gate.py","test_s1zsm_gate.py","test_safehead_ds.py","test_scorer1p6_gate.py","test_scorerft_profile.py","test_vdac_gate.py"]
new=["l3_train.py","l3_gate.py","test_l3.py","test_l3_gate.py","test_l3_resume.py","tiny3.py"]
items=[]
for f in mod+new:
    rp=f"{PK}/refe/{f}"; r=subprocess.run(["git","-C",MIR,"rev-parse",f"{TIP}:{rp}"],capture_output=True,text=True)
    base=r.stdout.strip() if r.returncode==0 else "absent"
    assert (f in mod)==(base!="absent"), (f,base)
    assert len(rp)<=200, (rp,len(rp))
    items.append([rp, f"{ST}/{f}", "raw", f"base={base}"])
json.dump({"tip":TIP,"items":items}, open("items_plan.json","w"), indent=1)
print(TIP, len(items), max(len(i[0]) for i in items))
