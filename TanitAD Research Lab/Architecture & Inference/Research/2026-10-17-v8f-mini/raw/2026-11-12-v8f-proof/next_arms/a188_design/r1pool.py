import json,glob,os
R="C:/Users/Admin"
F={}
for p in glob.glob(R+"/v8proof_reads*/anticopy/*/imag/RESULT_IMAG_s*.json"):
    a=p.replace("\\","/").split("/")[-3]; F.setdefault(a,p)
print(sorted(F))
cells=["L2|k5|speed","L2|k15|speed","L3|k5|speed","L3|k15|speed","L2|k15|lead_gap","L3|k15|lead_gap","L3|k15|ag1_pos"]
g=lambda a:json.load(open(F[a]))
pairs=[("RKHI_s0","CTL_s0"),("RKHI_s1","CTL_s1"),("A157_C0R1_s0","A157_C0R0_s0"),("A157_C0R1_s1","A157_C0R0_s1"),("CTLb_s0","CTL_s0"),("A157_C0R0b_s0","A157_C0R0_s0"),("A185B2_C0R0Bb_s0","A185B2_C0R0B_s0"),("RKLO_s0","CTL_s0"),("RKLO_s1","CTL_s1")]
for a,b in pairs:
    if a in F and b in F:
        x,y=g(a),g(b); print(a,"-",b,{c:(round(x["A3"][c]["skill"],3),round(y["A3"][c]["skill"],3),"D %+.3f"%(x["A3"][c]["skill"]-y["A3"][c]["skill"])) for c in cells if c in x["A3"]}, "A4sp",round(x["A4"]["L2|k5|lon|speed"]["slope"],3),round(y["A4"]["L2|k5|lon|speed"]["slope"],3))
    else: print("missing",a,a in F,b,b in F)
