"""tab188.py -- A3/A4 cells per arm, from the banked RESULT_IMAG files (T0). Read only."""
import json,glob,os,sys
R="C:/Users/Admin/v8proof_reads_a"
G=[p for c in ("157","179","180","181","182","184","185b2","186","187") for p in sorted(glob.glob(f"{R}{c}/anticopy/*/imag/RESULT_IMAG_s*.json"))]
out={}
for p in G:
    arm=p.replace("\\","/").split("/")[-3]; card=p.replace("\\","/").split("/")[3][14:]
    d=json.load(open(p)); out[f"{card}:{arm}"]={"path":p.replace("\\","/"),"A3":d["A3"],"A4":d["A4"]}
json.dump(out,open(os.path.dirname(os.path.abspath(__file__))+"/TAB188.json","w"),indent=0)
for var in ("speed","lead_gap","lead_closing"):
    print("==A3 skill",var); 
    cs=[f"L{l}|k{k}|{var}" for l,k in ((1,5),(1,10),(2,5),(2,15),(3,5),(3,15))]
    print(" "*28,*[f"{c[:6]:>9}" for c in cs])
    for a,v in out.items(): print(f"{a:28}",*[f"{v['A3'][c].get('skill',float('nan')):9.3f}" for c in cs])
print("==A3 L2k15 speed components"); 
for a,v in out.items():
    c=v["A3"]["L2|k15|speed"]; b=v["A3"]["L2|k5|speed"]; print(f"{a:28} k15 imag {c['mse_imag']:.2f} copy {c['mse_copy']:.2f} orc {c['mse_oracle']:.2f} d {c['copy_minus_imag']:.2f} {[round(x,2) for x in c['ci']]} | k5 {b['mse_imag']:.2f} {b['mse_copy']:.2f} {b['mse_oracle']:.2f} {[round(x,2) for x in b['ci']]}")
print("==A4")
cs=[f"L{l}|k{k}|lon|{v}" for v in ("lead_gap","speed") for l,k in ((1,10),(2,5),(3,3))]
print(" "*28,*[f"{c:>18}" for c in cs])
for a,v in out.items(): print(f"{a:28}",*[f"{v['A4'][c].get('slope',float('nan')):18.3f}" for c in cs], v['A4']["L2|k5|lon|speed"]["ci"])
