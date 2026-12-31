import sys, json; sys.path.insert(0,"F:/TanitAD-scratch/v8proof/visuals/src")
from vcommon import *
J = load_join()
A = load_dump(dump_dir("e1r/pull","H_RQ50K",0)); B = load_dump(dump_dir("e1r/pull","H_RQ50KE1",0))
assert A.keys()==B.keys(); print(len(A),"windows")
rows=[]
for key in sorted(A):
    wa, wb = A[key], B[key]
    assert np.array_equal(wa["g"],wb["g"])
    ma = window_metrics(J, wa, wa["ci"], key[1])
    if ma is None: continue
    mb = window_metrics(J, wb, wb["ci"], key[1])
    rows.append((key, ma, mb))
print("lead windows", len(rows))
U = [(r[1]["unsafe_m"], r[2]["unsafe_m"]) for r in rows if not r[1]["unsafe_l"]]
print("U base", np.mean([a for a,b in U]), "U E1", np.mean([b for a,b in U]), "n", len(U))
print("C base", np.mean([r[1]["contact_m"] for r in rows]), "E1", np.mean([r[2]["contact_m"] for r in rows]))
print("F base", np.mean([r[1]["fall"] for r in rows]), "E1", np.mean([r[2]["fall"] for r in rows]))
cand=[(r[2]["min_gm"]-r[1]["min_gm"], r[0]) for r in rows if r[1]["contact_m"] and not r[2]["contact_m"]]
cand.sort(key=lambda t:(-t[0], t[1][0], t[1][1]))
chosen=[]; eps=set()
for d,key in cand:
    if key[0] in eps: continue
    chosen.append(("best",key,d)); eps.add(key[0])
    if len(chosen)==3: break
worst=sorted([(r[2]["min_gm"]-r[1]["min_gm"], r[0]) for r in rows if r[0][0] not in eps], key=lambda t:(t[0],t[1][0],t[1][1]))[0]
chosen.append(("counter",worst[1],worst[0]))
print(len(cand),"candidates"); print(chosen)
json.dump([dict(kind=k,eid=key[0],ws=key[1],dmin=float(d)) for k,key,d in chosen], open("F:/TanitAD-scratch/v8proof/visuals/replay_selection.json","w"), indent=1)
