"""plumbing inputs for xtac_read on 4 real clips: score rows copied from a banked scorer CSV of ANOTHER read and shifted per arm. NEVER a reading."""
import csv, json, os, shutil
W = "F:/TanitAD-scratch/bevtrial/xt/"; SRC = "E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/nt/x2x3/sample/scores/r8sel_a1wrongtoken_R8_LEGAL/r8sel_a1wrongtoken_R8_LEGAL"
T4 = json.load(open(W + "o/t4.json"))["tokens"]; rows = list(csv.reader(open(SRC + ".csv"))); C = json.load(open(SRC + ".counts.json"))
body = [r for r in rows[1:] if r[1] in T4]; assert len(body) == 4
M = {"OWN": "own", "K-CUT": "kcut", "K-CUT_D1": "kcutd1", "K-SHUF": "kshuf4", "O-SHARP": "osharp", "O-HYP": "ohyp", "O-GOAL2": "ogoal2", "O-ALL": "oall", "SELF": "self"}
for a, d in M.items(): shutil.copytree(W + "o/roll_" + d, W + "rd/roll_" + a, dirs_exist_ok=True)
for i, a in enumerate(["OWN", "K-CUT", "K-SHUF", "O-SHARP", "O-HYP", "O-GOAL2", "O-ALL", "OWNREP"]):
    for s, arm in enumerate(("R8_LEGAL", "R8_LEGAL_s1")):
        l = f"r8sel_xt{a.replace('-', '')}_{arm}"; p = W + f"rd/scores/{l}"; os.makedirs(p, exist_ok=True); k = 0 if a == "OWNREP" else i
        b = [[r[0], r[1], r[2], *r[3:5], str(max(0.0, float(r[5]) - 0.01 * k - 0.003 * s * j)), *r[6:9], str(max(0.0, float(r[9]) - 0.004 * k - 0.001 * s * j))] for j, r in enumerate(body)]
        avg = ["4", "average", "True"] + [str(sum(float(r[c]) for r in b) / 4) for c in range(3, 10)]
        csv.writer(open(f"{p}/{l}.csv", "w", newline="")).writerows([rows[0], *b, avg]); json.dump({**C, "label": l}, open(f"{p}/{l}.counts.json", "w"))
print("made")
