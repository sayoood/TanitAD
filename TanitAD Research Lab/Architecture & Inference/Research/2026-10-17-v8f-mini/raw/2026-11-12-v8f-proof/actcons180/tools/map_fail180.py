import re, collections
L = open("F:/TanitAD-scratch/v8proof/actcons180/checks/suite_v8f_a180.log", encoding="utf-8", errors="replace").read().split("\n")
ids = [x.strip() for x in open("F:/TanitAD-scratch/v8proof/actcons180/checks/collect_v8f.txt") if "::" in x]
ch = ""
for l in L:
    m = re.match(r"^([.sFEx]+)( +\[ *\d+%\])?$", l.strip()) or re.match(r"^([.sFEx]+)Windows fatal", l)
    if m:
        ch += m.group(1)
    elif l.startswith("Windows fatal"):
        pass
print(len(ch), len(ids))
bad = [(i, ch[i]) for i in range(len(ch)) if ch[i] in "FE"]
c = collections.Counter(ids[i].split("::")[0] for i, _ in bad)
print(c)
open("F:/TanitAD-scratch/v8proof/actcons180/checks/failed_ids_a180.txt", "w").write("\n".join(ids[i] for i, _ in bad))
print("crash after index", len(ch), "next test:", ids[len(ch)] if len(ch) < len(ids) else None)
