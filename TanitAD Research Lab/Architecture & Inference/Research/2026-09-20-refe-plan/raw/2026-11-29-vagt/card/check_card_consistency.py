"""Consistency check: every --vagt-* flag named in PREREG_VAGT_TRK.md exists in vagt_train.py's argparse with the
status the card's section-13 table states, and every refe_vagt_* profile name exists in vagt_gate.py or the gate diff.
Read-only; prints file:line evidence."""
import re
import sys

CARD = "E:/Projects/TanitAD-artifacts/vagt/card/PREREG_VAGT_TRK.md"
TRAIN = "E:/Projects/TanitAD-artifacts/vagt/build/vagt_train.py"
GATE = "E:/Projects/TanitAD-artifacts/vagt/build/vagt_gate.py"
DIFF = "E:/Projects/TanitAD-artifacts/vagt/build/patches/launch_gate_vagt.diff"

card = open(CARD, encoding="utf-8").read()
tl = open(TRAIN, encoding="utf-8").read().splitlines()

# 1. argparse, statically
ap = {}
for i, ln in enumerate(tl, 1):
    m = re.search(r'a\(f?"(--vagt-[a-z0-9{}-]+)"', ln)
    if not m:
        continue
    name = m.group(1)
    if "required=True" in ln:
        st = "required"
    elif 'action="store_true"' in ln:
        st = "store_true"
    else:
        d = re.search(r"default=([^,)]+)", ln)
        st = "default " + (d.group(1) if d else "<none>")
    if "{k}" in name:
        loop = tl[i - 2]
        ks = re.findall(r'\("([a-z]+)", "', loop)
        for k in ks:
            ap[name.replace("{k}", k)] = (st, i)
    else:
        ap[name] = (st, i)
print(f"argparse flags parsed: {len(ap)}")

# 2. every flag named anywhere in the card exists
named = sorted(set(re.findall(r"--vagt-[a-z0-9]+(?:-[a-z0-9]+)*", card)))
named = [f for f in named if f != "--vagt-w"]          # "--vagt-w-*" written as a family
bad = [f for f in named if f not in ap]
print(f"flags named in card: {len(named)}; missing from argparse: {bad}")

# 3. the section-13 table's argparse column vs the source
fails = []
rows = re.findall(r"^\| (`--vagt-[^|]+)\| ([^|]+)\|", card, flags=re.M)
checked = 0
for cell, status in rows:
    flags = re.findall(r"`(--vagt-[a-z0-9-]+)`", cell)
    status = status.strip()
    for f in flags:
        if f not in ap:
            fails.append(f"{f}: in table, not in argparse"); continue
        src, line = ap[f]
        checked += 1
        if status == "required":
            ok = src == "required"
        elif status.startswith("default "):
            norm = lambda x: x.strip().strip("`").strip("\"'")
            ok = src.startswith("default") and norm(src.split(" ", 1)[1]) == norm(status.split(" ", 1)[1])
        elif status.startswith("defaults (gate only)"):
            ok = src != "required"
        else:
            ok = False
        print(f"  {f:30s} card={status:22s} source={src:22s} vagt_train.py:{line}  {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fails.append(f"{f}: card {status!r} vs source {src!r} (vagt_train.py:{line})")
untabled = sorted(set(ap) - {f for c, _ in rows for f in re.findall(r"`(--vagt-[a-z0-9-]+)`", c)})
print(f"table rows checked: {checked}; argparse flags absent from the table: {untabled}")

# 4. profile names
gate = open(GATE, encoding="utf-8").read().splitlines()
diff = open(DIFF, encoding="utf-8").read()
arms_line = next((i for i, ln in enumerate(gate, 1) if ln.startswith("ARMS = ")), None)
arms = set(re.findall(r'"(refe_vagt_[a-z0-9_]+)"', gate[arms_line - 1])) if arms_line else set()
profs = sorted(set(re.findall(r"refe_vagt_[a-z0-9_]+", card)))
for p in profs:
    where = [f"vagt_gate.py:{arms_line} ARMS"] if p in arms else []
    if re.search(rf"{p}\b", diff) or (p.startswith("refe_vagt_f8_") and "_f8_" + p.split("_f8_")[1] in diff):
        where.append("launch_gate_vagt.diff")
    print(f"  profile {p:22s} -> {where if where else 'NOT FOUND'}")
    if not where:
        fails.append(f"profile {p} not found")
print("RESULT:", "PASS" if not (bad or fails) else "FAIL", fails + bad)
sys.exit(0 if not (bad or fails) else 1)
