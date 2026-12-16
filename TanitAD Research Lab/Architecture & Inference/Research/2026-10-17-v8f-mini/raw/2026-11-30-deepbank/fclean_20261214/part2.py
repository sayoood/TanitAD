import csv, collections, os
A = "C:/Users/Admin/deepbank/aside_chk/"
P = "F:/TanitAD-scratch/"
HOLD = ("aside_from_E/probe_scratch/trigger_probe_scratch/", "aside_from_E/v8f-dag-orc-oacc")
n = b = hn = hb = 0
top = collections.Counter()
with open(A + "PART_FINAL.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for s, p in csv.reader(open(A + "PART.csv", newline="", encoding="utf-8")):
        r = p[len(P):]
        if r.startswith(HOLD) or r.count("/") < 2:
            hn += 1; hb += int(s); continue
        w.writerow((s, p)); n += 1; b += int(s); top["/".join(r.split("/")[:2])] += int(s)
print("PART_FINAL", n, "files", b, "B; held back", hn, hb)
for k, v in top.most_common(): print(v, k)
