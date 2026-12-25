"""The cards' decisions, read off the tables and nothing else. decide.py s2 READ_S2.json -> the parent arm and whether a full run is allowed; decide.py s3 READ_S3.json ARM PARENT -> the full arm."""
import json, sys
j = json.load(open(sys.argv[2])); L = lambda a, k="PDMS": j["level"][a][k][0]
def D(a, b, k="PDMS"):
    q = j["difference"]
    if f"{a} - {b}" in q: return tuple(q[f"{a} - {b}"][k])
    m, lo, hi = q[f"{b} - {a}"][k]; return -m, -hi, -lo                       # the table holds this pair the other way round
if sys.argv[1] == "s2":                                                       # PREREG_HACT2B: the better of Ma0 and Na0 goes on; bar 2 = at least +0.5 over PL, interval above 0
    p = "Ma0" if L("Ma0") >= L("Na0") else "Na0"; b1, b2 = D("Ma0", "Na0"), D(p, "PL")
    print("G" if p == "Ma0" else "H", p, "FULL" if b2[0] >= 0.5 and b2[1] > 0 else "NOFULL", "| imagined - control %+.2f [%+.2f, %+.2f] | better - PL %+.2f [%+.2f, %+.2f]" % (*b1, *b2))
else:                                                                         # PREREG_HACT2C: TTC at least +0.5, interval above 0; PDMS not below 0; NC and DAC not separated worse
    a, p = sys.argv[3:5]; t, s, n, d = (D(a, p, k) for k in ("TTC", "PDMS", "NC", "DAC")); ok1, ok2 = t[0] >= 0.5 and t[1] > 0, s[0] >= 0 and n[2] >= 0 and d[2] >= 0
    print((a if ok1 and ok2 else p)[0] + "f0", "| TTC %+.2f [%+.2f, %+.2f] %s | PDMS %+.2f [%+.2f, %+.2f] NC %+.2f [%+.2f, %+.2f] DAC %+.2f [%+.2f, %+.2f] %s" % (*t, "MET" if ok1 else "NOT MET", *s, *n, *d, "MET" if ok2 else "NOT MET"))
