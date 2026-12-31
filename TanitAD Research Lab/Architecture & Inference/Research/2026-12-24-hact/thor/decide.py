"""The cards' decisions, read off the tables and nothing else. decide.py s2 READ_S2.json -> the parent arm and whether a full run is allowed; decide.py s3 READ_S3.json ARM PARENT -> the full arm; decide.py s5 READ_S5.json -> the recipe of the full runs (PREREG_HACT2F); decide.py s6 READ_S6.json ARM -> the same for PREREG_HACT2G, and in how many layouts the full arms look at a scene."""
import json, sys
j = json.load(open(sys.argv[2])); L = lambda a, k="PDMS": j["level"][a][k][0]
def D(a, b, k="PDMS"):
    q = j["difference"]
    if f"{a} - {b}" in q: return tuple(q[f"{a} - {b}"][k])
    m, lo, hi = q[f"{b} - {a}"][k]; return -m, -hi, -lo                       # the table holds this pair the other way round
if sys.argv[1] == "s2":                                                       # PREREG_HACT2B: the better of Ma0 and Na0 goes on; bar 2 = at least +0.5 over PL, interval above 0
    p = "Ma0" if L("Ma0") >= L("Na0") else "Na0"; b1, b2 = D("Ma0", "Na0"), D(p, "PL")
    print("G" if p == "Ma0" else "H", p, "FULL" if b2[0] >= 0.5 and b2[1] > 0 else "NOFULL", "| imagined - control %+.2f [%+.2f, %+.2f] | better - PL %+.2f [%+.2f, %+.2f]" % (*b1, *b2))
elif sys.argv[1] == "s5":                                                     # PREREG_HACT2F: bar 1 Da0 - Ma0 at least +0.5, interval above 0; E instead if at least +0.2 over D and +0.5 over M, both intervals above 0; else M
    over = lambda q, w: q[0] >= w and q[1] > 0; d, e, m = D("Da0", "Ma0"), D("Ea0", "Da0"), D("Ea0", "Ma0"); r = "E" if over(e, 0.2) and over(m, 0.5) else "D" if over(d, 0.5) else "M"
    t, w = D("Da0", "Ma0", "TTC"), [k for k in ("NC", "DAC", "EP") if D("Da0", "Ma0", k)[2] < 0]; f = "%+.2f [%+.2f, %+.2f]"
    print(r, "| bar 1 Da0 - Ma0 PDMS", f % d, "MET" if over(d, 0.5) else "NOT MET", "| bar 2 TTC", f % t, "separated worse:", w or "none", "MET" if t[1] > 0 and not w else "NOT MET", "| Ea0 - Da0", f % e, "| Ea0 - Ma0", f % m)
elif sys.argv[1] == "s6":                                                     # PREREG_HACT2G: ARM - Ma0 at least +0.5, interval above 0; four layouts if at least +0.2 over the arm as it is, interval above 0
    a = sys.argv[3]; over = lambda q, w: q[0] >= w and q[1] > 0; d, v = D(a, "Ma0"), D(a + "v4", a); r = a[0] if over(d, 0.5) else "M"; f = "%+.2f [%+.2f, %+.2f]"
    print(r, "| VIEWS", "o,m,a,b" if r != "M" and over(v, 0.2) else "o", "|", a, "- Ma0 PDMS", f % d, "MET" if over(d, 0.5) else "NOT MET", "| TTC", f % D(a, "Ma0", "TTC"), "| separated worse:", [k for k in ("NC", "DAC", "TTC", "EP", "direction", "command") if D(a, "Ma0", k)[2] < 0] or "none", "| four layouts - one", f % v)
else:                                                                         # PREREG_HACT2C: TTC at least +0.5, interval above 0; PDMS not below 0; NC and DAC not separated worse
    a, p = sys.argv[3:5]; t, s, n, d = (D(a, p, k) for k in ("TTC", "PDMS", "NC", "DAC")); ok1, ok2 = t[0] >= 0.5 and t[1] > 0, s[0] >= 0 and n[2] >= 0 and d[2] >= 0
    print((a if ok1 and ok2 else p)[0] + "f0", "| TTC %+.2f [%+.2f, %+.2f] %s | PDMS %+.2f [%+.2f, %+.2f] NC %+.2f [%+.2f, %+.2f] DAC %+.2f [%+.2f, %+.2f] %s" % (*t, "MET" if ok1 else "NOT MET", *s, *n, *d, "MET" if ok2 else "NOT MET"))
