D = "F:/TanitAD-scratch/rollhist/deepbank/"
def ed(p, pairs):
    s = open(p, encoding="utf-8", newline="").read()
    for a, b in pairs:
        assert s.count(a) >= 1, (p, a); s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline="").write(s)
ed(D + "kit13/test_bs_asup_probe.py", [("w=1.0", "w=4.0"), ('- 1.0 * probe["term"]', '- 4.0 * probe["term"]')])
ed(D + "mm_bs/prelaunch_bs4.py", [(' or "1455" in t:', ' or "WinError 1455" in t:')])
