P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)
rep('''assert "BS4_s" in bs[bs.index("--tag") + 1] or "I10BS_" in bs[bs.index("--tag") + 1]''', '''assert "I10BS4_" in bs[bs.index("--tag") + 1]''')
rep('''startswith(HERE + "/out/t1/I10BS_")''', '''startswith(HERE + "/out/t1/I10BS4_")''')
rep('"term_logged": True, "total_minus_total_without": 0.9,', '"term_logged": True, "total_minus_total_without": 3.6,')
rep('''    cell = {"D": 0.3, "interval": [0.1, 0.5], "per_seed": [0.2, 0.4], "F": 0.05, "verdict": verdict}
    return {"aged_engine": {"pairs": {f"aged:{p}": {"families": {}} for p in pair_names}, "fresh_strategic_families": {f"fresh:{p}": "WORSE" for p in pair_names},''', '''    cell = {"D": 0.3, "interval": [0.1, 0.5], "per_seed": [0.2, 0.4], "F": 0.05, "verdict": verdict}
    return {"aged_engine": {"pairs": {f"aged:{p}": {"families": {}} for p in pair_names}, "fresh_strategic_families": {f"fresh:{p}": verdict for p in pair_names},''')
rep("abs(st[\"mean_dv_hat\"] - 0.3125) <= 1e-15", "abs(st[\"mean_dv_hat\"] - 0.4375) <= 1e-15")
rep('''    open(p, "w").write("old attempt: memory guard refused to start\\n")''', '''    open(p, "wb").write(b"old attempt: memory guard refused to start\\n")''')
rep('''    open(p, "a").write("new attempt: rc 1 boom\\n")''', '''    open(p, "ab").write(b"new attempt: rc 1 boom\\n")''')
rep('''t == "new attempt: rc 1 boom\\n" and''', '''t == "new attempt: rc 1 boom\\n" and''')
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
