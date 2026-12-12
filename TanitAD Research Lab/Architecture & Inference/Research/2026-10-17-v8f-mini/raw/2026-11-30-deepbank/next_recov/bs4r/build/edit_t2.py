P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
rep("assert list(H.smooth_l1([0.0, 0.5, -0.5, 1.0, 2.0, -3.0])) == [0.0, 0.125, 0.125, 0.5, 1.5, 2.5]", "assert list(H.smooth_l1([0.0, 0.5, -0.5, 1.0, 1.5, 2.0, -3.0])) == [0.0, 0.125, 0.125, 0.5, 1.0, 1.5, 2.5]")
rep("    assert H.skill_of(np.zeros_like(y), y) == 0.0 and H.skill_of(y, y) == 1.0\n", "    assert H.skill_of(np.zeros_like(y), y) == 0.0 and H.skill_of(y, y) == 1.0\n    assert H.controls_of(np.zeros(5))[\"pass\"] is False                                  # a zero target has no skill to read: the controls cannot pass on it\n")
rep('''    assert "if BS_ON:" in src''', '''    assert "if BS_ON:" in src''') if False else None
rep('''    assert 'C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1") + (("BS_s0", "BS_s1") if BS_ON else ())' in src''', '''    assert 'C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1") + (("BS_s0", "BS_s1") if BS_ON else ())' in src
    assert 'BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)' in src''')
rep('''    assert "never blocks" in src[src.index("headfit_{arm}"):src.index("headfit_{arm}") + 900]''', '''    assert "never blocks" in src[src.index("headfit_{arm}"):src.index("headfit_{arm}") + 900]
    assert '[PY, "-I", HERE + "/headfit.py", arm]' in src and '[PY, "-I", HERE + "/bs4_read.py", "--bs-check-only"]' in src
    assert 't = log_since(HERE + f"/blind_{nm}_s{k}.log", off)' in src and "            t = log_since(lf, off)" in src''')
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
