"""edit_kit13i.py (MM) -- cleanup()'s literal-prefix guard still read R + "/bs_" while this kit's temp folders are named bs4_*: the chain trained both arms and then stopped in cleanup (2026-12-13T09:52:12Z)."""
K = "F:/TanitAD-scratch/rollhist/deepbank/kit13/"


def sub(p, a, b):
    s = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in s else "\n"
    a, b = a.replace("\n", nl), b.replace("\n", nl)
    assert s.count(a) == 1, (p, s.count(a))
    open(p, "w", encoding="utf-8", newline="").write(s.replace(a, b))


sub(K + "run_bs_chain.py", 'assert p.startswith(R + "/bs_"), p', 'assert p.startswith(R + "/bs4_"), p')
sub(K + "test_bs_gate.py", "def test_mm13_lever_w_value_is_its_own_check():", '''def test_mm13_cleanup_guard_accepts_every_own_temp_path_and_nothing_else():
    import re
    src = open(os.path.dirname(os.path.abspath(CHECKER_PATH)).replace("\\\\", "/") + "/run_bs_chain.py", encoding="utf-8").read() if os.path.isfile(os.path.dirname(os.path.abspath(CHECKER_PATH)) + "/run_bs_chain.py") \\
        else open("F:/TanitAD-scratch/rollhist/deepbank/kit13/run_bs_chain.py", encoding="utf-8").read()
    pre = re.findall(r'assert p\\.startswith\\(R \\+ "(/[a-z0-9_]+)"\\), p', src)
    own = re.findall(r'R \\+ "(/[a-z0-9_]+)"', re.search(r"^OWN_TEMP = \\((.*?)\\)", src, re.M | re.S).group(1))
    assert len(pre) == 1 and len(own) >= 7, (pre, own)
    assert all(o.startswith(pre[0]) for o in own), "the cleanup guard refuses the chain's own temp folders: " + repr((pre, own))
    assert not any(x.startswith(pre[0]) for x in ("/bs_test_bt", "/done_bs4", "/lever3")), pre


def test_mm13_lever_w_value_is_its_own_check():''')
print("ok")
