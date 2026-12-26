"""fix_exists_test.py -- the refusal test asked that the REAL rollout folder does not exist, true only until the real rollouts ran; it now asks that the driver leaves the folder as it was (names and times)."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
i = s.index("def test_driver_refuses_to_roll_bs_without_both_arm_done_and_the_chain(tmp_path):")
j = s.index("\ndef test_driver_chain_state_and_awaited_paths", i)
b = s[i:j]
nl = "\r\n" if "\r\n" in b else "\n"
old = '    assert not os.path.exists(RL.T1 + "/I10BS4_RR50E1P30_s0")'
assert b.count(old) == 2
b = b.replace(old, "    assert real_rollouts() == before                                                                     # the driver touched no real rollout folder")
head = "def test_driver_refuses_to_roll_bs_without_both_arm_done_and_the_chain(tmp_path):" + nl
b = b.replace(head, head + nl.join(["    def real_rollouts():", "        return sorted((r, f, os.path.getmtime(os.path.join(r, f))) for r, _, fs in os.walk(RL.T1) for f in fs)", "    before = real_rollouts()", ""]))
s = s[:i] + b + s[j:]
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
