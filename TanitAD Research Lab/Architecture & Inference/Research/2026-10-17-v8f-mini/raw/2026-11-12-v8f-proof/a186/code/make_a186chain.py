"""make_a186chain.py -- derive b2_a186_chain.py (the four ADD186 runs on box 2) from the ADD185 box-2 chain b2_a185_chain.py (sha f674f12c, read from a185/b2port/code, not copied) by counted replacements.
Every replacement asserts its count. Usage: python -I make_a186chain.py   (writes b2_a186_chain.py next to this file). Kept verbatim from the parent: judge_selfcheck, check_pass_record, project / budget_ok, tree_state / binding_now, step, ledger,
GPU job, smoke / one_run bodies (with named edits), the busy-file lock."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.environ.get("A186_PARENT_CHAIN", "F:/TanitAD-scratch/v8proof/a185/b2port/code/b2_a185_chain.py")          # the installed ADD185 chain, read only (not copied into this folder)
raw = open(PARENT, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("f674f12c713b8fe5"), hashlib.sha256(raw).hexdigest()
t = raw.decode("utf-8")
assert "\r" not in t


def rep(a, b, n=1):
    global t
    c = t.count(a)
    assert c == n, (a[:90], c, n)
    t = t.replace(a, b)


def cut(a, b, new):
    """Replace the text from the first occurrence of a up to (not including) the first occurrence of b after it."""
    global t
    i0 = t.index(a)
    i1 = t.index(b, i0)
    t = t[:i0] + new + t[i1:]


def blk(name):
    return open(os.path.join(HERE, "blocks", name), encoding="utf-8").read()


cut('#!/usr/bin/env python3', 'import argparse', blk("00_doc.txt"))
cut('B2 = "D:/tanitad"', 'BASE_SHA = {', blk("01_consts.txt"))
cut('# PROBES_B2PORT.json:', '_SRC_SHA_P = SRC_ARGV', blk("02_probes.txt"))
rep('SEEDS = {"C0R0B_s0": 0, "V2DB_s0": 0, "C0R0Bb_s0": 100, "V2DBb_s0": 100, "V2TB_s0": 0}\n', 'SEEDS = {"V2E_s0": 0, "V2Eb_s0": 100, "V2F_s0": 0, "V2Fb_s0": 100}\n')
cut('# (name, arm, base, seed, c1, r1, level, source argv key)', 'STEPS = 3000', blk("03_runs.txt"))
rep('SMOKE_RUN = "V2DB_s0"\n', 'SMOKE_RUN = "V2E_s0"\n')
cut('PATH_MAP = [', 'def token_diff(a, b):', blk("04_render_arm.txt"))
rep('        f = f"{ROOT}/{rel}"\n', '        f = f"{P185}/{rel}"\n')
rep('# ------------------------------------------------------------------ runtime\n', blk("05_add185.txt") + '# ------------------------------------------------------------------ runtime\n')
rep('ZZ A185B2 CHAIN STOP ZZ', 'ZZ A186 CHAIN STOP ZZ')
cut('def render():', 'def cache_check', blk("06_render.txt"))
cut('def w_equal_bad(w_a, w_b):', 'def sc_run(r):', blk("07_wproblems.txt"))
rep('b2 ADD185 port: {msg}', 'b2 ADD186: {msg}')
rep('ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_vo' + 'id_p(int(p._handle)), ctypes.c_size_t(0xFF))', 'ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.wintypes.HANDLE(int(p._handle)), ctypes.c_size_t(0xFF))')
rep('            import ctypes\n', '            import ctypes\n            import ctypes.wintypes\n')
rep('"basis": "every run priced at the V2DB smoke pace until a run of its class has completed"', '"basis": "every run priced at the V2E smoke pace until a run of its class has completed"')
rep("probe sha256 in the selfcheck differs from the card's PROBES_ADD185.json", "probe sha256 in the selfcheck differs from the card's PROBES_A186.json")
rep("# ADD185: the vector form was BUILT and ran", "# ADD185 / ADD186: the vector form was BUILT and ran")
cut('def main():', 'if __name__ == "__main__":', blk("10_main.txt"))
i0 = t.index('if __name__ == "__main__":')
t = t[:i0] + blk("11_entry.txt")
open(os.path.join(HERE, "b2_a186_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("written", hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()), "lines")
