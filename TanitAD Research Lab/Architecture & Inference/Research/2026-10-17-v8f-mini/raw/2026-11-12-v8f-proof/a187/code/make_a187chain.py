"""make_a187chain.py -- derive b2_a187_chain.py (the two ADD187 runs on box 2) from the ADD186 box-2 chain b2_a186_chain.py (sha e58b3726, read from a186/code, not copied) by counted replacements.
Every replacement asserts its count. Usage: python -I make_a187chain.py   (writes b2_a187_chain.py next to this file). Kept verbatim from the parent: judge_selfcheck, check_pass_record, project / budget_ok, tree_state / binding_now, step, ledger,
GPU job, smoke / one_run bodies (with named edits), the busy-file lock, cache_check."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.environ.get("A187_PARENT_CHAIN", "F:/TanitAD-scratch/v8proof/a186/code/b2_a186_chain.py")          # the ADD186 chain, read only (not copied into this folder)
raw = open(PARENT, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("e58b3726f285a156"), hashlib.sha256(raw).hexdigest()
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
cut('# PROBES_A186.json:', '# pinned sha256 of every input', blk("02_probes.txt"))
rep('SEEDS = {"V2E_s0": 0, "V2Eb_s0": 100, "V2F_s0": 0, "V2Fb_s0": 100}\n', 'SEEDS = {"C0R0Bc_s0": 200, "V2Fc_s0": 200}\n')
cut('# (name, arm, base, seed, c1, r1, level, source argv key, dose)', 'STEPS = 3000', blk("03_runs.txt"))
rep('SMOKE_RUN = "V2E_s0"\n', 'SMOKE_RUN = "V2Fc_s0"\n')
cut('# ------------------------------------------------------------------ render (pure)', '# ------------------------------------------------------------------ selfcheck judge (pure)', blk("04_render.txt"))
cut('# ------------------------------------------------------------------ the ADD185 gate', '# ------------------------------------------------------------------ runtime', blk("05_gate.txt"))
cut('def load_parent_argv(r):', 'def cache_check(', blk("06_render.txt"))
cut('def w_equal_bad(', 'def _strip(', "")        # w_equal_bad and the dose-pair w_problems are replaced below
cut('def _strip(', 'def sc_run(', blk("07_w.txt"))
i0 = t.index('def main():')
t = t[:i0] + blk("10_main.txt")
# kept code: owner strings, subprocess encoding, doc strings that name the parent
rep('say("ZZ A186 CHAIN STOP ZZ " + why)', 'say("ZZ A187 CHAIN STOP ZZ " + why)')
rep('b2 ADD186: {msg}', 'b2 ADD187: {msg}')
rep('capture_output=True, text=True, timeout=30)', 'capture_output=True, text=True, encoding="utf-8", timeout=30)', 2)
rep('"every run priced at the V2E smoke pace until a run of its class has completed"', '"every run priced at the V2Fc smoke pace until a run of its class has completed"')
rep('a dead A185B2 chain (a reboot or', 'a dead A187 chain (a reboot or')
rep('differs from the card\'s PROBES_A186.json', 'differs from the card\'s PROBES_A187.json')

rep('# ADD185 / ADD186: the vector form', '# ADD185 / ADD186 / ADD187: the vector form')
open(os.path.join(HERE, "b2_a187_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("wrote b2_a187_chain.py", len(t.splitlines()), "lines")
