"""make_b2chain.py -- derive b2_a185_chain.py (the five ADD185-port runs on box 2) from a185b_chain.py by counted replacements.
Every replacement asserts its count; the source is pinned by sha256. Usage: python -I make_b2chain.py [SRC_DIR]   (writes next to this file)
Kept verbatim from the pod chain: judge_selfcheck, check_pass_record, project / budget_ok, tree_state / binding_now, step, ledger, smoke / one_run bodies (with named edits)."""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRCD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "code")
raw = open(os.path.join(SRCD, "a185b_chain.py"), "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("ae65f40fca5025c3"), hashlib.sha256(raw).hexdigest()
t = raw.decode("utf-8")
assert "\r" not in t


def rep(a, b, n=1):
    global t
    c = t.count(a)
    assert c == n, (a[:90], c, n)
    t = t.replace(a, b)


def cut(a, b, new, incl_b=False):
    """Replace the text from the first occurrence of a up to (not including, unless incl_b) the first occurrence of b after it."""
    global t
    i0 = t.index(a)
    i1 = t.index(b, i0) + (len(b) if incl_b else 0)
    t = t[:i0] + new + t[i1:]


def blk(name):
    return open(os.path.join(HERE, "blocks", name), encoding="utf-8").read()


cut('"""a185_chain.py', 'import argparse', blk("00_doc.txt"))
cut('ROOT = "/workspace/v8proof"', 'BASE_SHA = {', blk("01_consts.txt"))
cut('# {"probes"', 'W_NORM = ', blk("02_probes.txt"))
rep('SEEDS = {"V2D_s0": 0, "V2Db_s0": 100}\n', 'SEEDS = {"C0R0B_s0": 0, "V2DB_s0": 0, "C0R0Bb_s0": 100, "V2DBb_s0": 100, "V2TB_s0": 0}\n')
cut('# (name, arm, base, seed, c1, r1, level)', 'STEPS = 3000', blk("03_runs.txt"))
rep('SMOKE_RUN = "V2D_s0"\n', 'SMOKE_RUN = "V2DB_s0"\n')
cut('def render_arm(r, src, root=ROOT):', 'def token_diff(a, b):', blk("04_render_arm.txt"))
cut('def env_of(cpu):', 'def render():', blk("05_env_run.txt"))
cut('def render():', 'def w_equal_bad', blk("06_render.txt"))
cut('def w_problems(w, rule, parent, factor):', 'def sc_run(r):', blk("07_wproblems.txt"))
cut('def selfcheck_all():', 'def require_pass(r):', blk("08_selfcheck_all.txt"))
cut('def post_sharing(msg):', '# ------------------------------------------------------------------ smoke', blk("09_gpu.txt"))
rep('stopped for PRIORITY_refcv9}', 'stopped for a yield (none on box 2)}')
rep('ZZ A185 CHAIN STOP ZZ', 'ZZ A185B2 CHAIN STOP ZZ')
# smoke: record peak VRAM and the baseline; the pod-only pieces go
rep('"basis": "every run priced at the V2D smoke pace until a run of its class has completed", "smoke_gpu_s": used}',
    '"basis": "every run priced at the V2DB smoke pace until a run of its class has completed", "smoke_gpu_s": used, "peak_vram_mib_total": PEAK["mib"], "baseline_vram_mib": PEAK["base"], "peak_vram_mib_over_baseline": None if PEAK["mib"] is None else PEAK["mib"] - PEAK["base"], "vram_samples": PEAK["n"], "gpu": GPU_NAME}')
rep('"gpu": "RTX A5000 (pod)"}', '"gpu": GPU_NAME + " (box 2)"}')
cut('def main():', 'if __name__ == "__main__":', blk("10_main.txt"))
i0 = t.index('if __name__ == "__main__":')
t = t[:i0] + blk("11_entry.txt")
# the leftover pod tokens must be gone from live code
for bad in ("/workspace", "fcntl", "PRIORITY_refcv9", "preexec_fn", "os.nice", "RTX A5000", "SHARING.md"):
    live = [ln for ln in t.splitlines() if bad in ln and not ln.lstrip().startswith("#") and "PODTOKEN-OK" not in ln]
    assert not live, (bad, live[:3])
open(os.path.join(HERE, "b2_a185_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("written", hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()), "lines")
