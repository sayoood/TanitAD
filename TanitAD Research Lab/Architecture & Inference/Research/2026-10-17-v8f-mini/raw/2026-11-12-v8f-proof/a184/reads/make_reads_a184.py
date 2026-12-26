"""make_reads_a184.py -- derive the ADD184 read stack from the ADD182 files by counted replacements (nothing in ADD182's files is edited; outputs go beside this file under a184/reads/).
Names: U2D10 -> V2T, U2D30 -> V2Tb (the arms), 182 -> 184 in labels / paths / card names. The parent arms ADD182's U2D10_s0 / U2D30_s0 stay named where a file REFERENCES them as banked/reused
(pseudo-seed registry A182_*, reused dose points). Each file also gets its hand edits below, each with an asserted count. Usage: python -I make_reads_a184.py"""
import hashlib, os, re
V = "F:/TanitAD-scratch/v8proof"
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = {                     # dest -> source
    "ac_reads_driver_a184.py": V + "/anticopy/read2/ac_reads_driver_a182.py", "a184_cfg_export.py": V + "/anticopy/read2/a182_cfg_export.py",
    "read_acfam_a184.py": V + "/anticopy/read2/read_acfam_a182.py",
    "box2_a184_queue.py": V + "/anticopy/b2fam/box2_a182_queue.py", "mk_a184_sha.py": V + "/anticopy/b2fam/mk_a182_sha.py", "a184_q.cmd": V + "/anticopy/b2fam/a182_q.cmd",
    "run_drive_a184.cmd": V + "/anticopy/b2fam/run_drive_a182.cmd", "drive_a184.sh": V + "/anticopy/b2fam/drive_a182.sh",
    "pull_a184.sh": V + "/next_arms/pull_a182.sh", "run_a184_reads.sh": V + "/next_arms/run_a182_reads.sh", "run_assemble_a184.sh": V + "/next_arms/run_assemble_a182.sh",
    "run_reads_a184.cmd": V + "/next_arms/run_reads_a182.cmd", "watch_a184_reads.sh": V + "/next_arms/watch_a182_reads.sh", "watch_a184.sh": V + "/next_arms/watch_a182.sh",
    "adam_sat184.py": V + "/next_arms/adam_sat182.py",
}
EDITS = {}          # dest -> list of (old, new, count), applied AFTER the generic rename (so `old` is written in the renamed vocabulary unless it names the parent, which is protected as X\x01Y)


def P(x):
    """protect parent references through the generic rename"""
    for tok in ("U2D10", "U2D30", "A182", "a182", "ADD182"):
        x = x.replace(tok, tok[0] + "\x01" + tok[1:])
    return x


def generic(t):
    t = t.replace("U2D10", "V2T").replace("U2D30", "V2Tb")
    for a, b in (("ADD182", "ADD184"), ("A182", "A184"), ("a182", "a184"), ("sat182", "sat184"), ("ACTCONS-U2-LOWDOSE", "ACTCONS-V2"), ("actcons_u2lowdose", "actcons_v2")):
        t = t.replace(a, b)
    return t


def edit(dest, t):
    if dest == "ac_reads_driver_a184.py":
        t, n = re.subn(r"\(both level 2, W = [^)]*\), pseudo seeds 9038 and 9039", "(both level 2, the vector target, W = W_V of PROBES_ADD184.json; fine-tune seeds 0 and 100; pseudo seeds 9040 and 9041)", t, count=1)
        assert n == 1, "driver docstring W clause"
    if dest == "run_a184_reads.sh":
        assert t.count("pseudo seeds 9038 and 9039") == 1
        t = t.replace("pseudo seeds 9038 and 9039", "pseudo seeds 9040 and 9041")
    for old, new, n in EDITS.get(dest, []):
        c = t.count(old)
        assert c == n, (dest, old[:80], c, n)
        t = t.replace(old, new)
    return t


# ---- hand edits (renamed vocabulary on the left; \x01 = the protected parent token)
EDITS["ac_reads_driver_a184.py"] = [
    ('RUNLIST = ["V2T_s0", "V2Tb_s0"]; LEVEL = {"V2T_s0": 2, "V2Tb_s0": 2}', 'RUNLIST = ["V2T_s0", "V2Tb_s0"]; LEVEL = {"V2T_s0": 2, "V2Tb_s0": 2}', 1),
    ('A181_RUNLIST = ["U2M77_s0", "U2D3_s0"]          # ADD181 labels: registered before the ADD184 labels (their pseudo seeds precede the ADD184 ones)',
     'A181_RUNLIST = ["U2M77_s0", "U2D3_s0"]          # ADD181 labels: registered before the ADD182 / ADD184 labels (their pseudo seeds precede them)\nA182_RUNLIST = ["U2D10_s0", "U2D30_s0"]          # ADD182 labels (pseudo seeds 9038, 9039): registered before the ADD184 ones, so V2T_s0 = 9040 and V2Tb_s0 = 9041', 1),
    ('["A181_" + r for r in A181_RUNLIST] + ORDER', '["A181_" + r for r in A181_RUNLIST] + ["A182_" + r for r in A182_RUNLIST] + ORDER', 1),
    ('REUSED = {"A157_C0R0_s0": 9019}          # reused control whose extraction is read for the ceiling only, at level 2 (L2 k5; ADD184 has no level-1 arm)',
     'REUSED = {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}          # reused controls whose extractions are read for the ceiling only, at level 2 (L2 k5; ADD184 has no level-1 arm): C0R0_s0 (seed 0) and C0R0b_s0 (seed 100; only its L1 k10 c* is banked, ADD184 computes the L2 one)', 1),
]
EDITS["read_acfam_a184.py"] = [
    ('SEEDS_ALL = {"C0R0": (0,), "V2T": (0,), "V2Tb": (0,), "C0R0b": (0,)}', 'SEEDS_ALL = {"C0R0": (0,), "V2T": (0,), "V2Tb": (0,), "C0R0b": (0,)}', 1),
    ('LEVER_PAIRS = {"V2T-C0R0": ("V2T", "C0R0"), "V2Tb-C0R0": ("V2Tb", "C0R0")}', 'LEVER_PAIRS = {"V2T-C0R0": ("V2T", "C0R0"), "V2Tb-C0R0b": ("V2Tb", "C0R0b")}          # each arm against its OWN-seed control (card section 3 / 5): seed 0 and seed 100', 1),
    ('ROLE = {"V2T-C0R0": "named arm V2T (bar 3 of ACTCONS-U2L)", "V2Tb-C0R0": "named arm V2Tb (bar 3 of ACTCONS-U2L)", "FLOOR C0R0b-C0R0": "beside (noise floor, seed 0 only)"}',
     'ROLE = {"V2T-C0R0": "named arm V2T_s0 against C0R0_s0 (seed 0; bar 3 of ACTCONS-V2)", "V2Tb-C0R0b": "seed replicate V2Tb_s0 against C0R0b_s0 (fine-tune seed 100; bar 3 of ACTCONS-V2)", "FLOOR C0R0b-C0R0": "beside (the floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe)"}', 1),
]
import sys; sys.path.insert(0, HERE); import edits_adam184 as _EA
EDITS["adam_sat184.py"] = _EA.EDITS
EDITS["run_assemble_a184.sh"] = [("--pairs AC_V2T:AC_C0R0,AC_V2Tb:AC_C0R0 ", "--pairs AC_V2T:AC_C0R0,AC_V2Tb:AC_C0R0b ", 1)]
EDITS["box2_a184_queue.py"] = [('ARMS = ("V2T", "V2Tb")', 'ARMS = ("V2T", "V2Tb")', 1)]
EDITS["mk_a184_sha.py"] = [('NAMES = ("V2T_s0", "V2Tb_s0")', 'NAMES = ("V2T_s0", "V2Tb_s0")', 1)]


def run():
    out = {}
    for dest, src in SRC.items():
        raw = open(src, "rb").read().decode("utf-8")
        t = generic(raw)
        t = edit(dest, t)
        open(os.path.join(HERE, dest), "w", encoding="utf-8", newline="").write(t)
        out[dest] = (hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()))
    return out


if __name__ == "__main__":
    for k, v in run().items():
        print(k, *v)
