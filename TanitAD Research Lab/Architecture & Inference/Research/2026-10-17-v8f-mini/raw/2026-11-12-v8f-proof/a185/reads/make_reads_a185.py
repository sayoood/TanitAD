"""make_reads_a185.py -- derive the ADD185 read stack from the ADD184 read files (a184/reads/, NOT edited; outputs beside this file under a185/reads/) by a generic rename plus counted hand edits.
Names: V2Tb -> V2Db, V2T -> V2D (the arms of THIS card), ADD184 / A184 / a184 -> 185, ACTCONS-V2- -> ACTCONS-V2D-, pseudo seeds 9040 / 9041 -> 9042 / 9043, HF folder actcons_v2 -> actcons_v2d.
ADD184's own arms stay named V2T_s0 / V2Tb_s0 (labels A184_*, pseudo seeds 9040 / 9041, reads folder C:/Users/Admin/v8proof_reads_a184) where a file REFERENCES them as banked comparators: those references are
written in the hand edits below, AFTER the generic rename (so nothing renames them). Every edit asserts its count. Usage: python -I make_reads_a185.py"""
import hashlib, io, os, re, sys
V = "F:/TanitAD-scratch/v8proof"
S = V + "/a184/reads/"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DEST = {                      # source name (in a184/reads) -> dest name
    "ac_reads_driver_a184.py": "ac_reads_driver_a185.py", "a184_cfg_export.py": "a185_cfg_export.py", "read_acfam_a184.py": "read_acfam_a185.py", "box2_a184_queue.py": "box2_a185_queue.py",
    "mk_a184_sha.py": "mk_a185_sha.py", "a184_q.cmd": "a185_q.cmd", "run_drive_a184.cmd": "run_drive_a185.cmd", "drive_a184.sh": "drive_a185.sh", "pull_a184.sh": "pull_a185.sh",
    "run_a184_reads.sh": "run_a185_reads.sh", "run_assemble_a184.sh": "run_assemble_a185.sh", "run_reads_a184.cmd": "run_reads_a185.cmd", "watch_a184_reads.sh": "watch_a185_reads.sh",
    "watch_a184.sh": "watch_a185.sh", "adam_sat184.py": "adam_sat185.py", "assemble_a184.py": "assemble_a185.py", "wua_a184.py": "wua_a185.py",
}
# card_a185.py is hand-written (card_a184.py is not derived: the rows differ); test_card_a185.py likewise.


def generic(t):
    t = t.replace("V2Tb", "V2Db").replace("V2T", "V2D")
    for a, b in (("ADD184", "ADD185"), ("A184", "A185"), ("a184", "a185"), ("sat184", "sat185"), ("ACTCONS-V2-", "ACTCONS-V2D-"), ("actcons_v2/", "actcons_v2d/"), ("9040", "9042"), ("9041", "9043")):
        t = t.replace(a, b)
    return t


class Ed:
    def __init__(self, name, t):
        self.name, self.t = name, t

    def rep(self, old, new, n=1):
        c = self.t.count(old)
        assert c == n, (self.name, old[:90], c, n)
        self.t = self.t.replace(old, new)

    def cut(self, a, b, new):
        """replace from the first occurrence of a up to (not including) the first occurrence of b after it; a and b must each occur exactly once in the text"""
        assert self.t.count(a) == 1 and self.t.count(b) >= 1, (self.name, a[:60], self.t.count(a), b[:60], self.t.count(b))
        i0 = self.t.index(a)
        i1 = self.t.index(b, i0 + len(a))
        self.t = self.t[:i0] + new + self.t[i1:]


EDITS = {}


def edits(name):
    def deco(f):
        EDITS[name] = f
        return f
    return deco


# ------------------------------------------------------------------------------------------------ driver
@edits("ac_reads_driver_a185.py")
def _(e):
    e.rep("(both level 2, the vector target, W = W_V of PROBES_ADD185.json; fine-tune seeds 0 and 100; pseudo seeds 9042 and 9043)",
          "(both level 2, the vector target, W = 3 x ADD184's W_V = 1.44987e-05 of PROBES_ADD185.json; fine-tune seeds 0 and 100; pseudo seeds 9042 and 9043)")
    e.rep("# ADD181 labels: registered before the ADD182 / ADD185 labels (their pseudo seeds precede them)", "# ADD181 labels: registered before the ADD182 / ADD184 / ADD185 labels (their pseudo seeds precede them)")
    e.rep('A182_RUNLIST = ["U2D10_s0", "U2D30_s0"]          # ADD182 labels (pseudo seeds 9038, 9039): registered before the ADD185 ones, so V2D_s0 = 9042 and V2Db_s0 = 9043',
          'A182_RUNLIST = ["U2D10_s0", "U2D30_s0"]          # ADD182 labels (pseudo seeds 9038, 9039)\n'
          'A184_RUNLIST = ["V2T_s0", "V2Tb_s0"]          # ADD184 labels (pseudo seeds 9040, 9041; their extractions are read by the comparators, never re-read here): registered before the ADD185 ones, so V2D_s0 = 9042 and V2Db_s0 = 9043')
    e.rep('["A182_" + r for r in A182_RUNLIST] + ORDER', '["A182_" + r for r in A182_RUNLIST] + ["A184_" + r for r in A184_RUNLIST] + ORDER')
    e.rep("SEED = lambda label: 9000 + PSEUDO.index(label)\n", "SEED = lambda label: 9000 + PSEUDO.index(label)\nassert [SEED(\"A184_\" + r) for r in A184_RUNLIST] == [9040, 9041] and [SEED(l) for l in ORDER] == [9042, 9043] and [SEED(\"A182_\" + r) for r in A182_RUNLIST] == [9038, 9039]\n")


# ------------------------------------------------------------------------------------------------ wua
@edits("wua_a185.py")
def _(e):
    e.cut('"""wua_a185.py', "import os, sys", '''"""wua_a185.py -- ADD185 (ACTCONS-V2D) A3/A4 reads. New file beside wua_a184.py (unedited). Imports wua_a184 (which imports wua_a182, wua_a181, wua_a180, wua_a179 and wua_a157 and registers the ADD179 .. ADD184 labels),
then APPENDS the two ADD185 labels A185_<RUN> to wua_path_only.ORDER -> pseudo seeds 9042 (V2D_s0) and 9043 (V2Db_s0). Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
''')
    e.rep("import wua_a182 as X", "import wua_a184 as X")
    e.rep("assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9038, 9039]", "assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9040, 9041]")
    e.rep("assert [N.P.ORDER.index(r) for r in X.LABELS + LABELS] == list(range(N.P.ORDER.index(X.LABELS[0]), N.P.ORDER.index(X.LABELS[0]) + 4))      # the ADD182 labels sit right before the ADD185 ones",
          "assert [N.P.ORDER.index(r) for r in X.LABELS + LABELS] == list(range(N.P.ORDER.index(X.LABELS[0]), N.P.ORDER.index(X.LABELS[0]) + 4))      # the ADD184 labels sit right before the ADD185 ones")


# ------------------------------------------------------------------------------------------------ family reader
@edits("read_acfam_a185.py")
def _(e):
    # beside pairs: V2D vs ADD184's V2T and vs ADD182's U2D10 (read like the base-0 floor pair; never in bar 3)
    e.rep('SEEDS_ALL = {"C0R0": (0,), "V2D": (0,), "V2Db": (0,), "C0R0b": (0,)}', 'SEEDS_ALL = {"C0R0": (0,), "V2D": (0,), "V2Db": (0,), "C0R0b": (0,), "V2T": (0,), "V2Tb": (0,), "U2D10": (0,)}          # V2T / V2Tb = ADD184 arms, U2D10 = ADD182 arm: beside comparators only')
    e.rep('BASE0_PAIRS = {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")}', 'BASE0_PAIRS = {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")}\nBESIDE_PAIRS = {"V2D-V2T": ("V2D", "V2T"), "V2Db-V2Tb": ("V2Db", "V2Tb"), "V2D-U2D10": ("V2D", "U2D10")}          # card section 5 beside: the dose\'s own effect (vs ADD184) and the target form\'s (vs ADD182\'s scalar twin); decide no name')
    e.rep('"FLOOR C0R0b-C0R0": "beside (the floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe)"}',
          '"FLOOR C0R0b-C0R0": "beside (the floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe)",\n        "V2D-V2T": "beside: V2D_s0 minus ADD184\'s V2T_s0 (the dose\'s own effect; decides no name)", "V2Db-V2Tb": "beside: V2Db_s0 minus ADD184\'s V2Tb_s0 (decides no name)", "V2D-U2D10": "beside: V2D_s0 minus ADD182\'s U2D10_s0 (the target form\'s own effect at the same RMS-matched step; decides no name)"}')
    e.rep('pair_seeds = {nm: seeds for nm in LEVER_PAIRS}; pair_seeds.update({nm: (0,) for nm in BASE0_PAIRS})\n    ALLP = dict(LEVER_PAIRS); ALLP.update(BASE0_PAIRS)',
          'pair_seeds = {nm: seeds for nm in LEVER_PAIRS}; pair_seeds.update({nm: (0,) for nm in BASE0_PAIRS}); pair_seeds.update({nm: (0,) for nm in BESIDE_PAIRS})\n    ALLP = dict(LEVER_PAIRS); ALLP.update(BASE0_PAIRS); ALLP.update(BESIDE_PAIRS)')
    e.rep('for grp, sd, sub in ((LEVER_PAIRS, seeds, "q3"), (BASE0_PAIRS, (0,), "q3_base0")):', 'for grp, sd, sub in ((LEVER_PAIRS, seeds, "q3"), (BASE0_PAIRS, (0,), "q3_base0"), (BESIDE_PAIRS, (0,), "q3_beside")):')
    e.rep('for grp, sd in ((LEVER_PAIRS, seeds), (BASE0_PAIRS, (0,))):', 'for grp, sd in ((LEVER_PAIRS, seeds), (BASE0_PAIRS, (0,)), (BESIDE_PAIRS, (0,))):')
    # the beside pairs sit next to the floor pair: their per-cell floor comparison is meaningless, bar 3 reads only LEVER_PAIRS (the existing out[] loop covers ALLP, which is fine: reported as a beside role)
    e.rep('res["bar3"]["ADD185"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out}',
          'res["bar3"]["ADD185"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out, "beside_pairs": sorted(BESIDE_PAIRS), "note": "the V2D-V2T / V2Db-V2Tb / V2D-U2D10 pairs are BESIDE (they decide no name); their cells read as D = first minus second"}')
    e.rep("Pairs (A minus B, ONE base = RH_s0, seed 0, paired window differences, two-level bootstrap B 2,000 with one seed level): V2D-C0R0 and V2Db-C0R0 (bar 3 of each named arm; C0R0_s0 is ADD157's dump, reused).",
          "Pairs (A minus B, ONE base = RH_s0, seed 0, paired window differences, two-level bootstrap B 2,000 with one seed level): V2D-C0R0 and V2Db-C0R0b (bar 3 of each arm against its own-seed control; ADD157's dumps, reused).\nBeside pairs (decide no name): V2D-V2T, V2Db-V2Tb (ADD184's dumps) and V2D-U2D10 (ADD182's dump), same engines.")


# ------------------------------------------------------------------------------------------------ scripts
@edits("run_assemble_a185.sh")
def _(e):
    e.rep("--pairs AC_V2D:AC_C0R0,AC_V2Db:AC_C0R0b ", "--pairs AC_V2D:AC_C0R0,AC_V2Db:AC_C0R0b,AC_V2D:AC_V2T,AC_V2Db:AC_V2Tb,AC_V2D:AC_U2D10 ")
    e.rep("RP=/c/Users/Admin/v8proof_reads_a157;", "RP=/c/Users/Admin/v8proof_reads_a157; R4=/c/Users/Admin/v8proof_reads_a184; R2=/c/Users/Admin/v8proof_reads_a182;")
    e.rep("#   0. copy the reused ADD157 dumps (C0R0_s0, C0R0b_s0) into the ADD185 pull folder and verify each copy against the box-2 hash list ADD157 verified (never edits the ADD157 folder)",
          "#   0. copy the reused dumps into the ADD185 pull folder and verify each copy against the box-2 hash list its card verified (never edits the source folder): ADD157's C0R0_s0 and C0R0b_s0, ADD184's V2T_s0 and V2Tb_s0, ADD182's U2D10_s0 (~24 MB each)")
    e.rep("for a in AC_C0R0_s0 AC_C0R0b_s0; do\n  if [ ! -e $R/fam/pull/$a ]; then",
          "for a in AC_C0R0_s0 AC_C0R0b_s0 AC_V2T_s0 AC_V2Tb_s0 AC_U2D10_s0; do\n  case $a in AC_V2T*) RP=$R4;; AC_U2D10*) RP=$R2;; *) RP=/c/Users/Admin/v8proof_reads_a157;; esac\n  if [ ! -e $R/fam/pull/$a ]; then")


@edits("run_a185_reads.sh")
def _(e):
    e.rep("reused reads folders of ADD180 and ADD181 must exist (exit 3).", "reused reads folders of ADD180, ADD181 and ADD184 must exist (exit 3).")
    e.rep("/c/Users/Admin/v8proof_reads_a181/anticopy/A181_U2D3_s0/imag; do", "/c/Users/Admin/v8proof_reads_a181/anticopy/A181_U2D3_s0/imag /c/Users/Admin/v8proof_reads_a184/anticopy/A184_V2T_s0/imag /c/Users/Admin/v8proof_reads_a184/anticopy/A184_V2Tb_s0/imag /c/Users/Admin/v8proof_reads_a182/anticopy/A182_U2D10_s0/imag; do")


# ------------------------------------------------------------------------------------------------ mechanism read
@edits("adam_sat185.py")
def _(e):
    e.cut('"""adam_sat185.py', "import argparse, hashlib, json, os", '''"""adam_sat185.py -- ADD185 beside diagnostic (CPU, decides nothing): the mechanism prediction of the card (section 2).

Reads AdamW's second moment (exp_avg_sq) from each pulled run's train/ckpt_last.pt at step 3,000 and reports, per parameter group, the RMS of sqrt(exp_avg_sq).
Card section 2 mechanism prediction: the predictors.1 (group predictor_L2) ratio to the own-seed control at step 3,000 reads sqrt(1 + (52,700 x 1.66717e-05)^2) = 1.33 within +-25 % on BOTH arms
(V2D_s0 against C0R0_s0, V2Db_s0 against C0R0b_s0; C0R0_s0 when C0R0b_s0's optimizer state is absent, stated); U2D10_s0 (ADD182, the scalar twin at the same RMS-matched dose) read 1.367 and ADD184's V2T_s0 / V2Tb_s0 1.036 / 1.037.
1.66717e-05 = 3 x 4.8329e-06 x rho (rho 1.1499 of ADD184's RHO_A184.json); the card's constant is used as written. Second form: the implied coefficient sqrt(r^2 - 1) / W lies in [0.5, 2] x 52,700 rho.
  python -I adam_sat185.py [--out <json>]   (default C:/Users/Admin/v8proof_reads_a185/beside/ADAM_SAT_A185.json)
"""
''')
    e.cut("RUNS = ", "GROUPS = ", '''RUNS = "C:/Users/Admin/v8proof_runs"
PROBES = "F:/TanitAD-scratch/v8proof/a185/code/PROBES_ADD185.json"
RHO_JSON = "F:/TanitAD-scratch/v8proof/a184/calib/RHO_A184.json"          # ADD184's calibration (the base's rho; this card moves only W)
W_V = float(json.load(open(PROBES))["w"]["V2D_s0"])          # 1.44987e-05 (the chain refuses anything else)
W_PARENT = 4.8329e-06
CARD_WRHO = 1.66717e-05                                       # the card's prediction constant: 3 x 4.8329e-06 x rho
ARMS = [("A157_C0R0_s0", 0.0), ("A157_C0R0b_s0", 0.0), ("A185_V2D_s0", W_V), ("A185_V2Db_s0", W_V), ("A184_V2T_s0", W_PARENT), ("A184_V2Tb_s0", W_PARENT), ("A182_U2D10_s0", 1.66717e-05), ("A182_U2D30_s0", 5.55723e-06),
        ("A181_U2D3_s0", 5.55723e-05), ("A181_U2M77_s0", 0.000128372), ("A180_U2_s0", 0.000166717)]
OUT_DEFAULT = "C:/Users/Admin/v8proof_reads_a185/beside/ADAM_SAT_A185.json"          # read by assemble_a185.py (mechanism prediction, beside)
''')
    e.rep('pred = (1.0 + (52700.0 * W_V * (rho if rho else 1.0)) ** 2) ** 0.5', 'pred = (1.0 + (52700.0 * CARD_WRHO) ** 2) ** 0.5')
    e.rep('"W_V": W_V, "rho": rho, "arms": mech, "note": "decides no name"}', '"W_V": W_V, "rho": rho, "card_prediction_constant_W_rho": CARD_WRHO, "arms": mech, "note": "decides no name"}')


# ------------------------------------------------------------------------------------------------ assembler
@edits("assemble_a185.py")
def _(e):
    import assemble_edits_a185 as AE
    AE.apply(e)


def run():
    out = {}
    for src, dest in DEST.items():
        t = generic(io.open(S + src, encoding="utf-8", newline="").read())
        e = Ed(dest, t)
        if dest in EDITS:
            EDITS[dest](e)
        t = e.t
        io.open(os.path.join(HERE, dest), "w", encoding="utf-8", newline="").write(t)
        out[dest] = (hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()))
    return out


if __name__ == "__main__":
    for k, v in run().items():
        print(k, *v)
