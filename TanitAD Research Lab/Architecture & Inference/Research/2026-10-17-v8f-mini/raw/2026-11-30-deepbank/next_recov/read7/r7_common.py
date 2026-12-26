"""r7_common.py -- the recov_v1 read package's shared setup (card PREREG_RECOV_V1 sections "Read" and "Names"; mechanics of PREREG_V8F_DEEPBANK unchanged).
A THIN WRAPPER over lever 3's read package, exactly as deepbank/read/db_common.py is (imported READ-ONLY, bytecode off, nothing written under it).
Slots of this card:  A = T7_s<K> (the lever: recov_v1 label)   B = T6_s<K> (the control; floor F = its spread over seeds)   beside = D3K_s<K> (lever 3's dumps, read in place).
Dumps:  T7 -> read7/out/t1 (rolled by r7_roll.py);  T6 -> deepbank/read/out/t1 (BANKED, read in place, never written; see REUSE below);  D3K -> lever 3's out/t1.
REUSE of T6's dumps (decision, 2026-12-03): T6's four dumps were rolled on THIS box, in THIS venv, CPU, with l3_roll.env() (OMP/MKL/OPENBLAS = 2 threads), the same
wrappers/readers/maps/grid, and an argv that equals T7's except for the checkpoint and names (test_t7_argv_equals_t6_banked_argv_except_names).  The thread-drift note
(t1-dump-thread-drift-and-done-file) forbids comparing dumps made in DIFFERENT environments; here the environment is one.  Measured support: the 2026-12-03 offset replays of
T6_s0/s1 in this env reproduced the banked model-kind dpos with median |d| 5.6e-6 m (s0) and 4.8e-6 m (s1), Pearson 0.99997 / 1.0 (next_recov/RESULT_OFFSET_PROBE.json, C2).
The driver re-checks the premise at run time (env_unchanged_since: no venv package touched after T6's rollouts finished) and, if it fails, RE-ROLLS T6 in T7's env (recorded)."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")                           # deepbank/next_recov
DB = os.path.dirname(NR).replace("\\", "/")                             # deepbank
DB_READ = DB + "/read"                                                  # the DEEPBANK read package (banked T6 dumps, RESULT_*.json): READ-ONLY
T6_T1 = DB_READ + "/out/t1"
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"
L3_T1 = L3READ + "/out/t1"
OUT = HERE + "/out"
T7_T1 = OUT + "/t1"
os.environ["L3_OUT"] = OUT
if L3READ not in sys.path:
    sys.path.insert(0, L3READ)
import l3_read_common as C  # noqa: E402

ROLLABLE = ("T7_s0", "T7_s1", "T6_s0", "T6_s1")                         # T6 only in the re-roll fallback (env changed); T7 always
C.ARMS = ROLLABLE                                                       # l3_roll's argparse choices, render() and verify() iterate C.ARMS
KINDS = ("T6", "T7", "D3K")                                             # B (control, spread arm) first, then the lever, then the beside arm (lever 3 listed its control first)
FORMS = {"fresh": "RR50E1", "aged": "RR50E1P30"}
PRIMARY = ("aged", "T7_minus_T6", "TACTICAL:ade_tac_m")
RUNS = "C:/Users/Admin/lever3/runs"
ARM_DONE = {a: f"{RUNS}/{a}/ARM_DONE" for a in ("T7_s0", "T7_s1")}
CKPT = {a: f"{RUNS}/{a}/train/ckpt_last.pt" for a in ("T7_s0", "T7_s1")}


def t1_root(kind, rerolled_t6=False):
    return {"T7": T7_T1, "D3K": L3_T1, "T6": T7_T1 if rerolled_t6 else T6_T1}[kind]


FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def is_reparse(p):
    """True for a junction / symlink (a directory that is a window onto banked data): such a path is never mutated or removed recursively"""
    return bool(os.lstat(p).st_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT)
