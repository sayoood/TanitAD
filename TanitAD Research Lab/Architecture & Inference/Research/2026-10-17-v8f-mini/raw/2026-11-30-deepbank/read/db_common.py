"""db_common.py -- the DEEPBANK read package's shared setup (card PREREG_V8F_DEEPBANK_DRAFT sections 5 and 6).  A THIN WRAPPER over lever 3's read package.
Lever 3's package (F:/TanitAD-scratch/rollhist/lever3/read) is imported READ-ONLY, never copied and never written: nothing here creates a file under it
(bytecode writing is off).  What changes for this card is only the arm slots:  T6_s<K> takes the place D9K_s<K> had (the lever);  D3K_s<K> stays the
control (its lever-3 dumps are read in place);  D9K and RH are carried beside (T6 - D9K aged; D3K - RH).
Environment: L3_OUT is set to deepbank/read/out BEFORE l3_roll is imported, so the T6 rollouts land under deepbank/read/out/t1/I10T6_<FORM>_s<K>."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
L3READ = "F:/TanitAD-scratch/rollhist/lever3/read"                 # READ-ONLY source package
L3_T1 = L3READ + "/out/t1"                                          # D3K / D9K dumps of lever 3 (read in place)
L3_RH = L3READ + "/rh_dumps"                                        # RH copies of lever 3 (read in place)
OUT = HERE + "/out"
os.environ["L3_OUT"] = OUT
for p in (L3READ,):
    if p not in sys.path:
        sys.path.insert(0, p)
import l3_read_common as C  # noqa: E402

ROLLED = ("T6_s0", "T6_s1")                                         # the four rollouts: these two arms x {fresh, aged}
C.ARMS = ROLLED                                                     # l3_roll's argparse choices, render() and verify() iterate C.ARMS
KINDS = ("D3K", "T6", "RH", "D9K")                                  # lever 3's order (D3K, <lever>, RH) kept, the extra D9K appended (bootstrap draws may depend on order)
