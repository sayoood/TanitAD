"""edit_r5.py -- hand edit 5 of bsm_read.py: name_of in the prereg's row order (M-NO-EFFECT before M-RAISES: mutually exclusive, so the same names), secondary_1() as a function (the BS reads stay on one gated line each), g_head_read's controls
(P0, C0, C1, C2: the OWN condition's own controls; C3 is the label conditions' control, whose premise is wrong, codecarry/C3_DIAG.md, and is reported beside)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py"
ed.sub(P, '    if lo > BAR:\n        return "M-RAISES"\n    if lo > -BAR and hi < BAR:\n        return "M-NO-EFFECT"\n    return "UNRESOLVED"\n\n\ndef mask_name',
       '    if lo > -BAR and hi < BAR:\n        return "M-NO-EFFECT"\n    if lo > BAR:\n        return "M-RAISES"\n    return "UNRESOLVED"\n\n\ndef mask_name')

ed.sub(P, 'def g_head_read(path=None, arms=("BSM_s0", "BSM_s1")):', '''def secondary_1(bB, bBS):
    """SECONDARY 1 on blocks: D_MA = BSM - BS on the aged part `ra`, D_MAF on the fresh part `fa` (same pairing and bootstrap as the primary), and the name"""
    DMA, DMAF = delta(bB, bBS, "ra"), delta(bB, bBS, "fa")
    return {"D_MA": DMA, "D_MAF": DMAF, "name": mask_name(DMA, DMAF), "pair": "BSM - BS (BS files read in place, block EQUAL)", "part": "D_MA the aged part ra (REL_along_aged), D_MAF the fresh part fa (F_along_fresh)"}


def g_head_read(path=None, arms=("BSM_s0", "BSM_s1")):''')
ed.sub(P, '''    def _sec1():
        bBS = [blk("BS", k) for k in (0, 1)]
        DMA, DMAF = delta(bB, bBS, "ra"), delta(bB, bBS, "fa")
        return {"D_MA": DMA, "D_MAF": DMAF, "name": mask_name(DMA, DMAF), "pair": "BSM - BS (BS files read in place, block EQUAL)", "part": "D_MA the aged part ra (REL_along_aged), D_MAF the fresh part fa (F_along_fresh)"}
    res["secondary_1"] = _try(_sec1) if bs_ok else no_bs
''', '''    res["secondary_1"] = _try(lambda: secondary_1(bB, [blk("BS", k) for k in (0, 1)])) if bs_ok else no_bs
''')
ed.sub(P, 'the name HEAD-READS / HEAD-FLAT / HEAD-PARTIAL, Pearson and skill beside.  The codecarry controls C0..C3 of both arms must pass (else NOT-READ with the reason); a missing file is NOT-READ, never a pass."""',
       'the name HEAD-READS / HEAD-FLAT / HEAD-PARTIAL, Pearson and skill beside.  P0 and the OWN condition\'s controls C0 (OWN = the banked key rows), C1 (OWN2 = OWN) and C2 (the statistic reads 1.0 / 0.0 on the identity / zero inputs) of both arms must\n'
       '    pass (else NOT-READ with the reason); C3 belongs to the label conditions, its premise named the wrong time (codecarry/C3_DIAG.md: it read BLOCKED on BS and BS4 with C0, C1, C2, P0 passing) and is reported beside, never used.  A missing file is NOT-READ, never a pass."""')
ed.sub(P, '        bad_c = [k for k in ("C0", "C1", "C2", "C3") if cc.get(k) is not True]\n', '        bad_c = [k for k in ("C0", "C1", "C2") if cc.get(k) is not True]\n')
print("edit_r5 done")
