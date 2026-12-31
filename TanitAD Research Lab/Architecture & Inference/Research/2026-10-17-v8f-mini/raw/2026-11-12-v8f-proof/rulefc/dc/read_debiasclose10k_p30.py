"""read_debiasclose10k_p30.py -- card PREREG_V8F_PROOF_ADD159 (DEBIASCLOSE10K): the age read, one pair per process (--pair): DX-P30 = H_RQ50KHBX_P30 -
H_RQ50KV1X_P30 (primary), RV-P30 = H_RQ50KV1X_P30 - H_RQ50KV1_P30, RB-P30 = H_RQ50KHBX_P30 - H_RQ50KHB_P30 (reader-run floor), DO-P30 = H_RQ50KHB_P30 -
H_RQ50KV1_P30 (control d0, checked in combine_debiasclose.py); bar: spread of the pair's second arm. Card ADD154's age read (rulefc/hk/read_headconst10k_p30.py)
imported as a module and NOT edited; its k1 (HELDOUT.json and the three ADD154 tables against their rebuilds) runs together with the reader-pairing check of
card section 5 under the key k1_constant. Tier T1-kin/hb0.2; never driving performance.
Usage: python read_debiasclose10k_p30.py --pair DX|RV|RB|DO --pull PULL --read-dir D --out OUT.json --partners-sha SHA.txt --tracks native_tracks.pt [--skip-engines]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(RF, "hk"))
sys.path.insert(0, HERE)
import read_debiasclose10k as D  # noqa: E402  (extends the ADD154 tables with HBX and V1X)
import read_headconst10k_p30 as P  # noqa: E402
import dc_common as DC  # noqa: E402

E, M, HC = P.E, P.M, P.HC
QDC = os.path.join(HERE, "box2_debiasclose_queue.py")
HBX, V1X, HB, V1 = "H_RQ50KHBX_P30", "H_RQ50KV1X_P30", "H_RQ50KHB_P30", "H_RQ50KV1_P30"
P.PAIRS.update({"DX": (HBX, V1X, QDC, QDC), "RV": (V1X, V1, QDC, P.QHC), "RB": (HBX, HB, QDC, P.QHK), "DO": (HB, V1, P.QHK, P.QHC)})
NEW_X = (HBX, V1X)
_ck1 = P.c_k1


def c_k1(a, seeds):
    k1 = _ck1(a, seeds)
    arms = (P.NEW, P.PART)
    rd = DC.c_reader(a.pull, seeds, [x for x in arms if x in NEW_X], [x for x in arms if x not in NEW_X], M.key_of)
    return {"k1": k1, "reader_pairing": rd, "PASS": bool(k1.get("PASS") and rd["PASS"])}


E.c_k1 = c_k1


def configure(pair):
    P.configure(pair)
    E.CARD, E.PRE = "PREREG_V8F_PROOF_ADD159", "DEBIASCLOSE10K-%s-P30" % pair


def judge(blk):
    u = HC.u_word(blk["headway"]["U"])
    return ({"U": u, "C": HC.u_word(blk["headway"]["C"]), "F": HC.u_word(blk["headway"]["F"]), "families_WORSE": [f for f in E.FAMS if blk["families"][f] == "WORSE"],
             "families_BETTER": [f for f in E.FAMS if blk["families"][f] == "BETTER"], "families": blk["families"],
             "consequence": "card ADD159 section 4: combined with the grid141 read by combine_debiasclose.py"}, "DEBIASCLOSE10K-%s-P30-U-%s" % (P.PAIR, u))


E.judge = judge

if __name__ == "__main__":
    i = sys.argv.index("--pair")
    configure(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    sys.exit(E.main())
