"""read_debiasclose10k.py -- card PREREG_V8F_PROOF_ADD159 (DEBIASCLOSE10K): the grid141 read. Card ADD154's grid read (rulefc/hk/read_headconst10k.py, itself
read_rulefc10k.py of card ADD144 as a module) imported as a module and NOT edited. Pairs DX = H_RQ50KHBX - H_RQ50KV1X (primary), RV = H_RQ50KV1X - H_RQ50KV1,
RB = H_RQ50KHBX - H_RQ50KHB (the reader-run floor), DO = H_RQ50KHB - H_RQ50KV1 (control d0 against row 220's HV, checked in combine_debiasclose.py); bar: spread of
H_RQ50KE1. Controls: k1 (HELDOUT.json passed; HB_TABLE equals its rebuild; pins) together with the reader-pairing check of card section 5 under the key
k1_constant, r4 runs (argv equal to the card ADD159, ADD154 or ADD152 queue row), r4 partner (box-2 sha list of H_RQ50KE1), later looks q = 1..9, k3 fed values,
the landed readers' controls. Tier T1-kin/hb0.2; never driving performance.
Usage: python read_debiasclose10k.py --pull PULL --read-dir D --out OUT.json --partners-sha SHA.txt --tracks native_tracks.pt [--skip-engines]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.normpath(os.path.join(HERE, ".."))
HK = os.path.join(RF, "hk")
sys.path.insert(0, HK)
sys.path.insert(0, HERE)
import read_headconst10k as G  # noqa: E402  (patches read_rulefc10k)
import dc_common as DC  # noqa: E402

RD, HC, AT = G.RD, G.HC, G.AT
HBX, V1X, HB, V1 = "H_RQ50KHBX", "H_RQ50KV1X", "H_RQ50KHB", "H_RQ50KV1"
RD.CARD, RD.PRE = "PREREG_V8F_PROOF_ADD159", "DEBIASCLOSE10K"
RD.NEW_ARMS = (HBX, V1X, HB, V1)
RD.ALL_ARMS = RD.NEW_ARMS + (RD.SPREAD_ARM,)
RD.PAIRS = {"DX": (HBX, V1X), "RV": (V1X, V1), "RB": (HBX, HB), "DO": (HB, V1)}
RD.CONSEQUENCE = "card ADD159 section 4: combined with the P30 reads by combine_debiasclose.py"
RD.DEFAULT_QUEUE = os.path.join(HERE, "box2_debiasclose_queue.py")
G.TABLES.update({HBX: G.TABLES[HB], V1X: G.TABLES[V1]})
G.PIN_OF.update({HBX: "hb_table", V1X: "head_table"})
FED = (HBX, V1X, HB, V1)
QHK = G._load("q_hk_for_dc", os.path.join(HK, "box2_headconst_queue.py"))


def c_k1(a, seeds, queue):
    """k1 (card section 5): HELDOUT.json passed with 11,623 frames; HB_TABLE equals its rebuild from HEAD_TABLE and B; both pins; plus the reader pairing."""
    h = HC.jl(os.path.join(HK, "heldout", "HELDOUT.json")) or {}
    c = h.get("constants") or {}
    k1 = {"heldout_controls_all_pass": h.get("controls_all_pass") is True, "B": c.get("B"), "frames": c.get("frames")}
    ok = k1["heldout_controls_all_pass"] and c.get("frames") == 11623
    if ok:
        with np.load(G.TABLES[V1]) as z:
            head = {k: z[k] for k in ("clip_index", "frame", "est")}
        rb = AT.tables(head, c["K_HO"], c["B"])["HB"]
        with np.load(G.TABLES[HB]) as z:
            k1["hb_equal_rebuilt"] = bool(all(np.array_equal(z[k], rb[k], equal_nan=True) for k in ("clip_index", "frame", "est")))
        ok &= k1["hb_equal_rebuilt"]
    k1["hb_pin_equal"] = HC.sha(G.TABLES[HB]) == queue.PINNED_SHA["hb_table"]
    k1["head_pin_equal"] = HC.sha(G.TABLES[V1]) == queue.PINNED_SHA["head_table"]
    k1["PASS"] = bool(ok and k1["hb_pin_equal"] and k1["head_pin_equal"])
    rd = DC.c_reader(a.pull, seeds, (HBX, V1X), (HB, V1), RD.key_of)
    return {"k1": k1, "reader_pairing": rd, "PASS": bool(k1["PASS"] and rd["PASS"])}


def c_fed_card(a, seeds, queue):
    per = {arm: HC.c_fed(a.pull, seeds, (arm,), G.TABLES[arm], queue.PINNED_SHA[G.PIN_OF[arm]]) for arm in FED}
    return {"per_arm": per, "PASS": all(v["PASS"] for v in per.values())}


class _All:
    def __init__(self, q):
        self.q, self.PINNED_SHA = q, q.PINNED_SHA

    def build_runs(self, *a, **k):
        return self.q.build_runs() + QHK.build_runs() + G.QHC.build_runs()


def c_runs_card(a, seeds, queue):
    return G._orig_c_runs(a, seeds, _All(queue))


RD.c_k1, RD.c_fed_card, RD.c_runs_card = c_k1, c_fed_card, c_runs_card


def judge(blocks):
    out, names = {}, {}
    for nm, b in blocks.items():
        u = HC.u_word(b["headway"]["U"])
        names[nm] = "DEBIASCLOSE10K-%s-U-%s" % (nm, u)
        out[nm] = {"U": u, "C": HC.u_word(b["headway"]["C"]), "F": HC.u_word(b["headway"]["F"]),
                   "families_WORSE": [f for f in RD.FAMS if b["families"][f] == "WORSE"], "families_BETTER": [f for f in RD.FAMS if b["families"][f] == "BETTER"],
                   "families": b["families"], "consequence": RD.CONSEQUENCE}
    return out, names


RD.judge = judge

if __name__ == "__main__":
    sys.argv += [] if "--r1" in sys.argv else ["--r1", "unused"]
    sys.exit(RD.main())
