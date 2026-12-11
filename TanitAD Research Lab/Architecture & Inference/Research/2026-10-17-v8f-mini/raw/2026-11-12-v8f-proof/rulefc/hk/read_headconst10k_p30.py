"""read_headconst10k_p30.py -- card PREREG_V8F_PROOF_ADD154 with amendment 1 (9c88b4fb), HEADCONST10K: the age read, one pair per process (--pair):
VK-P30 = H_RQ50KV1_P30 - H_RQ50KKH_P30 (primary), VM-P30 = H_RQ50KV1_P30 - H_RQ50KM1_P30, HE-P30 = H_RQ50KHB_P30 - H_RQ50KE1_P30, HV-P30 = H_RQ50KHB_P30 - H_RQ50KV1_P30
(beside); bar: spread of the pair's second arm. Card ADD147's age read (rulefc/e1a/read_rulee1a10k.py) imported as a module and NOT edited, with the overrides of card
ADD152's age read: the RRe arms run the wrapper rzgfhqet, H_RQ50KE1_P30 runs rzgfhq (form RR); later looks q = 1..9 in both; k1 and k3 added. Tier T1-kin/hb0.2; never
driving performance.
Usage: python read_headconst10k_p30.py --pair VK|VM|HE|HV --pull PULL --read-dir D --out OUT.json --partners-sha SHA.txt --tracks native_tracks.pt [--skip-engines]
PULL holds both arms' runs and H_RLcA_P0_s* (the n1 control of card ADD140 amendment 2). SHA.txt: box-2 sha list of the second arm's files, "<sha> <run key>/<path>"."""
import inspect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(RF, "hc"))
sys.path.insert(0, os.path.join(RF, "e1a"))
import hc_common as HC  # noqa: E402
import read_headconst10k as G  # noqa: E402  (k1 and the tables)
import read_rulee1a10k as E  # noqa: E402

M = E.M
QHC = os.path.join(RF, "hc", "box2_headclose_queue.py")       # rows of H_RQ50KV1_P30 (card ADD152)
QHK = os.path.join(HERE, "box2_headconst_queue.py")           # rows of the amendment-1 arms (this card)
QE1 = os.path.join(RF, "e1a", "box2_rulee1a_queue.py")        # rows of H_RQ50KE1_P30 (card ADD147)
PAIRS = {"VK": ("H_RQ50KV1_P30", "H_RQ50KKH_P30", QHC, QHK), "VM": ("H_RQ50KV1_P30", "H_RQ50KM1_P30", QHC, QHK),
         "HE": ("H_RQ50KHB_P30", "H_RQ50KE1_P30", QHK, QE1), "HV": ("H_RQ50KHB_P30", "H_RQ50KV1_P30", QHK, QHC)}
RRE = ("RRe", "K", 30, "deadreckon", "30", "plan", 1, 0.2)
RR = ("RR", "K", 30, "deadreckon", "30", "plan", 1, 0.2)
PAIR, NEW, PART, TABLES = None, None, None, {}


def base_of(arm):
    return arm[:-len("_P30")]


def is_table_arm(arm):
    return base_of(arm) in G.TABLES


def configure(pair):
    global PAIR, NEW, PART, TABLES
    PAIR = pair
    NEW, PART, qn, qp = PAIRS[pair]
    E.CARD, E.PRE, E.NEW, E.PART = "PREREG_V8F_PROOF_ADD154", "HEADCONST10K-%s-P30" % pair, NEW, PART
    E.SPEC = {arm: (RRE if is_table_arm(arm) else RR) for arm in (NEW, PART)}
    M.NEW_ARMS, M.PARTNER_ARMS, M.FRESH_ARMS = (NEW,), (PART,), ()
    M.P_ARMS = (NEW, PART)
    M.ALL_ARMS = M.P_ARMS
    M.R3_PAIR, M.SPREAD_ARM_R3 = (NEW, PART), PART
    M.DEFAULT_QUEUE, M.DEFAULT_PARTNER_QUEUE = qn, qp
    M.WRAPPER_OF = {arm: "v8f_t1_eval_reader_rule_rzgfhqet.py" for arm in (NEW, PART) if is_table_arm(arm)}
    TABLES = {arm: G.TABLES[base_of(arm)] for arm in (NEW, PART) if is_table_arm(arm)}


_q2 = inspect.getsource(M.q2_argv)
_old = 'base == ("v8f_t1_eval_reader_rule_rzgfhq.py" if arm in P_ARMS else "v8f_t1_eval_reader_rule_rzgfh.py")'
assert _q2.count(_old) == 1
_q2 = _q2.replace(_old, 'base == (WRAPPER_OF.get(arm, "v8f_t1_eval_reader_rule_rzgfhq.py") if arm in P_ARMS else "v8f_t1_eval_reader_rule_rzgfh.py")')
exec(compile(_q2, "<q2_argv, card ADD154: the RRe arms run rzgfhqet>", "exec"), M.__dict__)


def c_later(a, seeds):
    per, ok = {}, True
    for m in seeds:
        for arm in (NEW, PART):
            key = M.key_of(arm, m)
            p = os.path.join(a.pull, key, "ticks", "rule_log_mid_%s.npz" % key)
            got = None
            if os.path.isfile(p):
                with np.load(p, allow_pickle=True) as z:
                    got = sorted(set(int(x) for x in z["q"]))
            per[key] = {"q_values": got, "PASS": got == list(range(1, 10))}
            ok &= got == list(range(1, 10))
    return {"per_run": per, "PASS": bool(ok and per)}


def c_k1(a, seeds):
    return G.c_k1(a, seeds, E.B.load_queue(QHK))


def c_fed_card(a, seeds):
    q = E.B.load_queue(QHK)
    per = {arm: HC.c_fed(a.pull, seeds, (arm,), TABLES[arm], q.PINNED_SHA[G.PIN_OF[base_of(arm)]]) for arm in TABLES}
    return {"per_arm": per, "PASS": bool(per) and all(v["PASS"] for v in per.values())}


E.c_later, E.c_k1, E.c_fed_card = c_later, c_k1, c_fed_card
_src = inspect.getsource(E.evaluate)
_old = '"q3_partners": M.q3_partners(a, seeds), "later_looks": c_later(a, seeds),'
assert _src.count(_old) == 1
_src = _src.replace(_old, '"q3_partners": M.q3_partners(a, seeds), "later_looks": c_later(a, seeds), "k1_constant": c_k1(a, seeds), "k3_fed": c_fed_card(a, seeds),')
exec(compile(_src, E.__file__, "exec"), E.__dict__)


def judge(blk):
    u, c = HC.u_word(blk["headway"]["U"]), HC.u_word(blk["headway"]["C"])
    return ({"U": u, "C": c, "F": HC.u_word(blk["headway"]["F"]), "families_WORSE": [f for f in E.FAMS if blk["families"][f] == "WORSE"],
             "families_BETTER": [f for f in E.FAMS if blk["families"][f] == "BETTER"], "families": blk["families"],
             "consequence": "card ADD154 section 5: combined with the grid141 read by combine_headconst.py"}, "HEADCONST10K-%s-P30-U-%s" % (PAIR, u))


E.judge = judge

if __name__ == "__main__":
    i = sys.argv.index("--pair")
    configure(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    sys.exit(E.main())
