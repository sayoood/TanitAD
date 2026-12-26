"""read_headconst10k.py -- card PREREG_V8F_PROOF_ADD154 (HEADCONST10K): the grid141 read. read_rulefc10k.py (card ADD144) as a module, NOT edited, as in card ADD152.
Amendment 1 (9c88b4fb). Pairs VK = H_RQ50KV1 - H_RQ50KKH (primary), VM = H_RQ50KV1 - H_RQ50KM1, HE = H_RQ50KHB - H_RQ50KE1, HV = H_RQ50KHB - H_RQ50KV1
(beside); bar: spread of H_RQ50KE1. Controls: k1 (HELDOUT.json passed; every table equals its rebuild; pins), r4 runs (argv equal to the card ADD154 or ADD152 queue
row), r4 partner (box-2 sha list of H_RQ50KE1), later looks q = 1..9, k3 fed values (every arm against its own table), the landed readers' controls. Tier T1-kin/hb0.2; never driving performance.
Usage: python read_headconst10k.py --pull PULL --read-dir D --out OUT.json --partners-sha SHA.txt --tracks native_tracks.pt [--skip-engines]"""
import importlib.util
import inspect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RF = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, RF)
sys.path.insert(0, os.path.join(RF, "hc"))
sys.path.insert(0, HERE)
import hc_common as HC  # noqa: E402
import read_rulefc10k as RD  # noqa: E402

RD.CARD, RD.PRE, RD.SPREAD_ARM = "PREREG_V8F_PROOF_ADD154", "HEADCONST10K", "H_RQ50KE1"
RD.FC_ARMS = ()
RD.NEW_ARMS = ("H_RQ50KKH", "H_RQ50KM1", "H_RQ50KHB", "H_RQ50KV1")
RD.ALL_ARMS = RD.NEW_ARMS + (RD.SPREAD_ARM,)
RD.PAIRS = {"VK": ("H_RQ50KV1", "H_RQ50KKH"), "VM": ("H_RQ50KV1", "H_RQ50KM1"), "HE": ("H_RQ50KHB", RD.SPREAD_ARM), "HV": ("H_RQ50KHB", "H_RQ50KV1")}
RD.CONSEQUENCE = "card ADD154 section 5: combined with the P30 read by combine_headconst.py"
RD.DEFAULT_QUEUE = os.path.join(HERE, "box2_headconst_queue.py")
TABLES = {"H_RQ50KKH": os.path.join(HERE, "table", "KHO_TABLE.npz"), "H_RQ50KM1": os.path.join(HERE, "table", "KM1_TABLE.npz"),
          "H_RQ50KHB": os.path.join(HERE, "table", "HB_TABLE.npz"), "H_RQ50KV1": os.path.join(RF, "hc", "table", "HEAD_TABLE.npz")}
PIN_OF = {"H_RQ50KKH": "kho_table", "H_RQ50KM1": "km1_table", "H_RQ50KHB": "hb_table", "H_RQ50KV1": "head_table"}
import mk_am1_tables as AT  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


QHC = _load("q_hc_for_hk", os.path.join(RF, "hc", "box2_headclose_queue.py"))


def c_k1(a, seeds, queue):
    """k1 (amendment 1): the held-out job passed; each table equals its rebuild from HEAD_TABLE and HELDOUT.json; the tables' sha256 equal the queue's pins."""
    h = HC.jl(os.path.join(HERE, "heldout", "HELDOUT.json")) or {}
    c = h.get("constants") or {}
    out = {"heldout_controls_all_pass": h.get("controls_all_pass") is True, "K_HO": c.get("K_HO"), "L_HO": c.get("L_HO"), "B": c.get("B"), "frames": c.get("frames")}
    ok = out["heldout_controls_all_pass"] and c.get("frames") == 11623
    if ok:
        with np.load(TABLES["H_RQ50KV1"]) as z:
            head = {k: z[k] for k in ("clip_index", "frame", "est")}
        rb = AT.tables(head, c["K_HO"], c["B"])
        for arm, key in (("H_RQ50KKH", "KHO"), ("H_RQ50KM1", "KM1"), ("H_RQ50KHB", "HB")):
            with np.load(TABLES[arm]) as z:
                same = all(np.array_equal(z[k], rb[key][k], equal_nan=True) for k in ("clip_index", "frame", "est"))
            pin = HC.sha(TABLES[arm]) == queue.PINNED_SHA[PIN_OF[arm]]
            out[arm] = {"equal_rebuilt": bool(same), "sha_equals_pin": bool(pin)}
            ok &= same and pin
    out["head_pin_equal"] = queue.PINNED_SHA["head_table"] == HC.sha(TABLES["H_RQ50KV1"])
    out["PASS"] = bool(ok and out["head_pin_equal"])
    return out


def c_later(a, seeds):
    per, ok = {}, True
    for m in seeds:
        for arm in RD.ALL_ARMS:
            key = RD.key_of(arm, m)
            p = os.path.join(a.pull, key, "ticks", "rule_log_mid_%s.npz" % key)
            got = None
            if os.path.isfile(p):
                with np.load(p, allow_pickle=True) as z:
                    got = sorted(set(int(x) for x in z["q"]))
            per[key] = {"q_values": got, "PASS": got == list(range(1, 10))}
            ok &= got == list(range(1, 10))
    return {"per_run": per, "PASS": bool(ok and per)}


def c_fed_card(a, seeds, queue):
    per = {arm: HC.c_fed(a.pull, seeds, (arm,), TABLES[arm], queue.PINNED_SHA[PIN_OF[arm]]) for arm in TABLES}
    return {"per_arm": per, "PASS": all(v["PASS"] for v in per.values())}


class _Both:
    def __init__(self, q):
        self.q, self.PINNED_SHA = q, q.PINNED_SHA

    def build_runs(self, *a, **k):
        return self.q.build_runs() + QHC.build_runs()


_orig_c_runs = RD.c_runs


def c_runs_card(a, seeds, queue):
    return _orig_c_runs(a, seeds, _Both(queue))


RD.c_k1, RD.c_later, RD.c_fed_card, RD.c_runs_card = c_k1, c_later, c_fed_card, c_runs_card
_src = inspect.getsource(RD.evaluate)
_old = 'C = {"r1": c_r1(a.r1), "r4_runs": c_runs(a, seeds, queue), "r4_partner": c_partner(a, seeds)}'
assert _src.count(_old) == 1
_src = _src.replace(_old, 'C = {"k1_constant": c_k1(a, seeds, queue), "r4_runs": c_runs_card(a, seeds, queue), "r4_partner": c_partner(a, seeds), '
                          '"later_looks": c_later(a, seeds), "k3_fed": c_fed_card(a, seeds, queue)}')
exec(compile(_src, RD.__file__, "exec"), RD.__dict__)


def judge(blocks):
    out, names = {}, {}
    for nm, b in blocks.items():
        u = HC.u_word(b["headway"]["U"])
        names[nm] = "HEADCONST10K-%s-U-%s" % (nm, u)
        out[nm] = {"U": u, "C": HC.u_word(b["headway"]["C"]), "F": HC.u_word(b["headway"]["F"]),
                   "families_WORSE": [f for f in RD.FAMS if b["families"][f] == "WORSE"], "families_BETTER": [f for f in RD.FAMS if b["families"][f] == "BETTER"],
                   "families": b["families"], "consequence": RD.CONSEQUENCE}
    return out, names


RD.judge = judge

if __name__ == "__main__":
    sys.argv += [] if "--r1" in sys.argv else ["--r1", "unused"]
    sys.exit(RD.main())
