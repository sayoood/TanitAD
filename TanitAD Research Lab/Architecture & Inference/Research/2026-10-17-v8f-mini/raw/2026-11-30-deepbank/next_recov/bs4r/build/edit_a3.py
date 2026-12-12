"""edit_a3.py -- hand edits on bs4_engine.py: the BS4 - BS pair beside BS4 - T9r (the B-s files of next_recov/bsr read in place, only when BS_BLOCK_CHECK.json says EQUAL)."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/bs4_engine.py"
s = open(P, encoding="utf-8", newline="").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)


rep('''KINDS = ("T9r", "BS4")
AG.KINDS = KINDS
C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1")
ROOT = {"T9r": NR + "/bhd/out/t1", "BS4": HERE + "/out/t1"}
''', '''

def bs_pair_on(path=None):
    """the BS4 - BS pair is read only when the B-s rollout files are the frozen ones: BS_BLOCK_CHECK.json (written by the driver from mm_bs/bs_block_manifest.py check) says equal.  A missing / unreadable record = off."""
    try:
        return json.load(open(path or HERE + "/BS_BLOCK_CHECK.json", encoding="utf-8")).get("equal") is True
    except (OSError, ValueError, AttributeError):
        return False


BS_ON = bool(bs_pair_on() and "--no-bs" not in sys.argv)
KINDS = ("T9r", "BS4") + (("BS",) if BS_ON else ())
AG.KINDS = KINDS
C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1") + (("BS_s0", "BS_s1") if BS_ON else ())
ROOT = {"T9r": NR + "/bhd/out/t1", "BS4": HERE + "/out/t1", "BS": NR + "/bsr/out/t1"}
''')
rep('''def pairs_list():
    return [(f"{age}:BS4_minus_T9r", LR.run("BS4", age), LR.run("T9r", age)) for age in ("aged", "fresh")]
''', '''def pairs_list():
    out = [(f"{age}:BS4_minus_T9r", LR.run("BS4", age), LR.run("T9r", age)) for age in ("aged", "fresh")]
    if BS_ON:                                                 # the weight's own effect: the same engines, BS4 minus the B-s arm; the floor stays T9r's spread over seeds
        out += [(f"{age}:BS4_minus_BS", LR.run("BS4", age), LR.run("BS", age)) for age in ("aged", "fresh")]
    return out
''')
rep('''        pa = {"aged:BS4_minus_T9r": (A["BS4"], A["T9r"])}''', '''        pa = {"aged:BS4_minus_T9r": (A["BS4"], A["T9r"])}
        if BS_ON:
            pa["aged:BS4_minus_BS"] = (A["BS4"], A["BS"])''')
rep('''        pf = {"fresh:BS4_minus_T9r": (F["BS4"], F["T9r"])}''', '''        pf = {"fresh:BS4_minus_T9r": (F["BS4"], F["T9r"])}
        if BS_ON:
            pf["fresh:BS4_minus_BS"] = (F["BS4"], F["BS"])''')
rep('usage: python -I bs4_engine.py [--dry]"""', 'The beside pair BS4 - BS (PREREG_L2_BS4) is added when BS_BLOCK_CHECK.json says EQUAL (the B-s files are read in place from next_recov/bsr, never written); `--no-bs` leaves it out.\nusage: python -I bs4_engine.py [--dry] [--no-bs]"""')
rep('"note": "BESIDE ONLY; names nothing; pair BS4 - T9r; floor = spread of T9r over seeds 0,1"', '"note": "BESIDE ONLY; names nothing; pairs BS4 - T9r" + (" and BS4 - BS" if BS_ON else "") + "; floor = spread of T9r over seeds 0,1", "bs_pair_read": BS_ON')
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
