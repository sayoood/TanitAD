#!/usr/bin/env python3
"""patch_db.py -- makes dscale10k_check_db.py from lever 3's dscale10k_check_l3.py. Adds the arm kind T6 (T6_s0, T6_s1; DEEPBANK card section 2) and nothing else.
T6 = RH-like, 3,000 steps, warmup 100, the L3 init rule (<root>/init/UE_sK/A/ckpt_last.pt), the bank path rule .../deepbank/bank/s{seed}, the pair T6_sK <-> D3K_sK (own function: --out, --dagger-bank and
--dagger-bank-sha256 only), and ONE new check for T6 only: bank.json common.ticks == [1, 2, 3] (inside C-BANK). D3K / D9K behave exactly as in the l3 checker.
Every edit is ASSERTED: the old text must occur exactly once, or the patch stops.
usage: patch_db.py <in: dscale10k_check_l3.py> <out: dscale10k_check_db.py>"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8", newline="").read()
sha8 = hashlib.sha256(s.encode("utf-8")).hexdigest()[:8]
n_edits = 0


def sub(old, new):
    global s, n_edits
    assert s.count(old) == 1, f"patch anchor occurs {s.count(old)} times (need exactly 1): {old[:90]!r}"
    s = s.replace(old, new)
    n_edits += 1


# 1. lineage
sub('"""[LEVER3 build: dscale10k_check_l3.py',
    f'"""[DEEPBANK build: dscale10k_check_db.py = dscale10k_check_l3.py {sha8} + the arms T6_s0 / T6_s1 and the C-BANK ticks check (patch_db.py); PREREG_V8F_DEEPBANK_DRAFT]\n[LEVER3 build: dscale10k_check_l3.py')

# 2. the merge tool sits in lever 3's kit, not beside this file
sub('''    sys.path.insert(0, HERE)
import dscale10k_merge as M  # noqa: E402''',
    '''    sys.path.insert(0, HERE)
_L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"           # DEEPBANK: dscale10k_merge.py stays in lever 3's kit (appended: this folder wins)
if _L3KIT not in sys.path:
    sys.path.append(_L3KIT)
import dscale10k_merge as M  # noqa: E402''')

# 3. the kind: every L3_KINDS branch (init path, literal steps / warmup, bank path + readout, RH_LIKE, stage-B steps, pair dispatch) now covers T6
sub('L3_KINDS = ("D3K", "D9K")\n', 'L3_KINDS = ("D3K", "D9K", "T6")                      # DEEPBANK: T6 = D3K\'s argv with the 6 s bank (--ticks 1,2,3); every L3_KINDS branch applies to it\n')
sub('L3_STEPS = {"D3K": 3000, "D9K": 9000}\n', 'L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000}\n')
sub('L3_ARMS = {"D3K_s0": ("D3K", 0), "D3K_s1": ("D3K", 1), "D9K_s0": ("D9K", 0), "D9K_s1": ("D9K", 1)}\n',
    'L3_ARMS = {"D3K_s0": ("D3K", 0), "D3K_s1": ("D3K", 1), "D9K_s0": ("D9K", 0), "D9K_s1": ("D9K", 1), "T6_s0": ("T6", 0), "T6_s1": ("T6", 1)}\n')

# 4. the bank path rule of T6
sub('''            if not bk3.endswith(f"/bank/s{seed}") or "/bank_k/" in bk3:''',
    '''            if not bk3.endswith(f"/bank/s{seed}") or "/bank_k/" in bk3 or (kind == "T6" and not bk3.endswith(f"/deepbank/bank/s{seed}")):      # DEEPBANK: T6 trains on .../deepbank/bank/s<seed>, never lever 3's bank''')

# 5. the ticks check (T6 only) + the T6 pair
sub('''def rh_bank_generator_problems(bank_dir, declared_sha: str, token: str, kappa: str = RH_KAPPA) -> list:''',
    '''T6_TICKS = [1, 2, 3]


def t6_ticks_problems(bank_dir, kind, b=None) -> list:
    """DEEPBANK C-BANK: a T6 arm's bank.json ``common.ticks`` must equal [1, 2, 3] (the generator's --ticks 1,2,3: own states at 2, 4 and 6 s). A T6 arm on a 2-tick bank (lever 3's: no ``ticks`` key, or [1, 2])
    is refused. Other kinds: no check (D3K / D9K behave as before). ``b`` = the parsed bank.json (else read from ``bank_dir``)."""
    if kind != "T6":
        return []
    if b is None:
        bj = os.path.join(bank_dir or "", "bank.json")
        if not os.path.isfile(bj):
            return [f"T6 ticks: no bank.json under {bank_dir!r}"]
        b = json.load(open(bj, encoding="utf-8"))
    ticks = (b.get("common") or {}).get("ticks")
    if not (isinstance(ticks, list) and len(ticks) == len(T6_TICKS) and all(type(x) is int for x in ticks) and ticks == T6_TICKS):
        return [f"T6 ticks: bank.json common.ticks reads {ticks!r}, the card's T6 bank is {T6_TICKS} (a 2-tick bank is lever 3's, not T6's)"]
    return []


def rh_bank_generator_problems(bank_dir, declared_sha: str, token: str, kappa: str = RH_KAPPA) -> list:''')
sub('''put("C-BANK", bank_problems(bank_dir, init, dry), n_shards=BANK_SHARDS)''',
    '''put("C-BANK", bank_problems(bank_dir, init, dry) + t6_ticks_problems(bank_dir, kind), n_shards=BANK_SHARDS)''')
sub('''def l3_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:''',
    '''def t6_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T6 arm: its pair is D3K of the SAME seed. Same flag set and equal values EXCEPT ``--out`` (each its own, naming its arm), ``--dagger-bank`` (T6: .../deepbank/bank/s<seed>; D3K: the lever-3
    bank, not deepbank) and ``--dagger-bank-sha256`` (must differ). Steps (3,000 both), init, dose, seed, readout token and kappa are therefore the same. The stock rollhist_pair_check.py (RH <-> B0: B0 has no
    bank and --dagger-p 0) cannot take this pair and is not run."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T6":
        return [f"{arm!r} is not a T6 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    skip = ("--out", "--dagger-bank", "--dagger-bank-sha256")
    for f in sorted(set(a) ^ set(b)):
        bad.append(f"flag {f} is on only one side of the T6 <-> D3K pair")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f not in skip:
            bad.append(f"flag {f}: {a[f]} differs from the pair's {b[f]} (the pair differs in --out, --dagger-bank and --dagger-bank-sha256 only)")
    if a.get("--steps") != ["3000"] or b.get("--steps") != ["3000"]:
        bad.append(f"--steps reads {a.get('--steps')} / the pair's {b.get('--steps')}, expected ['3000'] on both")
    if f"/D3K_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /D3K_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    ka, kb = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/"), _norm_path((b.get("--dagger-bank") or [""])[0]).rstrip("/")
    if not ka.endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"the arm's --dagger-bank {ka!r} is not .../deepbank/bank/s{seed}")
    if not kb.endswith(f"/bank/s{seed}") or "/deepbank/" in kb:
        bad.append(f"the pair's --dagger-bank {kb!r} is not lever 3's .../bank/s{seed}")
    if a.get("--dagger-bank-sha256") == b.get("--dagger-bank-sha256"):
        bad.append("the pair has the same --dagger-bank-sha256 as the arm (two different banks)")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def l3_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    if arm in RH_ARMS and RH_ARMS[arm][0] == "T6":                                       # DEEPBANK: the T6 <-> D3K pair
        return t6_pair_problems(toks, pair_toks, arm, token)
    return _l3_pair_problems(toks, pair_toks, arm, token)


def _l3_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:''')

open(dst, "w", encoding="utf-8", newline="").write(s)
print(f"patched {n_edits} anchors: {src} ({sha8}) -> {dst}")
