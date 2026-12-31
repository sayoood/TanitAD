"""mk_a194.py -- card ADD194 (ROADOUT) kit = the ADD193 kit with counted replacements.
Writes kit/b2_a194_chain.py, kit/gate_token_a194.py, kit/read_a194.py. Every replacement must match its count, or the build stops.
Usage: mk_a194.py CARD_SHA   (the frozen card's sha256; the chain checks the card on box 2)."""
import hashlib, sys

K3 = "C:/Users/Admin/v8proof_a186_drive/a193/kit"
K4 = "C:/Users/Admin/v8proof_a186_drive/a194/kit"
CARD_SHA = sys.argv[1]
assert len(CARD_SHA) == 64
URB_SHA = "25f7e8af74e9251f1544fe14f39decd70656eb21ebc30102d80e1dd9fabae8c4"
URB_MAN = "a498c7199cb96c1411649790977655c719a15632fa825cbb1ae6a8c33066d3a8"
DAY_SHA = "2d8b87b5bc9e1ea22d61a2c424eb737e6e63497204a7d0e5d0d336b3485b9d3f"
DAY_MAN = "a7d7d3caae8064b9bb23e71b35db0988a314c51ec9882fc666d3f5e20a3a813f"


def rep(t, pairs):
    for a, b, n in pairs:
        c = t.count(a)
        assert c == n, (c, n, a[:80])
        t = t.replace(a, b)
    return t


def out(name, t):
    open(f"{K4}/{name}", "w", encoding="utf-8", newline="\n").write(t)
    print(name, hashlib.sha256(t.encode("utf-8")).hexdigest())


# ---------------------------------------------------------------- chain
t = open(f"{K3}/b2_a193_chain.py", encoding="utf-8").read()
t = rep(t, [
    ('card ADD193 (NIGHTOUT, PREREG_V8F_PROOF_ADD193.md, frozen)', 'card ADD194 (ROADOUT, PREREG_V8F_PROOF_ADD194.md, frozen)', 1),
    ('own-state bank of each frozen parent; gate+train DAG_s, T1 dump; gate+train FLATDAG_s, T1 dump;\nthen the seed\'s bank shards are deleted',
     'then per parent: its own-state bank, gate+train of its fine-tune (DAG_s from HIER_s, FLATDAG_s from FLAT_s), T1 dump,\nand that bank\'s shards are deleted (ADD194: one bank on disk at a time)', 1),
    ('night-free', 'urban-only', 4),
    ('2,412 clips reachable', '2,927 clips reachable', 1),
    ('ROOT = B2 + "/a193"', 'ROOT = B2 + "/a194"', 1),
    ('TREE = ROOT + "/tree"', 'TREE = B2 + "/a193/tree"', 1),
    ('TREE_LIST = KIT + "/tree_a193.tar.sha256list"', 'TREE_LIST = B2 + "/a193/kit/tree_a193.tar.sha256list"   # ADD194 reads the a193 tree, unchanged', 1),
    ('CACHE = ROOT + "/cache_day"', 'CACHE = ROOT + "/cache_urban"', 1),
    ('REFCK = ROOT + "/ref/stopbal_BAL-NULL_s0/ckpt_last.pt"', 'REFCK = B2 + "/a193/ref/stopbal_BAL-NULL_s0/ckpt_last.pt"', 1),
    ('open(ROOT + "/ref/REF_SHA256.txt")', 'open(B2 + "/a193/ref/REF_SHA256.txt")', 1),
    ('os.environ.get("A193_SEEDS"', 'os.environ.get("A194_SEEDS"', 1),
    ('CARD = KIT + "/PREREG_V8F_PROOF_ADD193.md"', 'CARD = KIT + "/PREREG_V8F_PROOF_ADD194.md"', 1),
    ('CARD_SHA = "adaae67012640f90faaa15f318efde5a5b61ee4d644f04afa5108a38b325c107"', f'CARD_SHA = "{CARD_SHA}"', 1),
    (f'DAY_MANIFEST_SHA = "{DAY_MAN}"', f'DAY_MANIFEST_SHA = "{URB_MAN}"', 1),
    (f'DAY_SHA = "{DAY_SHA}"', f'DAY_SHA = "{URB_SHA}"', 1),
    ('N_DAY = 2412', 'N_DAY = 2927', 1),
    ('OWNER = "A193"', 'OWNER = "A194"', 1),
    ('line = f"[a193 {ts()}] {msg}"', 'line = f"[a194 {ts()}] {msg}"', 1),
    ('"gate_token_a193.py"', '"gate_token_a194.py"', 1),
    ('KIT + "/gate_token_a193.py"', 'KIT + "/gate_token_a194.py"', 1),
    ('KIT + "/day/manifest.jsonl"', 'KIT + "/road/manifest.jsonl"', 2),
    ('ROOT + "/A193_CHAIN.DONE"', 'ROOT + "/A194_CHAIN.DONE"', 1),
    ('writes ROOT/A193_CHAIN.DONE', 'writes ROOT/A194_CHAIN.DONE', 1),
    ('def drop_bank_shards(s):\n    for k in ("HIER", "FLAT"):',
     'def drop_bank_shards(s, kinds=("HIER", "FLAT")):\n    for k in kinds:', 1),
    ('    log(f"seed {s}: bank shards deleted (logged in DELETIONS.log)")',
     '    log(f"seed {s}: bank shards of {\'/\'.join(kinds)} deleted (logged in DELETIONS.log)")', 1),
    ('            for k in ("HIER", "FLAT"):\n                bank_arm(k, s)\n'
     '            for k in ("DAG", "FLATDAG"):\n'
     '                gate_arm(k, s); train_arm(k, s); t1dump(f"{RUN}/{k}_s{s}/ckpt_last.pt", f"{k}_s{s}"); log(f"ARM DONE {k}_s{s}"); status("RUNNING", f"{k}_s{s} done")\n'
     '            if not done(f"banks_dropped_s{s}"):\n                drop_bank_shards(s); mark(f"banks_dropped_s{s}")\n',
     '            for p, k in (("HIER", "DAG"), ("FLAT", "FLATDAG")):   # ADD194: bank one parent, fine-tune its child, drop that bank\n'
     '                bank_arm(p, s)\n'
     '                gate_arm(k, s); train_arm(k, s); t1dump(f"{RUN}/{k}_s{s}/ckpt_last.pt", f"{k}_s{s}"); log(f"ARM DONE {k}_s{s}"); status("RUNNING", f"{k}_s{s} done")\n'
     '                if not done(f"bank_dropped_{p}_s{s}"):\n                    drop_bank_shards(s, (p,)); mark(f"bank_dropped_{p}_s{s}")\n', 1),
])
for bad in ("a193/runs", "a193/t1", "a193/bank", "A193", "ADD193", "/a193\""):
    assert bad not in t, bad
out("b2_a194_chain.py", t)

# ---------------------------------------------------------------- gate token
g = open(f"{K3}/gate_token_a193.py", encoding="utf-8").read()
g = rep(g, [
    (f'DAY_SHA = "{DAY_SHA}"   # ADD193: the night-free set (2,412 clips)', f'DAY_SHA = "{URB_SHA}"   # ADD194: the urban-only set (2,927 clips)', 1),
    ('# ADD193: --steps-mult 4 on the smaller set', '# ADD194: --steps-mult 4 on the smaller set', 1),
    ('!= (2412, 0)', '!= (2927, 0)', 2),
    ('the night-free set {DAY_SHA[:12]}', 'the urban-only set {DAY_SHA[:12]}', 1),
    ('"prereg": "PREREG_V8F_PROOF_ADD193"', '"prereg": "PREREG_V8F_PROOF_ADD194"', 1),
])
assert "2412" not in g and "ADD193" not in g
out("gate_token_a194.py", g)

# ---------------------------------------------------------------- reader
r = open(f"{K3}/read_a193.py", encoding="utf-8").read()
r = rep(r, [
    ('read_a193.py T1_ROOT CHAIN_ROOT STRATA_JSON CLIPNAMES OUT HIERREP_CODE_DIR [A192_RESULT] -- card ADD193 (NIGHTOUT) reader.',
     'read_a194.py T1_ROOT CHAIN_ROOT STRATA_JSON CLIPNAMES OUT HIERREP_CODE_DIR [A192_RESULT] -- card ADD194 (ROADOUT) reader.', 1),
    (f'DAY_SHA = "{DAY_SHA}"', f'DAY_SHA = "{URB_SHA}"', 1),
    ('NIGHTOUT-', 'ROADOUT-', 4),
    ('    miss = [c for c in cl if c not in meta or not meta[c].get("daynight_clock")]\n'
     '    dn = np.array([meta[c]["daynight_clock"] if c in meta else "" for c in cl])\n'
     '    G = {"night": dn == "night", "day": dn == "day", "all": np.ones(nE, bool)}\n',
     '    miss = [c for c in cl if c not in meta or not meta[c].get("road_class")]\n'
     '    rc = np.array([meta[c]["road_class"] if c in meta else "" for c in cl])\n'
     '    G = {"heldout": (rc == "highway") | (rc == "intersection"), "seen": rc == "urban", "highway": rc == "highway", "intersection": rc == "intersection",\n'
     '         "all": np.ones(nE, bool)}\n', 1),
    ('"card": "ADD193"', '"card": "ADD194"', 1),
    ('            e = d[:, gs.index("night")] - d[:, gs.index("day")]\n'
     '            o[key]["inter_night_minus_day"] = {"D": o[key]["night"]["D"] - o[key]["day"]["D"]',
     '            e = d[:, gs.index("heldout")] - d[:, gs.index("seen")]\n'
     '            o[key]["inter_heldout_minus_seen"] = {"D": o[key]["heldout"]["D"] - o[key]["seen"]["D"]', 1),
    ('v.get("n_clips") == 2412', 'v.get("n_clips") == 2927', 1),
    ('(counts["night"], counts["day"]) == (65, 76)', '(counts["heldout"], counts["seen"], counts["highway"], counts["intersection"]) == (49, 92, 23, 26)', 1),
    ('"row": "night, DAG - FLATDAG, heading_mae_deg", **P["heading_mae_deg"]["night"]', '"row": "heldout (highway + intersection), DAG - FLATDAG, heading_mae_deg", **P["heading_mae_deg"]["heldout"]', 1),
    ('name_of(all(c.values()), P["heading_mae_deg"]["night"])', 'name_of(all(c.values()), P["heading_mae_deg"]["heldout"])', 1),
    ('        res["beside_ADD192_all_conditions_trained"] = {k: q.get(k, {}).get("night") for k in ("heading_mae_deg", "cross_mae_m", "joint_err_rate", "lat_err_rate", "ade6_m")}',
     '        res["beside_ADD192_all_conditions_trained"] = {k: {g: q.get(k, {}).get(g) for g in ("rare_road", "highway", "intersection", "urban")} for k in ("heading_mae_deg", "cross_mae_m", "joint_err_rate", "lat_err_rate", "ade6_m")}', 1),
])
assert "night" not in r and "ADD193" not in r and "2412" not in r, [l for l in r.splitlines() if "night" in l or "2412" in l]
out("read_a194.py", r)
