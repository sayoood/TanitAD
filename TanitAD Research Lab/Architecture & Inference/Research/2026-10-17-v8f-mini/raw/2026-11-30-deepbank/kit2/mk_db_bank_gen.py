"""mk_db_bank_gen.py -- derive db_bank_gen.py (the DEEPBANK bank driver) from lever 3's bank_gen.py by exact, asserted replacements.
Changes: the generator tree is the patched copy (tree_db, only v8f_dagger_bank.py differs from tree_cdb); the check scripts and inputs stay lever 3's (KIT);
`--ticks` is REQUIRED and passed to the generator; the per-shard commit default rises to 5.0 GiB (ESTIMATED: records grow 1.5x)."""
import sys
src = "F:/TanitAD-scratch/rollhist/lever3/kit/bank_gen.py"
dst = "F:/TanitAD-scratch/rollhist/deepbank/kit2/db_bank_gen.py"
s = open(src, encoding="utf-8", newline="").read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
rep('"""bank_gen.py -- the dev-box DAgger bank of card LEVER3 (CPU).', '"""db_bank_gen.py -- DEEPBANK (card PREREG_V8F_DEEPBANK): lever 3\'s bank_gen.py with the PATCHED generator tree (tree_db) and a required --ticks. Derived by mk_db_bank_gen.py.\nOriginal docstring: bank_gen.py -- the dev-box DAgger bank of card LEVER3 (CPU).')
rep('TREE = os.environ.get("L3_TREE", "C:/Users/Admin/lever3/tree_cdb")', 'TREE = os.environ.get("DB_TREE", "C:/Users/Admin/deepbank/tree_db")   # tree_cdb + the patched stack/scripts/v8f_dagger_bank.py (sha256 ed65cdb3...)')
rep('KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\\\", "/")', 'KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"   # lever 3\'s checks and inputs, unchanged')
rep('"--readout", "causal_g", "--acc-gain", "1", "--path-exec", "--kappa-max", "0.2"]', '"--readout", "causal_g", "--acc-gain", "1", "--path-exec", "--kappa-max", "0.2", "--ticks", a.ticks]')
rep('    ap.add_argument("--shards", type=int, default=4)', '    ap.add_argument("--ticks", required=True, help="DEEPBANK: passed to the generator as --ticks (1,2,3 = own states at 2, 4 and 6 s)")\n    ap.add_argument("--shards", type=int, default=4)')
rep('ap.add_argument("--commit-per-shard-gib", type=float, default=4.4,', 'ap.add_argument("--commit-per-shard-gib", type=float, default=5.0,')
open(dst, "w", encoding="utf-8", newline="").write(s)
print("ok", dst)
