"""Build the R10-RL in-run probe token set (LITERALS row 3a). Usage: build_probe_set.py <in_dir> <out_json> [--require-cache]"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "repo", "stack", "scripts"))
import r10rl_inputs as RI  # repo helper: read_manifest, order_key

try:
    sys.path.insert(0, os.path.join(HERE, "repo", "stack"))
    from tanitad.refs.refcv10_rl_train import sorted_tokens_sha256
    SRC = "refcv10_rl_train.sorted_tokens_sha256"
except Exception as e:  # same formula, copied from refcv10_rl_train.py:220-222
    def sorted_tokens_sha256(tokens):
        return hashlib.sha256("\n".join(sorted(str(t) for t in tokens)).encode()).hexdigest()
    SRC = "local copy (import failed: %s)" % type(e).__name__

ind, out = sys.argv[1], sys.argv[2]
req_cache = "--require-cache" in sys.argv
hold_logs = [x.strip() for x in open(os.path.join(ind, "RL_HOLD_LOGS.txt"), encoding="utf-8") if x.strip()]
hs = set(hold_logs)
man = RI.read_manifest(os.path.join(ind, "MANIFEST_A1.jsonl"))
cache = json.load(open(os.path.join(ind, "cache_index.json"), encoding="utf-8"))
pool = json.load(open(os.path.join(ind, "POOL_TOKENS_20000.json"), encoding="utf-8"))
pool = set(pool["tokens"] if isinstance(pool, dict) else pool)

by = {}
for t, r in man.items():
    if r["log_name"] in hs and (not req_cache or (t in cache and cache[t] == r["log_name"])):
        by.setdefault(r["log_name"], []).append(t)
n_hold = sum(len(v) for v in by.values())
sel = []
for lg, ts in by.items():
    sel += sorted(ts, key=RI.order_key)[:10]
n_cut = len(sel)
sel.sort(key=RI.order_key)
final = sel[:1000]
logs_cov = len({man[t]["log_name"] for t in final})
ident = hashlib.sha256(("\n".join(sorted(final)) + "\n").encode()).hexdigest()  # sealed form: sorted, newline-joined, trailing newline (repo sorted_tokens_sha256 has no trailing newline: 621b6464...)
print("helper:", SRC)
print("hold logs", len(hs), "logs with tokens", len(by), "hold tokens", n_hold, "before cut", n_cut, "after cut", len(final))
print("logs covered", logs_cov, "disjoint from pool", not (set(final) & pool), "dups", len(final) - len(set(final)))
print("identity sorted sha256", ident)
print("newline-joined hash-order sha (proposal 770bc3d0...)", hashlib.sha256(("\n".join(final) + "\n").encode()).hexdigest())
print("MATCH_SEALED", ident == "6f0f0a771ecfc060548d1a98365debba302308daded2de72c46a277f792e7df8")
if ident == "6f0f0a771ecfc060548d1a98365debba302308daded2de72c46a277f792e7df8" and "--write" in sys.argv:
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"tokens": final, "count": len(final), "sha256_sorted_tokens": ident,
                   "order": "sha256(token) ascending"}, fh)
    print("written", hashlib.sha256(open(out, "rb").read()).hexdigest())
