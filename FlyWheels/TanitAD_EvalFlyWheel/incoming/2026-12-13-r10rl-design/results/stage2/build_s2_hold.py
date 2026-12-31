#!/usr/bin/env python3
"""Build R10-RL's stage-2 HOLD token list (PREREG_R10RL.md line 42, LITERALS row 3b), MM 4a3d05 2026-12-21.

    python build_s2_hold.py <cache_index.json> <RL_HOLD_LOGS.txt> <out.json> <MANIFEST_A1.jsonl>

Rule as sealed: per RL-HOLD log (RL_HOLD_LOGS.txt, 108 logs), the min(n, 50) tokens with the smallest sha256(token).
Universe = the pool's own eligibility rule (r10rl_inputs.pool_select) minus its hold exclusion: a MANIFEST_A1 token
(its frames exist) that has a metric cache whose log equals the manifest's log.
Writes {"tokens": [...sorted], "rule", "counts", "sorted_sha256", "hold_file_sha256"}; never overwrites.
sorted_sha256 = sha256 of the newline-joined sorted tokens (the card's convention; the sample list reads 9dd68698659ec73c).
"""
import hashlib, json, os, sys

idx_path, hold_path, out, man_path = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: never overwritten"
idx = json.load(open(idx_path, encoding="utf-8"))
man = {}
for line in open(man_path, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        man[r["token"]] = r["log_name"]
hold = [l.strip() for l in open(hold_path, encoding="utf-8") if l.strip()]
hs = set(hold)
per = {}
for tok, log in man.items():
    if log in hs and idx.get(tok) == log:
        per.setdefault(log, []).append(tok)
toks, n_all = [], 0
for log in hold:
    t = sorted(per.get(log, []), key=lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    n_all += len(t)
    toks += t[:50]
srt = sorted(toks)
assert len(set(srt)) == len(srt)
sha = hashlib.sha256("\n".join(srt).encode("utf-8")).hexdigest()
rec = {"tokens": srt,
       "rule": "per RL-HOLD log the min(n, 50) tokens with the smallest sha256(token); universe = MANIFEST_A1 tokens whose metric-cache log equals the manifest log (pool rule)",
       "counts": {"hold_logs": len(hold), "logs_with_tokens": len(per), "logs_missing": len([l for l in hold if l not in per]),
                  "hold_tokens_uncapped": n_all, "tokens": len(srt)},
       "sorted_sha256": sha, "hold_file_sha256": hashlib.sha256(open(hold_path, "rb").read()).hexdigest()}
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(rec, f)
print("ZZS2HOLD", json.dumps(rec["counts"]), "sorted_sha256", sha[:16], "hold_file_sha256", rec["hold_file_sha256"][:16])
