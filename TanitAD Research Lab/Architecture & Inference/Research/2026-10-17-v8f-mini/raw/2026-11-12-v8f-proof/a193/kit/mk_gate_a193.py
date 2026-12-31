"""mk_gate_a193.py SRC DST -- gate_token_a193.py = ADD11's gate_token.py (pod/stageB, sha256 printed) with counted replacements for card ADD193:
the night-free training set (2,412 clips, no --exclude, set sha256 pinned) and the from-scratch step count 4 x ceil(n_windows / 64) read from the selfcheck."""
import hashlib, sys

src, dst = sys.argv[1:3]
t = open(src, encoding="utf-8").read()
print("source sha256", hashlib.sha256(t.encode("utf-8")).hexdigest())
DAY = "2d8b87b5bc9e1ea22d61a2c424eb737e6e63497204a7d0e5d0d336b3485b9d3f"
R = [
    ('EXPECT = {"HIER": ("full", 19164, 0.0), "FLAT": ("cut", 19164, 0.0),',
     'DAY_SHA = "%s"   # ADD193: the night-free set (2,412 clips)\nEXPECT = {"HIER": ("full", None, 0.0), "FLAT": ("cut", None, 0.0),' % DAY),
    ('    if sc.get("steps_total") != steps:\n',
     '    if steps is None:   # ADD193: --steps-mult 4 on the smaller set: 4 x ceil(n_windows / batch)\n'
     '        steps = 4 * (-(-int(i.get("n_windows") or 0) // int(i.get("batch") or 64))) if i.get("n_windows") else -1\n'
     '        if not (0 < int(i.get("n_windows") or 0) < 306566):\n'
     '            bad.append(f"n_windows {i.get(\'n_windows\')} not inside (0, 306566)")\n'
     '    if sc.get("steps_total") != steps:\n'),
    ('    if (i.get("n_clips"), i.get("n_excluded")) != (4512, 60):\n        bad.append(f"clips / excluded {(i.get(\'n_clips\'), i.get(\'n_excluded\'))} != (4512, 60)")\n',
     '    if (i.get("n_clips"), i.get("n_excluded")) != (2412, 0):\n        bad.append(f"clips / excluded {(i.get(\'n_clips\'), i.get(\'n_excluded\'))} != (2412, 0)")\n'
     '    if i.get("train_sha256") != DAY_SHA:\n        bad.append(f"train_sha256 {str(i.get(\'train_sha256\'))[:12]} != the night-free set {DAY_SHA[:12]}")\n'),
    ('    if not i.get("train_sha256") or not i.get("excluded_sha256"):\n        bad.append("train / excluded sha256 missing from the selfcheck")\n',
     '    if not i.get("train_sha256"):\n        bad.append("train sha256 missing from the selfcheck")\n'),
    ('"prereg": "PREREG_V8F_PROOF_ADD11"', '"prereg": "PREREG_V8F_PROOF_ADD193"'),
    ('"excluded_sha256": i["excluded_sha256"]', '"excluded_sha256": i.get("excluded_sha256")'),
]
for a, b in R:
    n = t.count(a)
    assert n == 1, (n, a[:60])
    t = t.replace(a, b)
open(dst, "w", encoding="utf-8", newline="\n").write(t)
print("written", dst, hashlib.sha256(t.encode("utf-8")).hexdigest())
