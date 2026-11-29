"""MM 2026-11-29 (~16:50Z, dump running on the patched ttc_dump.py, no part written yet): teach ttc_analyse.py the phantom-free variants.
Adds d0 / a0 to VARN (so every checker x ranking cell, share-of-ceiling and flag-quality row includes them), flagged_by_d0 / a0 in the
decomposition, a phantom summary, and control 5 (structural, cannot be tuned): removing agents can only remove collisions and TTC events, so
nc_d0 >= nc_d and ttc_d0 >= ttc_d (likewise a0 vs a) on every proposal, and tokens with nph == 0 must give d0 == d and a0 == a exactly.
Control 5 joins controls_pass.ALL. Writes atomically; keeps ttc_analyse.py.before_phantom."""
import os
P = "E:/Projects/TanitAD-artifacts/ttcveto/ttc_analyse.py"
s = open(P, encoding="utf-8").read(); orig = s


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


rep('"a": "a: agents present at t0, constant-velocity forecast", "b": "b: stationary-at-t0 agents + static, held still"}',
    '"a": "a: agents present at t0, constant-velocity forecast", "b": "b: stationary-at-t0 agents + static, held still",\n'
    '        "d0": "d0: agents ANNOTATED in the t0 frame (cache phantoms excluded), TRUE future",\n'
    '        "a0": "a0: agents ANNOTATED in the t0 frame (cache phantoms excluded), constant-velocity forecast"}')
rep('    for v in ("d", "a", "b"): d["flagged_by_" + v] = int((mm_ & flag_v[v]).sum())',
    '    for v in ("d", "a", "b", "d0", "a0"): d["flagged_by_" + v] = int((mm_ & flag_v[v]).sum())')
rep('ok123 = all(v["equal"] == v["of"] for v in ctl.values()) and (nprop == 777344 if FULL else True)',
    'ok123 = all(v["equal"] == v["of"] for v in ctl.values()) and (nprop == 777344 if FULL else True)\n'
    '# control 5 (MM phantom fix): fewer agents can only raise nc / ttc scores; no phantoms => identical\n'
    'nph = D["nph"].astype(int); z0 = nph == 0\n'
    'c5 = {}\n'
    'for v0, v in (("d0", "d"), ("a0", "a")):\n'
    '    for m in ("nc", "ttc"):\n'
    '        c5["%s_ge_%s_%s" % (v0, v, m)] = {"ok": int((D[m + "_" + v0] >= D[m + "_" + v] - 1e-12).sum()), "of": nprop}\n'
    '        c5["%s_eq_%s_%s_where_nph0" % (v0, v, m)] = {"ok": int((D[m + "_" + v0][z0] == D[m + "_" + v][z0]).sum()), "of": int(z0.sum() * 64)}\n'
    'ok5 = all(x["ok"] == x["of"] for x in c5.values())\n'
    'ctl["5_phantom_monotone"] = c5\n'
    'res["phantoms"] = {"tokens_with_phantom": int((nph > 0).sum()), "of": N, "mean_nph": float(nph.mean()), "max_nph": int(nph.max())}')
rep('res["controls_pass"] = {"1-3": ok123, "4": c4_ok, "ALL": bool(ok123 and c4_ok)}',
    'res["controls_pass"] = {"1-3": ok123, "4": c4_ok, "5": ok5, "ALL": bool(ok123 and c4_ok and ok5)}')
assert s != orig
compile(s, P, "exec")
if not os.path.exists(P + ".before_phantom"):
    open(P + ".before_phantom", "w", encoding="utf-8", newline="").write(orig)
open(P + ".new", "w", encoding="utf-8", newline="").write(s)
os.replace(P + ".new", P)
print("patched", P)
