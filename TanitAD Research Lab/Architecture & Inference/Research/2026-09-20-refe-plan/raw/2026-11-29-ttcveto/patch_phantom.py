"""MM 2026-11-29 16:45Z, BEFORE any TTC dump part existed (ttcveto/full/ empty): add phantom-free variants d0 / a0 to ttc_dump.py.
Why (MEASURED, vagt/build/diag_t0set.py): NAVSIM's metric cache appends a track observed in only ONE 2 Hz frame at EVERY step, t0 included
(metric_cache_processor.py, start_time == end_time). 16 / 16 cache step-0 objects missing from the label feed in 5 of 6 control tokens were
absent from the t0 frame and seen in exactly one pickle frame (+1.5 .. +5.0 s). Variants d / a take their agent set from the cache's step 0,
so they include these phantoms, which no t0 camera frame can show. d0 / a0 = d / a restricted to tracks annotated in the token's own t0
pickle frame (navsim_logs/test/<log>.pkl, frame whose token == the scene token). nph = phantoms per token. Writes the patched file atomically."""
import os
P = "E:/Projects/TanitAD-artifacts/ttcveto/ttc_dump.py"
s = open(P, encoding="utf-8").read()
orig = s


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)


rep('VARS = ["c", "c2", "d", "a", "b"]',
    'VARS = ["c", "c2", "d", "a", "b", "d0", "a0"]\n'
    'PKL_ROOT = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"\n'
    '_PK = {}\n\n\n'
    'def pickle_t0(log, token):\n'
    '    """track tokens annotated in the scene\'s own t0 pickle frame (MM 2026-11-29 phantom fix)."""\n'
    '    if log not in _PK:\n'
    '        _PK.clear()\n'
    '        fr = pickle.load(open(PKL_ROOT + log + ".pkl", "rb"))\n'
    '        _PK[log] = {f["token"]: set(f["anns"]["track_tokens"]) for f in fr}\n'
    '    return _PK[log][token]')
rep('R = {"idx": [], "token": [], "nt0": []}', 'R = {"idx": [], "token": [], "nt0": [], "nph": []}')
rep('            poly0 = {k: ob[0][k] for k in t0tok}\n',
    '            poly0 = {k: ob[0][k] for k in t0tok}\n'
    '            t0real = t0set & pickle_t0(logs[t], t)\n'
    '            nph = len(t0set - t0real)\n')
rep('            obsv["a"] = mk_obs(ob, polys, uq)\n',
    '            obsv["a"] = mk_obs(ob, polys, uq)\n'
    '            obsv["d0"] = mk_obs(ob, [{k: m[k] for k in m.tokens if k in t0real} for m in ob._occupancy_maps], uq)\n'
    '            obsv["a0"] = mk_obs(ob, [{k: p for k, p in polys[tt].items() if k in t0real} for tt in range(NM)], uq)\n')
rep('R["nt0"].append(len(t0tok))', 'R["nt0"].append(len(t0tok)); R["nph"].append(nph)')
assert s != orig
tmp = P + ".new"
open(tmp, "w", encoding="utf-8", newline="").write(s)
compile(s, P, "exec")
if not os.path.exists(P + ".before_phantom"):
    open(P + ".before_phantom", "w", encoding="utf-8", newline="").write(orig)
os.replace(tmp, P)
print("patched", P)
