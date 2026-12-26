"""make_a188chain.py -- derive b2_a188_chain.py (the two ADD188 runs on box 2) from the ADD187 box-2 chain b2_a187_chain.py (sha 059513e6..., read from a187/code, not copied) by counted replacements.
Every replacement asserts its count. Usage: python -I make_a188chain.py   (writes b2_a188_chain.py next to this file)."""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.environ.get("A188_PARENT_CHAIN", "F:/TanitAD-scratch/v8proof/a187/code/b2_a187_chain.py")
raw = open(PARENT, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("059513e6"), hashlib.sha256(raw).hexdigest()
t = raw.decode("utf-8")
assert "\r" not in t


def rep(a, b, n=1):
    global t
    c = t.count(a)
    assert c == n, (a[:90], c, n)
    t = t.replace(a, b)


def cut(a, b, new):
    global t
    i0 = t.index(a)
    i1 = t.index(b, i0)
    t = t[:i0] + new + t[i1:]


def blk(name):
    return open(os.path.join(HERE, "blocks", name), encoding="utf-8").read()


cut('#!/usr/bin/env python3', 'import argparse', blk("00_doc.txt"))
cut('B2 = "D:/tanitad"', 'BASE_SHA = {', blk("01_consts.txt"))
cut('# PROBES_A187.json:', '# pinned sha256 of every input', blk("02_pins.txt"))
rep(', "inputs/probe/PROBE180_U2_RH_s0.pt": "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"}', '}')
cut('W_NORM = ', 'SEEDS = ', '')
rep('SEEDS = {"C0R0Bc_s0": 200, "V2Fc_s0": 200}\n', 'SEEDS = {"C0R1Bb_s0": 100, "C0R1Bc_s0": 200}\n')
cut('# (name, arm, base, seed, c1, r1, level, source argv key)', 'STEPS = 3000', blk("03_runs.txt"))
rep('SMOKE_RUN = "V2Fc_s0"\n', 'SMOKE_RUN = "C0R1Bb_s0"\nVRAM_LIMIT_MIB = 7900                           # RTX 4060 8 GB = 8188 MiB; above this the driver spills to host memory (slow, no OOM): the smoke stops\n')
rep('REACH = {1: ("grad_norm_predictor_L1", "grad_norm_act_embed"), 2: ("grad_norm_predictor_L2", "grad_norm_macro_L2", "grad_norm_act_embed")}\n', '')
rep('def probe_key(r):\n    return r\n\n\ndef probe_path(r):\n    return PPATH[r]\n\n\n', '')
cut('ACFLAGS = [', 'def token_diff', blk("04_render.txt"))
# judge: the act-cons branch is gone, the no-act-cons check is unconditional
cut('    if s["c1"]:\n        p = sc.get("act_cons_probe") or {}', '    return bad\n\n\ndef check_pass_record', blk("05_judge_tail.txt"))
rep('    """AM1 section 3, per arm. Returns the list of failed conditions (empty = PASS)."""', '    """Card section 7, per arm: step 0 = RH_s0, the BUILT rollout lengths equal (10, 7, 3), no act-cons key anywhere. Returns the list of failed conditions (empty = PASS)."""')
# parents gate
rep('so the torch pin of PROBES_A187.json (MEASURED on box 2) is the reference;', 'so the torch pin of PINS_A188.json (MEASURED on box 2) is the reference;')
rep('''        run_rec = run_rec if isinstance(run_rec, dict) else {}
''', '''        run_rec = run_rec if isinstance(run_rec, dict) else {}
    if src_sha is not None and run_rec.get("argv_sha256") != src_sha:
        bad.append(f"{label}'s RUN_RECORD argv_sha256 of {run} is not the pinned source argv sha256")
''')
rep('bad.append("PROBES_A187.json has no torch_parents pin")', 'bad.append("PINS_A188.json has no torch_parents pin")')
rep('''    """recs = {label: (pass_rec, run_rec, done, run)}: both parents (ADD185's control, ADD186's V2F_s0) must hold the same tree, cache manifest and torch as now."""''',
    '''    """recs = {label: (pass_rec, run_rec, done, run)}: both parents (ADD185's C0R0Bb_s0, ADD187's C0R0Bc_s0) must hold the same tree, cache manifest, argv sha and torch as now. done is True for ADD187 without a chain marker (its chain is stopped on purpose after C0R0Bc_s0)."""''')
rep('''    return {"ADD185": (A185_PASS, A185_RECORD, A185_DONE, "C0R0B_s0"), "ADD186": (A186_PASS, A186_RECORD, A186_DONE, "V2F_s0")}''',
    '''    return {"ADD185": (A185_PASS, A185_RECORD, A185_DONE, "C0R0Bb_s0"), "ADD187": (A187_PASS, A187_RECORD, None, "C0R0Bc_s0")}      # ADD187: no chain marker is read (its chain stops after C0R0Bc_s0 on purpose); the run record is''')
rep('''    return {lab: (json.load(open(p)) if os.path.isfile(p) else None, json.load(open(rr)) if os.path.isfile(rr) else None, os.path.isfile(dn), run) for lab, (p, rr, dn, run) in parent_files().items()}''',
    '''    return {lab: (json.load(open(p)) if os.path.isfile(p) else None, json.load(open(rr)) if os.path.isfile(rr) else None, True if dn is None else os.path.isfile(dn), run) for lab, (p, rr, dn, run) in parent_files().items()}''')
rep('''        for f in (p, rr, dn):
            if not os.path.isfile(f):''', '''        for f in (p, rr, dn):
            if f is not None and not os.path.isfile(f):''')
# runtime strings
rep('say("ZZ A187 CHAIN STOP ZZ " + why)', 'say("ZZ A188 CHAIN STOP ZZ " + why)')
rep('b2 ADD187: {msg}', 'b2 ADD188: {msg}')
rep('say(f"A187 chain start pid {os.getpid()}")', 'say(f"A188 chain start pid {os.getpid()}")')
rep('open(RUN + "/A187_CHAIN.DONE", "w")', 'open(RUN + "/A188_CHAIN.DONE", "w")')
rep('say("ZZ A187 CHAIN DONE ZZ")', 'say("ZZ A188 CHAIN DONE ZZ")')
rep('Held by a dead A187 chain', 'Held by a dead A188 chain')
# card controls and W removed
cut('def w_problems(w, rule, parent, factor):', 'def sc_run(r):', blk("06_card.txt"))
rep('    w_equal_check()\n', '    no_act_cons_check()\n')
rep('The a187 root is not the parents\' root.', 'The a188 root is not the parents\' root.')
rep('if not d.startswith(RUN + "/") or d.startswith((P185, P186)):', 'if not d.startswith(RUN + "/") or d.startswith((P185, P187)):')
rep('''    wb = w_problems_now()
    if wb:
        stop(f"W is not the card's: {wb}")
    need = {r for r in NAMES if SPEC[r]["c1"]}
    if not (need <= set(PROBE) and need <= set(WSTR) and need <= set(PPATH)):
        stop(f"PROBES_A187.json lacks run keys {sorted(need - (set(PROBE) & set(WSTR) & set(PPATH)))}")
''', '''    pn = pin_problems()
    if pn:
        stop(f"PINS_A188.json: {pn}")
''')
rep('''    rec = {"tree_manifest_sha256": man, "runs": {}}''', '''    rec = {"tree_manifest_sha256": man, "rollout_k": ROLLOUT_K, "runs": {}}''')
rep('"differs_from_source_only_in": ROUTE_FLAGS,', '"differs_from_source_only_in": ROUTE_FLAGS + [ROLLOUT_FLAG],')
rep('"n_changed_tokens": len(token_diff(src, n))}', '"n_changed_tokens": len(token_diff(src, n))}  # token_diff counts the --out value and the tail beyond the source length')
rep('rendered {len(NAMES)} argv (token diff to the parents\' box-2 argv = --seed + --out only)', 'rendered {len(NAMES)} argv (diff to the parents\' box-2 argv = --out + the rollout flag with its three values only)')
# smoke
cut('    ac = [x.get("act_cons") for x in rows]', '    startup = max(', blk("07_smoke.txt"))
rep('"basis": "every run priced at the V2Fc smoke pace until a run of its class has completed"', '"basis": "every run priced at the C0R1Bb smoke pace until a run of its class has completed"')
rep('''    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
''', '''    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
    vp = vram_problem(PEAK["mib"])
    if vp:
        stop(f"smoke: {vp}")
''')
rep('def smoke():', '''def vram_problem(peak_mib):
    """The peak GPU memory in use (the whole card, desktop included) of the smoke must be readable and at most VRAM_LIMIT_MIB: the R1 rollout is longer than the parents' and the card has 8 GB."""
    if not (isinstance(peak_mib, (int, float)) and not isinstance(peak_mib, bool) and math.isfinite(peak_mib)):
        return f"peak VRAM not readable: {peak_mib!r}"
    return None if peak_mib <= VRAM_LIMIT_MIB else f"peak VRAM {peak_mib} MiB > {VRAM_LIMIT_MIB} MiB (an 8 GB card spills to host memory above this)"


def smoke():''')
# main
rep('''    parents_gate()                                 # every start, before any GPU step: tree, cache manifest and torch equal both parents'
''', '''    parents_gate()                                 # every start, before any GPU step: tree, cache manifest, argv sha and torch equal both parents' records
''')
# dry render
cut('def _src_dir():', 'def preflight():', blk("08_dry.txt"))
rep('''    out = {"inputs_problems": inputs_problems(), "w_problems": w_problems_now()}''', '''    out = {"inputs_problems": inputs_problems(), "pin_problems": pin_problems()}''')
rep('''(out["inputs_problems"] or out["w_problems"] or out["tree_bad"]''', '''(out["inputs_problems"] or out["pin_problems"] or out["tree_bad"]''')
rep('help="dev box only: folder holding the pulled A185B2_C0R0B_s0/argv.json and A186_V2F_s0/argv.json copies"', 'help="dev box only: folder holding the pulled A185B2_C0R0Bb_s0/argv.json and A187_C0R0Bc_s0/argv.json copies"')
rep('"""--preflight (read-only, box 2): inputs and their shas, tree, both parents\' records and the torch pin, free space, GPU memory, busy file.', '"""--preflight (read-only, box 2; runs while nothing else runs): inputs and their shas, tree, both parents\' records and the torch pin, free space, GPU memory, busy file.')
open(os.path.join(HERE, "b2_a188_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("wrote b2_a188_chain.py", hashlib.sha256(t.encode()).hexdigest()[:12], len(t.splitlines()), "lines")
