#!/usr/bin/env python3
"""b2_a188_chain.py -- TWO runs on box 2 (RTX 4060 8 GB, D:/tanitad/a188), card ADD188 (PREREG_V8F_PROOF_ADD188.md, frozen), built from the ADD187 box-2 chain b2_a187_chain.py (059513e6) by make_a188chain.py (counted replacements). NOT launched by its builder.
Runs (order): C0R1Bb_s0 (the box-2 argv of ADD185's C0R0Bb_s0, fine-tune seed 100, plus `--wm-rollout-k 10 7 3` appended at the end as in ADD157's C0R1_s0 argv, and --out changed, nothing else),
C0R1Bc_s0 (the box-2 argv of ADD187's C0R0Bc_s0, seed 200, the same tail and a new --out, nothing else). ONE lever: the longer training rollout R1. No act-cons flag, no probe, no W, DAgger off. 3,000 steps each, level 2, base RH_s0.
Source argv: src_argv/C0R0Bb_s0.argv.json and src_argv/C0R0Bc_s0.argv.json (sha256 pinned in src_argv/SRC_ARGV_SHA.json, equal to the argv_sha256 of the parents' PASS and RUN_RECORD). Rendering changes the value after --out and appends the four tail tokens, nothing else; the same holds against the argv files the parents wrote on box 2.
Reused IN PLACE, read only, never written: tree (D:/tanitad/a185b2/tree_a184, 873 files), inputs (a185b2/inputs, a185b2/rh), the cache (D:/tanitad/cache_union).
Refusal before any GPU step (parents_gate): the tree manifest and key-file shas, the cache manifest sha, the argv sha256 and the torch version must equal what the PASS / RUN_RECORD of BOTH parents (ADD185 C0R0Bb_s0, ADD187 C0R0Bc_s0) hold. ADD185's chain marker must exist. ADD187's chain marker is NOT read:
its chain is stopped on purpose after C0R0Bc_s0, so the evidence is the run record of C0R0Bc_s0 on box 2 (it may not exist yet: the gate then refuses and the chain waits for a relaunch). RUN_RECORD holds no torch version, so the torch pin is PINS_A188.json torch_parents (MEASURED on box 2).
The selfcheck judge requires the BUILT rollout lengths (wm_ladder_readback.built.k) and the declared ones to equal (10, 7, 3), and refuses any act-cons key in the selfcheck or in the argv.
Steps (done-file each; the first failure writes STOP.txt): render, parents gate, cache_check, selfcheck (CPU, one at a time), smoke (C0R1Bb_s0, 60 steps, peak VRAM + s/step; a peak above VRAM_LIMIT_MIB stops), run_<r> in the order above (resume from ckpt_last.pt after a reboot or a kill; seconds booked PER ATTEMPT in GPU_LEDGER.json / ATTEMPTS.jsonl).
STOP when realised + projected > BUDGET_S (3 GPU-h). A --out that already holds a train log or a checkpoint is refused at a fresh start (never overwrite). Free space on D: below DISK_FLOOR_GIB (2.0) refuses.
No pod lock, no PRIORITY file: the chain takes the box-2 busy file D:/tanitad/rhacc10k/BOX2_BUSY.txt (O_EXCL) and refuses while another owner holds it; the dev-box lock C:/Users/Admin/box2_ship/BOX2_BUSY.txt is taken by drive_a188.sh BEFORE this chain is launched.
Modes: --selftest (import only); --dry DEST (render the two argv to DEST, no box-2 files needed); --preflight (read-only checks on box 2, runs while nothing else runs).
The pure logic is tested by test_b2_a188_chain.py."""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback

import atexit, threading

B2 = "D:/tanitad"
ROOT = B2 + "/a188"
P185 = B2 + "/a185b2"                         # ADD185's root on box 2: tree, inputs and RH_s0 are REUSED IN PLACE from here (read only, never written)
P187 = B2 + "/a187"                           # ADD187's root on box 2 (its run records are read only)
CODE = ROOT + "/code"
TREE = P185 + "/tree_a184"                    # ADD185's tree (873 files = expected_tree.json), read only
RUN = ROOT + "/run_a188"
SRC_ARGV = CODE + "/src_argv"                 # the two box-2 argv of the parents this card renders from (sha pinned in SRC_ARGV_SHA.json)
CACHE_DIR = B2 + "/cache_union"               # <CACHE_DIR>/train/{manifest.jsonl, clips/}: ADD185's union cache, read only
CACHE_MANIFEST = CACHE_DIR + "/train/manifest.jsonl"
CACHE_MANIFEST_SHA = "86024091430ba6fa17308177501853c8b7aee614ee0a5fd15f3e211580f5d473"      # the pod's cache_union manifest: byte-identical
EXPECTED_TREE = CODE + "/expected_tree.json"
A185_RUN = P185 + "/run_a185b2"               # ADD185's run folder on box 2 (read only)
A185_PASS = A185_RUN + "/selfcheck/C0R0Bb_s0/PASS.json"          # tree, key-file, cache and argv bindings of ADD185's seed-100 control
A185_RECORD = A185_RUN + "/runs/C0R0Bb_s0/RUN_RECORD.json"
A185_DONE = A185_RUN + "/A185B2_CHAIN.DONE"
A185_ARGV_DIR = A185_RUN + "/argv"
A187_RUN = P187 + "/run_a187"                 # ADD187's run folder on box 2 (read only); its chain marker is NOT read (the chain stops after C0R0Bc_s0 on purpose)
A187_PASS = A187_RUN + "/selfcheck/C0R0Bc_s0/PASS.json"
A187_RECORD = A187_RUN + "/runs/C0R0Bc_s0/RUN_RECORD.json"
A187_ARGV_DIR = A187_RUN + "/argv"
PY = B2 + "/venv/Scripts/python.exe"
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"         # the box-2 busy file of the queue (box2_*_queue.py writes P['busy'] = <root>/BOX2_BUSY.txt)
BUDGET_S = 10800.0                            # the card's 3 GPU-h stop line
BUDGET_H = BUDGET_S / 3600.0
DISK_FLOOR_GIB = 2.0                          # free space on D: below this refuses (box 2 had 4.5 GiB; two runs + smoke need about 0.4 GiB)
GPU_IDLE_MIB = int(os.environ.get("B2_GPU_IDLE_MIB", "3000"))      # the PI's desktop holds ~1.4-1.9 GB; a trainer starts only below this
GPU_NAME = "RTX 4060 8 GB"
PEAK = {"mib": None, "base": 0, "n": 0}
OWNER = "A188"
BASE_SHA = {"0": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "1": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9",
            "2": "0ba5d78e766b6fd1575937bb0659757ab0b091f4c1bf54835ee81c01ba6064eb"}
# PINS_A188.json: {"torch_parents": "<version>", "rollout_k": [10, 7, 3]}; there is no W, no probe and no act-cons entry in this card. pin_problems() REFUSES a missing / different torch pin or rollout pin.
_PJP = CODE + "/PINS_A188.json"
if not os.path.isfile(_PJP):
    _PJP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PINS_A188.json")      # dev box: next to this file
_PJ = json.load(open(_PJP)) if os.path.isfile(_PJP) else {}
TORCH_PIN, PIN_K = _PJ.get("torch_parents"), _PJ.get("rollout_k")
ROLLOUT_FLAG = "--wm-rollout-k"
ROLLOUT_K = [10, 7, 3]                        # the card's lengths; the built ones are read back from the selfcheck
R1_TAIL = [ROLLOUT_FLAG] + [str(k) for k in ROLLOUT_K]       # appended at the END of the control's argv, where ADD157's C0R1_s0 argv has it
_SRC_SHA_P = SRC_ARGV + "/SRC_ARGV_SHA.json"
if not os.path.isfile(_SRC_SHA_P):
    _SRC_SHA_P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src_argv", "SRC_ARGV_SHA.json")
SRC_ARGV_SHA = json.load(open(_SRC_SHA_P)) if os.path.isfile(_SRC_SHA_P) else {}
# pinned sha256 of every input the five argv read, under ROOT (box 2); verified by render() before anything runs. Equal to the pod's push_state/B_inputs.done.
INPUT_PINS = {"inputs/v9_labels_union.npz": "c630dab018ce3b968b4c60a9ee7e1422a6cf6db3598a390e5c4a184c85314874", "inputs/lead_union.npz": "e96c2d5e315cb76e5eaf87fb303ba9de17e3ebabf873f6dbd15451c29d25bdb3",
              "inputs/speed_union.jsonl": "fd808a26c3e87ee1d7e65ea6183d6b4112476c1002fa6b1fdbfbf3aeb9cfaf9c", "inputs/join_union.npz": "4d3d5169e0c7760c1b5f3e78eb1c9b09918486974601116ca3822705a493a597",
              "inputs/p10/p10_prior.pt": "14a062a91078266a1b3226af91bf52b23b5238d84fe7e633323d0b0bea2703bf", "inputs/native_tracks_union.pt": "938bc57277e5b5f71bef9a9972004ce6332a377495a785c892c3759749724fc4",
              "rh/RH_s0/ckpt_last.pt": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"}
SEEDS = {"C0R1Bb_s0": 100, "C0R1Bc_s0": 200}
DROP1 = {"--dagger-bank", "--dagger-bank-sha256", "--dagger-seed", "--dagger-bank-readout", "--dagger-bank-kappa", "--wm-aux", "--w-wm-aux"}
KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_rh.py", "stack/tanitad/models/act_cons_lvl.py", "stack/tanitad/models/act_cons_vec.py", "stack/tanitad/models/v8f_mini.py",
             "stack/tanitad/models/hjepa.py", "stack/tanitad/data/v8f_mini_data.py", "stack/tanitad/data/v8f_dagger.py", "stack/scripts/v8f_dagger_bank.py",
             "stack/tests/test_v8f_act_cons_rh.py", "stack/tests/test_v8f_act_cons_lvl.py", "stack/tests/test_v8f_act_cons_vec.py"]
# (name, arm, base, seed, c1, r1, level, source argv key)  -- the run order of the card; the source is the parents' box-2 argv this run must reproduce with --out changed and the R1 tail appended only
RUNS = [("C0R1Bb_s0", "C0R1Bb", 0, 100, 0, 1, 2, "C0R0Bb_s0"), ("C0R1Bc_s0", "C0R1Bc", 0, 200, 0, 1, 2, "C0R0Bc_s0")]
NAMES = [r[0] for r in RUNS]
SPEC = {r[0]: dict(arm=r[1], base=r[2], seed=r[3], c1=bool(r[4]), r1=bool(r[5]), level=r[6], src=r[7]) for r in RUNS}
# the parent run each arm differs from: (label, run name in the parent's folder, argv dir of the parent on box 2, pulled-copy folder name on the dev box)
PARENT_OF = {"C0R1Bb_s0": ("ADD185", "C0R0Bb_s0", A185_ARGV_DIR, "A185B2_C0R0Bb_s0"), "C0R1Bc_s0": ("ADD187", "C0R0Bc_s0", A187_ARGV_DIR, "A187_C0R0Bc_s0")}
STEPS = 3000
SMOKE_RUN = "C0R1Bb_s0"
VRAM_LIMIT_MIB = 7900                           # RTX 4060 8 GB = 8188 MiB; above this the driver spills to host memory (slow, no OOM): the smoke stops


def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def argv_sha(argv):
    return hashlib.sha256(" ".join(argv).encode()).hexdigest()


# ------------------------------------------------------------------ render (pure)
ACFLAGS = ["--w-act-cons", "--act-cons-probe", "--act-cons-probe-sha256", "--act-cons-level", "--act-cons-target"]
ROUTE_FLAGS = ["--out"]


def act_cons_keys(o):
    """Every key anywhere in a nested dict / list that belongs to the act-cons term (this card has none)."""
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if str(k).startswith(("act_cons", "w_act_cons", "probe_base")):
                out.append(k)
            out += act_cons_keys(v)
    elif isinstance(o, list):
        for v in o:
            out += act_cons_keys(v)
    return out


def render_arm(r, src):
    """The box-2 argv of run r = the parent's box-2 argv with the value after --out = the a188 run dir, and the four tokens `--wm-rollout-k 10 7 3` appended at the end (where ADD157's C0R1_s0 argv has them). Nothing else changes."""
    n = list(src)
    n[n.index("--out") + 1] = f"{RUN}/runs/{r}/train"
    return n + list(R1_TAIL)


def only_diff_problems(a, b, flags, what="argv"):
    """a and b have the same length and differ EXACTLY at the value after each of `flags` (a flag whose value is equal in both is also a refusal: the difference the card names must exist)."""
    if len(a) != len(b):
        return [f"{what}: length {len(a)} vs {len(b)}"]
    try:
        want = sorted(a.index(f) + 1 for f in flags)
    except ValueError as e:
        return [f"{what}: lacks a flag: {e}"]
    d = [i for i in range(len(a)) if a[i] != b[i]]
    return [] if d == want else [f"{what}: token indices that differ {d}, expected exactly {flags} at {want}"]


def r1_diff_problems(src, box, what="argv"):
    """box = src with the value after --out changed and the R1 tail appended at the end, and nothing else: the source has no rollout flag, the box argv has it exactly once, as the last four tokens (flag, 10, 7, 3)."""
    bad = []
    if ROLLOUT_FLAG in src:
        bad.append(f"{what}: the source argv already carries {ROLLOUT_FLAG}")
    if box.count(ROLLOUT_FLAG) != 1:
        bad.append(f"{what}: {ROLLOUT_FLAG} occurs {box.count(ROLLOUT_FLAG)} times, not once")
    if len(box) != len(src) + len(R1_TAIL):
        return bad + [f"{what}: length {len(box)} vs source {len(src)} + {len(R1_TAIL)}"]
    if box[len(src):] != R1_TAIL:
        bad.append(f"{what}: the rollout tail is {box[len(src):]}, not {R1_TAIL}")
    return bad + only_diff_problems(src, box[:len(src)], ROUTE_FLAGS, what)


def argv_problems(r, src, box):
    """Per run: the diff to the source (a parent's box-2 argv) is exactly the value after --out and the R1 tail; the card's seed and run dir; the RH_s0 recipe (init ckpt, dagger-p 0); no act-cons flag."""
    s = SPEC[r]
    bad = r1_diff_problems(src, box, f"{r} vs its source argv")
    try:
        if box[box.index("--seed") + 1] != str(s["seed"]):
            bad.append(f"seed {box[box.index('--seed') + 1]} != {s['seed']}")
        if box[box.index("--out") + 1] != f"{RUN}/runs/{r}/train":
            bad.append(f"run dir {box[box.index('--out') + 1]}")
        if box[box.index("--init-ckpt") + 1] != f"{P185}/rh/RH_s0/ckpt_last.pt" or box[box.index("--dagger-p") + 1] != "0":
            bad.append("init ckpt / dagger-p differs from the RH_s0 recipe")
        if box[box.index("--cache-dir") + 1] != CACHE_DIR:
            bad.append("cache dir differs")
        if box[box.index("--steps") + 1] != str(STEPS):
            bad.append("steps differ")
        has = [f for f in ACFLAGS if f in box]
        if has:
            bad.append(f"act-cons flags {has}")
    except ValueError as e:
        bad.append(f"argv lacks a flag: {e}")
    return bad


def parent_diff_problems(r, box, parent):
    """The argv the parent wrote on box 2 (ADD185's C0R0Bb_s0, ADD187's C0R0Bc_s0): the diff is EXACTLY the value after --out and the R1 tail."""
    if parent is None:
        return [f"no box-2 argv of {PARENT_OF[r][0]} {PARENT_OF[r][1]} to compare with"]
    return r1_diff_problems(parent, box, f"{r} vs {PARENT_OF[r][0]} {PARENT_OF[r][1]}")


def token_diff(a, b):
    """The set of (index, a-token, b-token) at which two argv differ; a length difference is reported as a pseudo token."""
    d = [(k, a[k], b[k]) for k in range(min(len(a), len(b))) if a[k] != b[k]]
    if len(a) != len(b):
        d.append(("len", len(a), len(b)))
    return d


# ------------------------------------------------------------------ selfcheck judge (pure)
def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def find_key(o, key):
    """Every value stored under `key` anywhere in a nested dict/list."""
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                out.append(v)
            out += find_key(v, key)
    elif isinstance(o, list):
        for v in o:
            out += find_key(v, key)
    return out


def judge_selfcheck(r, sc, log, rc):
    """Card section 7, per arm: step 0 = RH_s0, the BUILT rollout lengths equal (10, 7, 3), no act-cons key anywhere. Returns the list of failed conditions (empty = PASS)."""
    s, bad = SPEC[r], []
    base_sha = BASE_SHA[str(s["base"])]
    if rc != 0 or "SELFCHECK PASS" not in log:
        bad.append(f"trainer selfcheck rc={rc} / no SELFCHECK PASS line")
    if "PASS" not in str(sc.get("declared_vs_built")).upper():
        bad.append(f"declared_vs_built {str(sc.get('declared_vs_built'))[:200]}")
    lv = sc.get("live") or {}
    if lv.get("pass") is not True:
        bad.append("G-LIVE pass is not True")
    if lv.get("missing_terms") or lv.get("unexpected_terms"):
        bad.append(f"G-LIVE terms missing {lv.get('missing_terms')} unexpected {lv.get('unexpected_terms')}")
    terms = lv.get("terms") or {}
    if not terms or not all(finite(v) for v in terms.values()):
        bad.append("G-LIVE: a declared loss term is not finite: " + str({k: v for k, v in terms.items() if not finite(v)}))
    levers = sc.get("levers") or {}
    if levers.get("dagger_p") != 0:
        bad.append(f"levers.dagger_p = {levers.get('dagger_p')!r}, must be 0")
    if any(v != 0 for v in find_key(levers.get("dagger"), "dagger_p")):
        bad.append("levers.dagger.dagger_p != 0")
    ic = (sc.get("info") or {}).get("init_ckpt") or {}
    if not (ic.get("applied") is True and ic.get("n_mismatch_after_load") == 0 and ic.get("sha256") == base_sha):
        bad.append(f"step 0 != RH_s{s['base']}: init_ckpt {json.dumps(ic)[:300]}")
    wl = levers.get("wm_ladder_readback")
    if s["r1"]:
        k = ((wl or {}).get("built") or {}).get("k")
        if k != [10, 7, 3] or (wl or {}).get("declared", {}).get("wm_rollout_k") != [10, 7, 3]:
            bad.append(f"R1 arm: wm_ladder_readback built k {k}, declared {(wl or {}).get('declared')}")
    else:
        k = ((wl or {}).get("built") or {}).get("k")
        if wl is not None and k != [1, 1, 1]:
            bad.append(f"R0 arm: wm_ladder_readback built k {k}")
    ak = act_cons_keys(sc)
    if ak:
        bad.append(f"act-cons keys in the selfcheck: {ak[:6]}")
    return bad


def check_pass_record(r, rec, cur):
    """A run starts only on a PASS record bound to the CURRENT argv sha256, tree shas, cache manifest sha256 and probe sha256."""
    bad = []
    if rec.get("PASS") is not True or rec.get("run") != r:
        bad.append("record is not a PASS of this run")
    for k in ("argv_sha256", "tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256", "probe_sha256"):
        # a C0 arm has no probe: its binding is probe_sha256 None in the record AND now (2026-12-06: the
        # unconditional None test refused every C0 run although its PASS record was valid)
        if k == "probe_sha256" and not SPEC[r]["c1"]:
            if k not in rec or rec[k] is not None or cur.get(k) is not None:
                bad.append(f"{k} of a C0 arm must be None in the PASS record and now")
            continue
        if rec.get(k) is None or rec.get(k) != cur.get(k):
            bad.append(f"{k} differs from the PASS record")
    return bad


def yield_loss():
    """{unit: GPU seconds of its attempts that were stopped for a yield (none on box 2)}. Those seconds are realised (they count against the line); they are neither a price nor progress."""
    p = RUN + "/YIELD_LOSS.json"
    return json.load(open(p)) if os.path.isfile(p) else {}


def book_yield_loss(name, sec):
    d = yield_loss()
    d[name] = d.get(name, 0.0) + sec
    json.dump(d, open(RUN + "/YIELD_LOSS.json", "w"))


# ------------------------------------------------------------------ pace projection (pure)
def project(ledger, remaining, smoke_est_s, loss=None):
    """Projected GPU-s of the runs still to run: per run the measured GPU-s of a completed run of the same class (C1?, R1?), else the smoke estimate (C1R1 pace, a conservative upper bound for the cheaper classes)."""
    loss = yield_loss() if loss is None else loss
    by_cls = {}
    for n, v in ledger.get("runs", {}).items():
        if v.get("done"):
            x = v["gpu_s"] - loss.get(n, 0.0)
            by_cls[(SPEC[n]["c1"], SPEC[n]["r1"])] = max(x, smoke_est_s) if loss.get(n) else x        # a resumed run may have skipped steps: never priced under the smoke estimate
    out = 0.0
    for n in remaining:
        v = ledger.get("runs", {}).get(n, {})
        if v.get("done"):
            continue
        est = by_cls.get((SPEC[n]["c1"], SPEC[n]["r1"]), smoke_est_s)
        out += max(0.0, est - max(0.0, v.get("gpu_s", 0.0) - loss.get(n, 0.0)))
    return out


def budget_ok(ledger, remaining, smoke_est_s, budget_h=BUDGET_H):
    realised = ledger.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in ledger.get("runs", {}).values())
    proj = project(ledger, remaining, smoke_est_s)
    return (realised + proj) / 3600.0 <= budget_h, realised, proj


# ------------------------------------------------------------------ tree / binding
def tree_state():
    exp = json.load(open(EXPECTED_TREE))
    bad = []
    for p, h in exp.items():
        f = f"{TREE}/{p}"
        if not os.path.isfile(f) or sha_f(f) != h:
            bad.append(p)
    for p in ("stack/tanitad/data/leadspeed.py", "stack/scripts/v8f_wm_aux_export.py"):
        if os.path.exists(f"{TREE}/{p}"):
            bad.append("present: " + p)
    man = hashlib.sha256("\n".join(f"{p} {exp[p]}" for p in sorted(exp)).encode()).hexdigest()
    return bad, man, {p: exp[p] for p in KEY_FILES}


def binding_now(r):
    bad, man, keys = tree_state()
    if bad:
        stop(f"tree_a184 differs from its expected tree (ADD184's tree, reused): {bad[:5]}")
    return {"argv_sha256": argv_sha(argv_of(r)), "tree_manifest_sha256": man, "tree_key_shas": keys, "cache_manifest_sha256": sha_f(CACHE_MANIFEST),
            "probe_sha256": sha_f(probe_path(r)) if SPEC[r]["c1"] else None}


# ------------------------------------------------------------------ the parents' gate (pure part + runtime part)
def parent_problems(label, run, pass_rec, run_rec, cur, torch_v, torch_pin, done=True, src_sha=None):
    """The tree, the key-file shas, the cache manifest sha and the torch version NOW must equal what a parent's records of its run hold. PASS.json holds tree + cache (+ the sha of the argv this card renders from); RUN_RECORD.json holds no torch version,
    so the torch pin of PINS_A188.json (MEASURED on box 2) is the reference; a torch key in either record, if one ever appears, must equal it as well."""
    bad = []
    if not done:
        bad.append(f"{label}'s chain is not done (its chain marker is absent)")
    if not isinstance(pass_rec, dict) or pass_rec.get("PASS") is not True or pass_rec.get("run") != run:
        bad.append(f"{label}'s PASS record of {run} is missing or not a PASS")
        pass_rec = pass_rec if isinstance(pass_rec, dict) else {}
    for k in ("tree_manifest_sha256", "tree_key_shas", "cache_manifest_sha256"):
        if pass_rec.get(k) is None or pass_rec.get(k) != cur.get(k):
            bad.append(f"{k} differs from {label}'s record of {run}")
    if src_sha is not None and pass_rec.get("argv_sha256") != src_sha:
        bad.append(f"{label}'s PASS argv_sha256 of {run} is not the pinned source argv sha256")
    if not isinstance(run_rec, dict) or run_rec.get("run") != run or not run_rec.get("ckpt_sha256"):
        bad.append(f"{label}'s RUN_RECORD of {run} is missing or incomplete")
        run_rec = run_rec if isinstance(run_rec, dict) else {}
    if src_sha is not None and run_rec.get("argv_sha256") != src_sha:
        bad.append(f"{label}'s RUN_RECORD argv_sha256 of {run} is not the pinned source argv sha256")
    if not torch_v:
        bad.append("torch version of box 2 not readable")
    if not torch_pin:
        bad.append("PINS_A188.json has no torch_parents pin")
    elif torch_v and torch_v != torch_pin:
        bad.append(f"torch {torch_v!r} != the parents' {torch_pin!r}")
    for rec in (run_rec, pass_rec):
        for k in ("torch", "torch_version"):
            if rec.get(k) is not None and torch_v and rec.get(k) != torch_v:
                bad.append(f"torch {torch_v!r} != {k} {rec.get(k)!r} of a {label} record")
    return bad


def parents_problems(recs, cur, torch_v, torch_pin):
    """recs = {label: (pass_rec, run_rec, done, run)}: both parents (ADD185's C0R0Bb_s0, ADD187's C0R0Bc_s0) must hold the same tree, cache manifest, argv sha and torch as now. done is True for ADD187 without a chain marker (its chain is stopped on purpose after C0R0Bc_s0)."""
    bad = []
    for label, (p, rr, dn, run) in recs.items():
        bad += parent_problems(label, run, p, rr, cur, torch_v, torch_pin, dn, SRC_ARGV_SHA.get(run))
    return bad


def parent_files():
    """label -> (PASS path, RUN_RECORD path, chain marker path, run name); read at call time."""
    return {"ADD185": (A185_PASS, A185_RECORD, A185_DONE, "C0R0Bb_s0"), "ADD187": (A187_PASS, A187_RECORD, None, "C0R0Bc_s0")}      # ADD187: no chain marker is read (its chain stops after C0R0Bc_s0 on purpose); the run record is


def read_parent_records():
    return {lab: (json.load(open(p)) if os.path.isfile(p) else None, json.load(open(rr)) if os.path.isfile(rr) else None, True if dn is None else os.path.isfile(dn), run) for lab, (p, rr, dn, run) in parent_files().items()}


def torch_now():
    """The torch version of the python that runs the trainer (one short CPU-only subprocess)."""
    try:
        o = subprocess.run([PY, "-c", "import torch;print(torch.__version__)"], capture_output=True, text=True, encoding="utf-8", timeout=300, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1")).stdout.split()
        return o[-1] if o else None
    except Exception:
        return None


def disk_problem(free_gib):
    """Free space on D: must be at least DISK_FLOOR_GIB (4.5 GiB on box 2 passes)."""
    if not (isinstance(free_gib, (int, float)) and not isinstance(free_gib, bool) and math.isfinite(free_gib)):
        return f"free space on D: not readable: {free_gib!r}"
    return None if free_gib >= DISK_FLOOR_GIB else f"free space on D: {free_gib:.2f} GiB < the floor {DISK_FLOOR_GIB} GiB"


def free_gib_now():
    import shutil
    try:
        return shutil.disk_usage(B2)[2] / 2 ** 30
    except OSError:
        return None


def parents_gate():
    """Before any GPU step, on every start: refuse unless tree, cache manifest and torch equal both parents' records."""
    for lab, (p, rr, dn, run) in parent_files().items():
        for f in (p, rr, dn):
            if f is not None and not os.path.isfile(f):
                stop(f"parents gate: {lab}: {f} is missing")
    bad, man, keys = tree_state()
    if bad:
        stop(f"parents gate: tree differs from its expected tree: {bad[:5]}")
    cur = {"tree_manifest_sha256": man, "tree_key_shas": keys, "cache_manifest_sha256": sha_f(CACHE_MANIFEST)}
    t = torch_now()
    pr = parents_problems(read_parent_records(), cur, t, TORCH_PIN)
    if pr:
        stop(f"parents gate: {pr}")
    dp = disk_problem(free_gib_now())
    if dp:
        stop(f"parents gate: {dp}")
    say(f"parents gate ok: tree {man[:12]}, cache manifest {cur['cache_manifest_sha256'][:12]}, torch {t}")


# ------------------------------------------------------------------ runtime
def say(m):
    line = time.strftime("%FT%TZ", time.gmtime()) + " " + m
    print(line, flush=True)
    open(RUN + "/logs/chain.log", "a").write(line + "\n")
    open(RUN + "/heartbeat.txt", "w").write(f"{line} pid {os.getpid()}\n")


def stop(why):
    say("ZZ A188 CHAIN STOP ZZ " + why)
    open(RUN + "/STOP.txt", "w").write(time.strftime("%FT%TZ", time.gmtime()) + " " + why + "\n")
    sys.exit(1)


def stop_requested():
    return os.path.exists(RUN + "/STOP.txt")


def step(name, fn):
    if os.path.isfile(f"{RUN}/done/{name}.done"):
        say(f"skip {name} (done)")
        return
    say(f"step {name} start")
    fn()
    open(f"{RUN}/done/{name}.done", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say(f"step {name} done")


def env_of(cpu):
    """Box 2 safe mode (D:/tanitad/env.cmd, verbatim values): 4 threads, AVX2 only, TEMP on D:. PYTHONPATH uses ';' (the Windows separator; ':' silently imports another tree)."""
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=";".join([TREE + "/stack", TREE + "/stack/scripts", TREE]), HF_HOME=B2 + "/hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
             PYTHONIOENCODING="utf-8", PYTHONUTF8="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4", ATEN_CPU_CAPABILITY="avx2",
             ONEDNN_MAX_CPU_ISA="AVX2", DNNL_MAX_CPU_ISA="AVX2", MKL_ENABLE_INSTRUCTIONS="AVX2", NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL",
             TEMP="D:\\tanitad\\tmp", TMP="D:\\tanitad\\tmp")
    if cpu:
        e["CUDA_VISIBLE_DEVICES"] = "-1"          # an EMPTY value shows the GPU on Windows
    else:
        e.pop("CUDA_VISIBLE_DEVICES", None)
    return e


TRAIN = [PY, "-P", TREE + "/stack/scripts/v8f_mini_train.py"]
argv_of = lambda r: json.load(open(f"{RUN}/argv/{r}.argv.json"))["argv"]
BELOW_NORMAL, NO_WINDOW = 0x00004000, 0x08000000


def spawn(args, env, fh):
    """Safe mode of %RUNSAFE%: below-normal priority, affinity 0xFF, no console window."""
    p = subprocess.Popen(args, env=env, cwd=TREE + "/stack/scripts", stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=BELOW_NORMAL | NO_WINDOW)
    if os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes
            ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.wintypes.HANDLE(int(p._handle)), ctypes.c_size_t(0xFF))
        except Exception:
            pass
    return p


def run_cpu(name, args, timeout=3 * 3600):
    with open(f"{RUN}/logs/{name}.log", "w") as fh:
        p = spawn(args, env_of(True), fh)
        try:
            return p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return -9


def inputs_problems(check_sha=True):
    """Every pinned input exists on box 2 and hashes to its pin (the pod's push_state values); the cache manifest is the pod's, byte for byte."""
    bad = []
    for rel, h in INPUT_PINS.items():
        f = f"{P185}/{rel}"
        if not os.path.isfile(f):
            bad.append("missing " + rel)
        elif check_sha and sha_f(f) != h:
            bad.append("sha256 differs " + rel)
    if not os.path.isfile(CACHE_MANIFEST):
        bad.append("missing cache manifest")
    elif sha_f(CACHE_MANIFEST) != CACHE_MANIFEST_SHA:
        bad.append("cache manifest sha256 differs from the pod's")
    return bad


def load_parent_argv(r):
    """The argv the parent of arm r wrote on box 2; None when the file is absent."""
    lab, run, d, _ = PARENT_OF[r]
    p = f"{d}/{run}.argv.json"
    return json.load(open(p))["argv"] if os.path.isfile(p) else None


def out_problems():
    """--out must be new: a run dir that already holds any file is refused (never overwrite). The a188 root is not the parents' root."""
    bad = []
    for r in NAMES:
        d = f"{RUN}/runs/{r}/train"
        if os.path.isdir(d) and os.listdir(d):
            bad.append(f"{d} is not empty")
        if not d.startswith(RUN + "/") or d.startswith((P185, P187)):
            bad.append(f"{d} lies under a parent root")
    return bad


def render():
    bad, man, _ = tree_state()
    if bad:
        stop(f"tree_a184 differs from its expected tree: {bad[:5]}")
    pn = pin_problems()
    if pn:
        stop(f"PINS_A188.json: {pn}")
    ip = inputs_problems()
    if ip:
        stop(f"inputs: {ip}")
    ob = out_problems()
    if ob:
        stop(f"--out must be new: {ob}")
    os.makedirs(RUN + "/argv", exist_ok=True)
    rec = {"tree_manifest_sha256": man, "rollout_k": ROLLOUT_K, "runs": {}}
    av = {}
    for r in NAMES:
        key = SPEC[r]["src"]
        src = json.load(open(f"{SRC_ARGV}/{key}.argv.json"))["argv"]
        if argv_sha(src) != SRC_ARGV_SHA.get(key):
            stop(f"source argv {key} differs from its pinned sha256")
        n = render_arm(r, src)
        pb = argv_problems(r, src, n)
        pb += parent_diff_problems(r, n, load_parent_argv(r))
        if pb:
            stop(f"render {r}: {pb}")
        json.dump({"run": r, "arm": SPEC[r]["arm"], "base": "RH_s0", "source": key, "argv": n}, open(f"{RUN}/argv/{r}.argv.json", "w"), indent=1)
        av[r] = n
        rec["runs"][r] = {"argv_sha256": argv_sha(n), "source": key, "source_argv_sha256": argv_sha(src), "differs_from_source_only_in": ROUTE_FLAGS + [ROLLOUT_FLAG],
                          "parent": PARENT_OF[r][0] + " " + PARENT_OF[r][1], "n_changed_tokens": len(token_diff(src, n))}  # token_diff counts the --out value and the tail beyond the source length
    cd = card_diff_problems(av)
    if cd:
        stop(f"card argv-diff controls: {cd}")
    json.dump(rec, open(RUN + "/B2_RENDER.json", "w"), indent=1)
    say(f"rendered {len(NAMES)} argv (diff to the parents' box-2 argv = --out + the rollout flag with its three values only); tree manifest {man[:12]}")


def cache_check(sample=150):
    """Every manifest row has its clip file with the manifest size (10k rows: the row's bytes; corpus rows: repack.src_bytes, the cache_full file); md5 of a deterministic sample of `sample` rows."""
    import hashlib as _h
    rows = [json.loads(x) for x in open(CACHE_MANIFEST, encoding="utf-8") if x.strip()]
    if len(rows) != 14512:
        stop(f"cache manifest has {len(rows)} rows, not 14512")
    bad = []
    for x in rows:
        f = f"{CACHE_DIR}/train/{x['file']}"
        want = x["bytes"] if x["repack"]["part"] == "10k" else x["repack"]["src_bytes"]
        if not os.path.isfile(f) or os.path.getsize(f) != want:
            bad.append(x["clip"])
    if bad:
        stop(f"cache_check: {len(bad)} clips missing or of the wrong size, first {bad[:3]}")
    k = max(1, len(rows) // sample)
    for x in rows[::k]:
        h = _h.md5()
        with open(f"{CACHE_DIR}/train/{x['file']}", "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""):
                h.update(b)
        want = x["md5"] if x["repack"]["part"] == "10k" else x["repack"]["src_md5"]
        if h.hexdigest() != want:
            stop(f"cache_check: md5 of {x['clip']} differs from the manifest")
    say(f"cache_check ok: {len(rows)} rows by size, {len(rows[::k])} by md5")


def pin_problems(torch_pin=None, k=None):
    """PINS_A188.json must hold a torch pin and the card's rollout lengths (10, 7, 3)."""
    torch_pin = TORCH_PIN if torch_pin is None else torch_pin
    k = PIN_K if k is None else k
    bad = []
    if not isinstance(torch_pin, str) or not torch_pin:
        bad.append(f"torch pin {torch_pin!r}")
    if k != ROLLOUT_K:
        bad.append(f"rollout_k {k!r} != {ROLLOUT_K}")
    return bad


def card_diff_problems(av):
    """The card controls on the two box-2 argv: each carries the rollout flag once, at the end, with (10, 7, 3), and no act-cons flag; seeds are 100 / 200; each --out is its own run dir; the two differ in --seed and --out only. Anything swapped, extra or missing refuses."""
    bad = []
    try:
        b, c = av["C0R1Bb_s0"], av["C0R1Bc_s0"]
        tok = lambda a, f: a[a.index(f) + 1]
        if [tok(b, "--seed"), tok(c, "--seed")] != ["100", "200"]:
            bad.append(f"seeds are {[tok(b, '--seed'), tok(c, '--seed')]}, not 100 / 200")
        for r in NAMES:
            a = av[r]
            if tok(a, "--out") != f"{RUN}/runs/{r}/train":
                bad.append(f"{r}: run dir {tok(a, '--out')}")
            if any(f in a for f in ACFLAGS):
                bad.append(f"{r} carries an act-cons flag")
            if a.count(ROLLOUT_FLAG) != 1 or a[-len(R1_TAIL):] != R1_TAIL:
                bad.append(f"{r}: the rollout flag is not exactly once at the end with {ROLLOUT_K}")
        bad += only_diff_problems(b, c, ["--seed", "--out"], "C0R1Bb_s0 vs C0R1Bc_s0")
    except (ValueError, KeyError, IndexError) as e:
        bad.append(f"argv lacks a flag or a run: {e}")
    return bad


def no_act_cons_check():
    """Card section 7, read back from the BUILT selfcheck of each run: the built rollout lengths equal (10, 7, 3) (and the declared ones), and no act-cons key exists anywhere in it."""
    for r in NAMES:
        sc = json.load(open(f"{RUN}/selfcheck/{r}/selfcheck.json"))
        wl = (sc.get("levers") or {}).get("wm_ladder_readback") or {}
        k = (wl.get("built") or {}).get("k")
        if k != ROLLOUT_K or (wl.get("declared") or {}).get("wm_rollout_k") != ROLLOUT_K:
            stop(f"card control: {r} built rollout lengths {k}, declared {(wl.get('declared') or {}).get('wm_rollout_k')}, not {ROLLOUT_K}")
        ak = act_cons_keys(sc)
        if ak:
            stop(f"card control: {r} selfcheck holds act-cons keys {ak[:6]}")
    say(f"card control ok: built rollout lengths {ROLLOUT_K} in both selfchecks, no act-cons key")


def sc_run(r):
    out = f"{RUN}/selfcheck/{r}"
    os.makedirs(out, exist_ok=True)
    a = argv_of(r)
    a[a.index("--out") + 1] = out
    a[a.index("--device") + 1] = "cpu"
    return run_cpu(f"selfcheck_{r}", TRAIN + a + ["--selfcheck-only"])


def selfcheck(r, rc):
    out = f"{RUN}/selfcheck/{r}"
    lg = open(f"{RUN}/logs/selfcheck_{r}.log", errors="replace").read()
    try:
        sc = json.load(open(out + "/selfcheck.json"))
    except Exception as e:
        stop(f"selfcheck {r}: no selfcheck.json ({type(e).__name__}); rc={rc} tail {lg[-300:]!r}")
    bad = judge_selfcheck(r, sc, lg, rc)
    if bad:
        stop(f"selfcheck {r} FAILED: {bad}")
    rec = {"run": r, "PASS": True, "selfcheck_sha256": sha_f(out + "/selfcheck.json"), **binding_now(r)}
    json.dump(rec, open(out + "/PASS.json", "w"), indent=1)


def selfcheck_all():
    """One at a time on CPU (box 2 safe mode: 4 threads)."""
    for r in NAMES:
        if os.path.isfile(f"{RUN}/done/selfcheck_{r}.done"):
            continue
        rc = sc_run(r)
        step(f"selfcheck_{r}", lambda r=r, rc=rc: selfcheck(r, rc))


def require_pass(r):
    rec = json.load(open(f"{RUN}/selfcheck/{r}/PASS.json"))
    bad = check_pass_record(r, rec, binding_now(r))
    if bad:
        stop(f"run {r}: no valid PASS record: {bad}")


# ------------------------------------------------------------------ ledger + GPU job
def ledger_load():
    p = RUN + "/GPU_LEDGER.json"
    return json.load(open(p)) if os.path.isfile(p) else {"smoke_s": 0.0, "smoke_est_s": None, "runs": {}}


def ledger_save(L):
    json.dump(L, open(RUN + "/GPU_LEDGER.json", "w"), indent=1)


def post_sharing(msg):
    try:
        open(RUN + "/SHARING.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} b2 ADD188: {msg}\n")
    except OSError:
        pass


def gpu_mem_used_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", timeout=30).stdout
        return int(o.split()[0])
    except Exception:
        return None


def attempt_book(name, t0, t1, rc, note=""):
    """ONE line per GPU attempt: seconds are realised whether the attempt finished, was aborted, or was killed by a reboot (the tick below also writes the running total to the ledger every 10 s)."""
    with open(RUN + "/ATTEMPTS.jsonl", "a") as f:
        f.write(json.dumps({"unit": name, "start": time.strftime("%FT%TZ", time.gmtime(t0)), "end": time.strftime("%FT%TZ", time.gmtime(t1)), "sec": round(t1 - t0, 1), "rc": rc, "note": note,
                            "peak_mem_used_mib": PEAK["mib"]}) + "\n")


def gpu_job(name, args, log, on_tick):
    """No pod lock, no PRIORITY file: the box-2 busy file is held by main(); a job starts only when the GPU memory in use is <= GPU_IDLE_MIB (the PI's desktop apps hold ~1.4-1.9 GB).
    Peak VRAM is sampled every 2 s. A STOP.txt or an on_tick reason terminates the trainer (it resumes from ckpt_last.pt on the next start). Returns (rc | 'ABORT:<why>', gpu_seconds)."""
    while True:
        if stop_requested():
            sys.exit(1)
        m = gpu_mem_used_mib()
        if m is not None and m <= GPU_IDLE_MIB:
            break
        say(f"{name}: GPU memory in use {m} MiB (idle bar {GPU_IDLE_MIB}); waiting")
        time.sleep(120)
    PEAK.update(base=m, mib=m, n=0)
    done = threading.Event()

    def sampler():
        while not done.is_set():
            v = gpu_mem_used_mib()
            if v is not None:
                PEAK["n"] += 1
                PEAK["mib"] = max(PEAK["mib"] or 0, v)
            done.wait(2.0)
    th = threading.Thread(target=sampler, daemon=True)
    t0 = time.time()
    say(f"{name}: GPU start (memory in use before: {m} MiB)")
    post_sharing(f"{name} GPU start")
    abort = None
    th.start()
    with open(log, "a") as fh:
        p = spawn(args, env_of(False), fh)
        while p.poll() is None:
            time.sleep(10)
            why = on_tick(time.time() - t0) if not abort else None
            if stop_requested() or why:
                abort = why or "STOP.txt present"
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                break
    done.set()
    th.join(5)
    t1 = time.time()
    attempt_book(name, t0, t1, p.returncode, abort or "")
    post_sharing(f"{name} GPU end rc {p.returncode}, {t1 - t0:.0f} s")
    return ("ABORT:" + abort if abort else p.returncode), t1 - t0


# ------------------------------------------------------------------ smoke
def vram_problem(peak_mib):
    """The peak GPU memory in use (the whole card, desktop included) of the smoke must be readable and at most VRAM_LIMIT_MIB: the R1 rollout is longer than the parents' and the card has 8 GB."""
    if not (isinstance(peak_mib, (int, float)) and not isinstance(peak_mib, bool) and math.isfinite(peak_mib)):
        return f"peak VRAM not readable: {peak_mib!r}"
    return None if peak_mib <= VRAM_LIMIT_MIB else f"peak VRAM {peak_mib} MiB > {VRAM_LIMIT_MIB} MiB (an 8 GB card spills to host memory above this)"


def smoke():
    r = SMOKE_RUN
    require_pass(r)
    D = RUN + "/smoke/" + SMOKE_RUN
    os.makedirs(D, exist_ok=True)
    a = argv_of(r)
    n = list(a)
    n[n.index("--out") + 1] = D + "/train"
    n[n.index("--steps") + 1] = "60"
    n += ["--log-every", "10", "--ckpt-every", "1000"]
    d = [x[0] for x in token_diff(a, n)]
    assert len(d) >= 2, d
    L = ledger_load()

    def tick(el):
        return None

    rc, used = gpu_job(f"smoke {SMOKE_RUN} 60 steps", TRAIN + n, D + "/smoke.log", tick)
    L["smoke_s"] = L.get("smoke_s", 0.0) + used
    ledger_save(L)
    lg = open(D + "/smoke.log", errors="replace").read()
    if rc != 0 or "DONE {" not in lg:
        stop(f"smoke FAILED rc={rc}; tail {lg[-400:]!r}")
    rows = [json.loads(x) for x in open(D + "/train/train_log.jsonl") if x.strip().startswith("{")]
    rows = [x for x in rows if "step" in x and "sec" in x]
    by = {x["step"]: x for x in rows}
    if not all(k in by for k in (20, 60)):
        stop(f"smoke: logged steps {sorted(by)}")
    pace = (by[60]["sec"] - by[20]["sec"]) / 40.0
    tot = [x.get("total") for x in rows]
    if not tot or not all(finite(v) for v in tot) or not all(finite(x.get("wm")) for x in rows):
        stop(f"smoke: total / wm not logged finite on every row: {tot[:6]}")
    if any(str(k).startswith("act_cons") for x in rows for k in x):
        stop("smoke: an act_cons key is logged (this card has none)")
    startup = max(0.0, used - yield_loss().get(f"smoke {SMOKE_RUN} 60 steps", 0.0) - by[60]["sec"])
    est = startup + STEPS * pace
    L["smoke_est_s"], L["smoke_pace_s_per_step"], L["smoke_startup_s"] = est, pace, startup
    ledger_save(L)
    ok, realised, proj = budget_ok(L, NAMES, est)
    rec = {"pace_s_per_step": pace, "startup_s": startup, "per_run_est_s": est, "projected_runs_gpu_h": (realised + proj) / 3600.0, "budget_h": BUDGET_H,
           "basis": "every run priced at the C0R1Bb smoke pace until a run of its class has completed", "smoke_gpu_s": used, "peak_vram_mib_total": PEAK["mib"], "baseline_vram_mib": PEAK["base"], "peak_vram_mib_over_baseline": None if PEAK["mib"] is None else PEAK["mib"] - PEAK["base"], "vram_samples": PEAK["n"], "gpu": GPU_NAME}
    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
    vp = vram_problem(PEAK["mib"])
    if vp:
        stop(f"smoke: {vp}")
    say(f"SMOKE pace {pace:.3f} s/step, startup {startup:.0f} s, per run {est:.0f} s, projection over all runs {rec['projected_runs_gpu_h']:.2f} GPU-h (bar {BUDGET_H})")
    if not ok:
        stop(f"smoke projection {rec['projected_runs_gpu_h']:.2f} GPU-h exceeds {BUDGET_H}")
    open(RUN + "/SMOKE_DONE", "w").write(json.dumps(rec) + "\n")
    # the smoke checkpoint is own temp (a 60-step probe run of no analysis value): delete by literal path, logged
    ck = D + "/train/ckpt_last.pt"
    if os.path.isfile(ck):
        sz = os.path.getsize(ck)
        os.remove(ck)
        say(f"deleted own temp {ck} ({sz} bytes)")


# ------------------------------------------------------------------ runs
def one_run(r):
    D = f"{RUN}/runs/{r}"
    require_pass(r)
    L = ledger_load()
    est = L.get("smoke_est_s")
    idx = NAMES.index(r)
    ok, realised, proj = budget_ok(L, NAMES[idx:], est)
    if not ok:
        stop(f"GPU BUDGET: realised {realised / 3600:.2f} h + projected {proj / 3600:.2f} h > {BUDGET_H} h before {r}")
    os.makedirs(D + "/train", exist_ok=True)
    prev = L["runs"].get(r, {}).get("gpu_s", 0.0)

    def tick(el):
        L2 = ledger_load()
        L2["runs"][r] = {"gpu_s": prev + el, "done": False}
        ledger_save(L2)
        tot = L2.get("smoke_s", 0.0) + sum(v.get("gpu_s", 0.0) for v in L2["runs"].values())
        return f"realised {tot / 3600:.2f} GPU-h > {BUDGET_H}" if tot / 3600.0 > BUDGET_H else None

    rc, used = gpu_job(r, TRAIN + argv_of(r), D + "/train.log", tick)
    L = ledger_load()
    L["runs"][r] = {"gpu_s": prev + used, "done": False}
    ledger_save(L)
    ck = D + "/train/ckpt_last.pt"
    lg = open(D + "/train.log", errors="replace").read()
    if isinstance(rc, str):
        stop(f"run {r} {rc}")
    if rc != 0 or not os.path.isfile(ck) or "DONE {" not in lg:
        stop(f"run {r} FAILED rc={rc}; tail {lg[-300:]!r}")
    L["runs"][r]["done"] = True
    ledger_save(L)
    rec = json.load(open(f"{RUN}/selfcheck/{r}/PASS.json"))
    json.dump({"run": r, "ckpt": ck, "ckpt_sha256": sha_f(ck), "argv_sha256": rec["argv_sha256"], "gpu_s": round(prev + used), "gpu": GPU_NAME + " (box 2)"}, open(D + "/RUN_RECORD.json", "w"), indent=1)
    say(f"run {r} done: {(prev + used) / 60:.0f} GPU-min; ledger total {(L.get('smoke_s', 0) + sum(v['gpu_s'] for v in L['runs'].values())) / 3600:.2f} GPU-h")


def pid_alive(pid):
    try:
        o = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FI", "IMAGENAME eq python.exe", "/NH"], capture_output=True, text=True, encoding="utf-8", timeout=30).stdout
        return str(pid) in o
    except Exception:
        return True                                   # unknown: assume alive, never take a lock over


def busy_body():
    return f"{OWNER} chain pid {os.getpid()} started {time.strftime('%FT%TZ', time.gmtime())}. Do NOT launch box 2 jobs while this file exists.\n"


def lock_release():
    try:
        if open(BUSY).read().startswith(f"{OWNER} chain pid {os.getpid()} "):
            os.remove(BUSY)
    except OSError:
        pass


def lock_take():
    """The box-2 busy file (what the queue's P['busy'] is): O_EXCL create. Held by another owner -> exit 4 (nothing is written, no STOP.txt: not a failure). Held by a dead A188 chain (a reboot or
    a kill) -> taken over, logged: the runs resume from ckpt_last.pt."""
    os.makedirs(os.path.dirname(BUSY), exist_ok=True)
    try:
        fd = os.open(BUSY, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, busy_body().encode())
        os.close(fd)
    except FileExistsError:
        cur = open(BUSY).read()
        pid = cur.split()[3] if cur.startswith(f"{OWNER} chain pid ") and len(cur.split()) > 3 else None
        if pid and pid.isdigit() and not pid_alive(int(pid)):
            open(BUSY, "w").write(busy_body())
            say(f"took over the busy file of a dead {OWNER} chain (pid {pid}): restart after a reboot / kill")
        else:
            print("busy-held:", cur[:200])
            sys.exit(4)
    atexit.register(lock_release)


def main():
    for d in (RUN, RUN + "/done", RUN + "/logs", RUN + "/argv", RUN + "/selfcheck", RUN + "/runs", B2 + "/tmp"):
        os.makedirs(d, exist_ok=True)
    if os.path.exists(RUN + "/STOP.txt"):
        print("STOP.txt present; remove it (and fix the cause) before a relaunch")
        sys.exit(1)
    lock_take()
    prev = RUN + "/chain.pid"
    if os.path.isfile(prev):
        say(f"previous chain pid {open(prev).read().strip()} is gone: resuming (done-files, ckpt_last.pt)")
    open(prev, "w").write(str(os.getpid()))
    say(f"A188 chain start pid {os.getpid()}")
    parents_gate()                                 # every start, before any GPU step: tree, cache manifest, argv sha and torch equal both parents' records
    step("render", render)
    step("cache_check", cache_check)
    selfcheck_all()
    no_act_cons_check()
    step("smoke", smoke)
    for r in NAMES:
        step(f"run_{r}", lambda r=r: one_run(r))
    open(RUN + "/A188_CHAIN.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say("ZZ A188 CHAIN DONE ZZ")


def _src_dir():
    return SRC_ARGV if os.path.isdir(SRC_ARGV) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "src_argv")


def dry_render(dest, parent_pulled=None):
    """--dry: render the two box-2 argv to DEST from the source argv (pure text). Refuses a wrong pin, a source with a wrong sha, a failed card control, a difference to the parents' box-2 argv other than --out and the R1 tail.
    The parents' box-2 argv are read from their run folders on box 2, or (dev box) from the pulled copies <parent_pulled>/<A185B2_C0R0Bb_s0 | A187_C0R0Bc_s0>/argv.json; with neither present the parent comparison is SKIPPED and says so."""
    pn = pin_problems()
    if pn:
        print("REFUSED: pins:", pn)
        return 1
    sd, av, rec = _src_dir(), {}, {}
    os.makedirs(dest, exist_ok=True)

    def parent(r):
        if parent_pulled:
            p = f"{parent_pulled}/{PARENT_OF[r][3]}/argv.json"
            return json.load(open(p))["argv"] if os.path.isfile(p) else None
        return load_parent_argv(r)
    for r in NAMES:
        key = SPEC[r]["src"]
        src = json.load(open(f"{sd}/{key}.argv.json"))["argv"]
        if argv_sha(src) != SRC_ARGV_SHA.get(key):
            print("REFUSED: source argv", key, "sha differs from its pin")
            return 1
        n = render_arm(r, src)
        pb = argv_problems(r, src, n)
        if pb:
            print("REFUSED:", r, pb)
            return 1
        par = parent(r)
        pc = "skipped (no parent argv here)" if par is None else "equal except --out and the rollout tail"
        if par is not None:
            pb = parent_diff_problems(r, n, par)
            if pb:
                print("REFUSED:", r, pb)
                return 1
        av[r] = n
        json.dump({"run": r, "arm": SPEC[r]["arm"], "base": "RH_s0", "source": key, "argv": n}, open(os.path.join(dest, f"{r}.argv.json"), "w"), indent=1)
        rec[r] = {"tokens": len(n), "argv_sha256": argv_sha(n), "source": key, "source_argv_sha256": argv_sha(src), "changed_tokens_vs_source": [x[0] for x in token_diff(src, n)], "parent": PARENT_OF[r][0] + " " + PARENT_OF[r][1], "parent_check": pc}
    cd = card_diff_problems(av)
    if cd:
        print("REFUSED: card argv-diff controls:", cd)
        return 1
    json.dump(rec, open(os.path.join(dest, "RENDER_A188.json"), "w"), indent=1)
    print(json.dumps({r: v["argv_sha256"][:12] for r, v in rec.items()}))
    return 0


def preflight():
    """--preflight (read-only, box 2; runs while nothing else runs): inputs and their shas, tree, both parents' records and the torch pin, free space, GPU memory, busy file. Prints one JSON line; exit 0 only if everything the chain needs is present."""
    out = {"inputs_problems": inputs_problems(), "pin_problems": pin_problems()}
    bad, man, keys = tree_state() if os.path.isfile(EXPECTED_TREE) and os.path.isdir(TREE) else (["no tree"], None, None)
    out["tree_bad"] = bad[:5]
    try:
        out["parents_problems"] = parents_problems(read_parent_records(), {"tree_manifest_sha256": man, "tree_key_shas": keys, "cache_manifest_sha256": sha_f(CACHE_MANIFEST)}, torch_now(), TORCH_PIN)
    except Exception as e:
        out["parents_problems"] = [f"{type(e).__name__}: {e}"]
    out["out_problems"] = out_problems()
    out["free_gib_D"] = None if free_gib_now() is None else round(free_gib_now(), 2)
    out["disk_problem"] = disk_problem(free_gib_now())
    out["gpu_mem_used_mib"] = gpu_mem_used_mib()
    out["busy_file"] = open(BUSY).read()[:120] if os.path.isfile(BUSY) else None
    out["python"] = sys.version.split()[0]
    print(json.dumps(out))
    return 0 if not (out["inputs_problems"] or out["pin_problems"] or out["tree_bad"] or out["parents_problems"] or out["disk_problem"]) else 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", metavar="DEST")
    ap.add_argument("--parent-pulled", metavar="DIR", help="dev box only: folder holding the pulled A185B2_C0R0Bb_s0/argv.json and A187_C0R0Bc_s0/argv.json copies")
    ap.add_argument("--preflight", action="store_true")
    A = ap.parse_args()
    if A.dry:
        sys.exit(dry_render(A.dry, A.parent_pulled))
    if A.preflight:
        sys.exit(preflight())
    if A.selftest:
        print("import ok")
        sys.exit(0)
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        stop("EXCEPTION " + traceback.format_exc()[-600:])
