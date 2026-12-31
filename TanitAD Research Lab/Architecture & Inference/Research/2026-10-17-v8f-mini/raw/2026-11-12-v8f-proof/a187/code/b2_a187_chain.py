#!/usr/bin/env python3
"""b2_a187_chain.py -- TWO runs on box 2 (RTX 4060 8 GB, D:/tanitad/a187), card ADD187 (PREREG_V8F_PROOF_ADD187.md, frozen), built from the ADD186 box-2 chain b2_a186_chain.py (e58b3726) by make_a187chain.py (counted replacements). NOT launched by its builder.
Runs (order): C0R0Bc_s0 (the argv of ADD185's box-2 C0R0B_s0 with --seed 200 and --out changed, nothing else; no act-cons flag), V2Fc_s0 (the argv of ADD186's box-2 V2F_s0 with --seed 200 and --out changed, nothing else; W 2.51125e-05 = 3 sqrt(3) x 4.8329e-06).
3,000 steps each, level 2, vector target, base RH_s0. The ONE difference from the parents is the fine-tune seed (card section 1).
Source argv: src_argv/C0R0B_s0.argv.json and src_argv/V2F_s0.argv.json are the two box-2 argv files of the parents (sha256 pinned in src_argv/SRC_ARGV_SHA.json, equal to the argv_sha256 of the parents' PASS records). Rendering changes the value after --seed and the value after --out and nothing else;
the same holds against the argv files the parents wrote on box 2 (A185 run_a185b2/argv/C0R0B_s0.argv.json, A186 run_a186/argv/V2F_s0.argv.json). Any third difference refuses.
Reused IN PLACE, read only, never written: tree (D:/tanitad/a185b2/tree_a184, 873 files), inputs (a185b2/inputs, a185b2/rh), the probe, the cache (D:/tanitad/cache_union).
Refusal before any GPU step (parents_gate): the tree manifest and key-file shas, the cache manifest sha and the torch version must equal what the PASS / RUN_RECORD of BOTH parents (ADD185 C0R0B_s0, ADD186 V2F_s0) hold; each parent's chain marker must exist. RUN_RECORD holds no torch version, so the torch pin is PROBES_A187.json torch_parents (the ADD186 pin, MEASURED on box 2).
Steps (done-file each; the first failure writes STOP.txt): render, parents gate, cache_check, selfcheck (CPU, one at a time, ADD186 judge unchanged), smoke (V2Fc_s0, 60 steps, peak VRAM + s/step),
run_<r> in the order above (resume from ckpt_last.pt after a reboot or a kill; seconds booked PER ATTEMPT in GPU_LEDGER.json / ATTEMPTS.jsonl). STOP when realised + projected > BUDGET_S (2.5 GPU-h). A --out that already holds a train log or a checkpoint is refused at a fresh start (never overwrite).
Free space on D: below DISK_FLOOR_GIB (2.0; box 2 had 4.5 GiB, a run is about 0.1 GiB) refuses; 4.5 GiB passes.
No pod lock, no PRIORITY file: the chain takes the box-2 busy file D:/tanitad/rhacc10k/BOX2_BUSY.txt (O_EXCL) and refuses while another owner holds it; the dev-box lock C:/Users/Admin/box2_ship/BOX2_BUSY.txt is taken by drive_a187.sh BEFORE this chain is launched.
Modes: --selftest (import only); --dry DEST (render the two argv to DEST, no box-2 files needed); --preflight (read-only checks on box 2).
The pure logic is tested by test_b2_a187_chain.py."""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback

import atexit, threading

B2 = "D:/tanitad"
ROOT = B2 + "/a187"
P185 = B2 + "/a185b2"                         # ADD185's root on box 2: tree, inputs, RH_s0 and the probe are REUSED IN PLACE from here (read only, never written)
P186 = B2 + "/a186"                           # ADD186's root on box 2 (its run records are read only)
CODE = ROOT + "/code"
TREE = P185 + "/tree_a184"                    # ADD185's tree (873 files = expected_tree.json), read only
RUN = ROOT + "/run_a187"
SRC_ARGV = CODE + "/src_argv"                 # the two box-2 argv of the parents this card renders from (sha pinned in SRC_ARGV_SHA.json)
CACHE_DIR = B2 + "/cache_union"               # <CACHE_DIR>/train/{manifest.jsonl, clips/}: ADD185's union cache, read only
CACHE_MANIFEST = CACHE_DIR + "/train/manifest.jsonl"
CACHE_MANIFEST_SHA = "86024091430ba6fa17308177501853c8b7aee614ee0a5fd15f3e211580f5d473"      # the pod's cache_union manifest: byte-identical
EXPECTED_TREE = CODE + "/expected_tree.json"
A185_RUN = P185 + "/run_a185b2"               # ADD185's run folder on box 2 (read only)
A185_PASS = A185_RUN + "/selfcheck/C0R0B_s0/PASS.json"          # tree, key-file and cache bindings of ADD185's control
A185_RECORD = A185_RUN + "/runs/C0R0B_s0/RUN_RECORD.json"
A185_DONE = A185_RUN + "/A185B2_CHAIN.DONE"
A185_ARGV_DIR = A185_RUN + "/argv"
A186_RUN = P186 + "/run_a186"                 # ADD186's run folder on box 2 (read only)
A186_PASS = A186_RUN + "/selfcheck/V2F_s0/PASS.json"
A186_RECORD = A186_RUN + "/runs/V2F_s0/RUN_RECORD.json"
A186_DONE = A186_RUN + "/A186_CHAIN.DONE"
A186_ARGV_DIR = A186_RUN + "/argv"
PY = B2 + "/venv/Scripts/python.exe"
BUSY = B2 + "/rhacc10k/BOX2_BUSY.txt"         # the box-2 busy file of the queue (box2_*_queue.py writes P['busy'] = <root>/BOX2_BUSY.txt)
BUDGET_S = 9000.0                             # the card's 2.5 GPU-h stop line
BUDGET_H = BUDGET_S / 3600.0
DISK_FLOOR_GIB = 2.0                          # free space on D: below this refuses (box 2 had 4.5 GiB; two runs + smoke need about 0.4 GiB)
GPU_IDLE_MIB = int(os.environ.get("B2_GPU_IDLE_MIB", "3000"))      # the PI's desktop holds ~1.4-1.9 GB; a trainer starts only below this
GPU_NAME = "RTX 4060 8 GB"
PEAK = {"mib": None, "base": 0, "n": 0}
OWNER = "A187"
BASE_SHA = {"0": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "1": "c387f4ce363ebb8cc534424cbd1934f5b8ab8191ce97f97caf62d10ec5ac9fd9",
            "2": "0ba5d78e766b6fd1575937bb0659757ab0b091f4c1bf54835ee81c01ba6064eb"}
# PROBES_A187.json: {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: box-2 path}, "w_rule": "3sqrt3_of_add184", "w_parent_add184": "4.8329e-06", "w_factor": {"F": 3 sqrt(3)}, "torch_parents": "<version>"}; only V2Fc_s0 has an entry (the control has no probe).
# w_problems() REFUSES a placeholder, a W entry for any run but V2Fc_s0, a W that is not the card's literal 2.51125e-05, a factor against 4.8329e-06 that is not 3 sqrt(3) (rtol 1e-5), a parent / rule that differs from this file's constants.
_PJP = CODE + "/PROBES_A187.json"
if not os.path.isfile(_PJP):
    _PJP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PROBES_A187.json")      # dev box: next to this file
_PJ = json.load(open(_PJP)) if os.path.isfile(_PJP) else {"probes": {}, "w": {}, "probe_path": {}}
PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]
W_RULE, W_PARENT, W_FACTOR, TORCH_PIN = _PJ.get("w_rule"), _PJ.get("w_parent_add184"), _PJ.get("w_factor"), _PJ.get("torch_parents")
PARENT_W = "4.8329e-06"                       # ADD184's V2T_s0 weight (its RMS-matched rule); the factor of this card is against it
FACTORS = {"F": 3.0 * math.sqrt(3.0)}
RTOL_W = 1e-5
W_CARD = "2.51125e-05"                        # the card's literal (ADD186's V2F_s0), asserted below against the rule
assert f"{FACTORS['F'] * float(PARENT_W):.6g}" == W_CARD
W_RULE_NAME = "3sqrt3_of_add184"
_SRC_SHA_P = SRC_ARGV + "/SRC_ARGV_SHA.json"
if not os.path.isfile(_SRC_SHA_P):
    _SRC_SHA_P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src_argv", "SRC_ARGV_SHA.json")
SRC_ARGV_SHA = json.load(open(_SRC_SHA_P)) if os.path.isfile(_SRC_SHA_P) else {}
# pinned sha256 of every input the five argv read, under ROOT (box 2); verified by render() before anything runs. Equal to the pod's push_state/B_inputs.done.
INPUT_PINS = {"inputs/v9_labels_union.npz": "c630dab018ce3b968b4c60a9ee7e1422a6cf6db3598a390e5c4a184c85314874", "inputs/lead_union.npz": "e96c2d5e315cb76e5eaf87fb303ba9de17e3ebabf873f6dbd15451c29d25bdb3",
              "inputs/speed_union.jsonl": "fd808a26c3e87ee1d7e65ea6183d6b4112476c1002fa6b1fdbfbf3aeb9cfaf9c", "inputs/join_union.npz": "4d3d5169e0c7760c1b5f3e78eb1c9b09918486974601116ca3822705a493a597",
              "inputs/p10/p10_prior.pt": "14a062a91078266a1b3226af91bf52b23b5238d84fe7e633323d0b0bea2703bf", "inputs/native_tracks_union.pt": "938bc57277e5b5f71bef9a9972004ce6332a377495a785c892c3759749724fc4",
              "rh/RH_s0/ckpt_last.pt": "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5", "inputs/probe/PROBE180_U2_RH_s0.pt": "03c9abe3ead900fe99713d458bebd68091f2f6bc5718bd123b1616f86b3d4f5b"}
W_NORM = 12.408699989318848                   # |w| of PROBE180_U2_RH_s0.pt (sha 03c9abe3...), MEASURED from the file; beta_norm of the built record must be 1 / W_NORM (rtol 1e-6)
SEEDS = {"C0R0Bc_s0": 200, "V2Fc_s0": 200}
DROP1 = {"--dagger-bank", "--dagger-bank-sha256", "--dagger-seed", "--dagger-bank-readout", "--dagger-bank-kappa", "--wm-aux", "--w-wm-aux"}
KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_rh.py", "stack/tanitad/models/act_cons_lvl.py", "stack/tanitad/models/act_cons_vec.py", "stack/tanitad/models/v8f_mini.py",
             "stack/tanitad/models/hjepa.py", "stack/tanitad/data/v8f_mini_data.py", "stack/tanitad/data/v8f_dagger.py", "stack/scripts/v8f_dagger_bank.py",
             "stack/tests/test_v8f_act_cons_rh.py", "stack/tests/test_v8f_act_cons_lvl.py", "stack/tests/test_v8f_act_cons_vec.py"]
# (name, arm, base, seed, c1, r1, level, source argv key)  -- the run order of the card; the source is the parents' box-2 argv this run must reproduce with --seed and --out changed only
RUNS = [("C0R0Bc_s0", "C0R0Bc", 0, 200, 0, 0, 2, "C0R0B_s0"), ("V2Fc_s0", "V2Fc", 0, 200, 1, 0, 2, "V2F_s0")]
NAMES = [r[0] for r in RUNS]
SPEC = {r[0]: dict(arm=r[1], base=r[2], seed=r[3], c1=bool(r[4]), r1=bool(r[5]), level=r[6], src=r[7]) for r in RUNS}
# the parent run each arm differs from by --seed and --out only: (label, run name in the parent's folder, argv dir of the parent on box 2, pulled-copy folder name on the dev box)
PARENT_OF = {"C0R0Bc_s0": ("ADD185", "C0R0B_s0", A185_ARGV_DIR, "A185B2_C0R0B_s0"), "V2Fc_s0": ("ADD186", "V2F_s0", A186_ARGV_DIR, "A186_V2F_s0")}
STEPS = 3000
SMOKE_RUN = "V2Fc_s0"
REACH = {1: ("grad_norm_predictor_L1", "grad_norm_act_embed"), 2: ("grad_norm_predictor_L2", "grad_norm_macro_L2", "grad_norm_act_embed")}


def sha_f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def argv_sha(argv):
    return hashlib.sha256(" ".join(argv).encode()).hexdigest()


def probe_key(r):
    return r


def probe_path(r):
    return PPATH[r]


# ------------------------------------------------------------------ render (pure)
ACFLAGS = ["--w-act-cons", "--act-cons-probe", "--act-cons-probe-sha256", "--act-cons-level", "--act-cons-target"]
ROUTE_FLAGS = ["--seed", "--out"]


def render_arm(r, src):
    """The box-2 argv of run r = the parent's box-2 argv with the value after --seed = the card's seed (200) and the value after --out = the a187 run dir. Nothing else changes."""
    n = list(src)
    n[n.index("--seed") + 1] = str(SPEC[r]["seed"])
    n[n.index("--out") + 1] = f"{RUN}/runs/{r}/train"
    return n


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


def argv_problems(r, src, box):
    """Per run: the token diff to the source (a parent's box-2 argv) is exactly --seed and --out; the card's seed and run dir; the R0 recipe (init ckpt RH_s0, dagger-p 0, no R1 flag); a C1 arm carries the five act-cons flags exactly as PROBES_A187.json
    says, with the card's W; the C0 arm carries none of them."""
    s = SPEC[r]
    bad = only_diff_problems(src, box, ROUTE_FLAGS, f"{r} vs its source argv")
    try:
        if box[box.index("--seed") + 1] != str(s["seed"]):
            bad.append(f"seed {box[box.index('--seed') + 1]} != {s['seed']}")
        if box[box.index("--out") + 1] != f"{RUN}/runs/{r}/train":
            bad.append(f"run dir {box[box.index('--out') + 1]}")
        if box[box.index("--init-ckpt") + 1] != f"{P185}/rh/RH_s0/ckpt_last.pt" or box[box.index("--dagger-p") + 1] != "0" or "--wm-rollout-k" in box:
            bad.append("init ckpt / dagger-p / R1 flag differs from the R0 RH_s0 recipe")
        if box[box.index("--cache-dir") + 1] != CACHE_DIR:
            bad.append("cache dir differs")
        has = [f for f in ACFLAGS if f in box]
        if s["c1"]:
            if has != ACFLAGS:
                bad.append(f"act-cons flags {has}")
            else:
                g = lambda f: box[box.index(f) + 1]
                if g("--w-act-cons") != WSTR.get(r) or g("--act-cons-probe") != PPATH.get(r) or g("--act-cons-probe-sha256") != PROBE.get(r) or g("--act-cons-level") != "2" or g("--act-cons-target") != "vector":
                    bad.append("act-cons flag values differ from PROBES_A187.json")
                if g("--w-act-cons") != W_CARD:
                    bad.append(f"--w-act-cons {g('--w-act-cons')} is not the card's {W_CARD}")
                elif abs(float(g("--w-act-cons")) / float(PARENT_W) / FACTORS["F"] - 1.0) > RTOL_W:
                    bad.append("--w-act-cons is not 3 sqrt(3) x 4.8329e-06")
        elif has:
            bad.append(f"the control carries act-cons flags {has}")
    except ValueError as e:
        bad.append(f"argv lacks a flag: {e}")
    return bad


def parent_diff_problems(r, box, parent):
    """The argv the parent wrote on box 2 (ADD185's C0R0B_s0 for the control, ADD186's V2F_s0 for the V2F arm): the token diff is EXACTLY the value after --seed and the value after --out."""
    if parent is None:
        return [f"no box-2 argv of {PARENT_OF[r][0]} {PARENT_OF[r][1]} to compare with"]
    return only_diff_problems(parent, box, ROUTE_FLAGS, f"{r} vs {PARENT_OF[r][0]} {PARENT_OF[r][1]}")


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
    """AM1 section 3, per arm. Returns the list of failed conditions (empty = PASS)."""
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
    if s["c1"]:
        p = sc.get("act_cons_probe") or {}
        if p.get("pass") is not True or p.get("act_cons") != "on":
            bad.append(f"act_cons_probe not on/pass: {str(p)[:200]}")
        if not (finite(p.get("n_valid")) and p["n_valid"] > 0):
            bad.append(f"act_cons_probe.n_valid {p.get('n_valid')} (must be > 0)")
        if not finite(p.get("term")):
            bad.append("act_cons_probe.term not finite")
        lvl = s["level"]
        for k_ in REACH[lvl]:
            if not (finite(p.get(k_)) and p[k_] > 0):
                bad.append(f"act_cons_probe.{k_} = {p.get(k_)} (must be > 0)")
        other = {k_ for L_, ks in REACH.items() if L_ != lvl for k_ in ks} - set(REACH[lvl])
        if any(k_ in p for k_ in other):
            bad.append(f"act_cons_probe carries reach keys of the other level: {sorted(k_ for k_ in other if k_ in p)}")
        rec_ = sc.get("act_cons") or {}
        if rec_.get("level") != lvl:
            bad.append(f"built act_cons level {rec_.get('level')} != declared {lvl}")
        if lvl == 1 and not (rec_.get("l1_k") == 10 and rec_.get("probe_level") == 1 and levers.get("act_cons_level") == 1
                             and (rec_.get("probe_meta") or {}).get("level") == 1 and rec_.get("reads") == [[6, 1.2], [10, 2.0]]):
            bad.append(f"level-1 record: l1_k {rec_.get('l1_k')} probe_level {rec_.get('probe_level')} levers.act_cons_level {levers.get('act_cons_level')} reads {rec_.get('reads')}")
        if lvl == 2 and not (rec_.get("l2_k") == 5 and "act_cons_level" not in levers and (rec_.get("probe_meta") or {}).get("level") in (None, 2)):
            bad.append(f"level-2 record: l2_k {rec_.get('l2_k')}, levers.act_cons_level present {'act_cons_level' in levers}, probe level {(rec_.get('probe_meta') or {}).get('level')}")
        # ADD185 / ADD186 / ADD187: the vector form was BUILT and ran (G-LIVE real-data probe): record, levers, split keys
        if rec_.get("target") != "vector" or rec_.get("eps_m") != 1e-6 or rec_.get("probe_form") != "u_response_direction":
            bad.append(f"built record target {rec_.get('target')!r} eps_m {rec_.get('eps_m')!r} probe_form {rec_.get('probe_form')!r} (must be vector / 1e-06 / u_response_direction)")
        bn = rec_.get("beta_norm")
        if not (finite(bn) and abs(bn * W_NORM - 1.0) < 1e-6):
            bad.append(f"built beta_norm {bn} != 1 / |w| = {1.0 / W_NORM}")
        if levers.get("act_cons_target") != "vector":
            bad.append(f"levers.act_cons_target = {levers.get('act_cons_target')!r}, must be 'vector'")
        if p.get("target") != "vector" or not (finite(p.get("par")) and finite(p.get("perp")) and finite(p.get("term")) and p["par"] <= p["term"] + 1e-6 and p["perp"] <= p["term"] + 1e-6 and p["perp"] > 0.0):
            bad.append(f"act_cons_probe vector split: target {p.get('target')!r} par {p.get('par')} perp {p.get('perp')} term {p.get('term')} (par, perp <= term, perp > 0 on real data)")
        if p.get("grad_abs_sum_elsewhere") != 0.0:
            bad.append(f"act_cons_probe.grad_abs_sum_elsewhere = {p.get('grad_abs_sum_elsewhere')}")
        if p.get("control_all_invalid_term") != 0.0 or p.get("control_all_invalid_has_graph") is not False:
            bad.append("act_cons_probe all-invalid control is not exactly 0.0 without a graph")
        if levers.get("w_act_cons") != float(WSTR[probe_key(r)]) or levers.get("act_cons_max") != 1.5:
            bad.append(f"levers.w_act_cons {levers.get('w_act_cons')} act_cons_max {levers.get('act_cons_max')}")
        if levers.get("act_cons_probe_sha256") != PROBE[probe_key(r)] or p.get("probe_sha256") != PROBE[probe_key(r)]:
            bad.append("probe sha256 in the selfcheck differs from the card's PROBES_A187.json")
        if levers.get("probe_base_sha256") != base_sha:
            bad.append(f"probe base sha {levers.get('probe_base_sha256')} != RH_s{s['base']} {base_sha}")
        if (sc.get("act_cons") or {}).get("probe_base_sha256") != base_sha:
            bad.append("info act_cons record: probe base sha differs")
    else:
        if "act_cons_probe" in sc or "act_cons" in sc or any(str(k_).startswith(("act_cons", "w_act_cons", "probe_base")) for k_ in levers):
            bad.append("C0 arm carries act-cons keys")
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
    so the torch pin of PROBES_A187.json (MEASURED on box 2) is the reference; a torch key in either record, if one ever appears, must equal it as well."""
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
    if not torch_v:
        bad.append("torch version of box 2 not readable")
    if not torch_pin:
        bad.append("PROBES_A187.json has no torch_parents pin")
    elif torch_v and torch_v != torch_pin:
        bad.append(f"torch {torch_v!r} != the parents' {torch_pin!r}")
    for rec in (run_rec, pass_rec):
        for k in ("torch", "torch_version"):
            if rec.get(k) is not None and torch_v and rec.get(k) != torch_v:
                bad.append(f"torch {torch_v!r} != {k} {rec.get(k)!r} of a {label} record")
    return bad


def parents_problems(recs, cur, torch_v, torch_pin):
    """recs = {label: (pass_rec, run_rec, done, run)}: both parents (ADD185's control, ADD186's V2F_s0) must hold the same tree, cache manifest and torch as now."""
    bad = []
    for label, (p, rr, dn, run) in recs.items():
        bad += parent_problems(label, run, p, rr, cur, torch_v, torch_pin, dn, SRC_ARGV_SHA.get(run))
    return bad


def parent_files():
    """label -> (PASS path, RUN_RECORD path, chain marker path, run name); read at call time."""
    return {"ADD185": (A185_PASS, A185_RECORD, A185_DONE, "C0R0B_s0"), "ADD186": (A186_PASS, A186_RECORD, A186_DONE, "V2F_s0")}


def read_parent_records():
    return {lab: (json.load(open(p)) if os.path.isfile(p) else None, json.load(open(rr)) if os.path.isfile(rr) else None, os.path.isfile(dn), run) for lab, (p, rr, dn, run) in parent_files().items()}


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
            if not os.path.isfile(f):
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
    say("ZZ A187 CHAIN STOP ZZ " + why)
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
    """--out must be new: a run dir that already holds any file is refused (never overwrite). The a187 root is not the parents' root."""
    bad = []
    for r in NAMES:
        d = f"{RUN}/runs/{r}/train"
        if os.path.isdir(d) and os.listdir(d):
            bad.append(f"{d} is not empty")
        if not d.startswith(RUN + "/") or d.startswith((P185, P186)):
            bad.append(f"{d} lies under a parent root")
    return bad


def render():
    bad, man, _ = tree_state()
    if bad:
        stop(f"tree_a184 differs from its expected tree: {bad[:5]}")
    wb = w_problems_now()
    if wb:
        stop(f"W is not the card's: {wb}")
    need = {r for r in NAMES if SPEC[r]["c1"]}
    if not (need <= set(PROBE) and need <= set(WSTR) and need <= set(PPATH)):
        stop(f"PROBES_A187.json lacks run keys {sorted(need - (set(PROBE) & set(WSTR) & set(PPATH)))}")
    ip = inputs_problems()
    if ip:
        stop(f"inputs: {ip}")
    ob = out_problems()
    if ob:
        stop(f"--out must be new: {ob}")
    os.makedirs(RUN + "/argv", exist_ok=True)
    rec = {"tree_manifest_sha256": man, "runs": {}}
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
        rec["runs"][r] = {"argv_sha256": argv_sha(n), "source": key, "source_argv_sha256": argv_sha(src), "differs_from_source_only_in": ROUTE_FLAGS,
                          "parent": PARENT_OF[r][0] + " " + PARENT_OF[r][1], "n_changed_tokens": len(token_diff(src, n))}
    cd = card_diff_problems(av)
    if cd:
        stop(f"card argv-diff controls: {cd}")
    json.dump(rec, open(RUN + "/B2_RENDER.json", "w"), indent=1)
    say(f"rendered {len(NAMES)} argv (token diff to the parents' box-2 argv = --seed + --out only); tree manifest {man[:12]}")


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


def w_problems(w, rule, parent, factor):
    """The W of the card: exactly one entry, V2Fc_s0, EXACTLY 2.51125e-05 (= 3 sqrt(3) x 4.8329e-06 rounded to 6 significant figures); the factor against 4.8329e-06 must be 3 sqrt(3) (rtol 1e-5); the rule name and the parent are this file's constants.
    A placeholder, a missing / extra W entry (the control has none), a W of another card (ADD184's 4.8329e-06, ADD185's 1.44987e-05, ADD186's 4.34961e-05) refuses."""
    bad = []
    need = {r for r in NAMES if SPEC[r]["c1"]}
    if set(w) != need:
        return [f"W entries {sorted(w)} != the card's C1 runs {sorted(need)}"]
    for r, v in w.items():
        try:
            x = float(v)
        except (TypeError, ValueError):
            bad.append(f"W of {r} is not a number (placeholder?): {v!r}")
            continue
        if not (math.isfinite(x) and x > 0) or "@@" in str(v):
            bad.append(f"W of {r} is not a finite positive number: {v!r}")
    if bad:
        return bad
    if rule != W_RULE_NAME:
        bad.append(f"w_rule {rule!r} must be {W_RULE_NAME!r}")
    if parent != PARENT_W:
        bad.append(f"w_parent_add184 {parent!r} != the ADD184 W {PARENT_W}")
    if not isinstance(factor, dict) or set(factor) != set(FACTORS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v / FACTORS[d] - 1.0) > RTOL_W for d, v in factor.items()):
        bad.append(f"w_factor {factor!r} != {FACTORS} (rtol {RTOL_W})")
    for r in need:
        v = str(w[r])
        if v != W_CARD:
            bad.append(f"W of {r} {v} != the card's {W_CARD} (= {FACTORS['F']:.10g} x {PARENT_W} rounded to 6 significant figures)")
        elif abs(float(v) / float(PARENT_W) / FACTORS["F"] - 1.0) > RTOL_W:
            bad.append(f"W of {r} is not {FACTORS['F']:.10g} x {PARENT_W} (rtol {RTOL_W})")
    return bad


def w_problems_now():
    return w_problems(WSTR, W_RULE, W_PARENT, W_FACTOR)


def card_diff_problems(av):
    """The card controls on the two box-2 argv: the control is the ADD185 recipe (no act-cons flag), V2Fc_s0 is the control plus the ten tokens of the five act-cons flag pairs at the end and nothing else; the two differ in --out (and in the act-cons tail) only;
    both carry seed 200; the W token is the card's literal; each --out is its own run dir. Anything swapped, extra or missing refuses."""
    bad = []
    try:
        c, v = av["C0R0Bc_s0"], av["V2Fc_s0"]
        tok = lambda a, f: a[a.index(f) + 1]
        if [tok(c, "--seed"), tok(v, "--seed")] != ["200", "200"]:
            bad.append(f"seeds are {[tok(c, '--seed'), tok(v, '--seed')]}, not 200 / 200")
        for r in NAMES:
            if tok(av[r], "--out") != f"{RUN}/runs/{r}/train":
                bad.append(f"{r}: run dir {tok(av[r], '--out')}")
        if any(f in c for f in ACFLAGS):
            bad.append("the control carries an act-cons flag")
        if len(v) != len(c) + 2 * len(ACFLAGS):
            bad.append(f"V2Fc_s0 has {len(v)} tokens, the control {len(c)}: expected {2 * len(ACFLAGS)} more")
        else:
            head, tail = v[:len(c)], v[len(c):]
            bad += only_diff_problems(c, head, ["--out"], "V2Fc_s0 (without the act-cons tail) vs the control")
            want = ["--w-act-cons", W_CARD, "--act-cons-probe", PPATH.get("V2Fc_s0"), "--act-cons-probe-sha256", PROBE.get("V2Fc_s0"), "--act-cons-level", "2", "--act-cons-target", "vector"]
            if tail != want:
                bad.append(f"the act-cons tail of V2Fc_s0 is {tail}, not {want}")
        if [f for f in v if f in ACFLAGS] != ACFLAGS:
            bad.append("V2Fc_s0: the five act-cons flags are not present exactly once, in order")
    except (ValueError, KeyError, IndexError) as e:
        bad.append(f"argv lacks a flag or a run: {e}")
    return bad


def w_equal_check():
    """Card section 5: levers.w_act_cons of V2Fc_s0's selfcheck equals the table (the card's W); the control's levers carry no w_act_cons."""
    for r in NAMES:
        sc = json.load(open(f"{RUN}/selfcheck/{r}/selfcheck.json"))
        w = (sc.get("levers") or {}).get("w_act_cons")
        if SPEC[r]["c1"]:
            if not (finite(w) and abs(w / float(W_CARD) - 1.0) < 1e-9):
                stop(f"card control W: built {r} {w} != the card's {W_CARD}")
        elif w is not None:
            stop(f"card control W: the control {r} built a w_act_cons {w}")
    say(f"card control W ok: V2Fc_s0 {W_CARD}, the control carries none")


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
        open(RUN + "/SHARING.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} b2 ADD187: {msg}\n")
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
    ac = [x.get("act_cons") for x in rows]
    if not ac or not all(finite(v) for v in ac) or not any(x.get("act_cons_n", 0) > 0 for x in rows):
        stop(f"smoke: act_cons not logged finite with n > 0: {ac[:6]}")
    if not all(finite(x.get("act_cons_par")) and finite(x.get("act_cons_perp")) for x in rows):
        stop("smoke: act_cons_par / act_cons_perp not logged finite on every row (the vector term did not run)")
    startup = max(0.0, used - yield_loss().get(f"smoke {SMOKE_RUN} 60 steps", 0.0) - by[60]["sec"])
    est = startup + STEPS * pace
    L["smoke_est_s"], L["smoke_pace_s_per_step"], L["smoke_startup_s"] = est, pace, startup
    ledger_save(L)
    ok, realised, proj = budget_ok(L, NAMES, est)
    rec = {"pace_s_per_step": pace, "startup_s": startup, "per_run_est_s": est, "projected_runs_gpu_h": (realised + proj) / 3600.0, "budget_h": BUDGET_H,
           "basis": "every run priced at the V2Fc smoke pace until a run of its class has completed", "smoke_gpu_s": used, "peak_vram_mib_total": PEAK["mib"], "baseline_vram_mib": PEAK["base"], "peak_vram_mib_over_baseline": None if PEAK["mib"] is None else PEAK["mib"] - PEAK["base"], "vram_samples": PEAK["n"], "gpu": GPU_NAME}
    json.dump(rec, open(D + "/SMOKE_PACE.json", "w"), indent=1)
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
    """The box-2 busy file (what the queue's P['busy'] is): O_EXCL create. Held by another owner -> exit 4 (nothing is written, no STOP.txt: not a failure). Held by a dead A187 chain (a reboot or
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
    say(f"A187 chain start pid {os.getpid()}")
    parents_gate()                                 # every start, before any GPU step: tree, cache manifest and torch equal both parents'
    step("render", render)
    step("cache_check", cache_check)
    selfcheck_all()
    w_equal_check()
    step("smoke", smoke)
    for r in NAMES:
        step(f"run_{r}", lambda r=r: one_run(r))
    open(RUN + "/A187_CHAIN.DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    say("ZZ A187 CHAIN DONE ZZ")


def _src_dir():
    return SRC_ARGV if os.path.isdir(SRC_ARGV) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "src_argv")


def dry_render(dest, parent_pulled=None):
    """--dry: render the two box-2 argv to DEST from the source argv (pure text). Refuses a wrong W, a source with a wrong sha, a third difference, a failed card control, a difference to the parents' box-2 argv other than --seed and --out.
    The parents' box-2 argv are read from their run folders on box 2, or (dev box) from the pulled copies <parent_pulled>/<A185B2_C0R0B_s0 | A186_V2F_s0>/argv.json; with neither present the parent comparison is SKIPPED and says so."""
    wb = w_problems_now()
    if wb:
        print("REFUSED: W:", wb)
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
        pc = "skipped (no parent argv here)" if par is None else "equal except --seed and --out"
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
    json.dump(rec, open(os.path.join(dest, "RENDER_A187.json"), "w"), indent=1)
    print(json.dumps({r: v["argv_sha256"][:12] for r, v in rec.items()}))
    return 0


def preflight():
    """--preflight (read-only, box 2): inputs and their shas, tree, both parents' records and the torch pin, free space, GPU memory, busy file. Prints one JSON line; exit 0 only if everything the chain needs is present."""
    out = {"inputs_problems": inputs_problems(), "w_problems": w_problems_now()}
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
    return 0 if not (out["inputs_problems"] or out["w_problems"] or out["tree_bad"] or out["parents_problems"] or out["disk_problem"]) else 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", metavar="DEST")
    ap.add_argument("--parent-pulled", metavar="DIR", help="dev box only: folder holding the pulled A185B2_C0R0B_s0/argv.json and A186_V2F_s0/argv.json copies")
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
