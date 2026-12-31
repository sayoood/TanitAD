"""[BSM build: dscale10k_check_bsm.py = dscale10k_check_bs.py (kit13) + the BSM kind (patch_checker_bsm.py; PREREG_L2_BSM): BSM_sK = T9_sK + --along-head on --w-along-sup W --along-sup-windows K --along-sup-code own]
[BS build: dscale10k_check_bs.py = dscale10k_check_bhd.py + the BS kind (patch_checker_bs.py; PREREG_L2_BS4): BS4_sK = T9_sK + --along-head on --w-along-sup W --along-sup-windows K]
[BHD build: dscale10k_check_bhd.py = dscale10k_check_l2b.py + the BHD kind (patch_checker_bhd.py; PREREG_L2_BHD): BHD_sK = T9_sK + --along-head on]
[L2B build: dscale10k_check_l2b.py = dscale10k_check_t9.py + the L2B kind (patch_checker_l2b.py; PREREG_L2_B + AM1): L2B_sK = T6_sK + --along-head on]
[DOSE build: dscale10k_check_t9.py = dscale10k_check_t8.py (SPEEDDB) + the T9 kind: T9_s0 / T9_s1 = T8_sK + --dagger-p 0.5 (patch_t9.py); PREREG_DOSE]
[SPEEDDB build: dscale10k_check_t8.py = dscale10k_check_t7.py (RECOV_V1) + the T8 kind: T8_s0 / T8_s1 = T6_sK + --dagger-label speed_v1, no cache flag (patch_t8.py); PREREG_SPEEDDB + BUILDCHECK_T8]
[RECOV_V1 build: dscale10k_check_t7.py = dscale10k_check_db.py (DEEPBANK, T6) + the T7 kind: T7_s0 / T7_s1 = T6_sK + --dagger-label recov_v1 + --dagger-label-cache (patch_t7.py); PREREG_RECOV_V1 + AM1]
[DEEPBANK build: dscale10k_check_db.py = dscale10k_check_l3.py 3a918065 + the arms T6_s0 / T6_s1 and the C-BANK ticks check (patch_db.py); PREREG_V8F_DEEPBANK_DRAFT]
[LEVER3 build: dscale10k_check_l3.py = dscale10k_check_s3.py 046deadd + the arms D3K_s0 / D3K_s1 / D9K_s0 / D9K_s1 (patch_l3.py); PREREG_V8F_LEVER3_V2 sha256 707c5225]
[SEED3 build: dscale10k_check_s3.py = dscale10k_check_ki.py fdc20896 + the arms B0_s2 / RH_s2 / KI_s2 and U_s2 (patch_s3.py); PREREG_V8F_SEED3]
[K-INPUT build: dscale10k_check_ki.py = dscale10k_check_rk.py 49a5a116 (revision 2) + the KI kind (patch_ki.py); PREREG_V8F_KINPUT]
[REVISION 2: dscale10k_check_rk.py = the revision-1 RK checker 273befbc + the `--dagger-label-cache` token pair of Amendment 1 (patch_rk2.py)]
[ROLLHIST/KINLAB RK build: dscale10k_check_rk.py = dscale10k_check_ra.py ba5dab8e + the RK kind (patch_rk.py); PREREG_V8F_KINLAB]
[ROLLHIST RA build: dscale10k_check_ra.py = dscale10k_check_rl.py 6f7e07f5 + the RA kind (patch_ra.py); PREREG_V8F_ROLLADD]
[ROLLHIST RL build: dscale10k_check_rl.py = dscale10k_check_rhk.py 1bd28255 + the RL kind (patch_rl.py); PREREG_V8F_ROLLHIST Amendment 9 DRAFT]
[ROLLHIST RHK build: dscale10k_check_rhk.py = dscale10k_check_rhp3.py dcee7cc1 + the RHK kind (patch_rhk.py); PREREG_V8F_ROLLHIST Amendment 8 DRAFT]
[ROLLHIST P03 build: dscale10k_check_rhp3.py = dscale10k_check_rh.py 69ff1a0f + the RHp3 kind (patch_rhp3.py); PREREG_V8F_ROLLHIST Amendment 7 DRAFT]
PREREG_V8F_DSCALE10K study checker (card section 5; MM freeze entry 2026-11-16: NO ``stack/`` change). Mints ``dscale10k-gate-token-v1``.

The pattern of ``stack/scripts/strat1_check.py`` (token = a record written ONLY by ``mint`` after every required check read PASS, bound to the commit, the
argv sha256, every data file, the tree, the trainer and this file; ``run`` REFUSES (rc 2) without a matching token). What is new here:

  * the accepted v9-md5 set is STUDY-LOCAL (``accepted_md5_set``): corpus ``83e30bd3...``, 10k ``39522144...``, plus the union / R md5 only after C-MERGE passed.
    ``ACCEPTED_TRAIN_MD5`` in ``v8f_mini_data.py`` has no reader (MM ruling 1b), so THIS file is the reader.
  * ``argv_diff_problems``: arm vs B_s0 may differ only in the flags the card section 5 lists (``--exclude`` on a union argv = G-R3).
  * data checks C-MERGE, C-JOIN-EQ, C-MASK (G-R2), C-DISJ (G-R1), C-HOLD, C-EXCL, C-STEPS, C-NCLIPS, C-CHUNK, C-TRAIN-SHA, report-only C-NAVCOV, C-LEADCOV, C-INIT, C-SESS.

Every ``*_problems`` function returns a list of strings, EMPTY = pass, and has a deliberate-regression arm in ``test_dscale10k.py`` that must make it non-empty.

POD-SIDE, NOT YET RUN (they need the pod's data or the trainer's GPU run): ``dry`` against the real union cache, the real-data G-LIVE reach probe (this file only
DECIDES from its record: ``reach_problems``), G-EVAL, G-CKPT, G-SUITE, the clock residuals of G-CLOCK, C-CACHE, C-SESS. They are marked ``"pod_side"`` in the evidence schema below.

Subcommands: ``diff`` (argv vs base), ``dry`` (build_data record), ``mint``, ``run``.

THIS FILE (dscale10k_check_rh.py, ROLLHIST gate build B3, 2026-11-20) is the reps1 copy (``blockreps1/study/dscale10k_check.py``, sha256 ac37c1b6..., itself a descendant of the
stage-B checker ``study/dscale10k_check.py`` 7467e5d7... that minted the U_s0 / U_s1 stage-B tokens) plus FOUR arm kinds, stage B only: ``RH_s0``, ``RH_s1`` (the roll-history DAgger arm)
and ``B0_s0``, ``B0_s1`` (its p = 0 control). Every other arm, check and token field is UNCHANGED (the identity test proves it). What is new:
  * ``rh_argv_problems``   argv == the arm's ``U_sK.B.tmpl.json`` except exactly: RH: the two declarations (``--dagger-bank-readout <token>`` ``--dagger-bank-kappa 0.2``), the arm's own
                           ``--out``, ``--init-ckpt`` (its OWN stage-A model ``runs/UE_sK/A/ckpt_last.pt``, K-B2) and the bank / bank sha256; B0: ``--dagger-p 0``, no bank flag, no declaration, own ``--out`` / ``--init-ckpt``.
  * ``rh_bank_generator_problems``  bank.json sha256 == ``--dagger-bank-sha256``; the bank's ``generator`` record (as ``DaggerSwap.built_levers`` reads it: absent = ``pinned`` / ``none``) equals the declared token and kappa.
  * ``rh_pair_problems``   ``stack/scripts/rollhist_pair_check.py`` PASS on the pair. That script hard-codes ``causal_g1x``: for ``causal_g1`` this checker REFUSES (a committed-code change is the MM's) and never patches it in process.
  * the token binds the template, the pair argv and the pair-check file besides everything the stage-B token binds; the declared readout token is recorded in ``checks["C-RH-PAIR"]``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"           # DEEPBANK: dscale10k_merge.py stays in lever 3's kit (appended: this folder wins)
if _L3KIT not in sys.path:
    sys.path.append(_L3KIT)
import dscale10k_merge as M  # noqa: E402

TOKEN_SCHEMA = "dscale10k-gate-token-v1"
GATE_TOKEN_FILE = "gate_gatetok.json"                  # LEVER3: was gate_token.json (a *token.json name fails the secret scan); content and schema unchanged
WRITTEN_BY = "dscale10k_check.py mint"
CARD_SHA256_PREFIX = "48a74901"                     # the FROZEN card (MM freeze 2026-11-16); the full value is the MM's. UNVERIFIED here: only the prefix was given
CODE_COMMIT = "648d4ca3"                             # blockum: the UM_s0 code of record (child of cdbff971)
TAC_FLAGS = ("--tac-src-w", "--tac-src-clips", "--tac-src-clips-sha256")
TAC_W = "0.0"
TAC_LIST = "/root/dscale10k/mix/bset_clips.txt"
TAC_SHA = "37f4f9ee468e0872134074a82d63c2915458596fdbcf3d0fcf5b09f1fe0d8cc1"     # B_s0's MEASURED train_sha256 = the byte sha256 of bset_clips.txt (card section 4)
UM_OUT = "/root/dscale10k/runs/UM_s0/A"
N_TENK = 10000
CORPUS_JOIN_MD5_PREFIX = "9ebc7a48"                 # join_train.npz (M via STRAT1); the full md5 is not in the card: prefix only
BASE_PARAMS = 7_214_495                              # M2b trainable parameters (card 5, G-HYG; M2b summary)
RUN_STEPS_A = 19164
STAGE_B_STEPS = 3000
CHUNK = 48
B_NCLIPS, U_NCLIPS, X_NCLIPS = 4512, 14512, 10000
GOAL22 = ("FOLLOW_LANE", "TURN_L", "TURN_R", "YIELD_FOR_TURN_L", "YIELD_FOR_TURN_R", "YIELD", "STOP_POINT", "SPEED_BAND", "CORRIDOR_OFFSET", "EVADE_IN_CORRIDOR",
          "OVERTAKE_VEHICLE", "MERGE", "GAP_TARGET", "REACT_ON_ONCOMING", "TAKE_EXIT_L", "TAKE_EXIT_R", "TRAFFIC_LIGHT_REACT", "TRAFFIC_LIGHT_REACT_RED",
          "TRAFFIC_LIGHT_REACT_YELLOW", "TRAFFIC_LIGHT_REACT_GREEN", "LANE_CHANGE_L", "LANE_CHANGE_R")

DATA_FLAGS = ("--cache-dir", "--v9-train", "--v9-train-md5", "--lead-train", "--speed-train", "--tracks", "--join-train")
UNION_FLAG_DELTA = set(DATA_FLAGS) | {"--out"}
#: arm -> set ("B" = 4,512; "U" = union 14,512; "R" = union with the 10k labels deranged; "X" = the 10k alone), stage-B yes/no, seed, dagger-seed, stage-A step rule
ARMS = {
    "B_s0": dict(set="B", stage_b=True, seed=0, dagger_seed=0, steps="mult"),
    "U_s0": dict(set="U", stage_b=True, seed=0, dagger_seed=0, steps="fixed"),
    "B_rep": dict(set="B", stage_b=True, seed=2, dagger_seed=0, steps="mult"),
    "R_s0": dict(set="R", stage_b=False, seed=0, dagger_seed=None, steps="fixed"),
    "B_s1": dict(set="B", stage_b=True, seed=1, dagger_seed=1, steps="mult"),
    "U_s1": dict(set="U", stage_b=True, seed=1, dagger_seed=1, steps="fixed"),
    "UE_s0": dict(set="U", stage_b=False, seed=0, dagger_seed=None, steps="ue"),
    "BL_s0": dict(set="B", stage_b=False, seed=0, dagger_seed=None, steps="ue"),
    "X_s0": dict(set="X", stage_b=True, seed=0, dagger_seed=0, steps="fixed"),
    "UM_s0": dict(set="U", stage_b=False, seed=0, dagger_seed=None, steps="ue"),      # blockum (PREREG_V8F_DSCALE_MIX section 4): UE_s0's argv + the three --tac-src-* flags
    "UE_s1": dict(set="U", stage_b=False, seed=1, dagger_seed=None, steps="ue"),      # REPS1: the seed-1 replicate of UE_s0 (Amendment UM-A2 DRAFT)
    "UM_s1": dict(set="U", stage_b=False, seed=1, dagger_seed=None, steps="ue"),      # REPS1: the seed-1 replicate of UM_s0
    "B_s3": dict(set="B", stage_b=True, seed=3, dagger_seed=3, steps="mult"), "U_s3": dict(set="U", stage_b=True, seed=3, dagger_seed=3, steps="fixed"),
    "B_s4": dict(set="B", stage_b=True, seed=4, dagger_seed=4, steps="mult"), "U_s4": dict(set="U", stage_b=True, seed=4, dagger_seed=4, steps="fixed"),
}
MIX_ARMS = ("UM_s0", "UM_s1")
#: ROLLHIST stage-B arms (this file): arm -> (kind, seed). Union set, stage B only; the template is ``argv/U_s<seed>.B.tmpl.json``; the init is the arm's own ``runs/UE_s<seed>/A/ckpt_last.pt``.
RH_ARMS = {"RH_s0": ("RH", 0), "RH_s1": ("RH", 1), "B0_s0": ("B0", 0), "B0_s1": ("B0", 1), "RHp3_s0": ("RHp3", 0), "RHp3_s1": ("RHp3", 1), "RHK_s0": ("RHK", 0), "RHK_s1": ("RHK", 1), "RL_s0": ("RL", 0), "RL_s1": ("RL", 1), "RA_s0": ("RA", 0), "RA_s1": ("RA", 1), "RK_s0": ("RK", 0), "RK_s1": ("RK", 1), "KI_s0": ("KI", 0), "KI_s1": ("KI", 1), "B0_s2": ("B0", 2), "RH_s2": ("RH", 2), "KI_s2": ("KI", 2)}
#: ROLLHIST next arm (card 3.4 PARTIAL row, Amendment 7): RHp3 = the RH arm with --dagger-p EXACTLY 0.3 on the SAME bank. RH_LIKE = the kinds that carry a bank and the two declarations.
RH_LIKE = ("RH", "RHp3", "RHK", "RL", "RA", "RK", "KI")
#: K-INPUT arm KI (PREREG_V8F_KINPUT): RH + exactly `--dagger-base logged` (two tokens, appended), the RH bank under bank/, RH's dose 0.1, human label (no label flag), no cache.
KI_P = "0.1"
KI_BASE_FLAG = "--dagger-base"
KI_BASE = ["logged"]
#: ROLLHIST/KINLAB arm RK (PREREG_V8F_KINLAB): RH + exactly `--dagger-label kin_v1` (two tokens), the RH bank under bank/, RH's dose 0.1.
RK_P = "0.1"
RK_LABEL = ["kin_v1"]
RK_CACHE_FLAG = "--dagger-label-cache"          # Amendment 1: execution-only; the cache of this seed's bank under kin_cache/
#: ROLLHIST arm RA (PREREG_V8F_ROLLADD): RH + exactly `--dagger-mode add` (two tokens), the RH bank under bank/, RH's dose 0.1.
RA_P = "0.1"
RA_MODE = ["add"]
#: ROLLHIST arm RL (the label lever, Amendment 9 DRAFT): RH + exactly `--dagger-label speed_v1` (two tokens), the RH bank under bank/, RH's dose 0.1.
RL_P = "0.1"
RL_LABEL = ["speed_v1"]
RHP3_P = "0.3"
#: ROLLHIST arm RHK (Amendment 8 DRAFT): RH's dose and flags, a bank generated under readout K (the eval name R0KHb20: --readout causal_g --acc-gain 0 --path-exec, kappa 0.2), kept at <root>/bank_k/s<seed>.
RHK_P = "0.1"
RHK_TOKENS = ("causal_g0x",)
RHK_BANK_DIR = "bank_k"
for _a, (_k, _s) in RH_ARMS.items():
    ARMS[_a] = dict(set="U", stage_b=True, seed=_s, dagger_seed=_s if _s else 0, steps="fixed")
ARMS["U_s2"] = dict(set="U", stage_b=True, seed=2, dagger_seed=2, steps="fixed")      # SEED3: the seed-2 stage-B template (kit U_s2.B.tmpl.json) is checked as the stage-B argv of U_s2 against B_s0's
#: LEVER3 (PREREG_V8F_LEVER3_V2 section 4): D3K = RH's argv on the rebuilt union with its own bank (3,000 steps); D9K = the same with `--steps 9000` (warmup 100, the cosine over its own 9,000 steps). Same readout token, kappa, dose p 0.1.
L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD", "BS", "BSM")                      # DEEPBANK: T6 = D3K's argv with the 6 s bank (--ticks 1,2,3); every L3_KINDS branch applies to it
L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000, "T7": 3000, "T8": 3000, "T9": 3000, "L2B": 3000, "BHD": 3000, "BS": 3000, "BSM": 3000}
L3_ARMS = {"D3K_s0": ("D3K", 0), "D3K_s1": ("D3K", 1), "D9K_s0": ("D9K", 0), "D9K_s1": ("D9K", 1), "T6_s0": ("T6", 0), "T6_s1": ("T6", 1), "T7_s0": ("T7", 0), "T7_s1": ("T7", 1), "T8_s0": ("T8", 0), "T8_s1": ("T8", 1), "T9_s0": ("T9", 0), "T9_s1": ("T9", 1), "L2B_s0": ("L2B", 0), "L2B_s1": ("L2B", 1), "BHD_s0": ("BHD", 0), "BHD_s1": ("BHD", 1), "BS4_s0": ("BS", 0), "BS4_s1": ("BS", 1), "BSM_s0": ("BSM", 0), "BSM_s1": ("BSM", 1)}
for _a, (_k, _s) in L3_ARMS.items():
    RH_ARMS[_a] = (_k, _s)
    ARMS[_a] = dict(set="U", stage_b=True, seed=_s, dagger_seed=_s if _s else 0, steps="fixed")
RH_LIKE = RH_LIKE + L3_KINDS
RH_TOKENS = ("causal_g1x", "causal_g1")
RH_KAPPA = "0.2"
RH_DECL = ("--dagger-bank-readout", "--dagger-bank-kappa")
RH_PAIR_CHECK_HARDCODED = "causal_g1x"
NCLIPS = {"B": B_NCLIPS, "U": U_NCLIPS, "R": U_NCLIPS, "X": X_NCLIPS}
STAGE_B_OWN = {"--init-ckpt", "--dagger-bank", "--dagger-bank-sha256"}          # the arm's OWN stage-A checkpoint and bank (card 2.1)


def sha_file(p):
    return M.sha256_file(p)


def md5_file(p):
    return M.md5_file(p)


# ------------------------------------------------------------------------------------------------ argv
def parse_argv(toks) -> dict:
    """``["--a", "1", "--flag", "--b", "x", "y"]`` -> ``{"--a": ["1"], "--flag": [], "--b": ["x", "y"]}`` (insertion order). A repeated flag or a leading value is refused."""
    out, cur = {}, None
    for t in toks:
        if isinstance(t, str) and t.startswith("--") and len(t) > 2:
            if t in out:
                raise ValueError(f"flag {t} appears twice")
            out[t] = []
            cur = t
        else:
            if cur is None:
                raise ValueError(f"value {t!r} before any flag")
            out[cur].append(str(t))
    return out


def argv_sha(toks):
    return hashlib.sha256(json.dumps(list(toks)).encode("utf-8")).hexdigest()


def argv_diff_problems(base_toks, toks, arm: str, stage: str = "A", ue_steps: int | None = None) -> list:
    """The G-DVB argv refusal (card section 5): ``toks`` (arm ``arm``, stage ``stage``) may differ from the B_s0 argv of the SAME stage ONLY in the flags the card lists.

    Allowed (and pinned) per arm: ``--out``; on a union / R / X arm the seven data flags, ``--fit-join`` added, ``--exclude`` removed, ``--steps`` added at 19,164
    (UE: ``ue_steps``; BL: B set + ``--steps`` = ``ue_steps``); on a different seed ``--seed`` (stage B: ``--dagger-seed``) at the arm's own value; stage B: this arm's own
    ``--init-ckpt`` / ``--dagger-bank`` / ``--dagger-bank-sha256``. Anything else, in either direction, is refused."""
    if arm not in ARMS:
        return [f"unknown arm {arm!r}"]
    spec = ARMS[arm]
    try:
        b, a = parse_argv(base_toks), parse_argv(toks)
    except ValueError as e:
        return [f"argv does not parse: {e}"]
    bad = []
    union = spec["set"] in ("U", "R", "X")
    allow_diff = {"--out"}
    allow_added, allow_removed = set(), set()
    if union:
        allow_diff |= set(DATA_FLAGS)
        allow_added |= {"--fit-join", "--steps"}
        allow_removed |= {"--exclude"}
    if arm in MIX_ARMS:
        allow_added |= set(TAC_FLAGS)
    if spec["steps"] in ("fixed", "ue") and not union:
        allow_added |= {"--steps"}                                                      # BL_s0: the B set at UE's step count
    if stage == "B":
        allow_diff |= STAGE_B_OWN
        allow_added |= STAGE_B_OWN
    allow_diff.add("--seed")                                                           # always allowed to differ, ALWAYS pinned to the arm's own value below
    pinned = {"--seed": [str(spec["seed"])]}
    if stage == "B" and spec["dagger_seed"] is not None:
        allow_diff.add("--dagger-seed")
        allow_added.add("--dagger-seed")
        pinned["--dagger-seed"] = [str(spec["dagger_seed"])]
    if spec["steps"] == "fixed" and stage == "A":
        pinned["--steps"] = [str(RUN_STEPS_A)]
    if spec["steps"] == "ue" and stage == "A":
        if ue_steps is None:
            bad.append("UE / BL arms need ue_steps (4 x S_U from the dry build)")
        else:
            pinned["--steps"] = [str(int(ue_steps))]
    if arm in MIX_ARMS:
        pinned.update({"--tac-src-w": [TAC_W], "--tac-src-clips": [TAC_LIST], "--tac-src-clips-sha256": [TAC_SHA]})
        for f in TAC_FLAGS:
            if f not in a:
                bad.append(f"UM_s0 argv has no {f}")
    if stage == "A" and spec["steps"] == "mult" and "--steps" in a:
        bad.append("--steps on a matched-epochs (--steps-mult) arm: C-STEPS")
    for f in a:
        if f not in b and f not in allow_added:
            bad.append(f"flag {f} {a[f]} is not in the B_s0 argv and is not an allowed addition for {arm}")
    for f in b:
        if f not in a and f not in allow_removed:
            bad.append(f"flag {f} {b[f]} of the B_s0 argv is missing from the {arm} argv")
    for f in a:
        if f in b and a[f] != b[f] and f not in allow_diff:
            bad.append(f"flag {f}: {a[f]} differs from the B_s0 value {b[f]} (not an allowed difference for {arm})")
    for f, v in pinned.items():
        if f in a and a[f] != v:
            bad.append(f"flag {f} reads {a[f]}, the card pins {v} for {arm}")
        if f not in a and f in ("--steps",):
            bad.append(f"{arm} stage {stage} has no {f} (the card pins {v})")
    if stage == "A" and "--seed" not in a:
        bad.append("no --seed on the argv")
    if union and "--exclude" in a:
        bad.append(f"C-EXCL / G-R3: --exclude {a['--exclude']} on a {spec['set']}-set argv (the 60 holdout clips are removed from the union files by id)")
    if not union and "--exclude" not in a:
        bad.append("C-EXCL: a B-set arm without --exclude (the 60 holdout clips would train)")
    if not union and a.get("--exclude") not in (None, ["540:600"]):
        bad.append(f"C-EXCL: B-set --exclude reads {a.get('--exclude')}, expected ['540:600']")
    if union and "--fit-join" not in a:
        bad.append("a union arm without --fit-join: the join would be read from a prebuilt file")
    if union and a.get("--join-train") == b.get("--join-train"):
        bad.append("a union arm that names the corpus --join-train path: it would read (or overwrite) the corpus join")
    return bad


# ------------------------------------------------------------------------------------------------ blockum: C-ARGV-MIX, C-TACSRC-LIST (card sections 4 and 7)
def mix_argv_problems(ue_toks, toks) -> list:
    """C-ARGV-MIX: UM's argv differs from UE_s0.A's ONLY in --out (= UM_OUT) and the three --tac-src-* flags at exactly the pinned values; lambda 0 needs a list, lambda 1 with a list does nothing (G-RM5 / G-RM6)."""
    try:
        u, a = parse_argv(ue_toks), parse_argv(toks)
    except ValueError as e:
        return [f"argv does not parse: {e}"]
    bad = []
    added = [f for f in a if f not in u]
    if sorted(added) != sorted(TAC_FLAGS):
        bad.append(f"flags added to UE_s0's argv: {sorted(added)}, expected exactly {sorted(TAC_FLAGS)}")
    bad += [f"flag {f} of UE_s0's argv is missing" for f in u if f not in a]
    for f in u:
        if f in a and a[f] != u[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from UE_s0's {u[f]}")
    exp_out = [(u.get("--out") or [""])[0].replace("/runs/UE_", "/runs/UM_")]
    if a.get("--out") != exp_out or exp_out == u.get("--out"):
        bad.append(f"--out reads {a.get('--out')}, expected {exp_out}")
    for f, v in (("--tac-src-w", [TAC_W]), ("--tac-src-clips", [TAC_LIST]), ("--tac-src-clips-sha256", [TAC_SHA])):
        if a.get(f) != v:
            bad.append(f"{f} reads {a.get(f)}, the card pins {v}")
    lam = a.get("--tac-src-w", ["1.0"])[0]
    has_list = bool(a.get("--tac-src-clips"))
    try:
        lf = float(lam)
    except ValueError:
        return bad + [f"--tac-src-w {lam!r} is not a number"]
    if lf != 1.0 and not has_list:
        bad.append("G-RM5: --tac-src-w != 1.0 without --tac-src-clips")
    if lf == 1.0 and has_list:
        bad.append("G-RM6: --tac-src-clips with --tac-src-w 1.0 (declared, does nothing)")
    return bad


def tacsrc_list_problems(raw: bytes, declared_sha: str, train_ids, b_ids) -> list:
    """C-TACSRC-LIST: the list parses to 4,512 ids, all in the union train clips, none of the 10,000 (= it equals B_s0's train clip list; union minus list = 10,000), sorted-join sha256 = byte sha256 = the pinned value."""
    bad = []
    sha = hashlib.sha256(raw).hexdigest()
    if sha != declared_sha:
        bad.append(f"G-RM4: the list file hashes {sha[:12]}, declared {str(declared_sha)[:12]}")
    if sha != TAC_SHA:
        bad.append(f"the list hashes {sha[:12]}, the card's {TAC_SHA[:12]}")
    if raw.endswith(b"\n"):
        bad.append("the list has a trailing newline")
    ids = raw.decode("utf-8").split("\n")
    if len(ids) != B_NCLIPS or len(set(ids)) != len(ids):
        bad.append(f"the list holds {len(ids)} ids ({len(set(ids))} distinct), expected {B_NCLIPS}")
    tr = set(train_ids)
    if not set(ids) <= tr:
        bad.append(f"{len(set(ids) - tr)} listed ids are not in the union train clips")
    if set(ids) != set(b_ids):
        bad.append("the list is not B_s0's train clip list")
    if len(tr) - len(set(ids) & tr) != N_TENK:
        bad.append(f"union train clips minus the list = {len(tr) - len(set(ids) & tr)}, expected {N_TENK} (the 10k)")
    if ids != sorted(ids, key=M.sha12):
        bad.append("the list is not in sha12 order")
    if M.train_sha256(ids) != sha:
        bad.append("the sorted-join sha256 of the ids != the byte sha256 of the file")
    return bad


def mix_regression(base_toks, ue_toks, toks, raw: bytes, train_ids, b_ids, ue_steps, arm="UM_s0") -> list:
    """G-RM1..G-RM7 (card section 4): each mutated argv / list must be REFUSED; the unmutated control must read clean. Returns [{"arm", "red", "expect", "problems"}]."""
    def setf(t, f, v):
        t = list(t)
        t[t.index(f) + 1] = v
        return t

    def full(t, r=raw):
        return (argv_diff_problems(base_toks, t, arm, "A", ue_steps) + mix_argv_problems(ue_toks, t)
                + tacsrc_list_problems(r, (parse_argv(t).get("--tac-src-clips-sha256") or [""])[0], train_ids, b_ids))

    ids = raw.decode().split("\n")
    no_list = [x for i, x in enumerate(toks) if not (x in ("--tac-src-clips", "--tac-src-clips-sha256") or (i > 0 and toks[i - 1] in ("--tac-src-clips", "--tac-src-clips-sha256")))]
    arms = [("G-RM1_steps_61569", full(setf(toks, "--steps", "61569"))), (f"G-RM2_seed_{ARMS[arm]['seed'] ^ 1}", full(setf(toks, "--seed", str(ARMS[arm]["seed"] ^ 1)))), ("G-RM3_w_0.5", full(setf(toks, "--tac-src-w", "0.5"))),
            ("G-RM4_list_one_clip_removed", full(toks, "\n".join(ids[1:]).encode())), ("G-RM5_w0_without_list", full(no_list)),
            ("G-RM6_w1_with_list", full(setf(toks, "--tac-src-w", "1.0"))), ("G-RM7_exclude_540_600", full(toks + ["--exclude", "540:600"]))]
    ctl = full(toks)
    res = [{"arm": "G-RM0_control_unmutated", "red": not ctl, "expect": "clean", "problems": list(ctl)[:3]}]
    res += [{"arm": n, "red": bool(p), "expect": "refused", "problems": list(p)[:2]} for n, p in arms]
    return res


# ------------------------------------------------------------------------------------------------ accepted md5 set (MM ruling 1b)
def accepted_md5_set(c_merge_pass: bool = False, union_md5: str | None = None, r_md5: str | None = None) -> dict:
    """md5 -> role. The union md5 enters ONLY when C-MERGE passed (the merged file equals the merge tool's output from the two pinned inputs, corpus side original bytes)."""
    s = {M.CORPUS_V9_MD5: "corpus", M.TENK_V9_MD5: "tenk"}
    if c_merge_pass and union_md5:
        s[union_md5] = "union"
    if c_merge_pass and r_md5:
        s[r_md5] = "R"
    return s


ROLE_OF_SET = {"B": "corpus", "U": "union", "R": "R", "X": "tenk"}


def md5_problems(arm: str, toks, accepted: dict, check_file: bool = True) -> list:
    """C-MD5: ``--v9-train-md5`` in the accepted set, of the role this arm's data set needs, and equal to the md5 of the ``--v9-train`` file (recomputed now)."""
    a = parse_argv(toks)
    bad = []
    v = (a.get("--v9-train-md5") or [""])[0]
    if v not in accepted:
        return [f"--v9-train-md5 {v!r} is not in the accepted set {sorted(accepted)}"]
    want = ROLE_OF_SET[ARMS[arm]["set"]]
    if accepted[v] != want:
        bad.append(f"--v9-train-md5 is the {accepted[v]!r} release; arm {arm} (set {ARMS[arm]['set']}) needs the {want!r} one")
    if check_file:
        p = (a.get("--v9-train") or [""])[0]
        if not os.path.isfile(p):
            bad.append(f"--v9-train {p!r} is not a file")
        elif md5_file(p) != v:
            bad.append(f"--v9-train {p!r} has md5 {md5_file(p)}, not the declared {v}")
    return bad


# ------------------------------------------------------------------------------------------------ counts: C-STEPS, C-NCLIPS, C-CHUNK, C-TRAIN-SHA
def total_steps(toks, rec) -> int:
    a = parse_argv(toks)
    st = int((a.get("--steps") or ["0"])[0])
    if st:
        return st
    return int(rec["S"]) * int((a.get("--steps-mult") or ["1"])[0])


def steps_problems(arm: str, toks, rec, ue_steps: int | None = None, stage: str = "A", u_rec=None) -> list:
    """C-STEPS. Stage A: 19,164 on B / U / R / X; UE and BL run 4 x S_U (and the same number). Stage B: 3,000.
    MM ruling 2026-11-17 (block 3, MM_RULING_BLOCK3_STEPS.md; card lines 75, 87, 195): UE_s0 = 4 x S_U of ITS OWN (union) record; BL_s0 = UE_s0's total, read from the UNION dry record ``u_rec``
    (U_s0's), never from the B record ``rec``. BL without ``u_rec`` is refused. When ``ue_steps`` is given (the evidence's value) it must equal that target."""
    spec, bad = ARMS[arm], []
    t = total_steps(toks, rec)
    if stage == "B":
        want_b = L3_STEPS.get((RH_ARMS.get(arm) or ("",))[0], STAGE_B_STEPS)
        return [] if t == want_b else [f"stage B runs {t} steps, the card says {want_b}"]
    if spec["steps"] == "ue":
        src = rec if spec["set"] == "U" else u_rec
        s_u = None if src is None else src.get("S_U")
        if s_u is None:
            return [f"{arm}: the union S_U is not recorded (UE: the dry build of the union arm; BL: the union dry record u_rec, U_s0's, is required: the B record's S_U is the B set's)"]
        if spec["set"] != "U" and src.get("n_clips") != NCLIPS["U"]:
            return [f"{arm}: the record the target is read from has n_clips {src.get('n_clips')}, not the union's {NCLIPS['U']} (a target from the B record)"]
        target = 4 * int(s_u)
        if t != target:
            bad.append(f"{arm} runs {t} steps, 4 x S_U of the union record = {target}")
        if ue_steps is not None and int(ue_steps) != target:
            bad.append(f"{arm}: the pair's step count {ue_steps} is not 4 x S_U of the union record ({target})")
    elif t != RUN_STEPS_A:
        bad.append(f"{arm} stage A runs {t} steps, the card says {RUN_STEPS_A}")
    return bad


def nclips_problems(arm: str, rec) -> list:
    want = NCLIPS[ARMS[arm]["set"]]
    return [] if rec.get("n_clips") == want else [f"built n_clips {rec.get('n_clips')} != {want} for arm {arm}"]


def chunk_problems(rec) -> list:
    """The sampler chunk the trainer builds is ``max(4, min(48, lru - 2))`` (v8f_mini_train.py:3320): it must be exactly 48."""
    lru = rec.get("lru")
    if lru is None:
        return ["the dry build record has no lru"]
    ch = max(4, min(48, int(lru) - 2))
    bad = [] if ch == CHUNK else [f"sampler chunk {ch} (lru {lru}) != {CHUNK}"]
    if rec.get("sampler_chunk") is not None and rec["sampler_chunk"] != ch:
        bad.append(f"recorded sampler_chunk {rec['sampler_chunk']} != recomputed {ch}")
    return bad


def train_sha_problems(arm: str, rec) -> list:
    """The record's ``train_sha256`` against the digest recomputed from the clip list the build actually used; B arms against the M2b summary's value."""
    bad = []
    clips = rec.get("train_clips")
    if clips is None:
        return ["the dry build record carries no train clip list"]
    if len(clips) != rec.get("n_clips"):
        bad.append(f"the clip list holds {len(clips)} clips, n_clips {rec.get('n_clips')}")
    if M.train_sha256(clips) != rec.get("train_sha256"):
        bad.append("train_sha256 of the record != the digest of its own clip list")
    if ARMS[arm]["set"] == "B" and rec.get("train_sha256") != M.B_TRAIN_SHA256:
        bad.append(f"B set train_sha256 {rec.get('train_sha256')} != the M2b summary's {M.B_TRAIN_SHA256}")
    return bad


# ------------------------------------------------------------------------------------------------ leakage and holdout: C-DISJ (G-R1), C-HOLD
def load_id_list(path) -> list:
    """.txt: one id per line; .json: a list of ids, or a dict whose values are lists (UNVERIFIED shape of the digest json files: flattened)."""
    if str(path).endswith(".json"):
        o = json.load(open(path, encoding="utf-8"))
        if isinstance(o, dict):
            o = [x for v in o.values() if isinstance(v, list) for x in v]
        return [str(x) for x in o]
    return [ln.strip() for ln in open(path, encoding="utf-8") if ln.strip()]


def disjoint_problems(train_ids, eval_ids, eval_sha12=()) -> list:
    """C-DISJ: ``assert_disjoint(U set, eval-141)`` by clip id AND by stable sid, and by sha12 against the digest lists. Expected 0 and 0 and 0."""
    tr, ev = set(train_ids), set(eval_ids)
    bad = []
    if tr & ev:
        bad.append(f"G-R1: {len(tr & ev)} eval clip ids are in the train set (first: {sorted(tr & ev)[:3]})")
    ts = {M.stable_episode_id(c) for c in tr}
    es = {M.stable_episode_id(c) for c in ev}
    if ts & es and not (tr & ev):
        bad.append(f"{len(ts & es)} eval stable sids are in the train set")
    t12 = {M.sha12(c) for c in tr}
    e12 = set(eval_sha12) | {M.sha12(c) for c in ev}
    if t12 & e12 and not (tr & ev):
        bad.append(f"{len(t12 & e12)} sha12 digests of the eval lists are in the train set")
    if not ev:
        bad.append("the eval id list is empty: C-DISJ reads nothing")
    return bad


def holdout_problems(train_ids, holdout) -> list:
    hit = set(train_ids) & set(holdout)
    bad = [f"C-HOLD: {len(hit)} of the {len(holdout)} RA-1 holdout clips are in the train set (first: {sorted(hit)[:3]})"] if hit else []
    if not holdout:
        bad.append("C-HOLD: the holdout list is empty")
    return bad


def sess_report(train_ids, eval_ids, session_of=None) -> dict:
    """C-SESS (report). ``session_of``: clip id -> session / drive key, or None when no such key exists ("not computable")."""
    if session_of is None:
        return {"computable": False, "note": "no session / drive key in clip_index.parquet or the clip metadata was supplied: the card keeps the residual risk in words"}
    es = {session_of[c] for c in eval_ids if c in session_of}
    hit = sorted(c for c in train_ids if session_of.get(c) in es)
    return {"computable": True, "n_shared": len(hit), "clips": hit[:50]}


# ------------------------------------------------------------------------------------------------ C-MASK (G-R2)
def vlm_mask_from_manifest(man: dict, exact: bool = False) -> int:
    """Bit mask over ``goal_w`` of the VLM-provenance goal classes. ``exact``: provenance exactly ``vlm`` (excludes ``sam3|vlm``). UNVERIFIED which the MM wants: default includes both."""
    prov = man["vocab"]["GOAL_PROV"]
    m = 0
    for i, g in enumerate(GOAL22):
        p = prov.get(g, "")
        if (p == "vlm") if exact else ("vlm" in p.split("|")):
            m |= 1 << i
    return m


def mask_problems(goal_w, is_tenk_row, vlm_mask: int) -> list:
    """C-MASK on any per-row ``goal_w`` array: 10k rows with a VLM-class bit of weight 1 must be exactly 0; the corpus control must be > 0."""
    gw = np.asarray(goal_w).astype(np.uint64)
    t = np.asarray(is_tenk_row, bool)
    hit = (gw & np.uint64(vlm_mask)) != 0
    n10, nc = int(hit[t].sum()), int(hit[~t].sum())
    bad = []
    if n10:
        per = {GOAL22[i]: int((((gw[t] >> np.uint64(i)) & np.uint64(1)) != 0).sum()) for i in range(22) if (vlm_mask >> i) & 1}
        bad.append(f"G-R2: {n10} 10k rows carry a VLM-class goal_w bit (imputed negatives); per bit {per}")
    if nc <= 0:
        bad.append("C-MASK control: no corpus row carries a VLM-class goal_w bit (the probe reads nothing)")
    return bad


def mask_problems_release(union_npz, tenk_npz, manifest_json=None, exact: bool = False) -> list:
    U = M.load_npz(union_npz)
    T = M.load_npz(tenk_npz)
    man = json.load(open(manifest_json or (os.path.splitext(str(union_npz))[0] + ".manifest.json"), encoding="utf-8"))
    tsid = set(T["clip__sid"].tolist())
    is_t = np.zeros(len(U["row__k"]), bool)
    for sid, r0, n in zip(U["clip__sid"].tolist(), U["clip__row0"].tolist(), U["clip__n_rows"].tolist()):
        if sid in tsid:
            is_t[r0:r0 + n] = True
    return mask_problems(U["row__goal_w"], is_t, vlm_mask_from_manifest(man, exact))


# ------------------------------------------------------------------------------------------------ C-JOIN-EQ, coverage report
JOIN_SKIP = ("clip", "off", "n")


def join_eq_problems(Ju: dict, Jc: dict, skip=()) -> list:
    """C-JOIN-EQ: every array of the union join restricted to the corpus clips equals the corpus join's (bit-equal; reports the differing element count)."""
    bad = []
    iu = {str(c): i for i, c in enumerate(Ju["clip"])}
    nu, nc = int(np.sum(Ju["n"])), int(np.sum(Jc["n"]))
    skip = {str(x) for x in skip}                       # pod-side patch 2026-11-16: the 60 holdout clips are in the corpus join and absent from the union BY DESIGN (card 2.2)
    miss = [str(c) for c in Jc["clip"] if str(c) not in iu and str(c) not in skip]
    if miss:
        return [f"{len(miss)} corpus-join clips are not in the union join (first: {miss[:3]})"]
    for k, vc in Jc.items():
        if k in JOIN_SKIP or not isinstance(vc, np.ndarray) or vc.ndim == 0:           # 0-d entries (n_clips_missing_labels) are per-file counts, not per-clip data
            continue
        if k not in Ju:
            bad.append(f"union join has no array {k}")
            continue
        vu = Ju[k]
        n_diff = 0
        for ci, c in enumerate(Jc["clip"]):
            if str(c) in skip:
                continue
            j = iu[str(c)]
            if vc.shape[0] == nc and vc.shape[0] != len(Jc["clip"]):
                a = vc[int(Jc["off"][ci]):int(Jc["off"][ci]) + int(Jc["n"][ci])]
                b = vu[int(Ju["off"][j]):int(Ju["off"][j]) + int(Ju["n"][j])]
            else:
                a, b = vc[ci:ci + 1], vu[j:j + 1]
            if a.shape != b.shape or a.dtype != b.dtype:
                n_diff += max(a.size, b.size)
            elif a.tobytes() != b.tobytes():
                with np.errstate(invalid="ignore"):
                    ne = (a != b) & ~(np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else (a != b)
                n_diff += int(ne.sum()) or 1
        if n_diff:
            bad.append(f"C-JOIN-EQ: array {k}: {n_diff} differing elements on the corpus clips")
    return bad


def coverage_report(J: dict, tenk_ids) -> dict:
    """C-NAVCOV / C-LEADCOV (report only): per set the has-row fraction of steps, the clips with no lead data, the lead_valid fraction."""
    tk = set(tenk_ids)
    isT = np.array([str(c) in tk for c in J["clip"]])
    out = {}
    for nm, sel in (("corpus", ~isT), ("tenk", isT)):
        steps = has = lv = 0
        no_lead_clips = 0
        for ci in np.where(sel)[0]:
            o, n = int(J["off"][ci]), int(J["n"][ci])
            steps += n
            has += int(J["has"][o:o + n].sum())
            lv += int((J["lead_valid"][o:o + n] == 1).sum())
            no_lead_clips += int(not np.isfinite(J["lead_gap"][o:o + n]).any())
        out[nm] = {"n_clips": int(sel.sum()), "steps": steps, "nav_has_row_frac": has / max(steps, 1), "lead_valid_frac": lv / max(steps, 1), "clips_without_lead_gap": no_lead_clips}
    return out


# ------------------------------------------------------------------------------------------------ G-CLOCK, G-HYG, reach table, C-INIT, C-CACHE
def clock_problems(res_tenk, res_corpus, margin: float = 0.0) -> list:
    """G-CLOCK: the per-clip residual of v9 ``now_s`` against the cache frame time: the 10k p99 must lie within the corpus p99. Regression arm: a +0.2 s shift of the 10k clock."""
    a, b = np.abs(np.asarray(res_tenk, float)), np.abs(np.asarray(res_corpus, float))
    if not len(a) or not len(b):
        return ["G-CLOCK: an empty residual list"]
    p10k, pc = float(np.percentile(a, 99)), float(np.percentile(b, 99))
    return [] if p10k <= pc + margin else [f"G-CLOCK: 10k p99 residual {p10k:.4g} s exceeds the corpus p99 {pc:.4g} s"]


def hyg_problems(rec_arm: dict, rec_base: dict) -> list:
    """G-HYG addition: the arm's built cfg and trainable parameter count equal B_s0's (M2b: 7,214,495)."""
    bad = []
    if rec_base.get("n_trainable") != BASE_PARAMS:
        bad.append(f"B_s0 reads {rec_base.get('n_trainable')} trainable parameters, the card says {BASE_PARAMS}")
    if rec_arm.get("n_trainable") != rec_base.get("n_trainable"):
        bad.append(f"trainable parameters {rec_arm.get('n_trainable')} != B_s0's {rec_base.get('n_trainable')}")
    if rec_arm.get("cfg") != rec_base.get("cfg"):
        bad.append("the built cfg differs from B_s0's")
    return bad


STAGE_A_TERMS = ("ckpt", "tac_lat", "tac_lon", "goal_geom", "goal_vlm", "cons_lat", "cons_lon", "cons_lc", "traj", "pen", "pen_self", "wm")
STAGE_B_TERMS = ("acc", "dagger")
MASKED_ZERO = {"goal_vlm": "grad", "cons_lc": "value"}              # exactly 0.0 on a 10k-only batch (card 2.4 table)


def reach_problems(rec: dict, stage_b: bool = False, kinds: tuple = ("corpus", "tenk", "mixed")) -> list:
    """G-LIVE reach table (card 2.4). ``rec = {batch_kind: {term: {"finite": bool, "value": float, "grad": float}}, "control": {"goal_vlm_grad": float}}`` for the batch kinds
    ``corpus``, ``tenk``, ``mixed``. Expected: every term finite on every kind; every term live (grad > 0) on ``tenk`` except ``goal_vlm`` (grad exactly 0.0) and ``cons_lc``
    (contribution exactly 0.0); a term live on mixed batches and dead on 10k-only batches outside those two is a blocker; the corpus control (a TL-positive batch) reads > 0."""
    terms = STAGE_A_TERMS + (STAGE_B_TERMS if stage_b else ())
    bad = []
    for kind in kinds:                                                        # a B-set arm has no 10k windows: kinds = ("corpus",) (gate patch 2026-11-17)
        k = rec.get(kind)
        if not k:
            bad.append(f"reach table: no {kind} batch record")
            continue
        for t in terms:
            r = k.get(t)
            if r is None:
                bad.append(f"reach table: {kind}: term {t} is absent")
                continue
            if not r.get("finite", False):
                bad.append(f"reach table: {kind}: term {t} is not finite")
            if kind == "tenk" and t in MASKED_ZERO:
                key = MASKED_ZERO[t]
                if r.get(key) != 0.0:
                    bad.append(f"reach table: tenk: masked term {t} reads {key} {r.get(key)}, expected exactly 0.0")
            elif t in ("goal_vlm", "cons_lc") and kind != "tenk":
                continue                                                      # live only where a batch holds a positive: the control below carries that claim
            elif not (r.get("grad", 0.0) > 0.0):
                bad.append(f"reach table: {kind}: term {t} is dead (grad {r.get('grad')})")
    c = (rec.get("control") or {}).get("goal_vlm_grad")
    if not (c is not None and c > 0.0):
        bad.append(f"reach table: the corpus control (a TL-positive batch) reads goal_vlm grad {c}, expected > 0")
    return bad


T_TERMS = ("tac_lat", "tac_lon", "goal_geom", "goal_vlm", "cons_lat", "cons_lon", "cons_lc")
NON_T_TERMS = ("ckpt", "traj", "pen", "pen_self", "wm", "acc")


def reach_um_problems(rec: dict) -> list:
    """G-LIVE reach table of UM_s0 at lambda 0 (card section 7), measured FRESH on the UM tree: kinds corpus / tenk / mixed + the lambda-1 control on the tenk batch.
    tenk (lambda 0): every T term reads value and grad EXACTLY 0.0, every non-T term stays live. mixed: T terms live (the corpus rows carry them). corpus: as the parent card's table.
    control: the same tenk batch at lambda 1 reproduces ``tenk_ref`` (probe2/UE_s0.A.json) to rtol 1e-3 on the T grads."""
    bad = reach_problems({"corpus": rec.get("corpus"), "control": rec.get("control")}, False, ("corpus",)) if rec.get("corpus") else ["reach table: no corpus record"]
    for kind in ("tenk", "mixed"):
        k = rec.get(kind)
        if not k:
            bad.append(f"reach um: no {kind} record")
            continue
        for t in T_TERMS + NON_T_TERMS:
            r = k.get(t)
            if r is None:
                if t in ("wm", "pen", "pen_self"):
                    continue
                bad.append(f"reach um: {kind}: term {t} absent")
                continue
            if not r.get("finite", False):
                bad.append(f"reach um: {kind}: {t} not finite")
            if kind == "tenk" and t in T_TERMS:
                if r.get("value") != 0.0 or r.get("grad") != 0.0:
                    bad.append(f"reach um: tenk at lambda 0: T term {t} reads value {r.get('value')} grad {r.get('grad')}, expected exactly 0.0 / 0.0")
            elif t in NON_T_TERMS or (kind == "mixed" and t not in ("goal_vlm", "cons_lc")):
                if not (r.get("grad", 0.0) > 0.0):
                    bad.append(f"reach um: {kind}: term {t} is dead (grad {r.get('grad')})")
    w1, ref = rec.get("tenk_w1"), rec.get("tenk_ref")
    if not w1 or not ref:
        bad.append("reach um: the lambda-1 control or its reference is missing")
    else:
        for t in ("tac_lat", "tac_lon", "goal_geom", "cons_lat", "cons_lon"):
            a, b = (w1.get(t) or {}).get("grad"), (ref.get(t) or {}).get("grad")
            if a is None or b is None or not (b > 0.0) or abs(a - b) > 1e-3 * abs(b):
                bad.append(f"reach um: lambda-1 control {t} grad {a} does not reproduce the reference {b}")
        for t in ("goal_vlm", "cons_lc"):
            if (w1.get(t) or {}).get("grad") != 0.0:
                bad.append(f"reach um: lambda-1 control {t} grad reads {(w1.get(t) or {}).get('grad')}, expected 0.0 on 10k rows")
    return bad


def state_dict_sha256(sd: dict) -> str:
    """C-INIT: a step-0 state dict's identity (sorted keys; tensor bytes, dtype and shape)."""
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        arr = v.detach().cpu().contiguous().view(-1).numpy() if hasattr(v, "detach") else np.ascontiguousarray(v)
        h.update(k.encode("utf-8") + str(tuple(getattr(v, "shape", ()))).encode() + str(getattr(v, "dtype", "")).encode() + arr.tobytes())
    return h.hexdigest()


def cache_problems(expected: dict, actual: dict) -> list:
    """C-CACHE: ``{relative .pt path: sha256}`` of the manifest against the ones recomputed (pod-side walk, not run here)."""
    bad = [f"cache file {k}: sha256 differs" for k in expected if k in actual and expected[k] != actual[k]]
    bad += [f"cache file {k}: absent" for k in expected if k not in actual]
    return bad[:50]


# ------------------------------------------------------------------------------------------------ C-MERGE (rebuild + verify)
def c_merge_problems(rec_path: str) -> tuple:
    """Re-runs the verification of ``merge_record.json``'s outputs against its inputs (hashes recomputed), then re-runs the merge into a scratch folder and compares every
    output's sha256 with the recorded (determinism: the merged file equals the merge tool's output from the two pinned inputs). Returns (problems, union md5)."""
    rec = json.load(open(rec_path, encoding="utf-8"))
    d = os.path.dirname(os.path.abspath(rec_path))
    inp = {k: v["path"] for k, v in rec["inputs"].items()}
    bad = []
    for k, v in rec["inputs"].items():
        if not os.path.isfile(v["path"]) or sha_file(v["path"]) != v["sha256"]:
            bad.append(f"input {k} differs from the recorded sha256")
    for k, v in rec["outputs"].items():
        if not os.path.isfile(os.path.join(d, k)) or sha_file(os.path.join(d, k)) != v["sha256"]:
            bad.append(f"output {k} differs from the recorded sha256")
    if inp["v9_corpus"] and md5_file(inp["v9_corpus"]) != M.CORPUS_V9_MD5 or md5_file(inp["v9_tenk"]) != M.TENK_V9_MD5:
        bad.append("a v9 input md5 is not the pinned one")
    if bad:
        return bad, None
    ids = M.holdout_ids(inp["corpus_manifest"], *rec["holdout"]["range"])
    o = lambda n: os.path.join(d, n)
    bad += M.verify_v9(inp["v9_corpus"], inp["v9_tenk"], o("v9_labels_union.npz"), ids)
    bad += M.verify_lead(inp["lead_corpus"], inp["lead_tenk"], o("lead_union.npz"), ids)
    bad += M.verify_speed(inp["speed_corpus"], inp["speed_tenk"], o("speed_union.jsonl"), ids)
    bad += M.verify_tracks(inp["tracks_corpus"], inp["tracks_tenk"], o("native_tracks_union.pt"), ids)
    scratch = tempfile.mkdtemp(prefix="ds10k_rebuild_", dir=os.environ.get("DS10K_TMP") or None)
    try:
        s = lambda n: os.path.join(scratch, n)
        M.merge_manifests(inp["corpus_manifest"], inp["tenk_manifest"], ids, s("manifest.jsonl"))
        M.merge_v9(inp["v9_corpus"], inp["v9_tenk"], ids, s("v9_labels_union.npz"))
        M.merge_lead(inp["lead_corpus"], inp["lead_tenk"], ids, s("lead_union.npz"))
        M.merge_speed(inp["speed_corpus"], inp["speed_tenk"], ids, s("speed_union.jsonl"))
        M.merge_tracks(inp["tracks_corpus"], inp["tracks_tenk"], ids, s("native_tracks_union.pt"))
        for n in ("manifest.jsonl", "v9_labels_union.npz", "v9_labels_union.manifest.json", "lead_union.npz", "speed_union.jsonl", "native_tracks_union.pt"):
            if sha_file(s(n)) != sha_file(o(n)):
                bad.append(f"rebuild: {n} differs from the merge tool's output of the pinned inputs")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)                                  # own temporary data
    return bad, md5_file(o("v9_labels_union.npz"))


# ------------------------------------------------------------------------------------------------ the dry build (pod-side: needs the trainer, torch and the real cache)
def dry_build(toks, root: str) -> dict:
    """Run the trainer's own ``build_data`` on the argv (no model, no step) and record what the gate needs. ``root`` holds ``stack/`` (the exported code of record).
    Writes the arm's ``--join-train`` file (the trainer's rule with ``--fit-join``). On the pod, UNION arms only after the union view exists: NOT YET RUN on real data."""
    for p in (os.path.join(root, "stack"), os.path.join(root, "stack", "scripts"), root):
        if p not in sys.path:
            sys.path.insert(0, p)
    import v8f_mini_train as T
    a = T.build_parser().parse_args([str(t) for t in toks])
    os.makedirs(a.out, exist_ok=True)
    cfg = T.make_config(a)
    store, J, wins, clips, info = T.build_data(a, cfg)
    S = math.ceil(info["n_windows_all_clips"] / a.batch)
    lru = int(info["lru"])
    return {"n_clips": int(info["n_clips"]), "n_clips_all": int(info["n_clips_all"]), "n_windows": int(info["n_windows"]), "n_windows_all_clips": int(info["n_windows_all_clips"]),
            "train_sha256": info["train_sha256"], "train_clips": sorted(clips, key=M.sha12), "lru": lru, "sampler_chunk": max(4, min(48, lru - 2)), "S": S, "S_U": S,
            "steps_mult": int(a.steps_mult), "batch": int(a.batch), "total_steps": int(a.steps or S * a.steps_mult), "v9_md5": info.get("v9_md5"),
            "n_excluded": int(info.get("n_excluded", 0)), "excluded_in_train": int(info.get("excluded_in_train", 0)), "argv_sha256": argv_sha(toks)}


# ------------------------------------------------------------------------------------------------ stage B: the bank (C-BANK) and the trainer's own stage-B G-LIVE (G-DAGGER)  [gate patch 2026-11-17]
BANK_SHARDS = 4                       # MM ruling 2026-11-17: every bank is built as the recipe of record builds banks: 4 shards, the 4 processes at the same time, then merge


def bank_problems(bank_dir, init_ckpt, dry) -> list:
    """C-BANK: the stage-B bank is complete (not PARTIAL), has n_shards == 4 with every shard file re-hashed, covers the arm's TRAIN list (clips and windows of the dry build), carries
    PASSing K-B4 / K-B5, zero K-B0 / K-B1 mismatches in every shard, an eval-141 overlap of 0, coverage >= 0.5, and was generated from this arm's own --init-ckpt (K-B2). The trainer re-checks
    K-B2 / K-B3 / COVERAGE at launch; this is the checker's own read of the same file, so a bank that the trainer would only refuse after the stage-B build is refused at the token."""
    bad = []
    bj, pj = os.path.join(bank_dir or "", "bank.json"), os.path.join(bank_dir or "", "PROVENANCE.json")
    if not (os.path.isfile(bj) and os.path.isfile(pj)):
        return [f"no bank.json / PROVENANCE.json under {bank_dir!r}: the bank was not built (or a control failed at the merge)"]
    b, p = json.load(open(bj, encoding="utf-8")), json.load(open(pj, encoding="utf-8"))
    if b.get("n_shards") != BANK_SHARDS:
        bad.append(f"bank n_shards {b.get('n_shards')} != {BANK_SHARDS} (the recipe of record's bank build)")
    if b.get("partial") or (b.get("common") or {}).get("partial"):
        bad.append("the bank is PARTIAL (--limit-clips): it may not train an arm")
    com = b.get("common") or {}
    tr = com.get("train") or {}
    if dry:
        if tr.get("n_clips") != dry.get("n_clips") or tr.get("n_windows") != dry.get("n_windows"):
            bad.append(f"bank TRAIN list {tr.get('n_clips')} clips / {tr.get('n_windows')} windows != the dry build's {dry.get('n_clips')} / {dry.get('n_windows')}")
        if tr.get("train_sha256") != dry.get("train_sha256"):
            bad.append("bank train_sha256 differs from the dry build's")
    else:
        bad.append("no dry record to compare the bank's TRAIN list with")
    if (com.get("eval") or {}).get("overlap") != 0 or (com.get("eval") or {}).get("n_clips") != 141:
        bad.append(f"bank eval-141 overlap {(com.get('eval') or {}).get('overlap')}, n_clips {(com.get('eval') or {}).get('n_clips')}")
    cov = b.get("coverage") or {}
    if cov.get("blocked") or not (cov.get("fraction", 0.0) >= 0.5):
        bad.append(f"bank COVERAGE {cov.get('fraction')} < 0.5 (BLOCKED)")
    if init_ckpt and os.path.isfile(init_ckpt) and com.get("ckpt_sha256") != sha_file(init_ckpt):
        bad.append("K-B2: the bank's generating checkpoint is not this arm's --init-ckpt")
    for sh in b.get("shards") or []:
        f = os.path.join(bank_dir, sh.get("file", ""))
        if not os.path.isfile(f) or sha_file(f) != sh.get("file_sha256"):
            bad.append(f"shard {sh.get('k')}: file absent or its sha256 differs from bank.json")
    if len(b.get("shards") or []) != BANK_SHARDS:
        bad.append(f"bank lists {len(b.get('shards') or [])} shards")
    ctl = p.get("controls") or {}
    for k in ("K-B4", "K-B5"):
        if not (ctl.get(k) or {}).get("PASS"):
            bad.append(f"control {k} does not read PASS in PROVENANCE.json")
    for i in range(BANK_SHARDS):
        sp = os.path.join(bank_dir, f"shard_{i:03d}of{BANK_SHARDS:03d}.provenance.json")
        if not os.path.isfile(sp):
            bad.append(f"shard {i}: no provenance file")
            continue
        s = json.load(open(sp, encoding="utf-8"))
        if (s.get("kb0_tick0_identity") or {}).get("mismatch") != 0:
            bad.append(f"shard {i}: K-B0 mismatches {(s.get('kb0_tick0_identity') or {}).get('mismatch')}")
        if (s.get("kb1_replay") or {}).get("mismatch_chunks") != 0:
            bad.append(f"shard {i}: K-B1 mismatched chunks {(s.get('kb1_replay') or {}).get('mismatch_chunks')}")
    if p.get("bank_sha256") != sha_file(bj):
        bad.append("PROVENANCE.json bank_sha256 != the sha256 of bank.json")
    return bad


def dagger_problems(sc: dict, toks) -> list:
    """G-DAGGER: the trainer's own ``--selfcheck-only`` record of the STAGE-B argv: declared_vs_built PASS; ``acc_probe`` PASS with the declared w_acc and a non-zero head_o gradient; ``dagger_probe`` active
    and PASS with a non-zero loss / gradient difference and every control EXACTLY 0.0 (the p = 0 identity, the repeat, the frozen prior, the world-model auxiliary); the bank controls it read (K-B2 / K-B3 /
    coverage) present and not blocked. Deliberate regression: a swap whose ``apply`` is a no-op makes the trainer's probe raise (the selfcheck then holds no passing record) -> RED here."""
    bad = []
    if sc.get("declared_vs_built") != "PASS":
        bad.append(f"declared_vs_built reads {sc.get('declared_vs_built')!r}")
    ap, dp = sc.get("acc_probe") or {}, sc.get("dagger_probe") or {}
    if not ap.get("pass"):
        bad.append("acc_probe does not read pass")
    elif not (ap.get("head_o_grad_diff", 0.0) > 0.0 and abs(float(ap.get("w_acc_declared", -1)) - 49.6969) < 1e-9):
        bad.append(f"acc_probe: w_acc {ap.get('w_acc_declared')}, head_o_grad_diff {ap.get('head_o_grad_diff')}")
    if dp.get("dagger") == "off" or not dp.get("pass") or "skipped" in dp:
        bad.append(f"dagger_probe is not active and passing: {str(dp)[:200]}")
    else:
        if not (dp.get("loss_diff", 0.0) != 0.0 and dp.get("grad_diff_all", 0.0) > 0.0):
            bad.append(f"dagger_probe: loss_diff {dp.get('loss_diff')}, grad_diff_all {dp.get('grad_diff_all')}: the swap does not reach the loss")
        for k in ("control_repeat_loss_diff", "control_repeat_grad_diff", "control_p0_loss_diff", "control_p0_grad_diff", "control_prior_grad_diff"):
            if dp.get(k) != 0.0:
                bad.append(f"dagger_probe control {k} reads {dp.get(k)}, expected exactly 0.0")
        if dp.get("control_wm_grad_diff") not in (0.0, None):
            bad.append(f"dagger_probe control control_wm_grad_diff reads {dp.get('control_wm_grad_diff')}")
        if dp.get("control_p0_same_object") is not True:
            bad.append("dagger_probe: p = 0 did not return the same batch object")
    ctl = (sc.get("info") or {}).get("dagger") or {}
    if not ctl or (ctl.get("coverage") or {}).get("blocked") or not (ctl.get("coverage") or {}).get("fraction", 0) >= 0.5:
        bad.append("the selfcheck carries no bank controls, or the bank coverage is blocked")
    pa = parse_argv(toks).get("--dagger-p")
    try:
        pv = float(pa[0]) if pa else 0.0
    except ValueError:                                                      # ROLLHIST P03 build: a non-numeric dose refuses, it does not crash
        pv = 0.0
    if not pv > 0:
        bad.append("the stage-B argv has no --dagger-p > 0")
    return bad


# ------------------------------------------------------------------------------------------------ ROLLHIST stage B (RH / B0): argv, bank generator record, pair, selfcheck levers  [B3 gate build 2026-11-20]
def readout_token(readout, acc_gain=None, path_exec=False) -> str:
    """Byte-for-byte the spelling of ``tanitad.data.v8f_dagger.readout_token`` at the port commit (cdbff971 + lever C; byte-identical blob to 2bda9e1a) (the ONE spelling; a test compares the two over a grid)."""
    if readout == "pinned":
        if acc_gain is not None or path_exec:
            raise ValueError("readout pinned takes no gain and no path-exec")
        return "pinned"
    if readout != "causal_g":
        raise ValueError(f"unknown readout {readout!r}")
    if acc_gain is None:
        raise ValueError("readout causal_g needs a gain")
    return f"causal_g{float(acc_gain):g}" + ("x" if path_exec else "")


def _norm_path(p) -> str:
    return str(p).replace("\\", "/")


def rh_stage_a_ckpt_problems(init: str, seed: int, kind: str | None = None) -> list:
    """K-B2: the arm's ``--init-ckpt`` is ITS OWN stage-A model ``.../runs/UE_s<seed>/A/ckpt_last.pt`` (RH and B0 of one seed start from the same UE_s<seed>.A checkpoint)."""
    want = f"/runs/UE_s{seed}/A/ckpt_last.pt"
    if kind in L3_KINDS:                                                                    # LEVER3: the dev-box layout of the stage-A checkpoints (sha256 pinned by the bank's K-B2 check)
        want = f"/init/UE_s{seed}/A/ckpt_last.pt"
    return [] if _norm_path(init).endswith(want) else [f"K-B2: --init-ckpt {init!r} is not this arm's stage A (a path ending {want})"]


def rh_argv_problems(base_toks, tmpl_toks, toks, arm: str, token: str | None = None) -> list:
    """C-ARGV of an RH / B0 arm. (1) the arm's ``U_s<seed>.B.tmpl.json`` is itself an accepted stage-B argv of U_s<seed> against the B_s0 stage-B template (the existing ``argv_diff_problems``);
    (2) ``toks`` equals the template EXCEPT exactly, RH: the two declarations (added; token in RH_TOKENS, kappa 0.2), the own ``--out`` (names the arm), the own ``--init-ckpt`` (UE_s<seed>.A), the bank and
    its sha256 (filled: no ``@`` placeholder, sha 64 hex), ``--dagger-p`` and ``--dagger-seed`` as the template; B0: ``--dagger-p 0``, no bank flag, no declaration, ``--dagger-seed`` absent or the default 0,
    the own ``--out`` / ``--init-ckpt``. A fifth changed, added or removed flag is refused."""
    if arm not in RH_ARMS:
        return [f"{arm!r} is not an RH / B0 arm"]
    kind, seed = RH_ARMS[arm]
    bad = [f"template: {x}" for x in argv_diff_problems(base_toks, tmpl_toks, f"U_s{seed}", "B")]
    try:
        t, a = parse_argv(tmpl_toks), parse_argv(toks)
    except ValueError as e:
        return bad + [f"argv does not parse: {e}"]
    dag_bank = {"--dagger-bank", "--dagger-bank-sha256"}
    added, removed = set(a) - set(t), set(t) - set(a)
    if kind in RH_LIKE:
        exp_added, exp_removed, own = set(RH_DECL) | ({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BS", "BSM") else set()) | ({"--along-head"} if kind in ("L2B", "BHD", "BS", "BSM") else set()) | ({"--w-along-sup", "--along-sup-windows"} if kind in ("BS", "BSM") else set()) | ({"--along-sup-code"} if kind == "BSM" else set()) | ({RK_CACHE_FLAG} if kind in ("RK", "T7") else set()) | ({"--dagger-mode"} if kind == "RA" else set()) | ({KI_BASE_FLAG} if kind == "KI" else set()), set(), {"--out", "--init-ckpt"} | dag_bank | ({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BS", "BSM") else set()) | ({"--steps"} if kind == "D9K" else set())
    else:
        exp_added, exp_removed, own = set(), dag_bank | {"--dagger-seed"}, {"--out", "--init-ckpt", "--dagger-p"}
    for f in sorted(added - exp_added):
        bad.append(f"flag {f} {a[f]} is not in the template and is not an allowed addition for {kind}")
    for f in sorted(exp_added - added):
        bad.append(f"{kind} argv does not name {f}")
    for f in sorted(removed - exp_removed):
        bad.append(f"flag {f} {t[f]} of the template is missing from the {kind} argv")
    for f in sorted(set(a) & set(t)):
        if a[f] != t[f] and f not in own:
            bad.append(f"flag {f}: {a[f]} differs from the template's {t[f]} (not an allowed difference for {kind})")
    if "--out" in a:
        if a["--out"] == t.get("--out") or f"/{arm}/" not in _norm_path(" ".join(a["--out"]) + "/"):
            bad.append(f"--out {a['--out']} is not the arm's own (must differ from the template's and name /{arm}/)")
    else:
        bad.append("no --out")
    init = (a.get("--init-ckpt") or [""])[0]
    if not init or init.startswith("@"):
        bad.append(f"--init-ckpt {init!r} is not filled")
    else:
        bad += rh_stage_a_ckpt_problems(init, seed, kind)
    if kind in RH_LIKE:
        for f in ("--dagger-bank", "--dagger-bank-sha256"):
            v = (a.get(f) or [""])[0]
            if not v or v.startswith("@"):
                bad.append(f"{f} {v!r} is not filled")
        sh = (a.get("--dagger-bank-sha256") or [""])[0]
        if sh and not sh.startswith("@") and not (len(sh) == 64 and all(c in "0123456789abcdefABCDEF" for c in sh)):
            bad.append(f"--dagger-bank-sha256 {sh!r} is not 64 hex digits")
        tk = (a.get("--dagger-bank-readout") or [""])[0]
        if tk not in (RHK_TOKENS if kind == "RHK" else RH_TOKENS):
            bad.append(f"--dagger-bank-readout {tk!r} is not one of {RHK_TOKENS if kind == 'RHK' else RH_TOKENS}")
        if token is not None and tk != token:
            bad.append(f"--dagger-bank-readout {tk!r} is not the declared token {token!r}")
        if a.get("--dagger-bank-kappa") != [RH_KAPPA]:
            bad.append(f"--dagger-bank-kappa reads {a.get('--dagger-bank-kappa')}, expected [{RH_KAPPA!r}]")
        if kind in L3_KINDS and a.get("--steps") != [str(L3_STEPS[kind])]:                 # LEVER3: the literal step count of the arm (3,000 / 9,000), never "the template's"
            bad.append(f"{kind} --steps reads {a.get('--steps')}, the card's only value for this arm is [{str(L3_STEPS[kind])!r}]")
        if kind in L3_KINDS and a.get("--warmup") != ["100"]:                               # the cosine runs over the arm's own steps with warmup 100
            bad.append(f"{kind} --warmup reads {a.get('--warmup')}, the card says ['100']")
        if kind in L3_KINDS:
            bk3 = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk3.endswith(f"/bank/s{seed}") or "/bank_k/" in bk3 or (kind in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS", "BSM") and not bk3.endswith(f"/deepbank/bank/s{seed}")):      # DEEPBANK: T6 trains on .../deepbank/bank/s<seed>, never lever 3's bank                     # the arm's own bank (card section 3.5), never the pod's and never a readout-K bank
                bad.append(f"{kind} --dagger-bank {bk3!r} is not a .../bank/s{seed} path")
            if tk != "causal_g1x":
                bad.append(f"{kind} --dagger-bank-readout {tk!r}: the card's bank is causal_g1x (RH's)")
        if kind == "T7":
            bad += t7_argv_pins(a, seed)
        if kind == "T8":
            bad += t8_argv_pins(a, seed)
        if kind == "T9":
            bad += t9_argv_pins(a, seed)
        if kind == "L2B":
            bad += l2b_argv_pins(a, seed)
        if kind == "BHD":
            bad += bhd_argv_pins(a, seed)
        if kind == "BS":
            bad += bs_argv_pins(a, seed)
        if kind == "BSM":
            bad += bsm_argv_pins(a, seed)
        if kind in ("T9", "BHD", "BS", "BSM"):
            pass                                    # DOSE: the dose is pinned literally to 0.5 in t9_argv_pins (the template carries 0.1)
        elif kind == "RH" or kind in L3_KINDS:
            if a.get("--dagger-p") != t.get("--dagger-p") or not (a.get("--dagger-p") and float(a["--dagger-p"][0]) > 0):
                bad.append(f"--dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')} (> 0 required)")
        elif kind == "RHK":                                                                      # RHK: RH's dose, the template's, AND the literal 0.1 (never "any p > 0")
            if a.get("--dagger-p") != t.get("--dagger-p") or a.get("--dagger-p") != [RHK_P]:
                bad.append(f"RHK --dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')}; the only dose for this arm is [{RHK_P!r}]")
            bk = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk.endswith(f"/{RHK_BANK_DIR}/s{seed}"):
                bad.append(f"RHK --dagger-bank {bk!r} is not a .../{RHK_BANK_DIR}/s{seed} path: the arm trains on the readout-K bank, never on the RH bank (bank/)")
        elif kind == "RA":                                                                        # RA: RH's dose, the RH bank, the add-mode lever and nothing else
            if a.get("--dagger-p") != t.get("--dagger-p") or a.get("--dagger-p") != [RA_P]:
                bad.append(f"RA --dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')}; the only dose for this arm is [{RA_P!r}]")
            bk = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk.endswith(f"/bank/s{seed}") or "/bank_k/" in bk:
                bad.append(f"RA --dagger-bank {bk!r} is not a .../bank/s{seed} path: the arm trains on RH's bank")
            if a.get("--dagger-mode") != RA_MODE:
                bad.append(f"RA --dagger-mode reads {a.get('--dagger-mode')}, the arm's only mode is {RA_MODE}")
        elif kind == "RK":                                                                        # RK: RH's dose, the RH bank, the kinematic label lever and nothing else
            if a.get("--dagger-p") != t.get("--dagger-p") or a.get("--dagger-p") != [RK_P]:
                bad.append(f"RK --dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')}; the only dose for this arm is [{RK_P!r}]")
            bk = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk.endswith(f"/bank/s{seed}") or "/bank_k/" in bk:
                bad.append(f"RK --dagger-bank {bk!r} is not a .../bank/s{seed} path: the arm trains on RH's bank")
            if a.get("--dagger-label") != RK_LABEL:
                bad.append(f"RK --dagger-label reads {a.get('--dagger-label')}, the arm's only label is {RK_LABEL}")
            kc = [_norm_path(x) for x in (a.get(RK_CACHE_FLAG) or [])]
            if len(kc) != 1 or not kc[0].endswith(f"/kin_cache/s{seed}_kin_v1.npz") or "/kin_cache/s" not in kc[0]:
                bad.append(f"RK {RK_CACHE_FLAG} reads {a.get(RK_CACHE_FLAG)}, the only cache for this arm is one path .../kin_cache/s{seed}_kin_v1.npz (this seed's bank, label kin_v1)")
        elif kind == "KI":                                                                        # KI: RH's dose, the RH bank, the logged-base lever and nothing else (no label, mode, cache or kin-tb flag: not admitted above)
            if a.get("--dagger-p") != t.get("--dagger-p") or a.get("--dagger-p") != [KI_P]:
                bad.append(f"KI --dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')}; the only dose for this arm is [{KI_P!r}]")
            bk = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk.endswith(f"/bank/s{seed}") or "/bank_k/" in bk:
                bad.append(f"KI --dagger-bank {bk!r} is not a .../bank/s{seed} path: the arm trains on RH's bank")
            if a.get(KI_BASE_FLAG) != KI_BASE:
                bad.append(f"KI {KI_BASE_FLAG} reads {a.get(KI_BASE_FLAG)}, the arm's only base is {KI_BASE}")
        elif kind == "RL":                                                                        # RL: RH's dose, the RH bank, the label lever and nothing else
            if a.get("--dagger-p") != t.get("--dagger-p") or a.get("--dagger-p") != [RL_P]:
                bad.append(f"RL --dagger-p reads {a.get('--dagger-p')}, the template's {t.get('--dagger-p')}; the only dose for this arm is [{RL_P!r}]")
            bk = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/")
            if not bk.endswith(f"/bank/s{seed}") or "/bank_k/" in bk:
                bad.append(f"RL --dagger-bank {bk!r} is not a .../bank/s{seed} path: the arm trains on RH's bank")
            if a.get("--dagger-label") != RL_LABEL:
                bad.append(f"RL --dagger-label reads {a.get('--dagger-label')}, the arm's only label is {RL_LABEL}")
        elif a.get("--dagger-p") != [RHP3_P]:                                                    # RHp3: the dose is EXACTLY 0.3, a literal, never "the template's" and never "any p > 0"
            bad.append(f"RHp3 --dagger-p reads {a.get('--dagger-p')}, the card's only dose for this arm is [{RHP3_P!r}]")
    else:
        for f in sorted((dag_bank | set(RH_DECL)) & set(a)):
            bad.append(f"B0 names {f} {a[f]}: a bank flag / declaration at --dagger-p 0 is declared and does nothing (the trainer refuses it)")
        if a.get("--dagger-p") != ["0"]:
            bad.append(f"B0 --dagger-p reads {a.get('--dagger-p')}, expected ['0']")
        if "--dagger-seed" in a and a["--dagger-seed"] != ["0"]:
            bad.append(f"B0 --dagger-seed {a['--dagger-seed']}: a non-default seed at --dagger-p 0 is declared and does nothing (trainer refuses)")
        if token is not None:
            bad.append("B0 takes no readout token (a declaration at --dagger-p 0 is refused by the trainer)")
    return bad


# ------------------------------------------------------------------------------------------------ RECOV_V1 (T7): the checker pins of DRAFT_GDVB_recov_v1.md section 2
T7_LABEL = "recov_v1"
T7_P = "0.1"
T7_CACHE_DIR = "C:/Users/Admin/deepbank/recov_cache"
T7_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "bc0847b6", "stack/tanitad/data/v8f_dagger.py": "8d5d3217", "stack/tanitad/data/v8f_recovery.py": "af0add3f"}   # card PREREG_RECOV_V1: tree_recov's three code files (sha256 prefixes)
T7_TREE_BASENAME = "tree_recov"


def t7_cache_path(seed) -> str:
    return f"{T7_CACHE_DIR}/s{seed}_{T7_LABEL}.npz"


def t7_argv_pins(a: dict, seed) -> list:
    """label = recov_v1 present and exact (one token); dose exactly 0.1; the cache path is this seed's; the bank is the T6 bank path of this seed. ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--dagger-label") != [T7_LABEL]:
        bad.append(f"T7 --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{T7_LABEL!r}] (absent = the trainer's default `human` runs T6 under this name)")
    if a.get("--dagger-p") != [T7_P]:
        bad.append(f"T7 --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{T7_P!r}]")
    kc = [_norm_path(x) for x in (a.get(RK_CACHE_FLAG) or [])]
    if kc != [t7_cache_path(seed)]:
        bad.append(f"T7 {RK_CACHE_FLAG} reads {kc}, the only cache for this arm is [{t7_cache_path(seed)!r}]")
    return bad


def t7_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T7 arm: its pair is T6 of the SAME seed. The flag sets differ in exactly --dagger-label and --dagger-label-cache (T7 only); every shared flag is equal EXCEPT --out (each its own,
    naming its arm). Bank, bank sha256, init, dose, seed, steps, readout token and kappa are therefore the same."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T7":
        return [f"{arm!r} is not a T7 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--dagger-label", RK_CACHE_FLAG]:
        bad.append(f"flags only on the T7 side: {only_a}, expected exactly ['--dagger-label', {RK_CACHE_FLAG!r}]")
    if only_b:
        bad.append(f"flags only on the T6 pair's side: {only_b}")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out, --dagger-label and --dagger-label-cache only)")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/T7_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T7_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t7_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str) -> list:
    """C-T7-PINS: everything the card pins for a T7 arm that is not an argv-flag comparison.
      * argv pins (label, dose, cache path); the bank is the T6 pair's, same path and sha256 (and the file hashes to it)
      * the cache file exists and its sha256 equals ``levers.dagger.dagger_label_cache_sha256`` of the trainer's selfcheck and the sha256 the selfcheck's load read
      * the trainer and tree are tree_recov's (root basename; the three code files' sha256 prefixes) and the cache header names this tree's labeller and dagger module
      * the selfcheck's build: label recov_v1, cache READ (the labeller did not run), eligibility widened, the DAgger probe passed
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += t7_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"T7 --dagger-bank {bk!r} is not the T6 pair's {bkp!r} (.../deepbank/bank/s{seed})")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    bj = os.path.join(bk, "bank.json")
    if shd != shp:
        bad.append("--dagger-bank-sha256 differs from the T6 pair's")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    if os.path.basename(root.rstrip("/\\")) != T7_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db's trainer under the T7 name is refused)")
    for rel, pre in T7_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to the card's {pre}...")
    cp = (a.get(RK_CACHE_FLAG) or [""])[0]
    csha = sha_file(cp) if os.path.isfile(cp) else None
    if csha is None:
        bad.append(f"the cache file {cp!r} does not exist")
    if sc is None:
        return bad + ["no selfcheck: the trainer's --selfcheck-only record of THIS T7 argv"]
    lab = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_label")}
    if lab != {T7_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{T7_LABEL!r}]")
    cs = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_label_cache_sha256")}
    if csha is None or cs != {csha}:
        bad.append(f"levers.dagger.dagger_label_cache_sha256 reads {sorted(cs)}, the cache file hashes to {csha!r}")
    cpath = {_norm_path(str(x)) for x in _find_key(sc.get("levers", {}), "dagger_label_cache")}
    if cpath != {_norm_path(cp)}:
        bad.append(f"levers.dagger.dagger_label_cache reads {sorted(cpath)}, the argv names {_norm_path(cp)!r}")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != T7_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}")
    lc = sl.get("label_cache") or {}
    if lc.get("read") is not True:
        bad.append("the selfcheck did not READ the cache (the labeller ran inside the gate): the cache must exist before the smoke")
    if lc.get("sha256") != csha:
        bad.append(f"the selfcheck's cache sha256 {str(lc.get('sha256'))[:12]} != the file's {str(csha)[:12]}")
    hd = lc.get("header") or {}
    for key, rel in (("labeller_sha256", "stack/tanitad/data/v8f_recovery.py"), ("dagger_sha256", "stack/tanitad/data/v8f_dagger.py")):
        fp = os.path.join(root, *rel.split("/"))
        if os.path.isfile(fp) and hd.get(key) != sha_file(fp):
            bad.append(f"the cache header's {key} is not this tree's {rel}")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and na > ne):
        bad.append(f"eligibility did not widen: n_eligible {ne!r}, n_eligible_after {na!r}")
    if not ((sc.get("dagger_probe") or {}).get("pass") is True):
        bad.append("the selfcheck's dagger_probe does not read pass")
    return bad


# ------------------------------------------------------------------------------------------------ SPEEDDB (T8): the checker pins of PREREG_SPEEDDB + BUILDCHECK_T8
T8_LABEL = "speed_v1"
T8_P = "0.1"
T8_C5_TICKS = (1, 2, 3)
T8_C5_FILE = "c5_t8.json"          # written by kit8/t8_c5.py next to the selfcheck it ran (same process), read here
T8_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")


def t8_argv_pins(a: dict, seed) -> list:
    """label = speed_v1 present and exact (one token); dose exactly 0.1; NO label-cache / mode / base / kin-tb flag. ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--dagger-label") != [T8_LABEL]:
        bad.append(f"T8 --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{T8_LABEL!r}] (absent = the trainer's default `human` runs T6 under this name)")
    if a.get("--dagger-p") != [T8_P]:
        bad.append(f"T8 --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{T8_P!r}]")
    for f in T8_NO_FLAGS:
        if f in a:
            bad.append(f"T8 names {f} {a[f]}: the arm is T6's argv + --dagger-label speed_v1 and nothing else (speed_v1 needs no cache; BUILDCHECK_T8 task 3)")
    return bad


def t8_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T8 arm: its pair is T6 of the SAME seed. The flag sets differ in exactly --dagger-label (T8 only); every shared flag is equal EXCEPT --out (each its own, naming its arm). Bank, bank
    sha256, init, dose, seed, steps, readout token and kappa are therefore the same."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T8":
        return [f"{arm!r} is not a T8 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--dagger-label"]:
        bad.append(f"flags only on the T8 side: {only_a}, expected exactly ['--dagger-label']")
    if only_b:
        bad.append(f"flags only on the T6 pair's side: {only_b}")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out and --dagger-label only)")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/T8_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T8_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t8_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5 (PREREG_SPEEDDB controls): the per-tick reachability record of THIS arm's selfcheck (kit8/t8_c5.py). Recomputed from the counts here, never read from the record's own verdict:
    the record binds the selfcheck file by sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({T8_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != "t8-c5-v1":
        bad.append(f"C5 schema reads {c5.get('schema')!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != T8_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {T8_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in T8_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(T8_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def t8_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-T8-PINS: everything the card pins for a T8 arm that is not an argv-flag comparison.
      * argv pins (label speed_v1, dose 0.1, no cache / mode / base flag); the bank is the T6 pair's, same path and sha256 (and the file hashes to it)
      * the trainer and tree are tree_recov's (root basename; the three code files' sha256 prefixes = T7_TREE_PINS)
      * the selfcheck's build: label speed_v1, NO cache (levers and record), eligibility UNCHANGED (n_eligible_after == n_eligible), the DAgger probe passed and its rl_label_rows_changed > 0
      * C5: the per-tick reachability record (t8_c5_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += t8_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"T8 --dagger-bank {bk!r} is not the T6 pair's {bkp!r} (.../deepbank/bank/s{seed})")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    bj = os.path.join(bk, "bank.json")
    if shd != shp:
        bad.append("--dagger-bank-sha256 differs from the T6 pair's")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    if os.path.basename(root.rstrip("/\\")) != T7_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db's trainer under the T8 name is refused)")
    for rel, pre in T7_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to the card's {pre}...")
    if sc is None:
        return bad + ["no selfcheck: the trainer's --selfcheck-only record of THIS T8 argv"]
    lev = sc.get("levers", {})
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {T8_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{T8_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: T8 builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != T8_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {T8_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: T8 builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r} (speed_v1 leaves the eligible index as it is)")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    bad += t8_c5_problems(c5, arm, sc_sha)
    return bad



# ------------------------------------------------------------------------------------------------ DOSE (T9): the checker pins of PREREG_DOSE (T8's pins carried over, the dose literal 0.5, the share rule)
T9_LABEL = "speed_v1"
T9_P = "0.5"
T9_SHARE_MIN = 0.30             # PREREG_DOSE C5 (post-training): dagger_label_replaced / dagger_rows >= 0.30 (the dose reached the batches)
T9_C5_TICKS = (1, 2, 3)
T9_C5_FILE = "c5_t9.json"          # written by kit9/t9_c5.py next to the selfcheck it ran (same process), read here
T9_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")


def t9_argv_pins(a: dict, seed) -> list:
    """label = speed_v1 present and exact (one token); dose exactly 0.1; NO label-cache / mode / base / kin-tb flag. ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--dagger-label") != [T9_LABEL]:
        bad.append(f"T9 --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{T9_LABEL!r}] (absent = the trainer's default `human` runs T6 under this name)")
    if a.get("--dagger-p") != [T9_P]:
        bad.append(f"T9 --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{T9_P!r}]")
    for f in T9_NO_FLAGS:
        if f in a:
            bad.append(f"T9 names {f} {a[f]}: the arm is T6's argv + --dagger-label speed_v1 and nothing else (speed_v1 needs no cache; BUILDCHECK_T9 task 3)")
    return bad


def t9_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T9 arm: its pair is T8 of the SAME seed (its argv of record). Same flag set (nothing added, nothing removed) and equal values EXCEPT --out (each its own, naming its arm) and --dagger-p (the arm 0.5,
    the pair 0.1). Label, bank, bank sha256, init, seed, steps, readout token and kappa are therefore T8's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T9":
        return [f"{arm!r} is not a T9 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        bad.append(f"flags only on the T9 side: {only_a}; only on the T8 pair's side: {only_b} (the flag sets must be equal)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f not in ("--out", "--dagger-p"):
            bad.append(f"flag {f}: {a[f]} differs from the T8 pair's {b[f]} (the pair differs in --out and --dagger-p only)")
    if a.get("--dagger-p") == b.get("--dagger-p"):
        bad.append(f"the pair has the same --dagger-p {b.get('--dagger-p')} as the arm (the lever is the dose)")
    if b.get("--dagger-p") != ["0.1"]:
        bad.append(f"the T8 pair's --dagger-p reads {b.get('--dagger-p')}, expected ['0.1']")
    if b.get("--dagger-label") != [T9_LABEL]:
        bad.append(f"the T8 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{T9_LABEL!r}]")
    if f"/T8_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T8_s{seed}/")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T9_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t9_share_problems(summary) -> list:
    """C5, post-training half (PREREG_DOSE): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the dose reached the batches). Pure; used by t9_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < T9_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {T9_SHARE_MIN} (the dose did not reach the batches)"]
    return []


def t9_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5 (PREREG_SPEEDDB controls): the per-tick reachability record of THIS arm's selfcheck (kit9/t9_c5.py). Recomputed from the counts here, never read from the record's own verdict:
    the record binds the selfcheck file by sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({T9_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != "t9-c5-v1":
        bad.append(f"C5 schema reads {c5.get('schema')!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != T9_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {T9_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in T9_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(T9_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def t9_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-T9-PINS: everything the card pins for a T9 arm that is not an argv-flag comparison.
      * argv pins (label speed_v1, dose 0.1, no cache / mode / base flag); the bank is the T8 pair's, same path and sha256 (and the file hashes to it)
      * the trainer and tree are tree_recov's (root basename; the three code files' sha256 prefixes = T7_TREE_PINS)
      * the selfcheck's build: label speed_v1, NO cache (levers and record), eligibility UNCHANGED (n_eligible_after == n_eligible), the DAgger probe passed and its rl_label_rows_changed > 0
      * C5: the per-tick reachability record (t9_c5_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += t9_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"T9 --dagger-bank {bk!r} is not the T8 pair's {bkp!r} (.../deepbank/bank/s{seed})")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    bj = os.path.join(bk, "bank.json")
    if shd != shp:
        bad.append("--dagger-bank-sha256 differs from the T8 pair's")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    if os.path.basename(root.rstrip("/\\")) != T7_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db's trainer under the T9 name is refused)")
    for rel, pre in T7_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to the card's {pre}...")
    if sc is None:
        return bad + ["no selfcheck: the trainer's --selfcheck-only record of THIS T9 argv"]
    lev = sc.get("levers", {})
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {T9_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{T9_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: T9 builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != T9_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {T9_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: T9 builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r} (speed_v1 leaves the eligible index as it is)")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    bad += t9_c5_problems(c5, arm, sc_sha)
    return bad


# ------------------------------------------------------------------------------------------------ L2B: the checker pins of PREREG_L2_B (+ AM1): T6_sK + `--along-head on`
L2B_TREE_BASENAME = "tree_l2b"
L2B_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "1a815f2250c316d06e85003d1de8c98170710b5b07d046c57fbaff39e575e4e5",       # the three patched files (patch_l2b.py), FULL sha256
                 "stack/tanitad/models/v8f_mini.py": "976803aeb83fd8957e5fe83da087b72001779f5741ee8f2faea76009db88e25a",
                 "stack/tests/test_v8f_along_head.py": "917eb2274005808eb830aa0184e6567317b726a44e5fadd67ee9bc5ec7da5336"}
L2B_TREE_PREFIX_PINS = {k: v for k, v in T7_TREE_PINS.items() if k != "stack/scripts/v8f_mini_train.py"}         # the two untouched data files of tree_recov
L2B_BANK = {0: ("C:/Users/Admin/deepbank/bank/s0", "416b873352777ad365ece33ad91fecd9902fb73a5e9f05c61e9e64e2ba3ab082"),
            1: ("C:/Users/Admin/deepbank/bank/s1", "1b37729304fd046deab79be219a5268bcf70f51ab1b8503cd386dfe7a5cbe302")}     # T6's banks (path and sha256 of bank.json)
L2B_P = "0.1"
L2B_TICKS = [1, 2, 3]
L2B_ID_MAX = 0.0                 # PREREG C2: identity_max_abs == 0.0 (the zero-initialised head is the identity)
L2B_BIAS_X_TOL = 1e-4            # bias_x_err <= 1e-4
L2B_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb", "--dagger-label")
L2B_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}   # T6_s0 / T6_s1 selfcheck levers.params (MEASURED)
L2B_ALONG_PARAMS = 262657        # MLP(fl = n_q*d = 4*256 = 1024, d = 256, 1): 1024*256 + 256 + 256 + 1
L2B_N_TRAINABLE = BASE_PARAMS + L2B_ALONG_PARAMS
assert sum(L2B_BASE_GROUPS.values()) == BASE_PARAMS, "L2B_BASE_GROUPS must sum to BASE_PARAMS"
assert L2B_ALONG_PARAMS == 4 * 256 * 256 + 256 + 256 + 1


def _l2b_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def l2b_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on] (one flag, one token); dose exactly [0.1]; NO label / cache / mode / base / kin-tb flag (T6's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"L2B --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T6 under this name)")
    if a.get("--dagger-p") != [L2B_P]:
        bad.append(f"L2B --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{L2B_P!r}]")
    for f in L2B_NO_FLAGS:
        if f in a:
            bad.append(f"L2B names {f} {a[f]}: the arm is T6's argv + --along-head on and nothing else")
    return bad


def l2b_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of an L2B arm: its pair is T6 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, readout token and kappa are therefore T6's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "L2B":
        return [f"{arm!r} is not an L2B arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--along-head"] or only_b:
        bad.append(f"flags only on the L2B side: {only_a}; only on the T6 pair's side: {only_b} (the arm's flag set is the pair's + --along-head and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out and --along-head only)")
    if "--along-head" in b:
        bad.append("the T6 pair carries --along-head")
    if b.get("--dagger-p") != [L2B_P]:
        bad.append(f"the T6 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{L2B_P!r}]")
    if "--dagger-label" in b:
        bad.append(f"the T6 pair carries --dagger-label {b.get('--dagger-label')}")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/L2B_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /L2B_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def l2b_hyg_problems(sc) -> list:
    """G-HYG of an L2B arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == the six T6 groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == L2B_N_TRAINABLE (B_s0's 7,214,495 + the head). The inherited B_s0 equality does not hold for this arm and is not what this checks."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(L2B_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == L2B_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {L2B_N_TRAINABLE} (= {BASE_PARAMS} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def l2b_selfcheck_problems(sc, allow_label=None, hyg=None) -> list:
    """The trainer's --selfcheck-only record of the L2B argv (PREREG C2), every bar RECOMPUTED from the numbers: declared_vs_built PASS; levers.along_head == on, levers.along_zero_init true; along_head_probe: pass,
    zero_init, identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0 (a record's own ``pass`` is never taken for the numbers)."""
    if not isinstance(sc, dict):
        return ["no selfcheck: the trainer's --selfcheck-only record of THIS L2B argv"]
    bad = []
    if sc.get("declared_vs_built") != "PASS":
        bad.append(f"declared_vs_built reads {sc.get('declared_vs_built')!r}")
    lev = sc.get("levers", {})
    ah = list(_find_key(lev, "along_head"))
    if not ah or any(x != "on" for x in ah):
        bad.append(f"levers.along_head reads {ah}, expected ['on']")
    az = list(_find_key(lev, "along_zero_init"))
    if not az or any(x is not True for x in az):
        bad.append(f"levers.along_zero_init reads {az}, expected [True]")
    lab = {str(x) for x in _find_key(lev, "dagger_label") if x not in (None, "")}
    if lab - ({"human"} if allow_label is None else {allow_label}):
        bad.append(f"the built levers carry dagger_label {sorted(lab)}: the arm trains with {allow_label or 'the default label'}")
    bad += (hyg or l2b_hyg_problems)(sc)
    pr = sc.get("along_head_probe")
    if not isinstance(pr, dict):
        return bad + ["the selfcheck carries no along_head_probe (the head is not G-LIVE-checked)"]
    if pr.get("pass") is not True:
        bad.append("along_head_probe does not read pass")
    if pr.get("zero_init") is not True:
        bad.append(f"along_head_probe.zero_init reads {pr.get('zero_init')!r}")
    v = pr.get("identity_max_abs")
    if not (_l2b_num(v) and v == L2B_ID_MAX):
        bad.append(f"along_head_probe.identity_max_abs reads {v!r}, expected exactly {L2B_ID_MAX}")
    v = pr.get("bias_x_err")
    if not (_l2b_num(v) and v <= L2B_BIAS_X_TOL):
        bad.append(f"along_head_probe.bias_x_err reads {v!r}, expected <= {L2B_BIAS_X_TOL}")
    v = pr.get("loss_grad_last_layer")
    if not (_l2b_num(v) and v > 0.0):
        bad.append(f"along_head_probe.loss_grad_last_layer reads {v!r}, expected > 0")
    for k in ("control_y_head_grad", "control_prior_grad"):
        v = pr.get(k)
        if not (_l2b_num(v) and v == 0.0):
            bad.append(f"along_head_probe.{k} reads {v!r}, expected exactly 0.0")
    return bad


def l2b_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-L2B-PINS: everything the card pins for an L2B arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.1, no label / cache / mode / base flag); no C5 record (``c5`` must be None)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_l2b (root basename), its three patched files hash to the card's full sha256 and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (l2b_selfcheck_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += l2b_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"L2B --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\")) != L2B_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov's trainer under the L2B name is refused)")
    for rel, full in L2B_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    if c5 is not None:
        bad.append("an L2B arm carries no C5 record (the label-reach record belongs to the label arms)")
    bad += l2b_selfcheck_problems(sc)
    return bad


# ------------------------------------------------------------------------------------------------ BHD: the checker pins of PREREG_L2_BHD: T9_sK + `--along-head on`
BHD_LABEL = "speed_v1"
BHD_P = "0.5"
BHD_SHARE_MIN = 0.30             # kit9's C5 post-training share (dagger_label_replaced / dagger_rows >= 0.30), KEPT: the label at dose 0.5 must reach the batches (used by bhd_arm_run)
BHD_C5_TICKS = (1, 2, 3)
BHD_C5_FILE = "c5_bhd.json"      # written by kit11/bhd_sc.py next to the selfcheck it ran (same process), read here
BHD_C5_SCHEMA = "bhd-c5-v1"
BHD_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")
# T9's own groups, MEASURED: C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json and T9_s1 (levers.params, levers.n_params_trainable 7,214,495 on both); the head adds ALONG 262,657
BHD_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}
BHD_BASE_N_TRAINABLE = 7214495
BHD_N_TRAINABLE = BHD_BASE_N_TRAINABLE + L2B_ALONG_PARAMS
assert sum(BHD_BASE_GROUPS.values()) == BHD_BASE_N_TRAINABLE, "BHD_BASE_GROUPS must sum to T9's n_params_trainable"


def bhd_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on]; dose exactly [0.5]; `--dagger-label` exactly [speed_v1]; NO label-cache / mode / base / kin-tb flag (T9's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"BHD --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T9 under this name)")
    if a.get("--dagger-p") != [BHD_P]:
        bad.append(f"BHD --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{BHD_P!r}]")
    if a.get("--dagger-label") != [BHD_LABEL]:
        bad.append(f"BHD --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{BHD_LABEL!r}] (absent = the trainer's default `human`)")
    for f in BHD_NO_FLAGS:
        if f in a:
            bad.append(f"BHD names {f} {a[f]}: the arm is T9's argv + --along-head on and nothing else (speed_v1 needs no cache)")
    return bad


def bhd_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a BHD arm: its pair is T9 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, label, readout token and kappa are therefore T9's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "BHD":
        return [f"{arm!r} is not a BHD arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--along-head"] or only_b:
        bad.append(f"flags only on the BHD side: {only_a}; only on the T9 pair's side: {only_b} (the arm's flag set is the pair's + --along-head and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T9 pair's {b[f]} (the pair differs in --out and --along-head only)")
    if "--along-head" in b:
        bad.append("the T9 pair carries --along-head")
    if b.get("--dagger-p") != [BHD_P]:
        bad.append(f"the T9 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{BHD_P!r}]")
    if b.get("--dagger-label") != [BHD_LABEL]:
        bad.append(f"the T9 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{BHD_LABEL!r}]")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T9_s{seed}/")
    if f"/BHD_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /BHD_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def bhd_hyg_problems(sc) -> list:
    """G-HYG of a BHD arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == T9's six groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == BHD_N_TRAINABLE (T9's 7,214,495 + the head). T9's groups are the ones in T9's own selfcheck records (BHD_BASE_GROUPS note)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(BHD_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == BHD_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {BHD_N_TRAINABLE} (= {BHD_BASE_N_TRAINABLE} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def bhd_label_problems(sc) -> list:
    """the label build of the arm's selfcheck (T9's rules): dagger_label speed_v1 on every built lever, no label cache, the speed_label record (label speed_v1, no cache block, eligibility UNCHANGED, labels emitted),
    the DAgger probe passed with rl_label_rows_changed > 0 (the label reaches the batch)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {BHD_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{BHD_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: BHD builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != BHD_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {BHD_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: BHD builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    return bad


def bhd_selfcheck_problems(sc) -> list:
    """The trainer's --selfcheck-only record of the BHD argv (PREREG R7 / C2), every bar RECOMPUTED from the numbers: L2B's head rules (declared_vs_built PASS, along_head on, along_zero_init, the along_head_probe numbers) with
    the label speed_v1 allowed, the BHD hygiene (T9's groups + ALONG), and T9's label-build rules."""
    bad = l2b_selfcheck_problems(sc, allow_label=BHD_LABEL, hyg=bhd_hyg_problems)
    if isinstance(sc, dict):
        bad += bhd_label_problems(sc)
    return bad


def bhd_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5, the per-tick label reach of THIS arm's selfcheck (kit11/bhd_sc.py, the kit9 recorder pattern). Recomputed from the counts here, never read from the record's own verdict: the record binds the selfcheck file by
    sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({BHD_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != BHD_C5_SCHEMA:
        bad.append(f"C5 schema reads {c5.get('schema')!r}, expected {BHD_C5_SCHEMA!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != BHD_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {BHD_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in BHD_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(BHD_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def bhd_share_problems(summary) -> list:
    """C5, post-training half (kit9's share rule, kept): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the label at dose 0.5 reached the batches). Pure; used by bhd_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < BHD_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {BHD_SHARE_MIN} (the label did not reach the batches)"]
    return []


def bhd_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-BHD-PINS: everything the card pins for a BHD arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.5, --dagger-label speed_v1, no cache / mode / base / kin-tb flag)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_l2b (root basename), its three patched files hash to the card's full sha256 and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (bhd_selfcheck_problems) and the per-tick label-reach record (bhd_c5_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += bhd_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"BHD --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\")) != L2B_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov's trainer under the BHD name is refused)")
    for rel, full in L2B_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    bad += bhd_selfcheck_problems(sc)
    bad += bhd_c5_problems(c5, arm, sc_sha)
    return bad


# ------------------------------------------------------------------------------------------------ BS: the checker pins of PREREG_L2_BS4: T9_sK + `--along-head on --w-along-sup W --along-sup-windows K`
BS_LABEL = "speed_v1"
BS_P = "0.5"
BS_SHARE_MIN = 0.30             # kit9's C5 post-training share (dagger_label_replaced / dagger_rows >= 0.30), KEPT: the label at dose 0.5 must reach the batches (used by bs_arm_run)
BS_C5_TICKS = (1, 2, 3)
BS_C5_FILE = "c5_bs.json"      # written by kit11/bs_sc.py next to the selfcheck it ran (same process), read here
BS_C5_SCHEMA = "bs-c5-v1"
BS_W = os.environ.get("BS_W", "4.0")                  # the weight, as str(float): the chain sets it from the PI go record; the argv must carry exactly this token
BS_K = os.environ.get("BS_K", "swap")                 # the window kind: swap (default) | all (option 2 of the card)
BS_WINDOWS = ("swap", "all")
BS_NEW_FLAGS = ("--along-head", "--along-sup-windows", "--w-along-sup")        # sorted: the arm's flags beyond its T9 pair
BS_TREE_BASENAME = "tree_bs"
BS_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "53c953b997a660520806b15c12d7ca84ea5238724cb1ace7d58bbbc99aae9909",             # tree_bs = tree_l2b + the patched trainer + one new test file (next_recov/bs/TREE_BS_DIFF.json), FULL sha256
                "stack/tests/test_v8f_along_sup.py": "9be49cfa13de59a6214d0a124df37c891f62d3d7c3132e12e9a9bb63da32aaff",
                "stack/tanitad/models/v8f_mini.py": "976803aeb83fd8957e5fe83da087b72001779f5741ee8f2faea76009db88e25a",                # unchanged from tree_l2b (the loss adds no parameter and no model code)
                "stack/tests/test_v8f_along_head.py": "917eb2274005808eb830aa0184e6567317b726a44e5fadd67ee9bc5ec7da5336"}
BS_ASUP_FILE = "asup_bs.json"                          # the along_sup_probe on the real argv (kit13/bs_sc.py), next to the selfcheck, bound to it by sha256
BS_ASUP_SCHEMA = "bs-asup-v1"
BS_LABEL_TOL = 1e-5                                    # real-bank label check: max |dv_tgt - (logged v - bank record's own v)| <= 1e-5 m/s
BS_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")
# T9's own groups, MEASURED: C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json and T9_s1 (levers.params, levers.n_params_trainable 7,214,495 on both); the head adds ALONG 262,657
BS_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}
BS_BASE_N_TRAINABLE = 7214495
BS_N_TRAINABLE = BS_BASE_N_TRAINABLE + L2B_ALONG_PARAMS
assert sum(BS_BASE_GROUPS.values()) == BS_BASE_N_TRAINABLE, "BS_BASE_GROUPS must sum to T9's n_params_trainable"


def bs_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on]; dose exactly [0.5]; `--dagger-label` exactly [speed_v1]; NO label-cache / mode / base / kin-tb flag (T9's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"BS --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T9 under this name)")
    if a.get("--dagger-p") != [BS_P]:
        bad.append(f"BS --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{BS_P!r}]")
    if a.get("--dagger-label") != [BS_LABEL]:
        bad.append(f"BS --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{BS_LABEL!r}] (absent = the trainer's default `human`)")
    try:
        _w = float(BS_W)
    except ValueError:
        _w = float("nan")
    if not (math.isfinite(_w) and _w > 0.0):
        bad.append(f"BS: the declared weight BS_W {BS_W!r} is not a finite number > 0")
    if BS_K not in BS_WINDOWS:
        bad.append(f"BS: the declared window kind BS_K {BS_K!r} is not one of {BS_WINDOWS}")
    if a.get("--w-along-sup") != [BS_W]:
        bad.append(f"BS --w-along-sup reads {a.get('--w-along-sup')}, the arm's only value is [{BS_W!r}] (absent = a default of 0.0 = B-hd under this name)")
    if a.get("--along-sup-windows") != [BS_K]:
        bad.append(f"BS --along-sup-windows reads {a.get('--along-sup-windows')}, the arm's only value is [{BS_K!r}] (absent = the default `swap`)")
    for f in BS_NO_FLAGS:
        if f in a:
            bad.append(f"BS names {f} {a[f]}: the arm is T9's argv + --along-head on and nothing else (speed_v1 needs no cache)")
    return bad


def bs_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a BS arm: its pair is T9 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, label, readout token and kappa are therefore T9's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "BS":
        return [f"{arm!r} is not a BS arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != sorted(BS_NEW_FLAGS) or only_b:
        bad.append(f"flags only on the BS side: {only_a}; only on the T9 pair's side: {only_b} (the arm's flag set is the pair's + --along-head --w-along-sup --along-sup-windows and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T9 pair's {b[f]} (the pair differs in --out and the three appended flags only)")
    for _f in BS_NEW_FLAGS:
        if _f in b:
            bad.append(f"the T9 pair carries {_f}")
    if b.get("--dagger-p") != [BS_P]:
        bad.append(f"the T9 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{BS_P!r}]")
    if b.get("--dagger-label") != [BS_LABEL]:
        bad.append(f"the T9 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{BS_LABEL!r}]")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T9_s{seed}/")
    if f"/BS4_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /BS4_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def bs_hyg_problems(sc) -> list:
    """G-HYG of a BS arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == T9's six groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == BS_N_TRAINABLE (T9's 7,214,495 + the head). T9's groups are the ones in T9's own selfcheck records (BS_BASE_GROUPS note)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(BS_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == BS_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {BS_N_TRAINABLE} (= {BS_BASE_N_TRAINABLE} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def bs_label_problems(sc) -> list:
    """the label build of the arm's selfcheck (T9's rules): dagger_label speed_v1 on every built lever, no label cache, the speed_label record (label speed_v1, no cache block, eligibility UNCHANGED, labels emitted),
    the DAgger probe passed with rl_label_rows_changed > 0 (the label reaches the batch)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {BS_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{BS_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: BS builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != BS_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {BS_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: BS builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    return bad


def bs_along_sup_lever_problems(sc) -> list:
    """G-DVB, the built side: levers.along_sup (the BUILT stage's own record, summary.json carries the same) must read exactly {w_along_sup: float(BS_W), along_sup_windows: BS_K}; absent = the stage was not built."""
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    asl = lev.get("along_sup")
    if not isinstance(asl, dict):
        return ["levers.along_sup is absent: the stage the term runs through was not built (a flag at its default 0.0 reads exactly like this)"]
    bad = []
    if sorted(asl) != ["along_sup_windows", "w_along_sup"]:
        bad.append(f"levers.along_sup keys {sorted(asl)}, expected ['along_sup_windows', 'w_along_sup']")
    w = asl.get("w_along_sup")
    if not (_l2b_num(w) and math.isfinite(w) and w == float(BS_W)):
        bad.append(f"levers.along_sup.w_along_sup reads {w!r}, expected {float(BS_W)}")
    if asl.get("along_sup_windows") != BS_K:
        bad.append(f"levers.along_sup.along_sup_windows reads {asl.get('along_sup_windows')!r}, expected {BS_K!r}")
    return bad


def bs_dvb_problems(a: dict, sc) -> list:
    """G-DVB for BOTH new flags: each is NAMED in the argv exactly once, and its argv value equals the value the BUILT run reports (selfcheck levers.along_sup), never the argv alone."""
    bad = []
    lev = (sc.get("levers", {}) if isinstance(sc, dict) else {}).get("along_sup")
    for fl, key, conv in (("--w-along-sup", "w_along_sup", float), ("--along-sup-windows", "along_sup_windows", str)):
        v = a.get(fl)
        if not (isinstance(v, list) and len(v) == 1):
            bad.append(f"G-DVB: {fl} is not named exactly once in the argv ({v})")
            continue
        if not isinstance(lev, dict) or key not in lev:
            bad.append(f"G-DVB: the built run reports no levers.along_sup.{key} to compare {fl} {v[0]!r} with")
            continue
        try:
            same = conv(v[0]) == lev[key]
        except ValueError:
            same = False
        if not same:
            bad.append(f"G-DVB: argv {fl} {v[0]!r} != the built run's levers.along_sup.{key} {lev[key]!r}")
    return bad


def bs_asup_problems(rec, arm: str, sc_sha: str | None) -> list:
    """The along_sup_probe on the real argv (kit13/bs_sc.py), every bar RECOMPUTED from the numbers: the term is finite, > 0 and LOGGED (the `along_sup` key of the loss terms); total moves by exactly w x term; on swapped rows the
    label is non-zero; the head's gradient from the term alone is > 0 while two parameters it cannot reach (prior.*, head_o.2.*) read EXACTLY 0.0; an all-false mask gives term 0.0 and head gradient EXACTLY 0.0; and the
    REAL-BANK label check: dv_tgt == logged speed - the bank record's own speed, recomputed from the bank's own arrays, max abs difference <= 1e-5 over n > 0 swapped rows (n, mean, median |dv_tgt| recorded)."""
    if not isinstance(rec, dict):
        return [f"no along_sup probe record ({BS_ASUP_FILE} next to the selfcheck): the term has not been measured on the real argv for this arm"]
    bad = []
    if rec.get("schema") != BS_ASUP_SCHEMA:
        bad.append(f"asup schema reads {rec.get('schema')!r}, expected {BS_ASUP_SCHEMA!r}")
    if rec.get("arm") != arm:
        bad.append(f"asup record names arm {rec.get('arm')!r}, not {arm!r}")
    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:
        bad.append(f"asup record's selfcheck_sha256 {str(rec.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    if rec.get("mode") != "real":
        bad.append(f"asup record mode {rec.get('mode')!r}, expected 'real' (the real argv on the real bank)")
    if not (_l2b_num(rec.get("w")) and rec.get("w") == float(BS_W)) or rec.get("windows") != BS_K:
        bad.append(f"asup record's (w, windows) = ({rec.get('w')!r}, {rec.get('windows')!r}), expected ({float(BS_W)}, {BS_K!r})")
    p = rec.get("probe")
    if not isinstance(p, dict):
        return bad + ["asup record has no probe block"]
    num = lambda k: p.get(k) if _l2b_num(p.get(k)) else None
    ns, nr, nok = p.get("n_swapped"), p.get("n_rows"), p.get("n_ok_rows")
    if not (isinstance(ns, int) and not isinstance(ns, bool) and ns > 0):
        bad.append(f"asup: n_swapped reads {ns!r} (> 0 required: the probe swapped no row)")
    if not (isinstance(nr, int) and isinstance(nok, int) and nr > 0):
        bad.append(f"asup: n_rows {nr!r} / n_ok_rows {nok!r}")
    elif BS_K == "swap" and nok != ns:
        bad.append(f"asup: windows swap but n_ok_rows {nok} != n_swapped {ns} (the mask must be the swapped rows only)")
    t = num("term")
    if not (t is not None and math.isfinite(t) and t > 0.0):
        bad.append(f"asup: the term reads {p.get('term')!r} (finite and > 0 required on swapped rows)")
    if p.get("term_logged") is not True:
        bad.append("asup: the term is not under the loss terms' `along_sup` key (not logged)")
    nz = p.get("n_swapped_dv_tgt_nonzero")
    if not (isinstance(nz, int) and not isinstance(nz, bool) and nz > 0):
        bad.append(f"asup: dv_tgt is non-zero on {nz!r} swapped rows (> 0 required)")
    d = num("total_minus_total_without")
    if t is not None and not (d is not None and abs(d - float(BS_W) * t) <= 1e-4 * (1.0 + abs(float(BS_W) * t))):
        bad.append(f"asup: total with the term minus total without reads {p.get('total_minus_total_without')!r}, expected w x term = {float(BS_W) * t}")
    g = num("head_grad_term_only")
    if not (g is not None and g > 0.0):
        bad.append(f"asup: the head's gradient from the term alone reads {p.get('head_grad_term_only')!r} (> 0 required)")
    z = p.get("n_head_params_zero_grad")
    if z != 0:
        bad.append(f"asup: {z!r} along_head.* parameters got no gradient from the term (expected 0: every layer is reachable once the head is woken)")
    for k in ("control_prior_grad", "control_head_o2_grad", "zero_mask_term", "zero_mask_head_grad"):
        v = p.get(k)
        if not (_l2b_num(v) and v == 0.0):
            bad.append(f"asup: control {k} reads {v!r}, expected exactly 0.0")
    lc = rec.get("label_check")
    if not isinstance(lc, dict):
        return bad + ["asup: no real-bank label_check block"]
    n = lc.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        bad.append(f"asup label_check: n reads {n!r} (> 0 swapped rows required)")
    m = lc.get("max_abs_diff")
    if not (_l2b_num(m) and m <= BS_LABEL_TOL):
        bad.append(f"asup label_check: max |dv_tgt - (logged v - bank own v)| reads {m!r}, expected <= {BS_LABEL_TOL}")
    for k in ("mean_dv_tgt", "median_abs_dv_tgt"):
        if not (_l2b_num(lc.get(k)) and math.isfinite(lc.get(k))):
            bad.append(f"asup label_check: {k} reads {lc.get(k)!r}")
    if lc.get("source") != "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch":
        bad.append(f"asup label_check: source reads {lc.get('source')!r}")
    return bad


def bs_selfcheck_problems(sc) -> list:
    """The trainer's --selfcheck-only record of the BS argv (PREREG R7 / C2), every bar RECOMPUTED from the numbers: L2B's head rules (declared_vs_built PASS, along_head on, along_zero_init, the along_head_probe numbers) with
    the label speed_v1 allowed, the BS hygiene (T9's groups + ALONG), and T9's label-build rules."""
    bad = l2b_selfcheck_problems(sc, allow_label=BS_LABEL, hyg=bs_hyg_problems)
    if isinstance(sc, dict):
        bad += bs_label_problems(sc)
    bad += bs_along_sup_lever_problems(sc)
    return bad


def bs_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5, the per-tick label reach of THIS arm's selfcheck (kit11/bs_sc.py, the kit9 recorder pattern). Recomputed from the counts here, never read from the record's own verdict: the record binds the selfcheck file by
    sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({BS_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != BS_C5_SCHEMA:
        bad.append(f"C5 schema reads {c5.get('schema')!r}, expected {BS_C5_SCHEMA!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != BS_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {BS_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in BS_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(BS_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def bs_share_problems(summary) -> list:
    """C5, post-training half (kit9's share rule, kept): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the label at dose 0.5 reached the batches). Pure; used by bs_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < BS_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {BS_SHARE_MIN} (the label did not reach the batches)"]
    return []


def bs_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None, asup=None) -> list:
    """C-BS-PINS: everything the card pins for a BS arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.5, --dagger-label speed_v1, no cache / mode / base / kin-tb flag)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_bs (root basename), its four pinned files hash to the full sha256 of TREE_BS_DIFF.json and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (bs_selfcheck_problems, incl. levers.along_sup), G-DVB of both new flags (bs_dvb_problems), the per-tick label-reach record (bs_c5_problems) and the along_sup probe (bs_asup_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += bs_argv_pins(a, seed)
    bad += bs_dvb_problems(a, sc)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"BS --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\")) != BS_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {BS_TREE_BASENAME} (tree_l2b / tree_recov's trainer under the BS name is refused)")
    for rel, full in BS_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    bad += bs_selfcheck_problems(sc)
    bad += bs_c5_problems(c5, arm, sc_sha)
    bad += bs_asup_problems(asup, arm, sc_sha)
    return bad


# ------------------------------------------------------------------------------------------------ BSM: the checker pins of PREREG_L2_BSM: T9_sK + `--along-head on --w-along-sup W --along-sup-windows K --along-sup-code own` (= BS_sK + the mask)
BSM_LABEL = "speed_v1"
BSM_P = "0.5"
BSM_SHARE_MIN = 0.30             # kit9's C5 post-training share (dagger_label_replaced / dagger_rows >= 0.30), KEPT: the label at dose 0.5 must reach the batches (used by bsm_arm_run)
BSM_C5_TICKS = (1, 2, 3)
BSM_C5_FILE = "c5_bsm.json"      # written by kit14/bsm_sc.py next to the selfcheck it ran (same process), read here
BSM_C5_SCHEMA = "bsm-c5-v1"
BSM_W = os.environ.get("BSM_W", "1.0")                  # the weight, as str(float): the chain sets it from the PI go record; the argv must carry exactly this token
BSM_K = os.environ.get("BSM_K", "swap")                 # the window kind: swap (default) | all (option 2 of the card)
BSM_WINDOWS = ("swap", "all")
BSM_CODE_FLAG, BSM_CODE = "--along-sup-code", "own"   # PREREG_L2_BSM: the supervision mask; the default `any` is B-s under this name, so the flag is NAMED and its only value is `own`
BSM_NEW_FLAGS = ("--along-head", "--along-sup-code", "--along-sup-windows", "--w-along-sup")        # sorted: the arm's flags beyond its T9 pair
BSM_DVB_FLAGS = (("--w-along-sup", "w_along_sup", float), ("--along-sup-windows", "along_sup_windows", str), ("--along-sup-code", "along_sup_code", str))     # G-DVB: argv flag -> the key of the BUILT run's levers.along_sup
BSM_DVB_FLAGS_NOT_READ_BACK = ("--along-head",)        # read back by the selfcheck's own along_head rules (l2b_selfcheck_problems: along_head on, along_zero_init), not by levers.along_sup
BSM_LEVER_KEYS = ["along_sup_code", "along_sup_windows", "w_along_sup"]
BSM_PROBE_FILE_KEY = "along_sup_code_probe"            # the selfcheck.json key the trainer writes at `own` only (PREREG C2)
BSM_TREE_BASENAME = "tree_bsm"
BSM_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "bc3376ac2bd5c8de3fc94e593347f607a087d0526c173bf512f5f4889150a33d",             # tree_bsm = tree_bs + the patched trainer + one new test file (next_recov/bsm/TREE_BSM_DIFF.json), FULL sha256
                "stack/tests/test_v8f_along_sup_code.py": "0e92a13fc55459c641a23e1df60af418eac606827e08a3251e602d5df0510f5f",
                "stack/tests/test_v8f_along_sup.py": "9be49cfa13de59a6214d0a124df37c891f62d3d7c3132e12e9a9bb63da32aaff",        # unchanged from tree_bs
                "stack/tanitad/models/v8f_mini.py": "976803aeb83fd8957e5fe83da087b72001779f5741ee8f2faea76009db88e25a",                # unchanged from tree_l2b (the mask adds no parameter and no model code)
                "stack/tests/test_v8f_along_head.py": "917eb2274005808eb830aa0184e6567317b726a44e5fadd67ee9bc5ec7da5336"}
BSM_ASUP_FILE = "asup_bsm.json"                          # the along_sup_probe on the real argv (kit14/bsm_sc.py), next to the selfcheck, bound to it by sha256
BSM_ASUP_SCHEMA = "bsm-asup-v1"
BSM_LABEL_TOL = 1e-5                                    # real-bank label check: max |dv_tgt - (logged v - bank record's own v)| <= 1e-5 m/s
BSM_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")
# T9's own groups, MEASURED: C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json and T9_s1 (levers.params, levers.n_params_trainable 7,214,495 on both); the head adds ALONG 262,657
BSM_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}
BSM_BASE_N_TRAINABLE = 7214495
BSM_N_TRAINABLE = BSM_BASE_N_TRAINABLE + L2B_ALONG_PARAMS
assert sum(BSM_BASE_GROUPS.values()) == BSM_BASE_N_TRAINABLE, "BSM_BASE_GROUPS must sum to T9's n_params_trainable"


def bsm_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on]; dose exactly [0.5]; `--dagger-label` exactly [speed_v1]; NO label-cache / mode / base / kin-tb flag (T9's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"BSM --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T9 under this name)")
    if a.get("--dagger-p") != [BSM_P]:
        bad.append(f"BSM --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{BSM_P!r}]")
    if a.get("--dagger-label") != [BSM_LABEL]:
        bad.append(f"BSM --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{BSM_LABEL!r}] (absent = the trainer's default `human`)")
    try:
        _w = float(BSM_W)
    except ValueError:
        _w = float("nan")
    if not (math.isfinite(_w) and _w > 0.0):
        bad.append(f"BSM: the declared weight BSM_W {BSM_W!r} is not a finite number > 0")
    if BSM_K not in BSM_WINDOWS:
        bad.append(f"BSM: the declared window kind BSM_K {BSM_K!r} is not one of {BSM_WINDOWS}")
    if a.get("--w-along-sup") != [BSM_W]:
        bad.append(f"BSM --w-along-sup reads {a.get('--w-along-sup')}, the arm's only value is [{BSM_W!r}] (absent = a default of 0.0 = B-hd under this name)")
    if a.get("--along-sup-windows") != [BSM_K]:
        bad.append(f"BSM --along-sup-windows reads {a.get('--along-sup-windows')}, the arm's only value is [{BSM_K!r}] (absent = the default `swap`)")
    if a.get(BSM_CODE_FLAG) != [BSM_CODE]:
        bad.append(f"BSM {BSM_CODE_FLAG} reads {a.get(BSM_CODE_FLAG)}, the arm's only value is [{BSM_CODE!r}] (absent = the default `any` = B-s under this name)")
    for f in BSM_NO_FLAGS:
        if f in a:
            bad.append(f"BSM names {f} {a[f]}: the arm is T9's argv + --along-head on and nothing else (speed_v1 needs no cache)")
    return bad


def bsm_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a BSM arm: its pair is T9 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, label, readout token and kappa are therefore T9's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "BSM":
        return [f"{arm!r} is not a BSM arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != sorted(BSM_NEW_FLAGS) or only_b:
        bad.append(f"flags only on the BSM side: {only_a}; only on the T9 pair's side: {only_b} (the arm's flag set is the pair's + --along-head --w-along-sup --along-sup-windows --along-sup-code and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T9 pair's {b[f]} (the pair differs in --out and the four appended flags only)")
    for _f in BSM_NEW_FLAGS:
        if _f in b:
            bad.append(f"the T9 pair carries {_f}")
    if b.get("--dagger-p") != [BSM_P]:
        bad.append(f"the T9 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{BSM_P!r}]")
    if b.get("--dagger-label") != [BSM_LABEL]:
        bad.append(f"the T9 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{BSM_LABEL!r}]")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T9_s{seed}/")
    if f"/BSM_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /BSM_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def bsm_hyg_problems(sc) -> list:
    """G-HYG of a BSM arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == T9's six groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == BSM_N_TRAINABLE (T9's 7,214,495 + the head). T9's groups are the ones in T9's own selfcheck records (BSM_BASE_GROUPS note)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(BSM_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == BSM_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {BSM_N_TRAINABLE} (= {BSM_BASE_N_TRAINABLE} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def bsm_label_problems(sc) -> list:
    """the label build of the arm's selfcheck (T9's rules): dagger_label speed_v1 on every built lever, no label cache, the speed_label record (label speed_v1, no cache block, eligibility UNCHANGED, labels emitted),
    the DAgger probe passed with rl_label_rows_changed > 0 (the label reaches the batch)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {BSM_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{BSM_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: BSM builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != BSM_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {BSM_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: BSM builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    return bad


def bsm_along_sup_lever_problems(sc) -> list:
    """G-DVB, the built side: levers.along_sup (the BUILT stage's own record, summary.json carries the same) must read exactly {w_along_sup: float(BSM_W), along_sup_windows: BSM_K, along_sup_code: "own"}; absent = the stage was not built."""
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    asl = lev.get("along_sup")
    if not isinstance(asl, dict):
        return ["levers.along_sup is absent: the stage the term runs through was not built (a flag at its default 0.0 reads exactly like this)"]
    bad = []
    if sorted(asl) != BSM_LEVER_KEYS:
        bad.append(f"levers.along_sup keys {sorted(asl)}, expected {BSM_LEVER_KEYS}")
    if asl.get("along_sup_code") != BSM_CODE:
        bad.append(f"levers.along_sup.along_sup_code reads {asl.get('along_sup_code')!r}, expected {BSM_CODE!r} (absent / any = the mask was not built)")
    w = asl.get("w_along_sup")
    if not (_l2b_num(w) and math.isfinite(w) and w == float(BSM_W)):
        bad.append(f"levers.along_sup.w_along_sup reads {w!r}, expected {float(BSM_W)}")
    if asl.get("along_sup_windows") != BSM_K:
        bad.append(f"levers.along_sup.along_sup_windows reads {asl.get('along_sup_windows')!r}, expected {BSM_K!r}")
    return bad


def bsm_dvb_table_problems(table=None, new_flags=None) -> list:
    """The checker's own rule: a flag of BSM_NEW_FLAGS that has no G-DVB entry (BSM_DVB_FLAGS, or the one flag deliberately read back elsewhere) is REFUSED, so a lever added to the argv cannot run unchecked. ``table`` / ``new_flags``
    default to the module's; tests pass a table with an entry removed."""
    table = BSM_DVB_FLAGS if table is None else table
    new_flags = BSM_NEW_FLAGS if new_flags is None else new_flags
    have = {t[0] for t in table} | set(BSM_DVB_FLAGS_NOT_READ_BACK)
    return [f"G-DVB: the new flag {f} has no read-back entry (BSM_DVB_FLAGS): a lever named in the argv that is never compared with the built run" for f in sorted(set(new_flags) - have)]


def bsm_code_probe_problems(sc) -> list:
    """PREREG_L2_BSM C2 (R7): the trainer's own `along_sup_code_probe` in the selfcheck (written at `own` only), every bar RECOMPUTED from the numbers: n_own_rows >= 1 and n_label_rows >= 1 (a labelled row of each kind was seen: the mask
    removed some rows and kept others), n_labelled >= 1, and the masked term equals the hand recomputation to its own tol (max_abs_term_diff <= tol <= 1e-5)."""
    p = sc.get(BSM_PROBE_FILE_KEY) if isinstance(sc, dict) else None
    if not isinstance(p, dict):
        return [f"the selfcheck has no {BSM_PROBE_FILE_KEY}: the supervision mask was never probed on the built model (it is written at --along-sup-code own only)"]
    bad = []
    for k in ("n_own_rows", "n_label_rows", "n_labelled"):
        v = p.get(k)
        if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
            bad.append(f"{BSM_PROBE_FILE_KEY}.{k} reads {v!r} (>= 1 required: a labelled row of each kind)")
    d, tol = p.get("max_abs_term_diff"), p.get("tol")
    if not (_l2b_num(d) and math.isfinite(d) and _l2b_num(tol) and math.isfinite(tol) and 0.0 < tol <= 1e-5 and 0.0 <= d <= tol):
        bad.append(f"{BSM_PROBE_FILE_KEY}: max_abs_term_diff {d!r} / tol {tol!r}: the masked term does not equal the hand recomputation within a tol <= 1e-5")
    pg = p.get("p_gt")
    if not (_l2b_num(pg) and 0.0 < pg < 1.0):
        bad.append(f"{BSM_PROBE_FILE_KEY}.p_gt reads {pg!r}, expected a teacher-forcing probability in (0, 1)")
    return bad


def bsm_dvb_problems(a: dict, sc) -> list:
    """G-DVB for the THREE flags the built run reports (w, windows, code): each is NAMED in the argv exactly once, and its argv value equals the value the BUILT run reports (selfcheck levers.along_sup), never the argv alone."""
    bad = []
    lev = (sc.get("levers", {}) if isinstance(sc, dict) else {}).get("along_sup")
    bad += bsm_dvb_table_problems()
    for fl, key, conv in BSM_DVB_FLAGS:
        v = a.get(fl)
        if not (isinstance(v, list) and len(v) == 1):
            bad.append(f"G-DVB: {fl} is not named exactly once in the argv ({v})")
            continue
        if not isinstance(lev, dict) or key not in lev:
            bad.append(f"G-DVB: the built run reports no levers.along_sup.{key} to compare {fl} {v[0]!r} with")
            continue
        try:
            same = conv(v[0]) == lev[key]
        except ValueError:
            same = False
        if not same:
            bad.append(f"G-DVB: argv {fl} {v[0]!r} != the built run's levers.along_sup.{key} {lev[key]!r}")
    return bad


def bsm_asup_problems(rec, arm: str, sc_sha: str | None) -> list:
    """The along_sup_probe on the real argv (kit14/bsm_sc.py), every bar RECOMPUTED from the numbers: the term is finite, > 0 and LOGGED (the `along_sup` key of the loss terms); total moves by exactly w x term; on swapped rows the
    label is non-zero; the head's gradient from the term alone is > 0 while two parameters it cannot reach (prior.*, head_o.2.*) read EXACTLY 0.0; an all-false mask gives term 0.0 and head gradient EXACTLY 0.0; and the
    REAL-BANK label check: dv_tgt == logged speed - the bank record's own speed, recomputed from the bank's own arrays, max abs difference <= 1e-5 over n > 0 swapped rows (n, mean, median |dv_tgt| recorded)."""
    if not isinstance(rec, dict):
        return [f"no along_sup probe record ({BSM_ASUP_FILE} next to the selfcheck): the term has not been measured on the real argv for this arm"]
    bad = []
    if rec.get("schema") != BSM_ASUP_SCHEMA:
        bad.append(f"asup schema reads {rec.get('schema')!r}, expected {BSM_ASUP_SCHEMA!r}")
    if rec.get("arm") != arm:
        bad.append(f"asup record names arm {rec.get('arm')!r}, not {arm!r}")
    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:
        bad.append(f"asup record's selfcheck_sha256 {str(rec.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    if rec.get("mode") != "real":
        bad.append(f"asup record mode {rec.get('mode')!r}, expected 'real' (the real argv on the real bank)")
    if not (_l2b_num(rec.get("w")) and rec.get("w") == float(BSM_W)) or rec.get("windows") != BSM_K:
        bad.append(f"asup record's (w, windows) = ({rec.get('w')!r}, {rec.get('windows')!r}), expected ({float(BSM_W)}, {BSM_K!r})")
    p = rec.get("probe")
    if not isinstance(p, dict):
        return bad + ["asup record has no probe block"]
    num = lambda k: p.get(k) if _l2b_num(p.get(k)) else None
    ns, nr, nok = p.get("n_swapped"), p.get("n_rows"), p.get("n_ok_rows")
    if not (isinstance(ns, int) and not isinstance(ns, bool) and ns > 0):
        bad.append(f"asup: n_swapped reads {ns!r} (> 0 required: the probe swapped no row)")
    if not (isinstance(nr, int) and isinstance(nok, int) and nr > 0):
        bad.append(f"asup: n_rows {nr!r} / n_ok_rows {nok!r}")
    elif BSM_K == "swap" and nok != ns:
        bad.append(f"asup: windows swap but n_ok_rows {nok} != n_swapped {ns} (the mask must be the swapped rows only)")
    t = num("term")
    if not (t is not None and math.isfinite(t) and t > 0.0):
        bad.append(f"asup: the term reads {p.get('term')!r} (finite and > 0 required on swapped rows)")
    if p.get("term_logged") is not True:
        bad.append("asup: the term is not under the loss terms' `along_sup` key (not logged)")
    nz = p.get("n_swapped_dv_tgt_nonzero")
    if not (isinstance(nz, int) and not isinstance(nz, bool) and nz > 0):
        bad.append(f"asup: dv_tgt is non-zero on {nz!r} swapped rows (> 0 required)")
    d = num("total_minus_total_without")
    if t is not None and not (d is not None and abs(d - float(BSM_W) * t) <= 1e-4 * (1.0 + abs(float(BSM_W) * t))):
        bad.append(f"asup: total with the term minus total without reads {p.get('total_minus_total_without')!r}, expected w x term = {float(BSM_W) * t}")
    g = num("head_grad_term_only")
    if not (g is not None and g > 0.0):
        bad.append(f"asup: the head's gradient from the term alone reads {p.get('head_grad_term_only')!r} (> 0 required)")
    z = p.get("n_head_params_zero_grad")
    if z != 0:
        bad.append(f"asup: {z!r} along_head.* parameters got no gradient from the term (expected 0: every layer is reachable once the head is woken)")
    for k in ("control_prior_grad", "control_head_o2_grad", "zero_mask_term", "zero_mask_head_grad"):
        v = p.get(k)
        if not (_l2b_num(v) and v == 0.0):
            bad.append(f"asup: control {k} reads {v!r}, expected exactly 0.0")
    lc = rec.get("label_check")
    if not isinstance(lc, dict):
        return bad + ["asup: no real-bank label_check block"]
    n = lc.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        bad.append(f"asup label_check: n reads {n!r} (> 0 swapped rows required)")
    m = lc.get("max_abs_diff")
    if not (_l2b_num(m) and m <= BSM_LABEL_TOL):
        bad.append(f"asup label_check: max |dv_tgt - (logged v - bank own v)| reads {m!r}, expected <= {BSM_LABEL_TOL}")
    for k in ("mean_dv_tgt", "median_abs_dv_tgt"):
        if not (_l2b_num(lc.get(k)) and math.isfinite(lc.get(k))):
            bad.append(f"asup label_check: {k} reads {lc.get(k)!r}")
    if lc.get("source") != "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch":
        bad.append(f"asup label_check: source reads {lc.get('source')!r}")
    return bad


def bsm_selfcheck_problems(sc) -> list:
    """The trainer's --selfcheck-only record of the BSM argv (PREREG R7 / C2), every bar RECOMPUTED from the numbers: L2B's head rules (declared_vs_built PASS, along_head on, along_zero_init, the along_head_probe numbers) with
    the label speed_v1 allowed, the BSM hygiene (T9's groups + ALONG), T9's label-build rules, levers.along_sup (w, windows, code) and the along_sup_code_probe."""
    bad = l2b_selfcheck_problems(sc, allow_label=BSM_LABEL, hyg=bsm_hyg_problems)
    if isinstance(sc, dict):
        bad += bsm_label_problems(sc)
    bad += bsm_along_sup_lever_problems(sc)
    bad += bsm_code_probe_problems(sc)
    return bad


def bsm_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5, the per-tick label reach of THIS arm's selfcheck (kit14/bsm_sc.py, the kit9 recorder pattern). Recomputed from the counts here, never read from the record's own verdict: the record binds the selfcheck file by
    sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({BSM_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != BSM_C5_SCHEMA:
        bad.append(f"C5 schema reads {c5.get('schema')!r}, expected {BSM_C5_SCHEMA!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != BSM_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {BSM_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in BSM_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(BSM_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def bsm_share_problems(summary) -> list:
    """C5, post-training half (kit9's share rule, kept): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the label at dose 0.5 reached the batches). Pure; used by bsm_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < BSM_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {BSM_SHARE_MIN} (the label did not reach the batches)"]
    return []


def bsm_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None, asup=None) -> list:
    """C-BSM-PINS: everything the card pins for a BSM arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.5, --dagger-label speed_v1, no cache / mode / base / kin-tb flag)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_bsm (root basename), its five pinned files hash to the full sha256 of TREE_BSM_DIFF.json and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (bsm_selfcheck_problems, incl. levers.along_sup and the along_sup_code_probe), G-DVB of the three flags (w, windows, code) (bsm_dvb_problems), the per-tick label-reach record (bsm_c5_problems) and the along_sup probe (bsm_asup_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += bsm_argv_pins(a, seed)
    bad += bsm_dvb_problems(a, sc)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"BSM --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\")) != BSM_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {BSM_TREE_BASENAME} (tree_bs / tree_l2b / tree_recov's trainer under the BSM name is refused)")
    for rel, full in BSM_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    bad += bsm_selfcheck_problems(sc)
    bad += bsm_c5_problems(c5, arm, sc_sha)
    bad += bsm_asup_problems(asup, arm, sc_sha)
    return bad


T6_TICKS = [1, 2, 3]


def t6_ticks_problems(bank_dir, kind, b=None) -> list:
    """DEEPBANK C-BANK: a T6 arm's bank.json ``common.ticks`` must equal [1, 2, 3] (the generator's --ticks 1,2,3: own states at 2, 4 and 6 s). A T6 arm on a 2-tick bank (lever 3's: no ``ticks`` key, or [1, 2])
    is refused. Other kinds: no check (D3K / D9K behave as before). ``b`` = the parsed bank.json (else read from ``bank_dir``)."""
    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS", "BSM"):
        return []
    if b is None:
        bj = os.path.join(bank_dir or "", "bank.json")
        if not os.path.isfile(bj):
            return [f"T6 ticks: no bank.json under {bank_dir!r}"]
        b = json.load(open(bj, encoding="utf-8"))
    ticks = (b.get("common") or {}).get("ticks")
    if not (isinstance(ticks, list) and len(ticks) == len(T6_TICKS) and all(type(x) is int for x in ticks) and ticks == T6_TICKS):
        return [f"T6 ticks: bank.json common.ticks reads {ticks!r}, the card's T6 bank is {T6_TICKS} (a 2-tick bank is lever 3's, not T6's)"]
    return []


def rh_bank_generator_problems(bank_dir, declared_sha: str, token: str, kappa: str = RH_KAPPA) -> list:
    """The RH bank is the bank the argv declares: ``bank.json``'s sha256 == ``--dagger-bank-sha256``, and its ``generator`` record, read as ``DaggerSwap.built_levers`` reads it (a record that is absent reads
    ``pinned`` / ``none``), equals the declared readout token and kappa; every shard's provenance carries the same record."""
    bj = os.path.join(bank_dir or "", "bank.json")
    if not os.path.isfile(bj):
        return [f"no bank.json under {bank_dir!r}"]
    bad = []
    if sha_file(bj) != declared_sha:
        bad.append(f"bank.json sha256 {sha_file(bj)[:12]} != --dagger-bank-sha256 {str(declared_sha)[:12]}")
    b = json.load(open(bj, encoding="utf-8"))

    def built(gen):
        gen = gen or {}
        try:
            return readout_token(gen.get("readout", "pinned"), gen.get("acc_gain"), bool(gen.get("path_exec", False))), str(gen.get("kappa_max", "none"))
        except ValueError as e:
            return f"<unreadable generator record: {e}>", str(gen.get("kappa_max", "none"))

    gen_b = (b.get("common") or {}).get("generator")         # ROLLHIST Amendment 5: the record the trainer reads (DaggerBank header = bank.json["common"], v8f_dagger.py:366)
    tk, kp = built(gen_b)
    if tk != token:
        bad.append(f"the bank's generator record reads readout {tk!r}, the argv declares {token!r}")
    if kp != kappa:
        bad.append(f"the bank's generator record reads kappa {kp!r}, the argv declares {kappa!r}")
    for sh in b.get("shards") or []:
        sp = os.path.join(bank_dir, f"shard_{int(sh.get('k', 0)):03d}of{int(b.get('n_shards', 0)):03d}.provenance.json")
        if os.path.isfile(sp) and json.load(open(sp, encoding="utf-8")).get("generator") != gen_b:
            bad.append(f"shard {sh.get('k')}: its provenance generator record differs from bank.json's")
    if "generator" in b and b["generator"] != gen_b:
        bad.append("bank.json carries a top-level generator record that differs from common.generator (the trainer reads only common)")
    return bad


def rh_pair_problems(rh_toks, b0_toks, token: str, bank_sha: str | None, pair_check_path: str, swap_k: bool = False) -> list:
    """``rollhist_pair_check.pair_problems`` (the committed stack/scripts file, loaded from ``pair_check_path``) on the pair. That file hard-codes ``causal_g1x``: for any other token this REFUSES with a message
    and does NOT patch the committed code in process (the committed-code change, a flag, is the MM's)."""
    if swap_k:                                                                      # RHK: the pin of the K token is THIS checker's (C-ARGV, C-RH-BANKGEN); the stock file never sees a different token and is not patched
        if token not in RHK_TOKENS:
            return [f"RHK readout token {token!r} is not one of {RHK_TOKENS}"]
        rh_toks = [str(t) for t in rh_toks]
        if "--dagger-bank-readout" not in rh_toks or rh_toks[rh_toks.index("--dagger-bank-readout") + 1] != token:
            return [f"the RHK argv does not declare --dagger-bank-readout {token!r}"]
        rh_toks[rh_toks.index("--dagger-bank-readout") + 1] = RH_PAIR_CHECK_HARDCODED
        token = RH_PAIR_CHECK_HARDCODED
    if token != RH_PAIR_CHECK_HARDCODED:
        return [f"readout {token!r}: stack/scripts/rollhist_pair_check.py hard-codes {RH_PAIR_CHECK_HARDCODED!r} (RH_READOUT / DECL), so it rejects every other declaration; this checker will not patch it in process. "
                f"It needs a flag (a committed-code change: the MM's) before {token!r} can be minted."]
    if not (pair_check_path and os.path.isfile(pair_check_path)):
        return [f"no rollhist_pair_check.py at {pair_check_path!r}"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("_rh_pair_check_loaded", pair_check_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if m.RH_READOUT != RH_PAIR_CHECK_HARDCODED:
        return [f"the loaded pair check declares {m.RH_READOUT!r}, expected {RH_PAIR_CHECK_HARDCODED!r}"]
    return list(m.pair_problems(rh_toks, b0_toks, bank_sha256=bank_sha))


def t6_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T6 arm: its pair is D3K of the SAME seed. Same flag set and equal values EXCEPT ``--out`` (each its own, naming its arm), ``--dagger-bank`` (T6: .../deepbank/bank/s<seed>; D3K: the lever-3
    bank, not deepbank) and ``--dagger-bank-sha256`` (must differ). Steps (3,000 both), init, dose, seed, readout token and kappa are therefore the same. The stock rollhist_pair_check.py (RH <-> B0: B0 has no
    bank and --dagger-p 0) cannot take this pair and is not run."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T6":
        return [f"{arm!r} is not a T6 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    skip = ("--out", "--dagger-bank", "--dagger-bank-sha256")
    for f in sorted(set(a) ^ set(b)):
        bad.append(f"flag {f} is on only one side of the T6 <-> D3K pair")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f not in skip:
            bad.append(f"flag {f}: {a[f]} differs from the pair's {b[f]} (the pair differs in --out, --dagger-bank and --dagger-bank-sha256 only)")
    if a.get("--steps") != ["3000"] or b.get("--steps") != ["3000"]:
        bad.append(f"--steps reads {a.get('--steps')} / the pair's {b.get('--steps')}, expected ['3000'] on both")
    if f"/D3K_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /D3K_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    ka, kb = _norm_path((a.get("--dagger-bank") or [""])[0]).rstrip("/"), _norm_path((b.get("--dagger-bank") or [""])[0]).rstrip("/")
    if not ka.endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"the arm's --dagger-bank {ka!r} is not .../deepbank/bank/s{seed}")
    if not kb.endswith(f"/bank/s{seed}") or "/deepbank/" in kb:
        bad.append(f"the pair's --dagger-bank {kb!r} is not lever 3's .../bank/s{seed}")
    if a.get("--dagger-bank-sha256") == b.get("--dagger-bank-sha256"):
        bad.append("the pair has the same --dagger-bank-sha256 as the arm (two different banks)")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def l3_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    if arm in RH_ARMS and RH_ARMS[arm][0] == "T6":                                       # DEEPBANK: the T6 <-> D3K pair
        return t6_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "T7":                                       # RECOV_V1: the T7 <-> T6 pair
        return t7_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "T8":                                       # SPEEDDB: the T8 <-> T6 pair
        return t8_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "T9":                                       # DOSE: the T9 <-> T8 pair
        return t9_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "L2B":                                      # L2B: the L2B <-> T6 pair
        return l2b_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "BHD":                                      # BHD: the BHD <-> T9 pair
        return bhd_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "BS":                                       # BS: the BS <-> T9 pair
        return bs_pair_problems(toks, pair_toks, arm, token)
    if arm in RH_ARMS and RH_ARMS[arm][0] == "BSM":                                      # BSM: the BSM <-> T9 pair
        return bsm_pair_problems(toks, pair_toks, arm, token)
    return _l3_pair_problems(toks, pair_toks, arm, token)


def _l3_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of an L3 arm: the arm's argv and its pair (D3K <-> D9K of the SAME seed) have the same flag set and equal values EXCEPT exactly ``--out`` (each its own, naming its arm) and ``--steps``
    (3,000 on D3K, 9,000 on D9K). The bank, its sha256, the init checkpoint, the dose, seed, readout token and kappa are therefore the same. There is no B0 arm in the LEVER3 card, so the stock
    ``rollhist_pair_check.py`` (RH <-> B0) is not run; this pair is the card's lever (steps) and nothing else."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] not in L3_KINDS:
        return [f"{arm!r} is not an L3 arm"]
    kind, seed = RH_ARMS[arm]
    other = "D9K" if kind == "D3K" else "D3K"
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    for f in sorted(set(a) ^ set(b)):
        bad.append(f"flag {f} is on only one side of the {kind} <-> {other} pair")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f not in ("--out", "--steps"):
            bad.append(f"flag {f}: {a[f]} differs from the pair's {b[f]} (the pair differs in --steps and --out only)")
    if a.get("--steps") != [str(L3_STEPS[kind])]:
        bad.append(f"{kind} --steps reads {a.get('--steps')}, expected [{str(L3_STEPS[kind])!r}]")
    if b.get("--steps") != [str(L3_STEPS[other])]:
        bad.append(f"the pair ({other}) --steps reads {b.get('--steps')}, expected [{str(L3_STEPS[other])!r}]")
    if f"/{other}_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /{other}_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def _find_key(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            yield from _find_key(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _find_key(v, key)


def rh_levers_problems(sc: dict, kind: str, token: str | None) -> list:
    """The trainer's BUILT levers (selfcheck ``levers``): RH carries the declared readout token and kappa; B0 reads the defaults (``pinned`` / ``None``)."""
    ro = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_bank_readout")}
    kp = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_bank_kappa")}
    bad = []
    if kind in RH_LIKE:
        if token not in ro:
            bad.append(f"the built levers do not carry dagger_bank_readout {token!r} (read {sorted(ro)})")
        if RH_KAPPA not in kp:
            bad.append(f"the built levers do not carry dagger_bank_kappa {RH_KAPPA!r} (read {sorted(kp)})")
    elif ro - {"pinned", "None"}:
        bad.append(f"B0 built levers carry a non-default dagger_bank_readout {sorted(ro)}")
    return bad


def b0_selfcheck_problems(sc: dict, toks) -> list:
    """G-DAGGER-B0: the trainer's own ``--selfcheck-only`` of the B0 argv: declared_vs_built PASS, acc_probe pass with the declared w_acc and a live head_o gradient, default dagger levers, ``--dagger-p`` 0."""
    bad = []
    if sc.get("declared_vs_built") != "PASS":
        bad.append(f"declared_vs_built reads {sc.get('declared_vs_built')!r}")
    ap = sc.get("acc_probe") or {}
    if not ap.get("pass"):
        bad.append("acc_probe does not read pass")
    elif not (ap.get("head_o_grad_diff", 0.0) > 0.0 and abs(float(ap.get("w_acc_declared", -1)) - 49.6969) < 1e-9):
        bad.append(f"acc_probe: w_acc {ap.get('w_acc_declared')}, head_o_grad_diff {ap.get('head_o_grad_diff')}")
    bad += rh_levers_problems(sc, "B0", None)
    if parse_argv(toks).get("--dagger-p") != ["0"]:
        bad.append("the B0 argv does not name --dagger-p 0")
    return bad


# ------------------------------------------------------------------------------------------------ the token
REQUIRED_TRAINER = ("G-HYG", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-SUITE")
REQUIRED_DATA = ("C-ARGV", "C-MD5", "C-STEPS", "C-NCLIPS", "C-CHUNK", "C-TRAIN-SHA", "C-DISJ", "C-HOLD")
REQUIRED_UNION = ("C-MERGE", "C-JOIN-EQ", "C-MASK")
REQUIRED_MIX = ("C-ARGV-MIX", "C-TACSRC-LIST")        # blockum
REQUIRED_RH_RH = ("C-BANK", "G-DAGGER", "C-RH-PAIR", "C-RH-BANKGEN")           # ROLLHIST RH: the stage-B checks + the pair + the bank's generator record
REQUIRED_T7 = ("C-T7-PINS",)
REQUIRED_T8 = ("C-T8-PINS",)
REQUIRED_T9 = ("C-T9-PINS",)
REQUIRED_L2B = ("C-L2B-PINS",)
REQUIRED_BHD = ("C-BHD-PINS",)
REQUIRED_BS = ("C-BS-PINS",)
REQUIRED_BSM = ("C-BSM-PINS",)
REQUIRED_RH_B0 = ("C-RH-PAIR", "G-DAGGER-B0")                                   # ROLLHIST B0: no bank, no DAgger probe; the pair + the trainer's own selfcheck of the p = 0 argv
REQUIRED_STAGE_B = ("C-BANK", "G-DAGGER")             # gate patch 2026-11-17: the bank (n_shards 4, complete, controls) and the trainer's own stage-B G-LIVE (acc + dagger probes)
TREE_DIRS = (("stack", "tanitad"), ("stack", "scripts"), ("stack", "tests"), ("taniteval"),)
TREE_EXT = (".py", ".txt", ".json", ".sh")
TRAINER_REL = os.path.join("stack", "scripts", "v8f_mini_train.py")
DATA_BIND_FLAGS = ("--v9-train", "--lead-train", "--speed-train", "--tracks", "--join-train", "--p10", "--init-ckpt", "--tac-src-clips", "--dagger-label-cache")


def required_checks(arm: str, stage: str = "A") -> tuple:
    if arm in RH_ARMS:
        return REQUIRED_DATA + REQUIRED_UNION + REQUIRED_TRAINER + (REQUIRED_RH_RH if RH_ARMS[arm][0] in RH_LIKE else REQUIRED_RH_B0) + (REQUIRED_T7 if RH_ARMS[arm][0] == "T7" else ()) + (REQUIRED_T8 if RH_ARMS[arm][0] == "T8" else ()) + (REQUIRED_T9 if RH_ARMS[arm][0] == "T9" else ()) + (REQUIRED_L2B if RH_ARMS[arm][0] == "L2B" else ()) + (REQUIRED_BHD if RH_ARMS[arm][0] == "BHD" else ()) + (REQUIRED_BS if RH_ARMS[arm][0] == "BS" else ()) + (REQUIRED_BSM if RH_ARMS[arm][0] == "BSM" else ())
    return REQUIRED_DATA + (REQUIRED_UNION if ARMS[arm]["set"] in ("U", "R", "X") else ()) + REQUIRED_TRAINER + (REQUIRED_STAGE_B if stage == "B" else ()) + (REQUIRED_MIX if arm in MIX_ARMS else ())


def tree_manifest_sha(root) -> str:
    out = {}
    for parts in TREE_DIRS:
        base = os.path.join(root, *([parts] if isinstance(parts, str) else parts))
        for dp, dn, fn in os.walk(base):
            dn[:] = sorted(d for d in dn if d != "__pycache__")
            for f in sorted(fn):
                if f.endswith(TREE_EXT):
                    out[os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/")] = sha_file(os.path.join(dp, f))
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()


def data_binding(toks) -> tuple:
    a = parse_argv(toks)
    d, bad = {}, []
    for fl in DATA_BIND_FLAGS:
        v = (a.get(fl) or [""])[0]
        if not v:
            continue
        if not os.path.isfile(v):
            if fl == "--join-train":                       # built by the dry build / --fit-join: bound once it exists
                continue
            bad.append(f"{fl} {v!r} is not a file")
        else:
            d[fl] = {"path": v, "size": os.path.getsize(v), "sha256": sha_file(v), "md5": md5_file(v)}
    c = (a.get("--cache-dir") or [""])[0]
    m = os.path.join(c, "train", "manifest.jsonl") if c else ""
    if m and os.path.isfile(m):
        d["cache/train/manifest.jsonl"] = {"path": m, "size": os.path.getsize(m), "sha256": sha_file(m), "md5": md5_file(m)}
    elif c:
        bad.append(f"the cache has no train/manifest.jsonl ({m})")
    bank = (a.get("--dagger-bank") or [""])[0]
    if bank:
        bj = os.path.join(bank, "bank.json")
        if not os.path.isfile(bj):
            bad.append("the dagger bank has no bank.json")
        else:
            d["bank/bank.json"] = {"path": bj, "sha256": sha_file(bj)}
            if (a.get("--dagger-bank-sha256") or [""])[0] != sha_file(bj):
                bad.append("--dagger-bank-sha256 differs from the sha256 of bank.json")
    return d, bad


def body_sha(tok):
    return hashlib.sha256(json.dumps({k: v for k, v in tok.items() if k != "body_sha256"}, sort_keys=True).encode("utf-8")).hexdigest()


def binding(arm, stage, toks, root, commit, extra_files: dict) -> tuple:
    d, bad = data_binding(toks)
    for k, p in (extra_files or {}).items():
        if p and os.path.isfile(p):
            d[k] = {"path": p, "sha256": sha_file(p), "md5": md5_file(p)}
        elif p:
            bad.append(f"bound file {k} {p!r} is absent")
    tr = os.path.join(root, TRAINER_REL)
    b = {"arm": arm, "stage": stage, "commit": commit, "argv_sha256": argv_sha(toks), "data": d, "tree_manifest_sha256": tree_manifest_sha(root) if os.path.isdir(root) else None,
         "trainer_sha256": sha_file(tr) if os.path.isfile(tr) else None, "checker_sha256": sha_file(os.path.abspath(__file__)), "merge_tool_sha256": sha_file(M.__file__),
         "card_sha256_prefix": CARD_SHA256_PREFIX}
    if b["trainer_sha256"] is None:
        bad.append("trainer not found under --root")
    return b, bad


def write_token(path, b, checks, arm):
    miss = [c for c in required_checks(arm, b.get("stage", "A")) if not (checks.get(c) or {}).get("pass")]
    if miss:
        raise ValueError(f"refusing to write a token: checks not PASS: {miss}")
    tok = {"schema": TOKEN_SCHEMA, "written_by": WRITTEN_BY, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": checks, **b}
    tok["body_sha256"] = body_sha(tok)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(tok, f, indent=1, sort_keys=True)
    os.replace(path + ".part", path)
    return tok


def token_problems(token_path, arm, stage, toks, root, commit, extra_files=None) -> list:
    """[] iff a token written by ``mint`` still binds this arm, stage, commit, argv, every data file, the tree, the trainer, this checker and the merge tool."""
    try:
        tok = json.load(open(token_path, encoding="utf-8"))
    except (OSError, ValueError):
        return ["no gate token"]
    p = []
    if tok.get("schema") != TOKEN_SCHEMA or tok.get("written_by") != WRITTEN_BY:
        p.append("token not written by the checker")
    if tok.get("body_sha256") != body_sha(tok):
        p.append("token body was edited (body_sha256)")
    miss = [c for c in required_checks(arm, stage) if not (tok.get("checks", {}).get(c) or {}).get("pass")]
    if miss:
        p.append(f"token checks not PASS: {miss}")
    want, bad = binding(arm, stage, toks, root, commit, extra_files)
    p += list(bad)
    for k, v in want.items():
        if k == "data":
            for name in sorted(set(v) | set(tok.get("data", {}))):
                if v.get(name) != tok.get("data", {}).get(name):
                    p.append(f"token data {name} differs from the current file")
        elif tok.get(k) != v:
            p.append(f"token {k} differs from the current {k}")
    return p


def mint(a) -> list:
    """Compute every check from the evidence on disk and write the token iff all required ones pass. Returns the problems (empty = token written)."""
    arm, stage, spec = a.arm, a.stage, ARMS[a.arm]
    toks = json.load(open(a.argv, encoding="utf-8"))
    base = json.load(open(a.base_argv, encoding="utf-8"))
    toks, base = (toks["argv"] if isinstance(toks, dict) else toks), (base["argv"] if isinstance(base, dict) else base)
    ev = json.load(open(a.evidence, encoding="utf-8")) if a.evidence else {}
    dry = json.load(open(a.dry, encoding="utf-8")) if a.dry else None
    checks = {}

    def put(name, problems, **kw):
        checks[name] = {"pass": not problems, "problems": list(problems), **kw}

    ue = ev.get("ue_steps")
    kind = RH_ARMS[arm][0] if arm in RH_ARMS else None
    if kind:
        tmpl = json.load(open(a.template, encoding="utf-8")) if getattr(a, "template", "") else None
        tmpl = tmpl["argv"] if isinstance(tmpl, dict) else tmpl
        pair = json.load(open(a.pair_argv, encoding="utf-8")) if getattr(a, "pair_argv", "") else None
        pair = pair["argv"] if isinstance(pair, dict) else pair
        rtok = getattr(a, "readout_token", "") or None
        pre = ([f"{arm} is a stage-B arm: stage {stage} refused"] if stage != "B" else []) + ([] if tmpl else ["no --template (the arm's U_sK.B.tmpl.json)"])
        if kind in RH_LIKE and not rtok:
            pre.append("an RH arm needs --readout-token (causal_g1x | causal_g1): the declaration is a CLI argument of the mint")
        put("C-ARGV", pre + (rh_argv_problems(base, tmpl, toks, arm, rtok) if tmpl else []))
        if kind in L3_KINDS:                                                                  # LEVER3: D3K <-> D9K of the same seed (no B0 in this card)
            put("C-RH-PAIR", l3_pair_problems(toks, pair, arm, rtok) if pair is not None else ["no --pair-argv (the other L3 arm's filled argv: D3K <-> D9K of the same seed)"],
                readout_token=rtok, pair_argv_sha256=argv_sha(pair) if pair is not None else None, pair_check_sha256=None, pair_form="D3K<->D9K: --steps and --out only")
        elif pair is None:
            put("C-RH-PAIR", ["no --pair-argv (the other arm's filled argv: RH <-> B0 of the same seed)"])
        else:
            p_tok = rtok if kind in RH_LIKE else ((parse_argv(pair).get("--dagger-bank-readout") or [""])[0])
            rh_t, b0_t = (toks, pair) if kind in RH_LIKE else (pair, toks)
            if kind == "RA":
                mi = [str(x) for x in rh_t].index("--dagger-mode") if "--dagger-mode" in [str(x) for x in rh_t] else -1
                if mi >= 0:
                    rh_t = [str(x) for x in rh_t][:mi] + [str(x) for x in rh_t][mi + 2:]
            if kind == "KI":                                                                      # the base pair is the arm's own, as the label pair of RL / RK: dropped before the stock pair check against B0
                bi = [str(x) for x in rh_t].index(KI_BASE_FLAG) if KI_BASE_FLAG in [str(x) for x in rh_t] else -1
                if bi >= 0:
                    rh_t = [str(x) for x in rh_t][:bi] + [str(x) for x in rh_t][bi + 2:]
            if kind in ("RL", "RK"):
                li = [str(x) for x in rh_t].index("--dagger-label") if "--dagger-label" in [str(x) for x in rh_t] else -1
                if li >= 0:
                    rh_t = [str(x) for x in rh_t][:li] + [str(x) for x in rh_t][li + 2:]
                ci = [str(x) for x in rh_t].index(RK_CACHE_FLAG) if RK_CACHE_FLAG in [str(x) for x in rh_t] else -1
                if ci >= 0 and kind == "RK":                                                         # the execution-only cache pair is the arm's own, as the label pair
                    rh_t = [str(x) for x in rh_t][:ci] + [str(x) for x in rh_t][ci + 2:]
            bsha = (parse_argv(rh_t).get("--dagger-bank-sha256") or [""])[0] or None
            pc = getattr(a, "pair_check", "")
            put("C-RH-PAIR", rh_pair_problems(rh_t, b0_t, p_tok, bsha, pc, kind == "RHK"), readout_token=p_tok, pair_argv_sha256=argv_sha(pair), pair_check_sha256=sha_file(pc) if pc and os.path.isfile(pc) else None)
    else:
        put("C-ARGV", argv_diff_problems(base, toks, arm, stage, ue))
    if arm in MIX_ARMS:
        ue_t = json.load(open(a.ue_argv, encoding="utf-8"))
        ue_t = ue_t["argv"] if isinstance(ue_t, dict) else ue_t
        raw = open(a.tacsrc_list, "rb").read() if a.tacsrc_list and os.path.isfile(a.tacsrc_list) else b""
        bdry = json.load(open(a.b_dry, encoding="utf-8")) if a.b_dry else {}
        udry = json.load(open(a.dry, encoding="utf-8")) if a.dry else {}
        mp = mix_argv_problems(ue_t, toks)
        rg = mix_regression(base, ue_t, toks, raw, udry.get("train_clips") or [], bdry.get("train_clips") or [], ue, arm)
        put("C-ARGV-MIX", mp + [f"deliberate-regression arm {r['arm']} did not read as required" for r in rg if not r["red"]], regression=rg, ue_argv_sha256=argv_sha(ue_t))
        put("C-TACSRC-LIST", tacsrc_list_problems(raw, (parse_argv(toks).get("--tac-src-clips-sha256") or [""])[0], udry.get("train_clips") or [], bdry.get("train_clips") or []),
            list_sha256=hashlib.sha256(raw).hexdigest(), b_dry_sha256=sha_file(a.b_dry) if a.b_dry else None)
    union = spec["set"] in ("U", "R", "X")
    c_merge_ok, union_md5, r_ok = False, None, False
    if union:
        if a.merge_record:
            mb, union_md5 = c_merge_problems(a.merge_record)
            put("C-MERGE", mb, union_md5=union_md5, merge_record_sha256=sha_file(a.merge_record))
            c_merge_ok = not mb
        else:
            put("C-MERGE", ["no --merge-record: C-MERGE not run (pod-side)"])
        if spec["set"] == "R":
            rp = []
            if not (a.r_release and a.union_release and a.tenk_v9 and os.path.isfile(a.r_release)):
                rp.append("R arm: --r-release / --union-release / --tenk-v9 are needed to verify the derangement")
            else:
                rp = ["derangement: " + x for x in M.verify_derange(a.union_release, a.r_release, a.tenk_v9)]
            if rp:
                checks["C-MERGE"]["problems"] += rp
                checks["C-MERGE"]["pass"] = False
            r_ok = not rp and c_merge_ok
    r_md5 = md5_file(a.r_release) if spec["set"] == "R" and a.r_release and os.path.isfile(a.r_release) else None
    acc = accepted_md5_set(c_merge_ok, union_md5, r_md5 if r_ok else None)
    put("C-MD5", md5_problems(arm, toks, acc), accepted_roles=sorted(acc.values()), union_md5=union_md5)
    if dry is None:
        for c in ("C-STEPS", "C-NCLIPS", "C-CHUNK", "C-TRAIN-SHA", "C-DISJ", "C-HOLD"):
            put(c, ["no --dry record: the dry build_data has not run (pod-side)"])
    else:
        ue_rec = json.load(open(a.ue_dry, encoding="utf-8")) if getattr(a, "ue_dry", "") else None
        put("C-STEPS", steps_problems(arm, toks, dry, ue, stage, ue_rec), ue_dry_sha256=sha_file(a.ue_dry) if getattr(a, "ue_dry", "") else None)
        put("C-NCLIPS", nclips_problems(arm, dry))
        put("C-CHUNK", chunk_problems(dry))
        put("C-TRAIN-SHA", train_sha_problems(arm, dry), train_sha256=dry.get("train_sha256"))
        tr = dry.get("train_clips") or []
        if a.eval_ids and a.holdout_manifest:
            ids = M.holdout_ids(a.holdout_manifest, *a.holdout)
            dig = []
            for p in a.digest_json or []:
                dig += [M.sha12(x) if len(x) > 12 else x for x in load_id_list(p)]
            put("C-DISJ", disjoint_problems(tr, load_id_list(a.eval_ids), dig))
            hp = holdout_problems(tr, ids)
            if list(a.holdout) == [M.HOLD_LO, M.HOLD_HI] and M.holdout_digest(ids) != M.EXCLUDED_SHA256:
                hp.append("the reproduced holdout digest != the M2b summary's excluded_sha256 (wrong manifest)")
            put("C-HOLD", hp)
        else:
            put("C-DISJ", ["no --eval-ids / --holdout-manifest (pod-side)"])
            put("C-HOLD", ["no --holdout-manifest (pod-side)"])
    if union:
        if a.union_release and a.tenk_v9 and os.path.isfile(a.union_release):
            rel = a.r_release if spec["set"] == "R" and a.r_release else a.union_release
            put("C-MASK", mask_problems_release(rel, a.tenk_v9))
        else:
            put("C-MASK", ["no --union-release / --tenk-v9"])
        if a.corpus_join and a.union_join and os.path.isfile(a.corpus_join) and os.path.isfile(a.union_join):
            if not os.path.basename(a.corpus_join) or md5_file(a.corpus_join)[:8] != CORPUS_JOIN_MD5_PREFIX:
                put("C-JOIN-EQ", [f"the corpus join md5 {md5_file(a.corpus_join)} does not start with {CORPUS_JOIN_MD5_PREFIX}"])
            else:
                put("C-JOIN-EQ", join_eq_problems(dict(np.load(a.union_join, allow_pickle=True)), dict(np.load(a.corpus_join, allow_pickle=True)),
                                                  skip=M.holdout_ids(a.holdout_manifest, *a.holdout) if a.holdout_manifest else ()))
        else:
            put("C-JOIN-EQ", ["no --corpus-join / --union-join (pod-side: the union join is written by the dry build)"])
    # the trainer-side checks: DECIDED here from the evidence they produce
    hy = ev.get("hyg")
    put("G-HYG", hyg_problems(hy["arm"], hy["base"]) if hy else ["no hyg evidence (pod-side)"])
    kinds = ("corpus",) if spec["set"] == "B" else ("corpus", "tenk", "mixed")
    if arm in MIX_ARMS:
        put("G-LIVE", reach_um_problems(ev["reach"]) if ev.get("reach") else ["no reach-table evidence (pod-side real-data smoke)"])
    else:
        put("G-LIVE", reach_problems(ev["reach"], False, kinds) if ev.get("reach") else ["no reach-table evidence (pod-side real-data smoke)"])
    if stage == "B":
        bank_dir = (parse_argv(toks).get("--dagger-bank") or [""])[0]
        init = (parse_argv(toks).get("--init-ckpt") or [""])[0]
        if kind != "B0":
            put("C-BANK", bank_problems(bank_dir, init, dry) + t6_ticks_problems(bank_dir, kind), n_shards=BANK_SHARDS)
        sc = json.load(open(a.selfcheck, encoding="utf-8")) if getattr(a, "selfcheck", "") and os.path.isfile(a.selfcheck) else None
        no_sc = ["no --selfcheck: the trainer's --selfcheck-only record of THIS stage-B argv (real bank, real init checkpoint)"]
        if kind == "B0":
            put("G-DAGGER-B0", b0_selfcheck_problems(sc, toks) if sc else no_sc, selfcheck_sha256=sha_file(a.selfcheck) if sc else None)
        else:
            put("G-DAGGER", (dagger_problems(sc, toks) + (rh_levers_problems(sc, "RH", rtok) if kind in RH_LIKE else [])) if sc else no_sc,
                selfcheck_sha256=sha_file(a.selfcheck) if sc else None)
        if kind == "T7":
            put("C-T7-PINS", t7_pins_problems(toks, pair, a.root, sc, arm) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root,
                cache_sha256=sha_file((parse_argv(toks).get(RK_CACHE_FLAG) or [""])[0]) if os.path.isfile((parse_argv(toks).get(RK_CACHE_FLAG) or [""])[0]) else None)
        if kind == "T8":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), T8_C5_FILE) if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            put("C-T8-PINS", t8_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root,
                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)
        if kind == "T9":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), T9_C5_FILE) if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            put("C-T9-PINS", t9_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T8 pair)"], tree_root=a.root,
                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)
        if kind == "L2B":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), "c5_t9.json") if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            put("C-L2B-PINS", l2b_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root)
        if kind == "BHD":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BHD_C5_FILE) if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            put("C-BHD-PINS", bhd_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,
                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)
        if kind == "BS":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BS_C5_FILE) if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            _asp = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BS_ASUP_FILE) if getattr(a, "selfcheck", "") else ""
            _as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None
            put("C-BS-PINS", bs_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, _as) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,
                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None, asup_record_sha256=sha_file(_asp) if _as is not None else None)
        if kind == "BSM":
            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BSM_C5_FILE) if getattr(a, "selfcheck", "") else ""
            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None
            _asp = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BSM_ASUP_FILE) if getattr(a, "selfcheck", "") else ""
            _as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None
            put("C-BSM-PINS", bsm_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, _as) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,
                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None, asup_record_sha256=sha_file(_asp) if _as is not None else None)
        if kind in RH_LIKE:
            put("C-RH-BANKGEN", rh_bank_generator_problems(bank_dir, (parse_argv(toks).get("--dagger-bank-sha256") or [""])[0], rtok or "", RH_KAPPA), readout_token=rtok, kappa=RH_KAPPA)
    ck = ev.get("clock")
    if not union:
        put("G-CLOCK", [], note="B set: no new label clock (the inherited corpus clock)")
    else:
        put("G-CLOCK", clock_problems(ck["tenk"], ck["corpus"]) if ck else ["no clock evidence (pod-side)"])
    for g in ("G-EVAL", "G-CKPT", "G-SUITE"):
        r = ev.get(g)
        put(g, [] if r and r.get("pass") is True else [f"no passing {g} record (pod-side)"], record_sha256=hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() if r else None)
    if "c_init" in ev:
        checks["C-INIT"] = {"pass": True, "report": ev["c_init"]}
    extra = {"--union-release": a.union_release, "tenk_v9": a.tenk_v9, "r_release": a.r_release, "merge_record": a.merge_record, "dry_record": a.dry, "evidence": a.evidence,
             "selfcheck": getattr(a, "selfcheck", ""), "tacsrc_list": getattr(a, "tacsrc_list", ""), "ue_argv": getattr(a, "ue_argv", ""), "b_dry": getattr(a, "b_dry", ""),
             "template": getattr(a, "template", ""), "pair_argv": getattr(a, "pair_argv", ""), "pair_check": getattr(a, "pair_check", "")}
    b, bad = binding(arm, stage, toks, a.root, a.commit, {k: v for k, v in extra.items() if v})
    fails = [f"check {c} did not pass: {json.dumps(checks.get(c))[:500]}" for c in required_checks(arm, stage) if not checks.get(c, {}).get("pass")]
    os.makedirs(a.gate_dir, exist_ok=True)
    json.dump(checks, open(os.path.join(a.gate_dir, "checks.json"), "w", encoding="utf-8"), indent=1)
    if bad or fails:
        return ["binding: " + x for x in bad] + fails
    write_token(os.path.join(a.gate_dir, GATE_TOKEN_FILE), b, checks, arm)
    return []


def run_arm(a) -> int:
    """The runner: REFUSE (rc 2) unless the token binds exactly the argv on disk, the commit, every data file and the tree; then start the trainer under the same argv."""
    import subprocess
    toks = json.load(open(a.argv, encoding="utf-8"))
    toks = toks["argv"] if isinstance(toks, dict) else toks
    g = lambda k: getattr(a, k, "") or ""
    extra = {"--union-release": g("union_release"), "tenk_v9": g("tenk_v9"), "r_release": g("r_release"), "merge_record": g("merge_record"), "dry_record": g("dry"), "evidence": g("evidence"),
             "selfcheck": g("selfcheck"), "tacsrc_list": g("tacsrc_list"), "ue_argv": g("ue_argv"), "b_dry": g("b_dry"),
             "template": g("template"), "pair_argv": g("pair_argv"), "pair_check": g("pair_check")}                                               # gate patch 2026-11-17: the same extra files mint bound
    bad = token_problems(os.path.join(a.gate_dir, GATE_TOKEN_FILE), a.arm, a.stage, toks, a.root, a.commit, {k: v for k, v in extra.items() if v})
    if bad:
        print(f"REFUSED {a.arm}: " + "; ".join(bad))
        return 2
    if a.arm in RH_ARMS:                                                  # ROLLHIST: stage B only, and the declared token is the one the token records
        tk = json.load(open(os.path.join(a.gate_dir, GATE_TOKEN_FILE), encoding="utf-8"))
        rec = ((tk.get("checks") or {}).get("C-RH-PAIR") or {}).get("readout_token")
        if a.stage != "B":
            print(f"REFUSED {a.arm}: a stage-B arm")
            return 2
        if RH_ARMS[a.arm][0] in RH_LIKE and g("readout_token") != rec:
            print(f"REFUSED {a.arm}: --readout-token {g('readout_token')!r} is not the token's {rec!r}")
            return 2
    print(f"TOKEN-OK {a.arm}")
    env = dict(os.environ)
    env.update({"PYTHONPATH": os.path.join(a.root, "stack") + os.pathsep + a.root, "CUDA_VISIBLE_DEVICES": a.gpu, "HF_HUB_DISABLE_XET": "1"})
    return subprocess.run([a.py, os.path.join(a.root, TRAINER_REL)] + list(toks), cwd=a.root, env=env).returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("diff"); p.add_argument("--arm", required=True, choices=sorted(ARMS)); p.add_argument("--stage", default="A", choices=("A", "B"))
    p.add_argument("--argv", required=True); p.add_argument("--base-argv", required=True); p.add_argument("--ue-steps", type=int)
    p = sub.add_parser("dry"); p.add_argument("--argv", required=True); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    for nm in ("mint", "run"):
        p = sub.add_parser(nm)
        p.add_argument("--arm", required=True, choices=sorted(ARMS)); p.add_argument("--stage", default="A", choices=("A", "B"))
        p.add_argument("--argv", required=True); p.add_argument("--root", required=True); p.add_argument("--commit", required=True); p.add_argument("--gate-dir", required=True)
        p.add_argument("--py", default=sys.executable); p.add_argument("--gpu", default="0")
        if nm == "run":
            p.add_argument("--evidence", default=""); p.add_argument("--dry", default=""); p.add_argument("--merge-record", default=""); p.add_argument("--union-release", default="")
            p.add_argument("--tenk-v9", default=""); p.add_argument("--r-release", default=""); p.add_argument("--selfcheck", default="")
            p.add_argument("--tacsrc-list", default=""); p.add_argument("--ue-argv", default=""); p.add_argument("--b-dry", default="")
            p.add_argument("--template", default=""); p.add_argument("--pair-argv", default=""); p.add_argument("--pair-check", default=""); p.add_argument("--readout-token", default="")
        if nm == "mint":
            p.add_argument("--base-argv", required=True); p.add_argument("--evidence", default=""); p.add_argument("--dry", default="")
            p.add_argument("--merge-record", default=""); p.add_argument("--union-release", default=""); p.add_argument("--tenk-v9", default=""); p.add_argument("--r-release", default="")
            p.add_argument("--corpus-join", default=""); p.add_argument("--union-join", default=""); p.add_argument("--eval-ids", default=""); p.add_argument("--digest-json", nargs="*")
            p.add_argument("--ue-dry", default=""); p.add_argument("--selfcheck", default=""); p.add_argument("--tacsrc-list", default=""); p.add_argument("--ue-argv", default=""); p.add_argument("--b-dry", default=""); p.add_argument("--template", default=""); p.add_argument("--pair-argv", default="")
            p.add_argument("--pair-check", default=""); p.add_argument("--readout-token", default=""); p.add_argument("--holdout-manifest", default=""); p.add_argument("--holdout", type=lambda s: tuple(int(x) for x in s.split(":")), default=(M.HOLD_LO, M.HOLD_HI))
    a = ap.parse_args(argv)
    if a.cmd == "diff":
        ld = lambda p: (lambda o: o["argv"] if isinstance(o, dict) else o)(json.load(open(p, encoding="utf-8")))
        bad = argv_diff_problems(ld(a.base_argv), ld(a.argv), a.arm, a.stage, a.ue_steps)
        print("PASS" if not bad else "REFUSED: " + "; ".join(bad))
        return 0 if not bad else 1
    if a.cmd == "dry":
        toks = json.load(open(a.argv, encoding="utf-8"))
        toks = toks["argv"] if isinstance(toks, dict) else toks
        rec = dry_build(toks, a.root)
        json.dump(rec, open(a.out, "w", encoding="utf-8"))
        print(json.dumps({k: v for k, v in rec.items() if k != "train_clips"}))
        return 0
    if a.cmd == "mint":
        bad = mint(a)
        print("TOKEN-WRITTEN " + a.arm if not bad else "REFUSED: " + "; ".join(bad))
        return 0 if not bad else 1
    return run_arm(a)


if __name__ == "__main__":
    sys.exit(main())
