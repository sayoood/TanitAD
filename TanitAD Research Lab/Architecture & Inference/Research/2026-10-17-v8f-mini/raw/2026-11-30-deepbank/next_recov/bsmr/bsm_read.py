"""bsm_read.py -- PREREG_L2_BSM.md (H-ST-BSM-1: B-s with a supervision mask = BS's argv + `--along-sup-code own`, vs the control T9r = the B-hd read's re-rolled T9, REUSED), implemented as written.  CPU only.
Port of next_recov/bs4r/bs4_read.py (the B-s at W 4.0 read), itself a port of bsr/bs_read.py; the base design is PREREG_L2_BS.md with PREREG_L2_BS_AM1.md, word for word except the changes listed in PREREG_L2_BSM.
usage: python -I bsm_read.py [--c1-only] [--bs-check-only] [--runs DIR]      (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_M = mean_w (along_excess_w(BSM) - along_excess_w(T9r)), aged P30, readout K, own-pose cells (statepart2.decompose over knots 10-29: REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled;
episode-cluster bootstrap over the episodes (clip_index; 141), B 2000, rng seed 0, 95 % percentile (statepart.boot_mean).  Floor F = 0.248 m, bar 1.0 m.  FRESH CLAUSE D_MF = the same on the fresh part `fa` (the arm's own fresh along error);
the fresh drive is NON-INFERIOR when D_MF's interval upper end is below +F.  Names, evaluated in the prereg's order: M-CLEARS / M-TRADES / M-NO-EFFECT / M-RAISES / UNRESOLVED (BLOCKED first: a failed control).
SECONDARY 1 (the mask's own effect, BSM - BS, the BS files of next_recov/bsr read in place and only when mm_bs/bs_block_manifest.py check printed EQUAL): D_MA on the aged part `ra`, D_MAF on the fresh part `fa`;
MASK-HELPS / MASK-TRADES / MASK-NONE / MASK-HURTS / UNRESOLVED.  SECONDARY 2 (the head): g_head per seed = the OWN condition's g of codecarry/codecarry.py + codecarry_read.py on the BSM aged argv (bsm_codecarry.py runs them
read-only against those two files, RESULT_CODECARRY_BSM.json); HEAD-READS (>= 0.10 both seeds) / HEAD-FLAT (< 0.06 both) / HEAD-PARTIAL, Pearson and skill beside.
CONTROLS: P0 the sha256 of PREREG_L2_BSM.md AND of the two base files (PREREG_L2_BS.md, PREREG_L2_BS_AM1.md) equals each frozen value and its own .sha256 file; C1 control identity = next_recov/bs/t9r_manifest.py check (rc 0, subprocess) AND
BS's block EQUAL (mm_bs/bs_block_manifest.py check) AND D_T9r against T6's banked dumps (this file's own code path) equals next_recov/bhd/C1_T9R.json's per-seed D and D_T9r to 4 decimals; C2 each BSM arm's selfcheck along_head_probe
(recomputed), the along_sup probe record asup_bs.json (recomputed, bound to the selfcheck by sha256) AND the selfcheck's `along_sup_code_probe` (read tolerantly, FAIL when absent or not passing); C3 along_head.2.weight non-zero, every
along_head.* parameter with optimiser state, strict load into read_tree_l2b, PLUS train_log.jsonl `along_sup` finite on every line with `along_sup_n` > 0 AND `along_sup_tf` > 0 on at least 50 of the 60 lines, and summary.json
levers.along_sup == {w_along_sup 1.0, along_sup_windows swap, along_sup_code own}; C4 the BSM window keys equal T9r's and T6's; C5 the BSM rollout argv equals T9r's (read from the argv.txt files on disk) except checkpoint, tag and paths.
Any failed control = BLOCKED (rc 2).  C6 (the launch gate) is a training-side control: its token is read by the MM, not by this read.
BLIND READS (conditional): only when the primary reads M-CLEARS (camera-frozen `--scene frozen`, band-off `--limit off`; both arms BSM and T9r; S_X = 1 - D^X / D_M with its interval from the same resamples); otherwise "not run".
BESIDE (never decisive): four families BSM - T9r and BSM - BS, aged and fresh (bsm_engine.py), STRATEGIC in full, the fresh guard on both pairs, beta on dv * t_k, BSM - T6 / BSM - BHD / BSM - BS4 (the BS4 files of next_recov/bs4r read in place) on the
along excess, RW - BSM on the aged part (the RGW files of next_recov/ridgehead_w read in place), T9r seed spread, the trunk cost BSM vs BHD, the head fit on training rows (headfit.py, own-code rows and teacher-forced rows apart), `along_sup_n` and
`along_sup_tf` per arm, the r_K ratio and the sign of mean dv_hat (dvhat replay).
Evidence class of every number written here: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = (os.environ.get("BSM_NR") or os.path.dirname(HERE)).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
for _p in (NR + "/statepart", NR + "/statepart2", NR + "/statepart4", HERE):  # HERE: python -I drops the script dir (bsm_roll at main)
    if _p not in sys.path:
        sys.path.insert(0, _p)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
DIAG = HERE + "/diag"
BHD_DIR = NR + "/bhd"                                # the B-hd read, read in place (T9r control, BHD beside); never written
BHD_T1, BHD_REPLAY = BHD_DIR + "/out/t1", BHD_DIR + "/replay"
RUNS = "C:/Users/Admin/lever3/runs"
READ_TREE = DB + "/read_tree_l2b"
BANKED_T1 = DB + "/read/out/t1"
PREREG_FILE = NR + "/l2/PREREG_L2_BSM.md"
PREREG_SHA_FILE = NR + "/l2/PREREG_L2_BSM.sha256"
PREREG_BASE_FILE = NR + "/l2/PREREG_L2_BS.md"                       # the base design (sha256 da9f8c0d...), word for word except the changes of PREREG_L2_BSM
PREREG_BASE_SHA_FILE = NR + "/l2/PREREG_L2_BS.sha256"
PREREG_AM1_FILE = NR + "/l2/PREREG_L2_BS_AM1.md"                 # the frozen amendment (tree_bs manifest b9ea2046...; nothing else changes)
PREREG_AM1_SHA_FILE = NR + "/l2/PREREG_L2_BS_AM1.sha256"
PREREG = {PREREG_FILE: "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f", PREREG_BASE_FILE: "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b",
          PREREG_AM1_FILE: "22fa0c27409e37c2e516d00d2dc70104bff7b9363a805af775ecaf40bcfc938d"}
PREREG_SHA_FILES = {PREREG_FILE: PREREG_SHA_FILE, PREREG_BASE_FILE: PREREG_BASE_SHA_FILE, PREREG_AM1_FILE: PREREG_AM1_SHA_FILE}
TREE_BS_MANIFEST = "b9ea204628c3ad5717d477239295115efafc8c1cecb9c52138400e7aae72f525"   # PREREG_L2_BS_AM1
C1_REF_FILE = BHD_DIR + "/C1_T9R.json"               # the B-hd read's C1: the per-seed D_T9r and D_T9r this read must reproduce to 4 decimals
MANIFEST_SCRIPT = NR + "/bs/t9r_manifest.py"
C1_PRE_PER_SEED, C1_PRE_D = [-0.5472, -0.5363], -0.5418       # the prereg's quoted values
C1_TOL = 5e-5                                       # |diff| < 5e-5 = equal to 4 decimals
BAR = 1.0
F_CARD = 0.248
B_BOOT = 2000
DT = 0.2
KB = list(range(10, 30))
N_AGED = 2542
N_WIN_SEED = 1271
SPEAKS, SILENT = 0.25, 0.05                           # the r_K ratio of the dv_hat replay (beside here; it named the head in the BS4 read)
HEAD_READS, HEAD_FLAT = 0.10, 0.06                   # SECONDARY 2: g_head >= 0.10 on both seeds / < 0.06 on both seeds
MASK_F = F_CARD                                      # SECONDARY 1 reads against the same floor
N_LOG_LINES, MIN_TF_LINES = 60, 50                   # C3: `along_sup_tf` > 0 on at least 50 of the 60 log lines
BSM_W, BSM_K, BSM_CODE = 1.0, "swap", "own"            # the arms' along_sup lever: BS's W 1.0 and swap windows, plus `--along-sup-code own` (PREREG_L2_BSM)
CODE_PROBE_KEYS = ("along_sup_code_probe", "along_sup_code")   # the selfcheck key of the new probe (its name "will be" the first; read tolerantly)
ASUP_FILE, ASUP_SCHEMA, ASUP_LABEL_TOL = "asup_bs.json", "bs-asup-v1", 1e-5
ASUP_LABEL_SOURCE = "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch"
BLIND_KINDS = ("BSMcam", "BSMoff", "T9rcam", "T9roff")
L2B_ROOT, L2B_REPLAY = NR + "/l2b/out/t1", NR + "/l2b/replay"
for _kd in ("T9r", "BHD"):                           # the control and the B-hd arm: read in place from the bhd folder
    SP.DUMP_ROOT[_kd] = BHD_T1
    SP.REC[_kd] = [f"{BHD_REPLAY}/REC_{_kd}_s{k}.npz" for k in (0, 1)]
for _kd in ("BSM",) + BLIND_KINDS:                    # the B-s arm and the blind re-rolls (both arms): this folder
    SP.DUMP_ROOT[_kd] = OUT_T1
    SP.REC[_kd] = [f"{REPLAY}/REC_{_kd}_s{k}.npz" for k in (0, 1)]
BS_DIR = NR + "/bsr"                                  # the B-s read (W 1.0), read in place: the beside pair BSM - BS and the port check; never written
BS_T1, BS_REPLAY = BS_DIR + "/out/t1", BS_DIR + "/replay"
SP.DUMP_ROOT["BS"] = BS_T1
SP.REC["BS"] = [f"{BS_REPLAY}/REC_BS_s{k}.npz" for k in (0, 1)]
BS_MANIFEST_SCRIPT = DB + "/mm_bs/bs_block_manifest.py"           # `check` prints EQUAL when the B-s rollout files are the frozen ones (l2/BS_BLOCK_MANIFEST.json)
BS_CHECK_FILE = HERE + "/BS_BLOCK_CHECK.json"
SP.DUMP_ROOT["L2B"] = L2B_ROOT                       # the banked L2B read (beta beside)
SP.REC["L2B"] = [f"{L2B_REPLAY}/REC_L2B_s{k}.npz" for k in (0, 1)]
BS4_DIR = NR + "/bs4r"                                # the B-s at W 4.0 read, read in place (beside BSM - BS4 on the excess); never written
SP.DUMP_ROOT["BS4"] = BS4_DIR + "/out/t1"
SP.REC["BS4"] = [f"{BS4_DIR}/replay/REC_BS4_s{k}.npz" for k in (0, 1)]
RW_DIR = NR + "/ridgehead_w"                          # the ridge readout RW (zero-training proxy), read in place (beside RW - BSM on the aged part); never written
SP.DUMP_ROOT["RGW"] = RW_DIR + "/out/t1"
SP.REC["RGW"] = [f"{RW_DIR}/out/replay/REC_RW_s{k}.npz" for k in (0, 1)]
CODECARRY_DIR = NR + "/codecarry"                     # codecarry.py / codecarry_read.py, REUSED read-only by bsm_codecarry.py
CODECARRY_RESULT = HERE + "/RESULT_CODECARRY_BSM.json"
ARM_KIND, CTL_KIND = "BSM", "T9r"                  # the primary's two sides: BSM - T9r (the reused control), never T6
FRESH_PAIR = "fresh:BSM_minus_T9r"
FRESH_PAIR_BS = "fresh:BSM_minus_BS"
NOT_RUN_BLIND = "not run (primary is not M-CLEARS)"
STATED_GUESS = ("`along_sup_n` about 20 % below BS's. g_head 0.05 to 0.15 (HEAD-PARTIAL most likely). D_MA -0.8 to -0.2 m (MASK-HELPS or UNRESOLVED). D_M -1.2 to -0.5 m, so M-NO-EFFECT or UNRESOLVED is the most likely primary name; "
                "M-CLEARS is possible but less likely than not (HYPOTHESIS, PREREG_L2_BSM)")
MEANING_TABLE = [
    {"primary": "M-CLEARS", "secondary": "any", "next": "the lever is found: blind reads and the fresh guard first; then a third seed and a same-flag replicate arm (PI go) before any adoption"},
    {"primary": "M-TRADES", "secondary": "any", "next": "the aged gain costs the fresh drive: no adoption; next arm BSM with `--along-sup-windows all` (own-code unswapped rows taught toward 0; no new code), PI go"},
    {"primary": "M-NO-EFFECT or UNRESOLVED", "secondary": "MASK-HELPS and HEAD-READS or HEAD-PARTIAL", "next": "the mask is a real lever but short of the bar: keep it on; next, option 2 (an input that carries the gap) WITH the mask, design and prereg first (PI go on the design)"},
    {"primary": "M-NO-EFFECT or UNRESOLVED", "secondary": "MASK-NONE, MASK-HURTS, or HEAD-FLAT", "next": "teacher-forced rows were not what kept the head flat: mask off; option 2 first (design first)"},
    {"primary": "M-RAISES", "secondary": "any", "next": "report with the fresh guard; mask off; option 2 first"},
    {"primary": "BLOCKED", "secondary": "-", "next": "fix the failed control and re-read; no new training"}]
MEANING_FOOTNOTES = ["MASK-TRADES or UNRESOLVED on secondary 1 is reported as written and routes like MASK-NONE for the next arm, with the numbers on the card.",
                     "A fresh-guard cell separated worse bars any proposal to adopt BSM until it is explained."]
FRESH_BAR_NOTE = "a fresh-guard cell separated worse is reported beside any name and bars a proposal to adopt BSM until it is explained (PREREG_L2_BSM)"


def meaning_of(name, mask=None, head=None):
    """the committed next step for (primary name, secondary 1 name, secondary 2 name), the prereg's table verbatim.  M-CLEARS / M-TRADES / M-RAISES / BLOCKED read one row whatever the secondaries say.  M-NO-EFFECT or UNRESOLVED:
    MASK-HELPS with HEAD-READS or HEAD-PARTIAL reads row 3, MASK-NONE / MASK-HURTS / HEAD-FLAT row 4; MASK-TRADES or UNRESOLVED on secondary 1 routes like MASK-NONE (the table's footnote); an unread secondary lists both rows."""
    T = {r["primary"] + "|" + r["secondary"]: r["next"] for r in MEANING_TABLE}
    row3 = T["M-NO-EFFECT or UNRESOLVED|MASK-HELPS and HEAD-READS or HEAD-PARTIAL"]
    row4 = T["M-NO-EFFECT or UNRESOLVED|MASK-NONE, MASK-HURTS, or HEAD-FLAT"]
    if name == "M-CLEARS":
        return [T["M-CLEARS|any"]]
    if name == "M-TRADES":
        return [T["M-TRADES|any"]]
    if name == "M-RAISES":
        return [T["M-RAISES|any"]]
    if name == "BLOCKED":
        return [T["BLOCKED|-"]]
    if name in ("M-NO-EFFECT", "UNRESOLVED"):
        if mask in ("MASK-NONE", "MASK-HURTS", "MASK-TRADES", "UNRESOLVED") or head == "HEAD-FLAT":
            return [row4]
        if mask == "MASK-HELPS" and head in ("HEAD-READS", "HEAD-PARTIAL"):
            return [row3]
        return [row3, row4]
    return []


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ blocks, primary
def seed_block_x(aged_kind, fresh_kind, k):
    """statepart2.seed_block2 with the aged run and the fresh run of different kinds (a blind read pairs the blind aged run with the arm's primary fresh run, and takes the own-pose reference from the blind run's record).
    For aged_kind == fresh_kind it is statepart2.seed_block2 exactly (a test compares them on T6's real data)."""
    A, F = SP.load_run(aged_kind, "aged", k), SP.load_run(fresh_kind, "fresh", k)
    z = np.load(SP.REC[aged_kind][k], allow_pickle=True)
    ka, kf = SP.keyed(A), SP.keyed(F)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg, gt = z["own"][ri], z["logged"][ri], z["gt"][ri]
    ref = SP.ref_track(SP.targets(own, lg), A["g"])
    fi = np.array([kf.get(key, -1) for key in ka], dtype=np.int64)
    pair = fi >= 0
    fic = np.clip(fi, 0, None)
    ra, rc, va, c1a, _, _ = S2.decompose(A["cl"], ref)
    fa_all, fc_all, vf, c1f, _, _ = S2.decompose(F["cl"], F["g"])
    ade_fresh = np.where(pair, SP.ade(F["cl"], F["g"])[fic], np.nan)
    rel = SP.ade(A["cl"], ref)
    return {"ra": ra, "rc": rc, "fa": np.where(pair, fa_all[fic], np.nan), "fc": np.where(pair, fc_all[fic], np.nan),
            "valid": va & np.where(pair, vf[fic], False), "pair": pair, "S_eucl": np.where(pair, rel - ade_fresh, np.nan),
            "dv": own[:, SP.P, 3] - lg[:, SP.P, 3], "dv_rec": z["dv"][ri], "group": np.asarray(A["clip_index"]), "c1": max(c1a, c1f), "n_aged": len(ka)}


def blk(aged_kind, k, fresh_kind=None):
    b = seed_block_x(aged_kind, fresh_kind or aged_kind, k)
    A = SP.load_run(aged_kind, "aged", k)
    b["keys"] = list(SP.keyed(A))
    b["ex_a"], b["ex_c"] = b["ra"] - b["fa"], b["rc"] - b["fc"]
    return b


def paired(bx, by, fam):
    """per-seed paired window differences X - Y of the excess (fam 'ex_a' or 'ex_c'), over windows valid in both.  -> (d pooled, groups pooled, per-seed means, n per seed)"""
    ds, gs, per, ns = [], [], [], []
    for x, y in zip(bx, by):
        iy = {key: i for i, key in enumerate(y["keys"])}
        sel = [(i, iy[key]) for i, key in enumerate(x["keys"]) if key in iy and x["valid"][i] and y["valid"][iy[key]]]
        ix, jy = np.array([s[0] for s in sel], dtype=np.int64), np.array([s[1] for s in sel], dtype=np.int64)
        d = x[fam][ix] - y[fam][jy]
        assert (x["group"][ix] == y["group"][jy]).all()
        ds.append(d), gs.append(x["group"][ix]), per.append(float(d.mean())), ns.append(int(len(d)))
    return np.concatenate(ds), np.concatenate(gs), per, ns


def delta(bx, by, fam):
    d, g, per, ns = paired(bx, by, fam)
    return {"D": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed_D": per, "n_windows_per_seed": ns, "n_episodes": int(len(np.unique(g)))}




REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def controls_ok(ctl):
    """every required control present and passing (a missing control is not a pass)"""
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def fresh_non_inferior(DF, F=F_CARD):
    """the fresh clause of PREREG_L2_BSM: the fresh drive is NON-INFERIOR when D_MF's interval upper end is below +F (D_MF = BSM - T9r on the fresh part `fa`, same pairing and bootstrap)"""
    return bool(DF["ci95"][1] < F)


def name_of(D, ok, F=F_CARD, DF=None):
    """the prereg's table, in its order: BLOCKED (a control fails) / M-CLEARS / M-TRADES / M-NO-EFFECT / M-RAISES / UNRESOLVED.  M-CLEARS and M-TRADES share their first three conditions (upper CI < -1.0 m, D_M < -F, both per-seed D_M
    below 0) and differ in the fresh clause: a read that reaches them without DF (= D_MF) raises, a missing clause is never read as non-inferior."""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        if not (isinstance(DF, dict) and "ci95" in DF):
            raise ValueError("the fresh clause D_MF is missing: M-CLEARS and M-TRADES cannot be told apart")
        return "M-CLEARS" if fresh_non_inferior(DF, F) else "M-TRADES"
    if lo > -BAR and hi < BAR:
        return "M-NO-EFFECT"
    if lo > BAR:
        return "M-RAISES"
    return "UNRESOLVED"


def mask_name(DMA, DMAF, F=MASK_F):
    """SECONDARY 1 (BSM - BS: the mask's own effect), the prereg's table in its order.  DMA = the aged part (`ra`), DMAF = the fresh part (`fa`), both delta() dicts.
    MASK-HELPS: D_MA <= -F AND its interval below 0 AND both seeds' D_MA below 0 AND D_MAF's upper end below +F.  MASK-TRADES: the D_MA part of MASK-HELPS holds AND D_MAF's upper end is not below +F.
    MASK-NONE: the whole D_MA interval inside +/- F (strict).  MASK-HURTS: D_MA >= +F AND its interval above 0 AND both seeds' D_MA above 0.  UNRESOLVED otherwise."""
    if not (isinstance(DMA, dict) and isinstance(DMAF, dict) and "ci95" in DMA and "ci95" in DMAF):
        raise ValueError("secondary 1 needs both D_MA and D_MAF")
    lo, hi = DMA["ci95"]
    if DMA["D"] <= -F and hi < 0 and all(x < 0 for x in DMA["per_seed_D"]):
        return "MASK-HELPS" if DMAF["ci95"][1] < F else "MASK-TRADES"
    if lo > -F and hi < F:
        return "MASK-NONE"
    if DMA["D"] >= F and lo > 0 and all(x > 0 for x in DMA["per_seed_D"]):
        return "MASK-HURTS"
    return "UNRESOLVED"


def head_g_name(g):
    """SECONDARY 2: g = [g_head_s0, g_head_s1] (the OWN condition's slope of dv_hat on -dv): HEAD-READS g >= 0.10 on both seeds, HEAD-FLAT g < 0.06 on both, else HEAD-PARTIAL; anything unreadable is NOT-READ"""
    if len(g) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in g):
        return "NOT-READ"
    if all(x >= HEAD_READS for x in g):
        return "HEAD-READS"
    if all(x < HEAD_FLAT for x in g):
        return "HEAD-FLAT"
    return "HEAD-PARTIAL"


def head_name(r):
    """the r_K ratio's table (BESIDE in the BSM read; it was the BS4 secondary): r = [r_s0, r_s1] (median |dv_hat| / median |dv|); HEAD-SPEAKS r >= 0.25 on both seeds, HEAD-SILENT r < 0.05 on both, else HEAD-PARTIAL"""
    if len(r) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in r):
        return "NOT-READ"
    if all(x >= SPEAKS for x in r):
        return "HEAD-SPEAKS"
    if all(x < SILENT for x in r):
        return "HEAD-SILENT"
    return "HEAD-PARTIAL"


def manifest_check(script=None, runner=None):
    """C1 part 1: next_recov/bs/t9r_manifest.py check as a SUBPROCESS (rc 0 = the T9r block sha256 is EQUAL to the frozen one).  runner(cmd) -> (rc, stdout) is a test seam.  A refused / crashed run is a failure, never a pass."""
    script = script or MANIFEST_SCRIPT
    cmd = [PY, "-I", script, "check"]
    try:
        if runner is not None:
            rc, out = runner(cmd)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            rc, out = r.returncode, r.stdout
    except Exception as e:  # noqa: BLE001
        return {"pass": False, "rc": None, "problem": repr(e)[:300]}
    return {"pass": bool(rc == 0), "rc": rc, "stdout_tail": str(out).strip()[-400:], "cmd": cmd}


def c1_eval(D, ref, man, tol=C1_TOL, prereg_ps=None, prereg_D=C1_PRE_D, bs=None):
    """C1 = control identity: (a) the manifest check passed (rc 0), (b) D_T9r (this code path, T9r vs T6's banked dumps) equals the B-hd read's C1_T9R.json D_T9r per-seed values AND pooled D to 4 decimals (|diff| < tol on EACH
    seed and on the pooled D), (c) that reference file itself passed and equals the prereg's quoted -0.5472 / -0.5363 / -0.5418 to 4 decimals.  Pure."""
    prereg_ps = list(C1_PRE_PER_SEED if prereg_ps is None else prereg_ps)
    rd = (ref or {}).get("D_T9r") or {}
    ref_ps, ref_D = list(rd.get("per_seed_D") or []), rd.get("D")
    diffs = [float(a - b) for a, b in zip(D["per_seed_D"], ref_ps)]
    d_pool = float(D["D"] - ref_D) if isinstance(ref_D, (int, float)) else float("nan")
    pre_ok = bool(len(ref_ps) == len(prereg_ps) == 2 and all(abs(round(a, 4) - b) < 1e-9 for a, b in zip(ref_ps, prereg_ps)) and isinstance(ref_D, (int, float)) and abs(round(ref_D, 4) - prereg_D) < 1e-9)
    ref_pass = bool((ref or {}).get("pass") is True)
    reproduced = bool(len(diffs) == 2 and len(ref_ps) == 2 and all(abs(x) < tol for x in diffs) and abs(d_pool) < tol)
    man_ok = bool((man or {}).get("pass") is True)
    bs_ok = bool((bs or {}).get("equal") is True)                                  # PREREG_L2_BSM C1: BS's block is EQUAL to l2/BS_BLOCK_MANIFEST.json as well
    return {"pass": bool(man_ok and bs_ok and reproduced and pre_ok and ref_pass), "manifest": man, "manifest_equal": man_ok, "bs_block": bs, "bs_block_equal": bs_ok, "reproduced_to_4dp": reproduced, "tol_m": tol, "per_seed_diff_m": diffs, "pooled_D_diff_m": d_pool,
            "ref_per_seed_D_T9r": ref_ps, "ref_D_T9r": ref_D, "prereg_per_seed_D_T9r": prereg_ps, "prereg_D_T9r": prereg_D, "ref_numbers_equal_prereg_to_4dp": pre_ok, "ref_file_pass": ref_pass, "D_T9r": D}


def primary(arm_kind=None, ctl_kind=None, blk_fn=None):
    """the primary: D_S = mean_w (excess(arm) - excess(control)), blocks of both seeds.  -> (D, arm blocks, control blocks)"""
    arm_kind, ctl_kind, blk_fn = arm_kind or ARM_KIND, ctl_kind or CTL_KIND, blk_fn or blk
    bA, bC = [blk_fn(arm_kind, k) for k in (0, 1)], [blk_fn(ctl_kind, k) for k in (0, 1)]
    return delta(bA, bC, "ex_a"), bA, bC


def c1_t9r(tol=C1_TOL, ref_file=None, kind="T9r", ctl_kind="T6", blk_fn=None, man=None, bs=None):
    """C1 on the real data: the read's own code path (blk, delta over the along excess, aged P30, seeds pooled, episode-cluster bootstrap) with T9r in the arm slot and T6's banked dumps as the control, against the B-hd read's C1_T9R.json;
    plus the manifest check (a subprocess unless `man` is given)"""
    ref = json.load(open(ref_file or C1_REF_FILE, encoding="utf-8"))
    D = primary(kind, ctl_kind, blk_fn)[0]
    return c1_eval(D, ref, man if man is not None else manifest_check(), tol, bs=bs if bs is not None else bs_block_check())


# ------------------------------------------------------------------ blind reads: S_X on the same resamples
def draws(k, B=B_BOOT, seed=0):
    """the episode-resample count matrix [B, k] of statepart.boot_mean (rng seed 0, k episodes drawn with replacement B times)"""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)


def boot_stats(d, g, eps, cnt):
    """the resampled window mean of d under the count matrix cnt over the episode universe eps (ratio of cluster sums, as statepart.boot_mean)"""
    idx = np.searchsorted(eps, g)
    assert (eps[idx] == g).all()
    n_c = np.bincount(idx, minlength=len(eps)).astype(np.float64)
    sx = np.bincount(idx, weights=d, minlength=len(eps))
    return (cnt @ sx) / (cnt @ n_c)


def s_stat(dB, gB, dX, gX, B=B_BOOT, seed=0, tiny=1e-9):
    """S_X = 1 - D_B^X / D_B (point estimate) with its interval from the SAME episode resamples: one draw matrix over the union of the episodes, resample b of D_B^X over resample b of D_B (paired by resample index).
    A resample whose D_B is within `tiny` of 0 gives no ratio: counted in n_unstable, left out of the percentile."""
    eps = np.unique(np.concatenate([gB, gX]))
    cnt = draws(len(eps), B, seed)
    mB, mX = boot_stats(dB, gB, eps, cnt), boot_stats(dX, gX, eps, cnt)
    ok = np.abs(mB) > tiny
    s = 1.0 - mX[ok] / mB[ok]
    pt = float("nan") if abs(dB.mean()) <= tiny else float(1.0 - dX.mean() / dB.mean())
    lo, hi = (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else (float("nan"), float("nan"))
    return {"S": pt, "ci95": [lo, hi], "n_resamples": int(B), "n_unstable": int((~ok).sum()), "n_episodes_union": int(len(eps)),
            "D_B_ci_same_draws": [float(np.percentile(mB, 2.5)), float(np.percentile(mB, 97.5))], "D_X_ci_same_draws": [float(np.percentile(mX, 2.5)), float(np.percentile(mX, 97.5))]}




def blind_read(mode, B=B_BOOT, runs_ok=True):
    """D_S^X for mode in ('cam', 'off'): BHD<mode> minus T9r<mode>, the primary's statistic under the mode.  An error (a missing dump or record, window keys that differ) is the read's status BLOCKED with the reason: never replaced, never a pass."""
    try:
        kl, kt = "BSM" + mode, "T9r" + mode
        bL = [blk(kl, k, fresh_kind="BSM") for k in (0, 1)]
        bT = [blk(kt, k, fresh_kind="T9r") for k in (0, 1)]
        D = delta(bL, bT, "ex_a")
        dX, gX, _, _ = paired(bL, bT, "ex_a")
        return {"status": "READ", "mode_flag": {"cam": "--scene frozen", "off": "--limit off"}[mode], "D": D, "_pooled": (dX, gX)}
    except Exception as e:  # noqa: BLE001
        return {"status": "BLOCKED", "why": repr(e)[:400], "note": "the blind read could not be made; it is reported as BLOCKED and not replaced (PREREG)"}


def wording(name, s_cam, s_off, d_off, F=F_CARD):
    """PREREG_L2_B AM1 wording rule for an M-CLEARS.  s_cam / s_off: {'S', 'ci95'} or None (blind read BLOCKED); d_off: the band-off read's D dict or None.  Any other name: no wording rule applies."""
    if name != "M-CLEARS":
        return ["no wording rule applies: the name is not M-CLEARS"]
    out = ["the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27); at evaluation the primary reads a causal band (--limit causal) and a dead-reckoned route (--nav deadreckon), so the gain is not carried at evaluation by the future-derived band or the future route (AM1)"]
    if s_cam is None:
        out.append("camera-frozen read BLOCKED: the gain is NOT reported as camera-carried")
    elif s_cam["ci95"][0] > 0.5:
        out.append(f"camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"NOT reported as camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} is not above 0.5")
    if s_off is None:
        out.append("band-off read BLOCKED: nothing is said about the band channel")
    elif s_off["ci95"][0] > 0.5:
        out.append(f"the gain needs the band channel (causal at evaluation): S_band lower CI {s_off['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"the gain is not stated to need the band channel: S_band lower CI {s_off['ci95'][0]:.3f} is not above 0.5")
    if d_off is not None:
        out.append(f"D_S^off (band zeroed) upper CI {d_off['ci95'][1]:.3f} m vs -F = {-F:.3f} m: " + ("a separated gain remains with the band zeroed" if d_off["ci95"][1] < -F else "no separated gain remains with the band zeroed") + " (information; the primary's own band is causal)")
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def c2_probe(sc):
    """C2 (a) on one selfcheck dict: along_head_probe numbers recomputed against the PREREG_L2_BHD / PREREG_L2_BSM bars (identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0);
    the record's own `pass` is reported beside and never used."""
    p = (sc or {}).get("along_head_probe") if isinstance(sc, dict) else None
    if not isinstance(p, dict):
        return {"pass": False, "problems": ["no along_head_probe in the selfcheck"]}
    bad = []
    for key in ("identity_max_abs", "bias_x_err", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad"):
        if not _num(p.get(key)):
            bad.append(f"{key} reads {p.get(key)!r}: not a finite number")
    if not bad:
        if not p["identity_max_abs"] == 0.0:
            bad.append(f"identity_max_abs {p['identity_max_abs']!r} != 0.0")
        if not p["bias_x_err"] <= 1e-4:
            bad.append(f"bias_x_err {p['bias_x_err']!r} > 1e-4")
        if not p["loss_grad_last_layer"] > 0:
            bad.append(f"loss_grad_last_layer {p['loss_grad_last_layer']!r} is not > 0")
        if not p["control_y_head_grad"] == 0.0:
            bad.append(f"control_y_head_grad {p['control_y_head_grad']!r} != 0.0")
        if not p["control_prior_grad"] == 0.0:
            bad.append(f"control_prior_grad {p['control_prior_grad']!r} != 0.0")
    return {"pass": not bad, "problems": bad, "numbers": {k: p.get(k) for k in ("identity_max_abs", "bias_x_err", "bias_x_at_6s", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad")},
            "record_own_pass_field_NOT_USED": p.get("pass"), "levers_along_head": ((sc.get("levers") or {}).get("along_head") if isinstance(sc.get("levers"), dict) else None)}


VERDICT_KEYS = ("pass", "passed", "ok")
#: the keys of the trainer's own record (tree_bsm/stack/scripts/v8f_mini_train.py, along_sup_code_probe's return); pinned against that source by a test
CODE_PROBE_REQUIRED = ("p_gt", "n_labelled", "n_own_rows", "n_label_rows", "max_abs_term_diff", "tol")
CODE_PROBE_P_GT, CODE_PROBE_TOL_MAX = 0.5, 1e-6


def code_probe_problems(sc):
    """C2 (c): the selfcheck's `along_sup_code_probe` (PREREG_L2_BSM C2: a teacher-forced forward of a COPY of the built model at p_gt 0.5; every labelled row reads exactly T's own code or exactly the label code; the mask is True
    exactly on the own rows and the unlabelled rows; at least one row of each kind; the masked term equals the hand-recomputed masked mean to 1e-6).  The key is looked up in CODE_PROBE_KEYS (top level or under `probes`); an ABSENT
    record FAILS.  The record is the trainer's own (CODE_PROBE_REQUIRED, no verdict key: a failed probe exits the selfcheck before selfcheck.json is written).  Every key must be present and its numbers are re-checked here:
    p_gt == 0.5, n_labelled / n_own_rows / n_label_rows >= 1, tol <= 1e-6, max_abs_term_diff <= tol.  A verdict key, if a record carries one, must be exactly True.  [] = pass."""
    if not isinstance(sc, dict):
        return ["selfcheck is not a record"]
    p = None
    for holder in (sc, sc.get("probes") if isinstance(sc.get("probes"), dict) else {}):
        for k in CODE_PROBE_KEYS:
            if isinstance(holder.get(k), dict):
                p = holder[k]
                break
        if p is not None:
            break
    if p is None:
        return [f"no along_sup_code probe in the selfcheck (looked for {', '.join(CODE_PROBE_KEYS)}): the mask has not been measured on the real argv for this arm"]
    missing = [k for k in CODE_PROBE_REQUIRED if k not in p]
    if missing:
        return [f"along_sup_code probe: keys {missing} missing (the trainer's record carries {list(CODE_PROBE_REQUIRED)})"]
    bad = []
    for k in VERDICT_KEYS:
        if k in p and p[k] is not True:
            bad.append(f"the along_sup_code probe's verdict {k} reads {p[k]!r}")
    for k in ("n_labelled", "n_own_rows", "n_label_rows"):
        if not (_num(p[k]) and p[k] >= 1):
            bad.append(f"along_sup_code probe: {k} reads {p[k]!r} (at least one row of each kind required)")
    if not (_num(p["p_gt"]) and p["p_gt"] == CODE_PROBE_P_GT):
        bad.append(f"along_sup_code probe: p_gt reads {p['p_gt']!r} (the prereg's probe runs at {CODE_PROBE_P_GT})")
    tol_ok = _num(p["tol"]) and 0.0 < p["tol"] <= CODE_PROBE_TOL_MAX
    if not tol_ok:
        bad.append(f"along_sup_code probe: tol reads {p['tol']!r} (at most {CODE_PROBE_TOL_MAX})")
    if not (_num(p["max_abs_term_diff"]) and p["max_abs_term_diff"] >= 0.0 and tol_ok and p["max_abs_term_diff"] <= p["tol"]):
        bad.append(f"along_sup_code probe: max_abs_term_diff reads {p['max_abs_term_diff']!r} against tol {p['tol']!r} (the masked term must equal the hand-recomputed masked mean)")
    return bad


def selfcheck_path(arm, runs=RUNS):
    for c in [f"{runs}/{arm}/selfcheck/selfcheck.json"] + sorted(glob.glob(f"{runs}/{arm}/gpu_smoke/**/selfcheck.json", recursive=True)) + [f"{runs}/{arm}/train/selfcheck.json"]:
        if os.path.isfile(c):
            return c
    return None


def asup_problems(rec, arm, sc_sha, w=BSM_W, k=BSM_K, tol=ASUP_LABEL_TOL):
    """C2 (b): the along_sup probe record (kit13/bs_sc.py -> asup_bs.json, next to the selfcheck), every bar RECOMPUTED here from the numbers (the record's own verdict is never read): schema, arm, bound to this selfcheck by sha256, mode real, (w, windows) = (1.0, swap);
    the term finite > 0 and logged; total moves by exactly w x term; n_ok_rows == n_swapped (swap); dv_tgt non-zero on swapped rows; the head's gradient from the term alone > 0 with 0 head params without gradient; the controls prior.*, head_o.2.*, the all-false mask
    term and head gradient EXACTLY 0.0; the real-bank label check n > 0, max abs diff <= 1e-5.  [] = pass."""
    if not isinstance(rec, dict):
        return [f"no along_sup probe record ({ASUP_FILE} next to the selfcheck): the term has not been measured on the real argv for this arm"]
    bad = []
    if rec.get("schema") != ASUP_SCHEMA:
        bad.append(f"asup schema reads {rec.get('schema')!r}, expected {ASUP_SCHEMA!r}")
    if rec.get("arm") != arm:
        bad.append(f"asup record names arm {rec.get('arm')!r}, not {arm!r}")
    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:
        bad.append(f"asup record's selfcheck_sha256 {str(rec.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    if rec.get("mode") != "real":
        bad.append(f"asup record mode {rec.get('mode')!r}, expected 'real'")
    if not (_num(rec.get("w")) and rec.get("w") == float(w)) or rec.get("windows") != k:
        bad.append(f"asup record's (w, windows) = ({rec.get('w')!r}, {rec.get('windows')!r}), expected ({float(w)}, {k!r})")
    p = rec.get("probe")
    if not isinstance(p, dict):
        return bad + ["asup record has no probe block"]
    num = lambda key: p.get(key) if _num(p.get(key)) else None  # noqa: E731
    isint = lambda x: isinstance(x, int) and not isinstance(x, bool)  # noqa: E731
    ns, nr, nok = p.get("n_swapped"), p.get("n_rows"), p.get("n_ok_rows")
    if not (isint(ns) and ns > 0):
        bad.append(f"asup: n_swapped reads {ns!r} (> 0 required)")
    if not (isint(nr) and isint(nok) and nr > 0):
        bad.append(f"asup: n_rows {nr!r} / n_ok_rows {nok!r}")
    elif k == "swap" and nok != ns:
        bad.append(f"asup: windows swap but n_ok_rows {nok} != n_swapped {ns}")
    t = num("term")
    if not (t is not None and t > 0.0):
        bad.append(f"asup: the term reads {p.get('term')!r} (finite and > 0 required)")
    if p.get("term_logged") is not True:
        bad.append("asup: the term is not under the loss terms' `along_sup` key (not logged)")
    nz = p.get("n_swapped_dv_tgt_nonzero")
    if not (isint(nz) and nz > 0):
        bad.append(f"asup: dv_tgt is non-zero on {nz!r} swapped rows (> 0 required)")
    d = num("total_minus_total_without")
    if t is not None and not (d is not None and abs(d - float(w) * t) <= 1e-4 * (1.0 + abs(float(w) * t))):
        bad.append(f"asup: total with the term minus total without reads {p.get('total_minus_total_without')!r}, expected w x term = {float(w) * t}")
    g = num("head_grad_term_only")
    if not (g is not None and g > 0.0):
        bad.append(f"asup: the head's gradient from the term alone reads {p.get('head_grad_term_only')!r} (> 0 required)")
    if p.get("n_head_params_zero_grad") != 0:
        bad.append(f"asup: {p.get('n_head_params_zero_grad')!r} along_head.* parameters got no gradient from the term (expected 0)")
    for key in ("control_prior_grad", "control_head_o2_grad", "zero_mask_term", "zero_mask_head_grad"):
        v = p.get(key)
        if not (_num(v) and v == 0.0):
            bad.append(f"asup: control {key} reads {v!r}, expected exactly 0.0")
    lc = rec.get("label_check")
    if not isinstance(lc, dict):
        return bad + ["asup: no real-bank label_check block"]
    n = lc.get("n")
    if not (isint(n) and n > 0):
        bad.append(f"asup label_check: n reads {n!r} (> 0 swapped rows required)")
    m = lc.get("max_abs_diff")
    if not (_num(m) and m <= tol):
        bad.append(f"asup label_check: max abs diff reads {m!r}, expected <= {tol}")
    for key in ("mean_dv_tgt", "median_abs_dv_tgt"):
        if not _num(lc.get(key)):
            bad.append(f"asup label_check: {key} reads {lc.get(key)!r}")
    if lc.get("source") != ASUP_LABEL_SOURCE:
        bad.append(f"asup label_check: source reads {lc.get('source')!r}")
    return bad


def c2_check(runs=RUNS, arms=("BSM_s0", "BSM_s1")):
    rows = {}
    for a in arms:
        p = selfcheck_path(a, runs)
        if p is None:
            rows[a] = {"pass": False, "problems": [f"no selfcheck.json under {runs}/{a} (selfcheck/, gpu_smoke/**, train/)"]}
            continue
        try:
            sc = json.load(open(p, encoding="utf-8"))
            r = c2_probe(sc)
            ap_path = os.path.join(os.path.dirname(p), ASUP_FILE).replace("\\", "/")
            try:
                rec = json.load(open(ap_path, encoding="utf-8"))
            except (OSError, ValueError):
                rec = None
            ap = asup_problems(rec, a, sha256_file(p))
            r["asup_problems"], r["asup_path"] = ap, ap_path
            cp = code_probe_problems(sc)
            r["code_probe_problems"] = cp
            r["pass"] = bool(r["pass"] and not ap and not cp)
            if ap:
                r["problems"] = list(r["problems"]) + ["along_sup probe: " + x for x in ap]
            if cp:
                r["problems"] = list(r["problems"]) + ["along_sup_code probe: " + x for x in cp]
        except (OSError, ValueError) as e:
            r = {"pass": False, "problems": [f"selfcheck unreadable: {e!r}"]}
        r["path"] = p
        rows[a] = r
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}


def c3_ckpt(path, tree=READ_TREE, prefix="along_head.", weight_key="along_head.2.weight", require_prefix=True):
    """C3 (a-c) on one checkpoint: (a) <weight_key> in the model state is non-zero, (b) every parameter named <prefix>* has optimiser state (Adam allocates state lazily: a registered parameter with no entry never got a gradient), the
    index -> name map rebuilt from the BUILT model the way the trainer's optimiser was (decay = named_parameters with requires_grad and ndim >= 2, then no-decay), its group sizes and the shapes of the stored state checked against it
    (a map that cannot be verified is a FAIL, never a guess), (c) the checkpoint loads STRICT into read_tree_l2b's model (cfg.along_head 'on' builds the head; no missing or unexpected key)."""
    import torch
    for p_ in (tree + "/stack", tree + "/taniteval"):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    from tanitad.models import v8f_mini as M
    bad = []
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    try:
        model.load_state_dict(ck["model"], strict=True)
        strict_ok = True
    except Exception as e:  # noqa: BLE001
        strict_ok = False
        bad.append("strict load into read_tree_l2b failed: " + repr(e)[:200])
    w = ck["model"].get(weight_key)
    wsum = float(w.abs().sum()) if w is not None else None
    if w is None or not wsum > 0.0:
        bad.append(f"{weight_key} is {'absent' if w is None else 'all zero'} in the checkpoint")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    order = [(n, p) for n, p in named if p.ndim >= 2] + [(n, p) for n, p in named if p.ndim < 2]
    opt = ck.get("opt") or {}
    groups = opt.get("param_groups") or []
    n_reg = sum(len(g["params"]) for g in groups)
    state = opt.get("state") or {}
    mapped_ok = n_reg == len(order) and [len(g["params"]) for g in groups][:2] == [sum(p.ndim >= 2 for _, p in named), sum(p.ndim < 2 for _, p in named)]
    if not mapped_ok:
        bad.append(f"optimiser registers {n_reg} parameters in groups {[len(g['params']) for g in groups]}, the built model has {len(order)} trainable ({sum(p.ndim >= 2 for _, p in named)} decay): the index map cannot be verified")
    idx_of = {}
    if mapped_ok:
        flat = [i for g in groups[:2] for i in g["params"]]
        idx_of = {n: i for (n, _), i in zip(order, flat)}
        shape_bad = [n for n, p in order if idx_of[n] in state and "exp_avg" in state[idx_of[n]] and tuple(state[idx_of[n]]["exp_avg"].shape) != tuple(p.shape)]
        if shape_bad:
            mapped_ok = False
            bad.append(f"stored optimiser state shapes disagree with the rebuilt map for {shape_bad[:3]}: the map is wrong")
    heads = [n for n, _ in order if n.startswith(prefix)]
    if require_prefix and not heads:
        bad.append(f"the built model has no trainable {prefix}* parameter (head off?)")
    no_state = [n for n in heads if mapped_ok and not (idx_of.get(n) in state and "exp_avg" in state[idx_of[n]])]
    if no_state:
        bad.append(f"{prefix}* parameters with NO optimiser state (never received a gradient): {no_state}")
    return {"path": path, "pass": not bad and mapped_ok and strict_ok, "problems": bad, "weight_key": weight_key, "weight_abs_sum": wsum, "head_params": heads, "head_params_without_state": no_state,
            "n_registered": n_reg, "n_trainable_built": len(order), "map_verified": bool(mapped_ok), "strict_load_ok": strict_ok, "cfg_along_head": getattr(cfg, "along_head", None),
            "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def along_sup_log_problems(log_path):
    """C3 (d): train_log.jsonl of the run: `along_sup` finite (and >= 0) on EVERY line with `along_sup_n` > 0, no line with a non-finite `along_sup`, at least one line with `along_sup_n` > 0 (the term saw a row), at least one `along_sup` value.
    NEW in PREREG_L2_BSM: `along_sup_tf` (swapped rows the mask removed in the log interval) > 0 on at least 50 of the 60 log lines.  A run without the keys (B-hd's, BS's) fails here.  [] = pass."""
    if not os.path.isfile(log_path):
        return [f"no training log {log_path}"]
    bad, n_val, n_rows, n_lines, n_tf = [], 0, 0, 0, 0
    for ln in open(log_path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        n_lines += 1
        if _num(r.get("along_sup_tf")) and r["along_sup_tf"] > 0:
            n_tf += 1
        has_n = r.get("along_sup_n")
        if "along_sup" in r:
            v = r["along_sup"]
            if not (_num(v) and v >= 0.0):
                bad.append(f"train_log: along_sup reads {v!r} at step {r.get('step')!r} (finite and >= 0 required)")
                break
            n_val += 1
        if _num(has_n) and has_n > 0:
            n_rows += 1
            if "along_sup" not in r:
                bad.append(f"train_log: step {r.get('step')!r} has along_sup_n {has_n} but no along_sup value")
                break
    if n_tf < MIN_TF_LINES:
        bad.append(f"train_log: `along_sup_tf` > 0 on {n_tf} of {n_lines} lines (at least {MIN_TF_LINES} of the {N_LOG_LINES} log lines required): the mask removed no teacher-forced rows on enough lines")
    if n_val == 0:
        bad.append("train_log carries no `along_sup` value: the term never reached the loss")
    if n_rows == 0:
        bad.append("train_log: `along_sup_n` is > 0 on no line: the term never saw a row")
    return bad


def along_sup_lever_problems(summary_path, w=BSM_W, k=BSM_K, code=BSM_CODE):
    """C3 (e): summary.json `levers.along_sup` (the BUILT stage's levers) equals the argv's: {w_along_sup: 1.0, along_sup_windows: swap, along_sup_code: own}.  [] = pass."""
    try:
        s = json.load(open(summary_path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"no readable run record {summary_path}: {e!r}"]
    got = ((s or {}).get("levers") or {}).get("along_sup")
    want = {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": code}
    return [] if got == want else [f"summary levers.along_sup reads {got!r}, expected {want!r}"]


def c3_run(runs, arm, tree=READ_TREE, w=BSM_W, k=BSM_K):
    """C3 for one arm: the checkpoint checks (a-c), the training log (d) and the lever record (e); all must pass"""
    p = f"{runs}/{arm}/train/ckpt_last.pt"
    try:
        r = c3_ckpt(p, tree)
    except Exception as e:  # noqa: BLE001
        r = {"path": p, "pass": False, "problems": ["checkpoint check raised: " + repr(e)[:300]]}
    lp, lv = along_sup_log_problems(f"{runs}/{arm}/train/train_log.jsonl"), along_sup_lever_problems(f"{runs}/{arm}/train/summary.json", w, k)
    r["along_sup_log_problems"], r["along_sup_lever_problems"] = lp, lv
    r["problems"] = list(r.get("problems") or []) + ["along_sup log: " + x for x in lp] + ["along_sup lever: " + x for x in lv]
    r["pass"] = bool(r.get("pass") and not lp and not lv)
    return r


def c3_check(runs=RUNS, arms=("BSM_s0", "BSM_s1"), tree=READ_TREE):
    rows = {a: c3_run(runs, a, tree) for a in arms}
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}




def window_keys(kind, age, k):
    A = SP.load_run(kind, age, k)
    return set(SP.keyed(A))


def c4_keys(arm_kind="BSM", ctl_kind="T9r", ref_kind="T6", blind=True):
    """C4: the BSM rollouts' window keys equal T9r's AND T6's (the same banked grids): primary aged and fresh runs per seed (gating); the blind aged runs per seed (reported; a mismatch makes that blind read BLOCKED)"""
    rows, ok = {}, True
    for age in ("aged", "fresh"):
        for k in (0, 1):
            try:
                a, c, r0 = window_keys(arm_kind, age, k), window_keys(ctl_kind, age, k), window_keys(ref_kind, age, k)
                r = {"n_arm": len(a), "n_ctl": len(c), "n_T6": len(r0), "equal_to_ctl": a == c, "equal_to_T6": a == r0, "equal": a == c and a == r0, "n_only_arm": len(a - c), "n_only_ctl": len(c - a)}
            except Exception as e:  # noqa: BLE001
                r = {"equal": False, "problem": repr(e)[:200]}
            rows[f"{age}_s{k}"] = r
            ok &= bool(r["equal"])
    bl = {}
    if blind:
        for kd in BLIND_KINDS:
            for k in (0, 1):
                try:
                    a, c = window_keys(kd, "aged", k), window_keys(ctl_kind, "aged", k)
                    bl[f"{kd}_s{k}"] = {"n": len(a), "equal_to_ctl_aged": a == c}
                except Exception as e:  # noqa: BLE001
                    bl[f"{kd}_s{k}"] = {"equal_to_ctl_aged": None, "problem": repr(e)[:160]}
    return {"pass": bool(ok), "primary": rows, "blind_reported": bl}


def c4_share(blocks):
    n = sum(len(b["valid"]) for b in blocks)
    ex = sum(int((~b["valid"]).sum()) for b in blocks)
    return {"n_aged": int(n), "n_excluded": int(ex), "share": ex / n, "per_seed_share": [float((~b["valid"]).mean()) for b in blocks]}




def prereg_pins(pins=None, sha_file=None, sha_files=None):
    """P0: EACH pinned file (the prereg and its AM1) has a sha256 equal to its frozen value AND to the first token of its own .sha256 file; a mismatch on either is BLOCKED.
    sha_file (tests) overrides the .sha256 file of the first pinned file only; sha_files maps file -> .sha256 file."""
    pins = PREREG if pins is None else pins
    sf = dict(PREREG_SHA_FILES if sha_files is None else sha_files)
    if sha_file is not None:
        sf[next(iter(pins))] = sha_file
    rows = {p: {"expected": s, "found": (sha256_file(p) if os.path.isfile(p) else None)} for p, s in pins.items()}
    for p, r in rows.items():
        try:
            filed = open(sf[p], encoding="utf-8").read().split()[0].lower()
        except (OSError, IndexError, KeyError):
            filed = None
        r["sha_file_value"] = filed
        r["pass"] = bool(r["found"] == r["expected"] and filed == r["expected"])
    return {"pass": all(r["pass"] for r in rows.values()), "files": rows}


def replay_fidelity(out_dir, rec_path):
    """beside (not a PREREG control): the replay record's own-vs-logged offsets against the run's own preroll_offsets file (kind 'model'): pearson >= 0.99, median |d| <= 0.01 m, same window count"""
    fs = sorted(glob.glob(f"{out_dir}/ticks/preroll_offsets_*.npz"))
    if not fs or not os.path.isfile(rec_path):
        return {"pass": False, "problem": "offsets file or record missing"}
    z = np.load(rec_path, allow_pickle=True)
    o = np.load(fs[0])
    m = o["kind"] == "model"
    b = {(int(c), int(t)): float(d) for c, t, d in zip(o["ci"][m], o["t0"][m], o["dpos"][m])}
    try:
        bd = np.array([b[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
    except KeyError as e:
        return {"pass": False, "problem": f"record window {e} not in the offsets file"}
    ad = np.abs(bd - z["dpos"])
    pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": pr, "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()), "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


# ------------------------------------------------------------------ fresh guard
def fresh_guard(beside, pair=None):
    """(pair: the fresh pair name, default BSM - T9r; the beside BSM - BS reads the same rule on its own pair)  every FRESH four-family cell where BSM is separated worse than T9r (verdict WORSE: interval above 0, both seeds above 0, |D| > the T6 seed-spread floor), with value, interval, per-seed, floor; cells whose interval excludes 0
    with |D| <= F in the worse direction, and cells not computable, are listed apart (never dropped); STRATEGIC fresh cells with value and interval when the engine kept them, else the family string.  A missing or errored
    engine reads NOT-COMPUTABLE, never a pass.  Pure."""
    pair = pair or FRESH_PAIR
    if not isinstance(beside, dict) or not isinstance(beside.get("frozen_decide"), dict) or pair not in beside["frozen_decide"]:
        return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no frozen_decide for " + pair + " (engine failed or not run)", "worse_cells": []}
    pr = beside["frozen_decide"][pair]
    worse, straddle_worse, n = [], [], 0
    for name, c in (pr.get("cells") or {}).items():
        n += 1
        row = {"cell": name, "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": c.get("verdict")}
        if c.get("verdict") == "WORSE":
            worse.append(row)
        elif c.get("straddle_sign_verdict") == "WORSE":
            straddle_worse.append(row)
        elif c.get("verdict") == "NOT-COMPUTABLE":
            row["note"] = "NOT-COMPUTABLE: " + str(c.get("why"))
            straddle_worse.append(dict(row, listed_because="not computable"))
    ae = beside.get("aged_engine") or {}
    sc = (ae.get("fresh_strategic_cells") or {}).get(pair)
    fam = (ae.get("fresh_strategic_families") or {}).get(pair)
    strat = {"family": fam, "cells": sc}
    if isinstance(sc, list):
        for c in sc:
            n += 1
            if c.get("verdict") == "WORSE":
                worse.append({"cell": f"STRATEGIC:pos_{c.get('arc_m')}m", "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": "WORSE"})
    elif fam in ("WORSE", "MIXED"):
        worse.append({"cell": "STRATEGIC (family only: the engine kept no cell values)", "D": None, "interval": None, "verdict": fam})
    elif fam is None:
        strat["note"] = "fresh STRATEGIC not read (engine failed): NOT-COMPUTABLE"
    status = "WORSE-CELLS-LISTED" if worse else ("NOT-COMPUTABLE-PART" if strat.get("note") else "NONE-SEPARATED-WORSE")
    return {"status": status, "pair": pair, "n_cells_read": n, "worse_cells": worse, "straddle_or_uncomputable_listed_apart": straddle_worse, "strategic_fresh": strat,
            "families_fresh": pr.get("families"), "note": "reported with every name; estimator: episode-cluster bootstrap, seeds pooled; a separated cell answers the episode question only (H-ESTIM-SEED-1)"}




# ------------------------------------------------------------------ secondary: does the head speak
def ratio_of(dvhat_abs_p50, dv):
    """r = median |dv_hat| / median |dv| (dv: the speed offset at the final pre-roll re-base, own minus logged, m/s, over all windows of the arm's replay record).  NaN when the median gap is 0."""
    med = float(np.median(np.abs(np.asarray(dv, np.float64).reshape(-1))))
    return float(dvhat_abs_p50) / med if med > 0 else float("nan")


def secondary_read(diag=DIAG, replay=REPLAY, max_windows=20, kind="BSM"):
    """r_K per arm (kind BSM; the port check reads kind BHD) from diag/DVHAT_<kind>_s<k>.json (dvhat_replay.py, rc 0, > 0 model calls, 20 clips) and replay/REC_<kind>_s<k>.npz; the head name.  A missing or wrong input = NOT-READ with the reason."""
    rows, rs = {}, []
    for k in (0, 1):
        try:
            d = json.load(open(f"{diag}/DVHAT_{kind}_s{k}.json", encoding="utf-8"))
            dv = np.asarray(np.load(f"{replay}/REC_{kind}_s{k}.npz")["dv"], np.float64).reshape(-1)
            bad = [] if (d.get("rc") == 0 and d.get("n_calls", 0) > 0 and d.get("max_windows_clips") == max_windows) else [f"dvhat run rc {d.get('rc')}, n_calls {d.get('n_calls')}, max_windows_clips {d.get('max_windows_clips')} (need rc 0, > 0 calls, {max_windows})"]
            r = ratio_of(d["abs_p50"], dv)
            rows[f"{kind}_s{k}"] = {"r": r, "median_abs_dv_hat": d["abs_p50"], "median_abs_dv": float(np.median(np.abs(dv))), "n_windows_dv": int(dv.size), "n_dvhat_values": d.get("n_values"), "problems": bad,
                                 "mean_dv_hat": d.get("mean"), "mean_dv": float(dv.mean()), "abs_p90_dv_hat": d.get("abs_p90"), "source": f"{diag}/DVHAT_{kind}_s{k}.json"}
            rs.append(float("nan") if bad else r)
        except Exception as e:  # noqa: BLE001
            rows[f"{kind}_s{k}"] = {"problems": [repr(e)[:300]]}
            rs.append(float("nan"))
    return {"head_name": head_name(rs), "r": rs, "arms": rows, "bars": {"HEAD-SPEAKS": f"r >= {SPEAKS} on both seeds", "HEAD-SILENT": f"r < {SILENT} on both seeds", "HEAD-PARTIAL": "otherwise"},
            "BHD_reference_r": [0.0187, 0.0213], "L2B_reference_r": [0.0143, 0.0101], "note": "B-hd reads r 0.0187 / 0.0213 and L2B 0.0143 / 0.0101 under this rule (both HEAD-SILENT; the prereg quotes them for reference)"}


def dvhat_sign_beside(sec):
    """beside: the sign of mean dv_hat against the sign of -mean dv per seed (mean dv over the arm's whole replay record; dv_hat over the 20-clip replay): a head that corrects has dv_hat of the sign of -dv"""
    rows = {}
    for a, r in (sec.get("arms") or {}).items():
        if r.get("mean_dv_hat") is None or r.get("mean_dv") is None:
            rows[a] = {"read": False}
            continue
        sg = lambda x: (x > 0) - (x < 0)  # noqa: E731
        rows[a] = {"mean_dv_hat": r["mean_dv_hat"], "minus_mean_dv": -r["mean_dv"], "sign_dv_hat": sg(r["mean_dv_hat"]), "sign_minus_dv": sg(-r["mean_dv"]), "same_sign": sg(r["mean_dv_hat"]) == sg(-r["mean_dv"])}
    return rows


# ------------------------------------------------------------------ beside blocks
def t9r_seed_spread(bT, D_t9r=None):
    """T9r's own seed spread: per-seed mean along excess of T9r over its valid windows, their difference, and the per-seed D_T9r against T6 (from C1) with its difference; compared with F"""
    per = [float(b["ex_a"][b["valid"]].mean()) for b in bT]
    out = {"per_seed_mean_along_excess_m": per, "abs_diff_between_seeds_m": abs(per[0] - per[1]), "F_card_m": F_CARD}
    if D_t9r:
        out["per_seed_D_T9r_minus_T6_m"] = list(D_t9r["per_seed_D"])
        out["abs_diff_per_seed_D_m"] = abs(D_t9r["per_seed_D"][0] - D_t9r["per_seed_D"][1])
    return out


def blind_section(name, bB, bC, kb, blind_fn=None):
    """the blind reads, ONLY when the primary reads M-CLEARS (otherwise the string 'not run (primary is not M-CLEARS)' and the no-rule wording); the wording rule needs both S_X.  -> (blind_reads, wording)"""
    blind_fn = blind_fn or blind_read
    if name == "M-CLEARS":
        dB, gB, _, _ = paired(bB, bC, "ex_a")
        blind = {}
        for mode in ("cam", "off"):
            r = blind_fn(mode)
            if r["status"] == "READ":
                dX, gX = r.pop("_pooled")
                r["S"] = s_stat(dB, gB, dX, gX)
                if not all(kb.get(f"{kd}_s{k}", {}).get("equal_to_ctl_aged") for kd in (("BSM" + mode), ("T9r" + mode)) for k in (0, 1)):
                    r = {"status": "BLOCKED", "why": "a blind run's window keys differ from T9r's (C4 blind)", "detail": {kd: kb.get(kd) for kd in kb if kd.endswith(("_s0", "_s1")) and mode in kd}}
            blind[mode] = r
        s_cam = blind["cam"].get("S") if blind["cam"].get("status") == "READ" else None
        s_off = blind["off"].get("S") if blind["off"].get("status") == "READ" else None
        d_off = blind["off"].get("D") if blind["off"].get("status") == "READ" else None
        return blind, wording(name, s_cam, s_off, d_off, F_CARD)
    return NOT_RUN_BLIND, wording(name, None, None, None, F_CARD)


def trunk_cost(runs=RUNS, n_last=50, arm="BSM", ref="BHD", keys=("ade", "lon", "total")):
    """beside: the training-side trunk cost, BSM against BHD: per seed the mean of `ade`, `lon`, `total` over the last 50 log lines of train_log.jsonl, the BSM - BHD difference, and BSM's `along_sup` at the last step"""
    def tail(path):
        rows = []
        for ln in open(path, encoding="utf-8", errors="replace"):
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    rows.append(json.loads(ln))
                except ValueError:
                    pass
        return rows[-n_last:]
    out = {"n_last": n_last, "per_seed": {}}
    for k in (0, 1):
        a, b = tail(f"{runs}/{arm}_s{k}/train/train_log.jsonl"), tail(f"{runs}/{ref}_s{k}/train/train_log.jsonl")
        mean = lambda rows, key: float(np.mean([r[key] for r in rows if key in r])) if any(key in r for r in rows) else None  # noqa: E731
        ma, mb = {x: mean(a, x) for x in keys}, {x: mean(b, x) for x in keys}
        out["per_seed"][f"s{k}"] = {arm: ma, ref: mb, "diff_" + arm + "_minus_" + ref: {x: (ma[x] - mb[x]) if ma[x] is not None and mb[x] is not None else None for x in keys},
                                    "n_lines": {arm: len(a), ref: len(b)}, "along_sup_last_step": (a[-1].get("along_sup") if a else None), "last_step": (a[-1].get("step") if a else None)}
    return out


AGED_HEADFIT_NOT_COMPUTED = ("not computed: dvhat_replay.py stores 36 batched model calls per arm (30 values each, pre-roll and rollout ticks mixed) with no window key, and `_along_shift(h)` is handed h only; pairing a dv_hat with its window's dv "
                             "needs a keyed record of the final pre-roll re-base call, i.e. a change to the shared offset_replay.py path (sha-pinned, not changed here)")


def bs_block_check(path=None, script=None, runner=None):
    """the beside gate for every read of the B-s files: mm_bs/bs_block_manifest.py check as a SUBPROCESS (rc 0 and stdout starting EQUAL).  The record is written to BS_BLOCK_CHECK.json.  runner(cmd) -> (rc, stdout) is a test seam.
    A refused / crashed run is `equal` False, never a pass."""
    path, script = path or BS_CHECK_FILE, script or BS_MANIFEST_SCRIPT
    cmd = [PY, "-I", script, "check"]
    try:
        if runner is not None:
            rc, out = runner(cmd)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            rc, out = r.returncode, r.stdout
        rec = {"equal": bool(rc == 0 and str(out).strip().startswith("EQUAL")), "rc": rc, "stdout_tail": str(out).strip()[-300:], "cmd": cmd}
    except Exception as e:  # noqa: BLE001
        rec = {"equal": False, "rc": None, "problem": repr(e)[:300], "cmd": cmd}
    rec["utc"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(rec, open(path, "w", encoding="utf-8"), indent=1)
    return rec


def bs_block_equal(path=None):
    """True only when the record written by bs_block_check says equal (a missing or unreadable record is False)"""
    try:
        return json.load(open(path or BS_CHECK_FILE, encoding="utf-8")).get("equal") is True
    except (OSError, ValueError, AttributeError):
        return False


def families_view(beside, suffix="BSM_minus_BS"):
    """the part of BESIDE_FAMILIES.json (bsm_engine.py) that belongs to one pair: every entry whose pair name ends with `suffix` (aged cells, STRATEGIC, the frozen headway / q3 decisions).  An absent pair is `not_read`, never an empty pass."""
    if not isinstance(beside, dict):
        return {"not_read": "BESIDE_FAMILIES.json unreadable"}
    ae = beside.get("aged_engine") if isinstance(beside.get("aged_engine"), dict) else {}
    pick = lambda d: {k: v for k, v in d.items() if str(k).endswith(suffix)} if isinstance(d, dict) else None  # noqa: E731
    out = {"aged_pairs": pick(ae.get("pairs")), "fresh_strategic_families": pick(ae.get("fresh_strategic_families")), "fresh_strategic_cells": pick(ae.get("fresh_strategic_cells")),
           "frozen_decide": pick(beside.get("frozen_decide"))}
    if not any(out.values()):
        return {"not_read": f"BESIDE_FAMILIES.json holds no pair ending {suffix} (the BS pair was not read, or the engine failed)", "engine_error": ae.get("error")}
    out["floor"] = "spread of T9r over seeds 0, 1 (the same floor as BSM - T9r)"
    return out


HEADFIT_KEYS = ("n", "g_fit", "pearson", "skill", "mean_abs_dv_tgt", "median_abs_dv_tgt", "median_abs_dv_hat", "rows_sha256", "controls", "pass", "n_base_windows", "own_code_rows", "teacher_forced_rows", "split")


def headfit_beside(d=None, arms=("BS_s0", "BS_s1", "BS4_s0", "BS4_s1", "BSM_s0", "BSM_s1"), fallback=None):
    """beside: the head fit on training rows (headfit.py -> HEADFIT_<arm>.json): n, g_fit, Pearson, skill per arm, the two controls, the OWN-CODE rows and the TEACHER-FORCED rows of the BSM arms reported apart (`own_code_rows`, `teacher_forced_rows`),
    and whether BS and BSM of one seed were fitted on the SAME rows (rows_sha256); the BS and BS4 files are read in place from next_recov/bs4r (`fallback`, used when `d` is not given); the aged-window form is reported as not computed with its reason"""
    fallback = (BS4_DIR if d is None else None) if fallback is None else fallback
    d = d or HERE
    rows = {}
    for a in arms:
        rows[a] = None
        for dd in (d, fallback):
            if dd is None:
                continue
            try:
                r = json.load(open(f"{dd}/HEADFIT_{a}.json", encoding="utf-8"))
                rows[a] = {k: r.get(k) for k in HEADFIT_KEYS}
                rows[a]["source"] = f"{dd}/HEADFIT_{a}.json"
                break
            except (OSError, ValueError) as e:
                err = repr(e)[:200]
        if rows[a] is None:
            rows[a] = {"not_read": err}
    same = {}
    for k in (0, 1):
        a, b = rows.get(f"BS_s{k}") or {}, rows.get(f"BSM_s{k}") or {}
        if a.get("rows_sha256") and b.get("rows_sha256"):
            same[f"s{k}"] = {"same_rows": bool(a["rows_sha256"] == b["rows_sha256"]), "n_BS": a.get("n"), "n_BSM": b.get("n")}
        else:
            same[f"s{k}"] = {"same_rows": None, "why": "both arms' head fits are needed"}
    return {"arms": rows, "same_rows_BS_vs_BSM": same, "aged_windows": {"status": "not computed", "reason": AGED_HEADFIT_NOT_COMPUTED},
            "note": "training rows = the arm's own loader, every row swapped (dagger p 1.0), the checkpoint in eval mode, CPU, no optimiser step; names nothing; the BSM rows are split into rows where O read T's own code and rows where O read the label code"}


def _log_rows(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def along_sup_counts(runs=RUNS, arms=("BS_s0", "BS_s1", "BSM_s0", "BSM_s1")):
    """beside: `along_sup_n` (swapped rows the term saw) and `along_sup_tf` (swapped rows the mask removed) per arm from train_log.jsonl: log lines, mean and sum per line, lines with a positive value; and BSM's along_sup_n against BS's per seed
    (the prereg's stated guess: about 20 % below).  An unreadable log is `not_read`, never an empty pass."""
    out = {"arms": {}, "note": "names nothing; BS's log has no `along_sup_tf` key (the mask does not exist there)"}
    for a in arms:
        try:
            rows = _log_rows(f"{runs}/{a}/train/train_log.jsonl")
            n = [r["along_sup_n"] for r in rows if _num(r.get("along_sup_n"))]
            tf = [r["along_sup_tf"] for r in rows if _num(r.get("along_sup_tf"))]
            out["arms"][a] = {"n_log_lines": len(rows), "along_sup_n_lines": len(n), "along_sup_n_mean": float(np.mean(n)) if n else None, "along_sup_n_sum": float(np.sum(n)) if n else None,
                              "along_sup_tf_lines": len(tf), "along_sup_tf_positive_lines": int(sum(1 for x in tf if x > 0)), "along_sup_tf_mean": float(np.mean(tf)) if tf else None, "along_sup_tf_sum": float(np.sum(tf)) if tf else None}
        except OSError as e:
            out["arms"][a] = {"not_read": repr(e)[:200]}
    for k in (0, 1):
        a, b = out["arms"].get(f"BS_s{k}") or {}, out["arms"].get(f"BSM_s{k}") or {}
        if a.get("along_sup_n_mean") and b.get("along_sup_n_mean") is not None:
            out[f"BSM_vs_BS_along_sup_n_mean_ratio_s{k}"] = b["along_sup_n_mean"] / a["along_sup_n_mean"]
    return out


def secondary_1(bB, bBS):
    """SECONDARY 1 on blocks: D_MA = BSM - BS on the aged part `ra`, D_MAF on the fresh part `fa` (same pairing and bootstrap as the primary), and the name"""
    DMA, DMAF = delta(bB, bBS, "ra"), delta(bB, bBS, "fa")
    return {"D_MA": DMA, "D_MAF": DMAF, "name": mask_name(DMA, DMAF), "pair": "BSM - BS (BS files read in place, block EQUAL)", "part": "D_MA the aged part ra (REL_along_aged), D_MAF the fresh part fa (F_along_fresh)"}


def g_head_read(path=None, arms=("BSM_s0", "BSM_s1")):
    """SECONDARY 2 from RESULT_CODECARRY_BSM.json (bsm_codecarry.py: codecarry_read.read_arm on the BSM aged replays): g_head per seed = conditions.OWN.g (slope through the origin of dv_hat on -dv, first scored calls under T's own code),
    the name HEAD-READS / HEAD-FLAT / HEAD-PARTIAL, Pearson and skill beside.  P0 and the OWN condition's controls C0 (OWN = the banked key rows), C1 (OWN2 = OWN) and C2 (the statistic reads 1.0 / 0.0 on the identity / zero inputs) of both arms must
    pass (else NOT-READ with the reason); C3 belongs to the label conditions, its premise named the wrong time (codecarry/C3_DIAG.md: it read BLOCKED on BS and BS4 with C0, C1, C2, P0 passing) and is reported beside, never used.  A missing file is NOT-READ, never a pass."""
    path = path or CODECARRY_RESULT
    try:
        r = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"head_name": "NOT-READ", "why": f"{path} unreadable: {e!r}"[:300]}
    g, rows, why = [], {}, []
    ctl = r.get("controls") or {}
    if ctl.get("P0") is not True:
        why.append("codecarry P0 (PREREG_CODECARRY.md sha256) does not pass")
    for a in arms:
        c = (((r.get("arms") or {}).get(a) or {}).get("conditions") or {}).get("OWN")
        cc = ctl.get(a) or {}
        if not isinstance(c, dict) or not _num(c.get("g")):
            g.append(float("nan"))
            why.append(f"{a}: no OWN condition g in {path}")
            continue
        bad_c = [k for k in ("C0", "C1", "C2") if cc.get(k) is not True]
        if bad_c:
            why.append(f"{a}: codecarry controls {bad_c} do not pass")
        g.append(float(c["g"]) if not bad_c else float("nan"))
        rows[a] = {"g_head": c["g"], "g_ci95": c.get("g_ci95"), "pearson": c.get("pearson"), "pearson_ci95": c.get("pearson_ci95"), "skill": c.get("skill"), "skill_ci95": c.get("skill_ci95"),
                   "median_abs_dv_hat": c.get("median_abs_dv_hat"), "n_windows": ((r.get("arms") or {}).get(a) or {}).get("n_windows"), "controls": cc}
    return {"head_name": head_g_name(g) if not why else "NOT-READ", "g_head": g, "arms": rows, "problems": why, "source": path,
            "bars": {"HEAD-READS": f"g_head >= {HEAD_READS} on both seeds", "HEAD-FLAT": f"g_head < {HEAD_FLAT} on both seeds", "HEAD-PARTIAL": "otherwise"},
            "BS_reference_g_head": [0.0363, "s1 0.032 (PREREG_L2_BSM: the same path read BS at 0.036 / 0.032)"], "tier": "T1-kin aged P30 replay, first scored call, the OWN condition (T's own code)"}


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if "--bs-check-only" in a:                      # the BS block check: record whether the B-s rollout files are the frozen ones (a control of C1, and the gate of every beside read of the B-s files)
        rec = bs_block_check()
        print("BS block check equal", rec.get("equal"), rec.get("stdout_tail"))
        return 0
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    try:
        c1 = c1_t9r()
    except Exception as e:  # noqa: BLE001
        c1 = {"pass": False, "problem": repr(e)[:400]}
    json.dump(c1, open(HERE + "/C1_BSM.json", "w", encoding="utf-8"), indent=1)
    print("C1", c1["pass"], flush=True)
    if "--c1-only" in a:
        return 0 if c1["pass"] else 2
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": list(PREREG), "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds; episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, bsm_read.py"}
    ctl = {"P0": prereg_pins(), "C1": c1}
    import bsm_roll as RL
    ctl["C2"] = c2_check(runs)
    ctl["C3"] = c3_check(runs)
    ctl["C4"] = c4_keys()
    ctl["C5"] = _try(RL.c5_from_disk)
    ctl["C5"].setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    res["C6_launch_gate"] = "not read here: a training-side control (the PASS token minted for tree_bsm and each arm's argv); the MM records it"
    res["F_card_m"] = F_CARD
    res["stated_guess_before_data"] = STATED_GUESS
    try:
        D, bB, bC = primary()
        DF = delta(bB, bC, "fa")
        ctl["C4"]["share_beside"] = {"BSM": c4_share(bB), "T9r": c4_share(bC), "n_aged_expected": N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE, "meaning_footnotes": MEANING_FOOTNOTES})
        json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
        print("BLOCKED: the primary could not be computed", repr(e)[:300])
        return 2
    res["D_M"], res["D_MF"] = D, DF
    res["fresh_clause"] = {"non_inferior": fresh_non_inferior(DF), "D_MF_upper_ci": DF["ci95"][1], "bound_m": F_CARD, "rule": "NON-INFERIOR when D_MF's interval upper end is below +F (PREREG_L2_BSM)"}
    res["name"] = name_of(D, ok, F_CARD, DF)
    res["meaning_committed"], res["meaning_footnotes"] = MEANING_TABLE, MEANING_FOOTNOTES
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)         # primary banked before the secondaries, the blind reads and the beside block
    if not os.path.isfile(BS_CHECK_FILE):
        _try(bs_block_check)
    bs_ok = bs_block_equal()
    no_bs = {"name": "NOT-READ", "not_read": "bs_block_manifest.py check did not print EQUAL (BS_BLOCK_CHECK.json): the B-s files are not the frozen ones; recorded, never blocks the name"}

    res["secondary_1"] = _try(lambda: secondary_1(bB, [blk("BS", k) for k in (0, 1)])) if bs_ok else no_bs
    res["mask_name"] = res["secondary_1"].get("name") if isinstance(res["secondary_1"], dict) and res["secondary_1"].get("name") else "NOT-READ"
    res["secondary_2"] = _try(g_head_read)
    res["head_name"] = res["secondary_2"].get("head_name", "NOT-READ")
    res["meaning_of_this_name"] = meaning_of(res["name"], res["mask_name"], res["head_name"])
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    res["blind_reads"], res["wording"] = blind_section(res["name"], bB, bC, ctl["C4"].get("blind_reported", {}))
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["cross_track_delta_BSM_minus_T9r"] = _try(lambda: delta(bB, bC, "ex_c"))
    bs["along_parts_BSM_minus_T9r"] = _try(lambda: {"aged_part_ra": delta(bB, bC, "ra"), "fresh_part_fa": delta(bB, bC, "fa")})
    bs["BSM_minus_T6_along_excess"] = _try(lambda: delta(bB, [blk("T6", k) for k in (0, 1)], "ex_a"))
    bs["BSM_minus_BHD_along_excess"] = _try(lambda: delta(bB, [blk("BHD", k) for k in (0, 1)], "ex_a"))
    bs["BSM_minus_BS4_along_excess"] = _try(lambda: delta(bB, [blk("BS4", k) for k in (0, 1)], "ex_a"))          # the BS4 files of next_recov/bs4r, read in place
    bs["RW_minus_BSM_aged_part"] = _try(lambda: {"aged_part_ra": delta([blk("RGW", k) for k in (0, 1)], bB, "ra"), "fresh_part_fa": delta([blk("RGW", k) for k in (0, 1)], bB, "fa"),
                                                 "along_excess": delta([blk("RGW", k) for k in (0, 1)], bB, "ex_a"), "note": "RW = the ridge readout of h fitted on training rows (zero training; next_recov/ridgehead_w read in place): does training beat the zero-training readout?"})
    bs["trunk_cost_BSM_vs_BHD"] = _try(lambda: trunk_cost(runs))
    bs["along_sup_n_and_tf_per_arm"] = _try(lambda: along_sup_counts(runs))
    bs["T9r_seed_spread"] = _try(lambda: t9r_seed_spread(bC, c1.get("D_T9r")))
    bs["bs_block_manifest_check"] = _try(lambda: json.load(open(BS_CHECK_FILE, encoding="utf-8")))
    bs["BSM_minus_BS_along_excess"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_a")) if bs_ok else no_bs
    bs["BSM_minus_BS_cross_track"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_c")) if bs_ok else no_bs
    bs["head_fit_on_training_rows"] = _try(headfit_beside)
    sec = _try(secondary_read)
    bs["r_K_ratio_dv_hat_replay"] = sec
    bs["dv_hat_sign_vs_minus_dv"] = _try(lambda: dvhat_sign_beside(sec))

    def _beta():
        import statepart4 as SP4
        return {kd: SP4.beta([SP4.block(kd, k) for k in (0, 1)]) for kd in ("BSM", "T9r", "BHD", "L2B")}
    bs["beta_on_dv_times_t_k"] = _try(_beta)
    bs["replay_fidelity_beside_not_a_control"] = {f"{kd}_s{k}": _try(lambda kd=kd, k=k: replay_fidelity(f"{OUT_T1}/I10{kd}_{SP.FORM['aged']}_s{k}", f"{REPLAY}/REC_{kd}_s{k}.npz")) for kd in ("T9r", "BSM") for k in (0, 1)}
    try:
        bs["four_families_BSM_minus_T9r"] = json.load(open(HERE + "/BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_BSM_minus_T9r"] = {"error": repr(e)}
    bs["four_families_BSM_minus_BS"] = _try(lambda: families_view(bs["four_families_BSM_minus_T9r"], "BSM_minus_BS")) if bs_ok else no_bs
    res["beside_names_nothing"] = bs
    res["fresh_bar_note"] = FRESH_BAR_NOTE
    fam = bs["four_families_BSM_minus_T9r"] if isinstance(bs.get("four_families_BSM_minus_T9r"), dict) else None
    res["fresh_guard"] = _try(lambda: fresh_guard(fam))
    res["fresh_guard_vs_BS"] = _try(lambda: fresh_guard(fam, FRESH_PAIR_BS)) if bs_ok and fam is not None else no_bs
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "mask_name": res["mask_name"], "head_name": res["head_name"], "controls": {c: ctl[c]["pass"] for c in ctl}, "D_M": D, "D_MF": DF, "wording": res["wording"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
