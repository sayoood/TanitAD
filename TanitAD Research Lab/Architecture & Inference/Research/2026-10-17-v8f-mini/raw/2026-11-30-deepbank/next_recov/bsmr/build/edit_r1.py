"""edit_r1.py -- hand edit 1 of bsm_read.py: docstring, constants, the three name tables (primary M-*, secondary 1 MASK-*, secondary 2 HEAD-READS / FLAT / PARTIAL), the committed meaning table, the kinds read in place (BS4, RGW)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py"
SHA = "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f"

DOC = '''"""bsm_read.py -- PREREG_L2_BSM.md (H-ST-BSM-1: B-s with a supervision mask = BS's argv + `--along-sup-code own`, vs the control T9r = the B-hd read's re-rolled T9, REUSED), implemented as written.  CPU only.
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
'''

# ---- docstring
s = ed.read(P)
i, j = s.index('"""bsm_read.py'), s.index("import glob\n")
ed.write(P, s[:i] + DOC + s[j:])

# ---- constants
ed.sub(P, 'PREREG = {PREREG_FILE: "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da",', 'PREREG = {PREREG_FILE: "%s",' % SHA)
ed.sub(P, 'SPEAKS, SILENT = 0.25, 0.05\n', 'SPEAKS, SILENT = 0.25, 0.05                           # the r_K ratio of the dv_hat replay (beside here; it named the head in the BS4 read)\nHEAD_READS, HEAD_FLAT = 0.10, 0.06                   # SECONDARY 2: g_head >= 0.10 on both seeds / < 0.06 on both seeds\nMASK_F = F_CARD                                      # SECONDARY 1 reads against the same floor\nN_LOG_LINES, MIN_TF_LINES = 60, 50                   # C3: `along_sup_tf` > 0 on at least 50 of the 60 log lines\n')
ed.sub(P, 'BSM_W, BSM_K = 4.0, "swap"                             # the arms\' along_sup lever (PI go 2026-12-12, B-s at W 4.0)\n',
       'BSM_W, BSM_K, BSM_CODE = 1.0, "swap", "own"            # the arms\' along_sup lever: BS\'s W 1.0 and swap windows, plus `--along-sup-code own` (PREREG_L2_BSM)\nCODE_PROBE_KEYS = ("along_sup_code_probe", "along_sup_code")   # the selfcheck key of the new probe (its name "will be" the first; read tolerantly)\n')

# ---- the kinds read in place beside the BSM kinds
ed.sub(P, 'SP.REC["L2B"] = [f"{L2B_REPLAY}/REC_L2B_s{k}.npz" for k in (0, 1)]\n',
       'SP.REC["L2B"] = [f"{L2B_REPLAY}/REC_L2B_s{k}.npz" for k in (0, 1)]\n'
       'BS4_DIR = NR + "/bs4r"                                # the B-s at W 4.0 read, read in place (beside BSM - BS4 on the excess); never written\n'
       'SP.DUMP_ROOT["BS4"] = BS4_DIR + "/out/t1"\n'
       'SP.REC["BS4"] = [f"{BS4_DIR}/replay/REC_BS4_s{k}.npz" for k in (0, 1)]\n'
       'RW_DIR = NR + "/ridgehead_w"                          # the ridge readout RW (zero-training proxy), read in place (beside RW - BSM on the aged part); never written\n'
       'SP.DUMP_ROOT["RGW"] = RW_DIR + "/out/t1"\n'
       'SP.REC["RGW"] = [f"{RW_DIR}/out/replay/REC_RW_s{k}.npz" for k in (0, 1)]\n'
       'CODECARRY_DIR = NR + "/codecarry"                     # codecarry.py / codecarry_read.py, REUSED read-only by bsm_codecarry.py\n'
       'CODECARRY_RESULT = HERE + "/RESULT_CODECARRY_BSM.json"\n')

# ---- the guess, the meaning table, the fresh pair names
s = ed.read(P)
i, j = s.index("STATED_GUESS = "), s.index("FRESH_BAR_NOTE = ")
NEW = '''STATED_GUESS = ("`along_sup_n` about 20 % below BS's. g_head 0.05 to 0.15 (HEAD-PARTIAL most likely). D_MA -0.8 to -0.2 m (MASK-HELPS or UNRESOLVED). D_M -1.2 to -0.5 m, so M-NO-EFFECT or UNRESOLVED is the most likely primary name; "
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
'''
ed.write(P, s[:i] + NEW + s[j:])
ed.sub(P, "FRESH_PAIR = \"fresh:BSM_minus_T9r\"\n", "FRESH_PAIR = \"fresh:BSM_minus_T9r\"\nFRESH_PAIR_BS = \"fresh:BSM_minus_BS\"\n")

# ---- meaning_of
s = ed.read(P)
i, j = s.index("def meaning_of(name, head):"), s.index("def sha256_file(p):")
NEW = '''def meaning_of(name, mask=None, head=None):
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


'''
ed.write(P, s[:i] + NEW + s[j:])
print("edit_r1 done")
