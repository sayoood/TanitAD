"""edit_a1.py -- hand edits on bs4_read.py (constants, meaning table, docstrings). Each replacement is asserted to apply exactly once."""
import re
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


i = s.index('"""\nimport glob')
DOC = '''"""bs4_read.py -- PREREG_L2_BS4.md (H-ST-BS4-1: B-s at W 4.0 = T9's argv + `--along-head on --w-along-sup 4.0 --along-sup-windows swap`, vs the control T9r = the B-hd read's re-rolled T9, REUSED), implemented as written.  CPU only.
Port of next_recov/bsr/bs_read.py (the B-s read at W 1.0); the base design is PREREG_L2_BS.md with PREREG_L2_BS_AM1.md, word for word except the changes listed in PREREG_L2_BS4.
usage: python -I bs4_read.py [--c1-only] [--runs DIR]      (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_S4 = mean_w (along_excess_w(BS4) - along_excess_w(T9r)), aged P30, readout K, own-pose cells (statepart2.decompose over knots 10-29: REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled;
episode-cluster bootstrap over the episodes (clip_index; 141), B 2000, rng seed 0, 95 % percentile (statepart.boot_mean).  Floor F = 0.248 m, bar 1.0 m.  Names: S-LOWERS / S-NO-EFFECT / S-RAISES / UNRESOLVED / BLOCKED.
SECONDARY r_K = median |dv_hat| / median |dv| per BS4 arm (diag/DVHAT_BS4_sK.json from dvhat_replay.py; dv from REC_BS4_sK.npz); head names HEAD-SPEAKS (r >= 0.25 on both seeds) / HEAD-SILENT (r < 0.05 on both) / HEAD-PARTIAL.
CONTROLS: P0 the sha256 of PREREG_L2_BS4.md AND of the two base files (PREREG_L2_BS.md, PREREG_L2_BS_AM1.md) equals each frozen value and its own .sha256 file; C1 control identity = next_recov/bs/t9r_manifest.py check (rc 0, subprocess) AND D_T9r against T6's banked
dumps (this file's own code path) equals next_recov/bhd/C1_T9R.json's per-seed D and D_T9r to 4 decimals; C2 each BS4 arm's selfcheck along_head_probe (recomputed) AND the along_sup probe record asup_bs.json (recomputed, bound to the selfcheck by sha256);
C3 along_head.2.weight non-zero, every along_head.* parameter with optimiser state, strict load into read_tree_l2b, PLUS train_log.jsonl `along_sup` finite on every line with `along_sup_n` > 0 (and at least one such line) and summary.json
levers.along_sup == {w_along_sup 4.0, along_sup_windows swap}; C4 the BS4 window keys equal T9r's and T6's; C5 the BS4 rollout argv equals T9r's (read from the argv.txt files on disk) except checkpoint, tag and paths.  Any failed control = BLOCKED (rc 2).
BLIND READS (conditional): only when the primary reads S-LOWERS (camera-frozen `--scene frozen`, band-off `--limit off`; both arms BS4 and T9r; S_X = 1 - D^X / D_S4 with its interval from the same resamples); otherwise "not run".
BESIDE (never decisive): four families BS4 - T9r (bs4_engine.py), STRATEGIC in full, the fresh guard, beta on dv * t_k (BS4, T9r, BHD, L2B), BS4 - T6 and BS4 - BHD along excess, T9r seed spread, mean dv_hat sign vs -mean dv, the trunk cost BS4 vs BHD;
NEW in PREREG_L2_BS4: BS4 - BS on the along excess and the four families (the B-s files of next_recov/bsr read in place, only when bs_block_manifest.py check prints EQUAL), and the head fit on training rows (headfit.py; HEADFIT_<arm>.json).
Evidence class of every number written here: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
'''
s = DOC + s[i + 4:]
rep('PREREG_AM1_FILE = NR + "/l2/PREREG_L2_BS_AM1.md"                 # the frozen amendment (tree_bs manifest b9ea2046...; nothing else changes)',
    'PREREG_BASE_FILE = NR + "/l2/PREREG_L2_BS.md"                       # the base design (sha256 da9f8c0d...), word for word except the changes of PREREG_L2_BS4\nPREREG_BASE_SHA_FILE = NR + "/l2/PREREG_L2_BS.sha256"\nPREREG_AM1_FILE = NR + "/l2/PREREG_L2_BS_AM1.md"                 # the frozen amendment (tree_bs manifest b9ea2046...; nothing else changes)')
rep('PREREG = {PREREG_FILE: "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b", PREREG_AM1_FILE: "22fa0c27409e37c2e516d00d2dc70104bff7b9363a805af775ecaf40bcfc938d"}',
    'PREREG = {PREREG_FILE: "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da", PREREG_BASE_FILE: "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b",\n          PREREG_AM1_FILE: "22fa0c27409e37c2e516d00d2dc70104bff7b9363a805af775ecaf40bcfc938d"}')
rep("PREREG_SHA_FILES = {PREREG_FILE: PREREG_SHA_FILE, PREREG_AM1_FILE: PREREG_AM1_SHA_FILE}", "PREREG_SHA_FILES = {PREREG_FILE: PREREG_SHA_FILE, PREREG_BASE_FILE: PREREG_BASE_SHA_FILE, PREREG_AM1_FILE: PREREG_AM1_SHA_FILE}")
rep('BS4_W, BS4_K = 1.0, "swap"                             # the arms\' along_sup lever (PI go 2026-12-10, option 1)',
    'BS4_W, BS4_K = 4.0, "swap"                             # the arms\' along_sup lever (PI go 2026-12-12, B-s at W 4.0)')
rep('SP.DUMP_ROOT["L2B"] = L2B_ROOT ', 'BS_DIR = NR + "/bsr"                                  # the B-s read (W 1.0), read in place: the beside pair BS4 - BS and the port check; never written\nBS_T1, BS_REPLAY = BS_DIR + "/out/t1", BS_DIR + "/replay"\nSP.DUMP_ROOT["BS"] = BS_T1\nSP.REC["BS"] = [f"{BS_REPLAY}/REC_BS_s{k}.npz" for k in (0, 1)]\n'
    'BS_MANIFEST_SCRIPT = DB + "/mm_bs/bs_block_manifest.py"           # `check` prints EQUAL when the B-s rollout files are the frozen ones (l2/BS_BLOCK_MANIFEST.json)\nBS_CHECK_FILE = HERE + "/BS_BLOCK_CHECK.json"\nSP.DUMP_ROOT["L2B"] = L2B_ROOT ')
i0 = s.index("STATED_GUESS = ")
i1 = s.index("\n\n\ndef meaning_of")
NEW = '''STATED_GUESS = "HEAD-PARTIAL (r 0.1 to 0.3 on s0, below 0.25 on s1), D_S4 between -0.9 and -0.3 m, so S-NO-EFFECT is the most likely name; the training fit stays weak (skill below 0.3) (HYPOTHESIS, PREREG_L2_BS4)"
MEANING_TABLE = [
    {"primary": "S-LOWERS", "head": "SPEAKS or PARTIAL", "next": "the lever is found: blind reads, fresh guard; then a third seed and the head-only (`h.detach`) arm (PI go)"},
    {"primary": "S-LOWERS", "head": "HEAD-SILENT", "next": "the trunk change carries it: the head-only arm (PI go)"},
    {"primary": "S-NO-EFFECT", "head": "HEAD-SPEAKS", "next": "the head says a gap of the right size but not the right one per window: no larger W; next, what the head reads (PI card)"},
    {"primary": "S-NO-EFFECT", "head": "SILENT or PARTIAL", "next": "the weight is not the limit: no larger W; next, give the head an input that carries the gap, checked first by a held-out probe on CPU (PI card)"},
    {"primary": "S-RAISES", "head": "any", "next": "report with the fresh guard; W 1.0 stays the best B-s"},
    {"primary": "UNRESOLVED", "head": "any", "next": "a third seed for BS4 and T9 (PI go)"},
    {"primary": "BLOCKED", "head": "-", "next": "fix the failed control and re-read; no new training"}]
FRESH_BAR_NOTE = "a fresh-guard cell separated worse is reported beside any name and bars a proposal to adopt BS4 until it is explained (PREREG_L2_BS4)"'''
s = s[:i0] + NEW + s[i1:]
rep("(kit12/bs_sc.py -> asup_bs.json", "(kit13/bs_sc.py -> asup_bs.json")
rep("(w, windows) = (1.0, swap)", "(w, windows) = (4.0, swap)")
rep("{w_along_sup: 1.0, along_sup_windows: swap}.  [] = pass.", "{w_along_sup: 4.0, along_sup_windows: swap}.  [] = pass.")
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
