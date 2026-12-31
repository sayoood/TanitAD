# HANDOFF trainclip (2026-12-17): instrument built, NOT run, NOT frozen

State: all inputs exist and are staged; the draft prereg waits for the MM's thresholds and freeze; the codecarry name is not read here. Nothing heavy ran. No GPU. No git.
Dir: F:/TanitAD-scratch/rollhist/deepbank/next_recov/trainclip/ (T = C:/Users/Admin/deepbank/trainclip_tmp)

Artifacts
* INPUTS.md (where each input lives, which pool), SELECTION.json (141 clips, rule, grid sha256 cbc56e6f1f6e), grid_trainclip.json, argv/{BS,BS4}_s{0,1}.txt (banked argv, 4 values swapped).
* PREREG_TRAINCLIP_DRAFT.md (draft thresholds, controls, meaning, 3 caveats).
* make_inputs.py (selection + copy; ran, 21 s), trainclip_read.py, selftest_read.py (PASS), run_trainclip.py (selftest PASS: `python -I -X utf8 run_trainclip.py --selftest`), run_trainclip.cmd, run_trainclip_smoke.cmd.
* T/cache/eval/clips: 141 copied clip files (587 MB, md5 checked). Delete T/cache by literal path after the read (source stays on E:).

Smoke: NOT run. Free commit was 10.3 to 11.2 GiB (GlobalMemoryStatusEx) at 3 checks; the rule needs 12. The driver's --smoke refuses below 12 GiB. So peak memory with the 14.5k-clip join (join_union.npz) is unmeasured.
Estimates: ESTIMATED from dvkey's eval replays (MEASURED: BS4_s0 540 s for 1,271 windows = 3.8 s per clip, `dvkey/out/BS4_s0.att0.log`; own peak 4.1 GiB, `dvkey/run_dvkey.out`): four arms about 36 to 40 min plus 2 min for the reads. The larger join may add a few hundred MB.

Exact next steps
1. When the MM has named the codecarry outcome and wants this read: freeze PREREG_TRAINCLIP_DRAFT.md (set the constants at the top of trainclip_read.py to match; write its sha256).
2. Smoke first, at free commit >= 12 GiB: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I C:/Users/Admin/deepbank/sup/launch_wmi.py F:/TanitAD-scratch/rollhist/deepbank/next_recov/trainclip/run_trainclip_smoke.cmd` (about 1 to 2 min; writes out/SMOKE_RESULT.json with peak and wall; check CAPS in run_trainclip.py against that peak).
3. Full read: same command with run_trainclip.cmd. Log run_trainclip.out, rc run_trainclip.rc, results out/ and RESULT_TRAINCLIP_{BS,BS4}.json. Skip-done, so a relaunch after a stop continues.

Open questions for the MM
* Thresholds (proposed: CLIPS-CARRY g>=0.25, Pearson>=0.30, diff CI low >0.10; ROWS-CARRY g<0.10) and the K2 gate (K2b null mean instead of dvkey's single shuffle).
* Corpus part only (same encoder as eval) or also the 10k part? Pool membership is not exposure at 3,000 steps (caveat 1).
* BS4_s1 has no g_fit: the share-closed number is blank for it.
* The driver must not run while run_codecarry holds its lock (C:/Users/Admin/deepbank/sup/codecarry.lock names pid 49812; its log's last line is from 2026-12-14). The driver has its own lock T/trainclip.lock and only checks free commit, not the codecarry lock.

Deletions: none. (The synthetic selftest cleans its own folder T/selftest.)
