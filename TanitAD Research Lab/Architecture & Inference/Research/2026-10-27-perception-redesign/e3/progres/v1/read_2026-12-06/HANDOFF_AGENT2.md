# HANDOFF2 - V1 glue fix + IC + score + rule (2026-12-06)

Base: mirror FETCH_HEAD 5b15672d3d1184d49fb5135eedc2f0bc499b38a3. Staged (stage/): stack/scripts/r9_e3_w12.py (base blob b66cd9fe), stack/ops/r9e3_read/r9_pr_v1.py (864c9161), stack/tests/test_r9_pr_v1.py (4673cc5b). aux/: ic_check.py, rest_run2.sh (run-side, not for the repo).

## Result: V1-M, rule rc 0 (out/V1_VERDICT.md, out/V1_EVIDENCE.json, out/rule.log). IC_PASS True (out/IC_RESULT.json, out/ic2.log).

## Defect + fix
w1_fd_vs passed population="compliant" with no mask -> Refused (score would too). Sealed text: PREREG_R9_PROGRESS_RESIDUAL sec 3 "`r9_e3_w12.py` (W1/W2, S6 compliant)"; sec 1 cites "S6 compliant GT-cruise n 1,857". Mask source: DEPLOY8_POS_step48852ema_pf_s<S>.npz (H2CN_DEPLOY8; C:/Users/Admin/w12b_tip/...); sha256 equals the plan_npz_sha256 in E3's banked read (e3read_work/pull/read/w12_s{0,1}.json: de578f0c..., 1727d098...). Mask is seed-independent: same compliant_mask_sha256 2366387b... n_compliant 3251 both seeds.
Each side keeps its OWN dump `os` plan (--b-plan-npz would replace the b plan by refcv8+H2cn's: wrong for model-vs-model). So: new keyword r9_e3_w12.build(compliant_npz=None): mask only, same row-for-row alignment check as apply_plan_npz (S6_ws/S6_clip/seed), S6_pos discarded, exclusive with b_plan_npz; default None = bit-identical (test). w1_fd_vs now REQUIRES compliant_npz (SystemExit if missing), expect_episodes kwarg; score gets --compliant-npz-s0/-s1 (required); the population record (mask sha, n) goes to sidecar V1_EVIDENCE.json.w1_population.json (the rule's evidence schema is a closed key set; I first put it inside and the rule REFUSED, so moved it out; rule untouched).
Tests: before 74 passed (5 files: test_r9_pr_v1, _rule, _train_inputs, test_r9_e3_w12, _clock); after 79 passed (+5 new in test_r9_pr_v1.py: mask+own plans with decoy S6_pos, identity, RED arm no-mask refuses, misaligned/wrong-seed npz refuses, default None bit-identical + exclusivity). Needs R9_W12_BATTERY_CODE or the repo battery dir + taniteval/ in the tree (the archive of stack alone lacks both; new tests skip without the battery).
ic_check.py had a second bug of its own: for seed 1 it passed the s1 dumps as --s2-dump-s0, so apply used seed 0's plans with seed 1's shift (first run: S2/S6 max-abs 3.24/23.9 at s1). Fixed (--s{s} flags, cell dirs S*_s{s}); not a reader bug.

## IC numbers (pass conditions as written)
os max-abs diff vs E3 dumps: S2 s0 0.0, s1 0.0 (4,754 windows); S6 s0 0.0, s1 0.0 (3,668 windows) (< 1e-4).
E3 vs E3: FD/MD/ade_m delta exactly 0, not separated, both seeds. Extra (not a pass condition): E3's FD on the sealed population reproduces its banked w12 exactly: FD 0.18417 (s0) / 0.18848 (s1), n 1,857 / 135 ep; MD 0.45683 / 0.45526, n 637 / 79 ep; mask sha + window-set sha equal.

## Bars (T1 stamp from the sealed readers; paired episode-cluster bootstrap B 2000 seed 0, delta = A - B, CI [lo,hi])
FD vs E3 raw, S6 compliant, n 1,857 windows / 135 ep:
 TS-D s0 +0.0334 [+0.0095,+0.0596] separated WORSE; s1 +0.0291 [+0.0066,+0.0542] separated WORSE (rates 0.2176 vs 0.1842 / 0.1885)
 TS-S s0 -0.0921 [-0.1525,-0.0312] separated LOWER; s1 -0.0964 [-0.1602,-0.0348] separated LOWER (rate 0.0921 both seeds)
 K-DER s0 -0.0027 [-0.0745,+0.0639] not sep; s1 -0.0065 [-0.0766,+0.0602] not sep
ade_m S2 (4,754 w / 139 ep): TS-D vs TS-S s0 +0.1202 [+0.0905,+0.1513], s1 +0.1203 [+0.0904,+0.1511], separated worse; K-DER vs TS-S s0 +0.0404 [+0.0272,+0.0555], s1 +0.0404 [+0.0270,+0.0555] worse.
K-DER vs TS-S FD: +0.0894 [+0.0485,+0.1313] / +0.0899 [+0.0486,+0.1319] (K-DER does not beat TS-S: probe valid).
O2 (h2n 5-fold CV train300 minus eval139 R2, mean over 4 S2 knots): TS-D 0.4402 (per knot 0.311/0.357/0.496/0.597) >= bar 0.20 = SIGNATURE; TS-S -0.1277, no signature.
Rule: V1-M ("O2 signature or TS-D worse than TS-S on ade_m, and TS-S lowers FD") -> PR-S scalar-only, a PI question (sec 7); V0 go flags PASS/PASS -> go to Thor True. NB TS-D is itself separated WORSE than E3 on FD at both seeds (not just "not lower").

## Deviations / caveats
* Mask path is new glue, not in the sealed text: the prereg names the instrument and population, not the mask file; the file is E3's own read's, identity proven above.
* FD gate on the V1 side uses the plain paired CI (no clock shift: both sides are E3-clock dumps; gt_source absent), unlike V0's refcv8 comparison.
* Evidence-class note: previous handoff drafted tier T0; the sealed prereg sec 3 and the readers stamp "T1 self-action open loop on logged eval139 frames (not driving performance)". Plans are E3's own dump plans shifted offline, never re-rolled; MM to choose the stamp.
* TS-S FD rate is identical (0.09208) at both seeds: scalar-only shift; plausible, not independently checked.
* Single-seed fits (fit seed 0): H-ESTIM-SEED-1; the CI answers the episode-draw question only.
* Deleted (mine, re-creatable): v1_read/tree (364 MB, = FETCH_HEAD stack + battery code + taniteval + my 3 staged edits), C:/Users/Admin/v1_read_t0 (371 MB baseline test tree), out/ic_cells_s0, ic_cells_s1 (8 MB), t0.sh/chain2.sh. Kept pull/, out/.

## Draft GOALS row (NOT inserted)
H-R9-PR-V1: V1 of sealed PREREG_R9_PROGRESS_RESIDUAL: rule V1-M (rc 0) -> PR-S scalar-only, PI question; TS-S FD lower than E3 raw both seeds (-0.092/-0.096, separated), TS-D FD separated worse (+0.033/+0.029) with ade_m worse than TS-S (+0.120) and O2 signature 0.44 (bar 0.20). Evidence class MEASURED (ours; out/V1_EVIDENCE.json, V1_VERDICT.md, IC_RESULT.json). Tier per sealed stamp: T1 self-action open loop on logged eval139 frames (offline-shifted E3 plans; not driving performance). Estimator: paired episode-cluster bootstrap B 2000 seed 0 (FD n 1,857 / 135 ep; ade_m n 4,754 / 139 ep); single fit seed, inference seeds 0/1 never pooled.
