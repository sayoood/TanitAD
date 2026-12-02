# RUNBOOK_X2X3 -- X2 (H-NT-DECIDE-1 read of nt-a1-s0 / theta_DEC) and X3 (bev_wp gate knockout), Thor, after E3

Written 2026-12-02 by the EvalFlyWheel build agent. **Nothing here was executed**: no GPU, no Thor write, no push. Every script is `bash -n` / pytest checked
only. Register row: `D-REFC-DDGAP-1`. PI approval: "Go, first free GPU" (2026-12-02, chat). The frozen prereg for X2 is `PREREG_NT_DECIDE.md` +
`PREREG_NT_DECIDE_AMENDMENT1.md` + `AMENDMENT_ACK_NT.txt` (L_D = **84.5**) in `Research/2026-10-21-nt-decide/`; **it is followed exactly and not changed.**
X3's prereg is `PREREG_X3.md` (DRAFT: the Master Mind freezes it BEFORE any number exists).

Evidence classes: MEASURED (artifact named) / PUBLISHED / INHERITED (not re-verified here) / ESTIMATED (basis stated).
Tier of every number produced: NAVSIM v1.1 PDMS, non-reactive open-loop plan scored against logged agents (T1-family, not closed loop), one backend (Thor CUDA roll, Thor CPU scorer).

## 0. State found (probed 2026-12-02, Thor read-only: ls / cat / df only)

| fact | value | class |
|---|---|---|
| A1 run dir | `/home/nvidia/r8ns/nt/runs/nt-a1-s0/`, `summary.json`: `done: true`, `final_step 12478`, `zerograd_gate PASS` (re-gate 2026-10-26 21:29) | MEASURED |
| A1 snapshots present | `ckpt_ema_{0,1560,3120,5000,6239,9359,12478}.pt` and RAW `ckpt_{0,1560,3120,5000,6239,9359,12478}.pt` (403 MB each). **`5000` is NOT in the prereg set: ignore it.** | MEASURED |
| A1r (seed 1) | **not trained** (only `nt-a1-s0` exists). Needed only under PREREG 4.3 (boundary band) | MEASURED |
| A0 = theta_DEC | `/home/nvidia/r8ns/navtrain_sel/wiseft/ckpt_mod2/ckpt_wiseft_mod2_DEC.pt` (md5 `dad4cb5b4fb316922b4e9a7e85cee8f8`; the file's md5 is checked by the scripts) | MEASURED path, md5 INHERITED from PREREG 2 |
| refcv8 EMA-48,852 | `/home/nvidia/r8ns/ckpt/ckpt_ema_48852.pt` (md5 `b4364029b68f29a33eeb4aebbbbd002b`); banked navtest read `r8nt_s48852e_R8_LEGAL{,_s1}` under `/home/nvidia/r8ns/navtest_read/full/scores_navtest/` | MEASURED |
| E3 done-marker | `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/summary.json` has `"done": true`, `"final_step": 73280` (`stack/ops/r9e3_read/r9e3_read_env.thor.sh:8`) | READ from source |
| K1 / K2 on the FINAL labels | `/home/nvidia/r8ns/nt/labels/a1_controls/CONTROLS_B_final.json`: `K1 true, K2 true, ALL_OK true`, mutation arms recorded | MEASURED |
| Thor `/` | 937 G, **25 G free** (98 %) at 2026-12-02 | MEASURED |
| bridge config for A1 | `$R/ckpt/config.json` (refcv8 launch config; A1 keeps the architecture, `nt_k0_bridge.sh` header) | READ |
| GPU lock | `/home/nvidia/refcv7_post/thor_gpu.lock` (`flock -o`, blocking) + `nvidia-smi` empty + no `python` of user nvidia | READ |

### The camera question: does the bridge feed nt-a1 its NAVSIM front-120 L0/F0/R0 stitch?  **YES, the unchanged refcv8 bridge does.**
`refcv8_bridge.py` header: `frames 416x1024 CYLINDRICAL 3-camera re-stitch of CAM_L0/F0/R0 (f_ref 488.924 px, hfov 120.000 deg) ... ST: every 10 Hz slot <- t0`.
nt-a1 was trained on exactly that feed: INTERFACE.md sec. 3 (`raw rows 2-9: t0 stitch (ST)`, poses by calling the bridge's `ego_history_poses`), and control K1 pins
train feed == bridge feed (frame sha16, poses <= 1e-6, nav, speed row `(0,0)`, lift grid <= 1e-5), **MEASURED ALL_OK** on the final labels. The bank the bridge reads
(`$NT/frame_bank`, navtest; `$N/frame_bank`, navtrain sample) is the same 416x1024 bank layout. **No new bridge code is needed for X2.** (The refcv8 PhysicalAI
input is a single front 120 deg camera at 416x1024; nt-a1 trains on the L0/F0/R0 re-stitch of the same size, so the inference seam is shared.)

### Gaps (code missing or unverified), and what covers each
| # | gap | covered by | status |
|---|---|---|---|
| G1 | no committed code for A1's snapshot selection, F_inf, plateau rule, the PREREG 4.1 table, D / D_M | `code/nt_decide_rules.py` (pure functions, 5 tests green) | **BUILT here** |
| G2 | single-checkpoint, 2-seed navtest read script (the refcv8 kit hard-wires EMA-48,852 and RT/PRIV arms) | `code/x2x3_navtest_read.sh` (derived from `r8nt_wiseft_LAUNCH.sh`, bash -n only) | **BUILT, never run: first use is the smoke in step 9** |
| G3 | rolling arbitrary A1 snapshots on the navtrain sample (only `nt_k0_bridge.sh` does it, for step 0) | `code/x2x3_roll_sample.sh`, `x2x3_score_sample.sh` | **BUILT, never run** |
| G4 | the dev-box reader that joins A1 / A0 / REFe CSVs, runs the **three-arm paired log-cluster bootstrap (B 2000 seed 0)** and writes the verdict JSON. Precedent: `wiseft/mod2/code/wisemod2_read.py` (`B.read_scores_csv`, `B.pair_record`) | **NOT BUILT.** Spec in step 12 | **OPEN, ~100 lines, needs a builder** |
| G5 | PREREG 4.1 has **no row** for "P >= 84.5 but A1 - A0 not separated at both clusters" | `nt_decide_rules.verdict` returns `UNSPECIFIED_...`; the MM must rule BEFORE the read (see Decisions) | **OPEN, MM** |
| G6 | `nt_k0_bridge.sh`, `nt_controls.py`, `nt_common.py` are not found on Thor under `/home/nvidia/r8ns/nt` (find, depth 3) | ship copies into the kit dir (step 0) | ship |
| G7 | whether `--arms R8_BLIND` is accepted with `--split navtrain` (K5): the navtest launch uses it only for warmup | smoke it first (step 7, `--limit`-free but 2,089 rows, 12 min) | UNVERIFIED |
| G8 | A1r is not trained; PREREG 4.3 requires it when P is within +-1.0 of 84.5 or 75.0 | `/home/nvidia/r8ns/nt/runs.d/nt-a1r-s1.argv.json` exists in the repo (`stack/ops/runs.d/nt-a1r-s1.argv.json`); ~31 Thor-h of training | **PI compute decision after the read** |
| G9 | R8_PRIOR/PRIOR_ha0p, STOP, CV floors "on the same tokens" (PREREG 3): the banked refcv8 read already holds PRIOR_ha0p and the STOP csv for the identical 12,146 tokens | reuse `r8nt_s48852e_PRIOR_ha0p` and `$X/controls/STOP_navtest.csv`; CV: official scorer, `r8nt_score.py --arm CV=CV` (+7 min CPU) | reuse |

## Step 0. Ship the kit (the Master Mind; dev box -> Thor)  [0 GPU, ~30 MB]
After landing the hold, copy to **`/home/nvidia/r8ns/code/x2x3/`** (LF endings; `git -c core.autocrlf=false archive`, never a CRLF copy):
`x2x3_env.sh x2x3_roll_sample.sh x2x3_score_sample.sh x2x3_navtest_read.sh x2x3_after_e3.sh gate_knockout.py nt_decide_rules.py x3_identity_check.py`
plus, unchanged from the NT package (`Research/2026-10-21-nt-decide/build/trainer/code/`): `nt_k0_bridge.sh nt_controls.py nt_common.py nt_k6.py`.
Then on Thor (read-only check): `bash /home/nvidia/r8ns/code/x2x3/x2x3_after_e3.sh --dry` prints which gates are met. **Do not start the waiter before step 1.**

## Step 1. Freeze and go  (the Master Mind; 0 GPU)
1. Freeze `PREREG_X3.md` (commit sha), rule on G5 (Decisions below), choose the order against the E3 read roll (Decisions below).
2. Write `/home/nvidia/r8ns/nt/AMENDMENT_ACK_X2X3.txt`: the PI go text ("Go, first free GPU", date), the blob shas of `PREREG_NT_DECIDE.md`, `..._AMENDMENT1.md`,
   `AMENDMENT_ACK_NT.txt`, `PREREG_X3.md`, and the G5 ruling. `x2x3_navtest_read.sh` REFUSES without it (`ZZREFUSE_no_go_ack`); the selection rolls do not need it (sample reads are not navtest).
3. Start the waiter: `cd /home/nvidia/r8ns/nt/x2x3; nohup setsid bash /home/nvidia/r8ns/code/x2x3/x2x3_after_e3.sh > after_e3.out 2>&1 < /dev/null &`.
   It waits for the E3 marker + an idle GPU, runs preflight (md5s, 12 A1 snapshot files, sample inputs, kit present, disk >= 15 G, ACK present), prints `ZZX2X3_PREFLIGHT_PASS`, then runs step 2.
   STOP: any `ZZREFUSE_*` in `after_e3.out` = nothing ran; read the line, fix, restart. Waiting costs no tokens.

## Step 2. K0, the warm-start identity (GPU)  [ESTIMATED 35 min GPU; basis: 4 rolls x 2,089 rows x 0.19 s + loads]
Run by the waiter: `bash x2x3/nt_k0_bridge.sh /home/nvidia/r8ns/nt/runs/nt-a1-s0` (unchanged NT script; touches `NT_LAUNCH_PENDING`, takes the GPU lock itself).
Output `/home/nvidia/r8ns/nt/k0_bridge/K0_BRIDGE.json`, marker `ZZK0_PASS`. **REFUSE/STOP if `ZZK0_FAIL` or any `ZZREFUSE_*`: no verdict is written (PREREG 6).**
CPU half (nice 19, after the roll): `NT_TREE=/home/nvidia/r8ns/nt/launch_tree $PY x2x3/nt_controls.py k0-weights --theta-dec $THETA_DEC --ckpt0 $A1RUN/ckpt_0.pt --ema0 $A1RUN/ckpt_ema_0.pt --out $X23/K0_weights.json` -> exit 0.
K0 passing also fixes A0's sample PDMS at the banked **76.36 / 75.68** (bit-identical rows); A0 is **not** re-rolled on the sample.

## Step 3. Selection rolls on the registered navtrain sample (GPU)  [ESTIMATED 1.6 h EMA only; 2.7 h with RAW. basis: 0.19 s/fwd MEASURED A-R8-NS1 x 2,089 x 2 seeds x 5 = 20,890 fwd + ~3 min per invocation]
```bash
cd /home/nvidia/r8ns/nt/x2x3; K=/home/nvidia/r8ns/code/x2x3; A1RUN=/home/nvidia/r8ns/nt/runs/nt-a1-s0
for s in 1560 3120 6239 9359 12478; do bash $K/x2x3_roll_sample.sh ema$s $A1RUN/ckpt_ema_$s.pt R8_LEGAL,R8_LEGAL_s1; done   # EMA first: priority order
for s in 1560 3120 6239 9359 12478; do bash $K/x2x3_roll_sample.sh raw$s $A1RUN/ckpt_$s.pt R8_LEGAL,R8_LEGAL_s1; done       # RAW: reported beside, never chosen
# run the two loops as ONE nohup'd shell (nohup setsid bash -c '...' > rolls.out 2>&1 < /dev/null &). Each call re-takes the GPU lock.
```
Output per snapshot: `$X23/sample/<tag>/bridge/seam_R8_LEGAL{,_s1}.npz` + `READY_*`; markers `ZZWROLLED_<tag>_<arm>`. STOP if any `ZZREFUSE_*` (K0/KD on CUDA, post-gate: 2,089 rows, 0 missing, 0 stand-ins).
Disk ESTIMATED 0.1 GB (seams 5.2 MB MEASURED for 12,146 rows; sample rows ~8 MB). Checkpoints are read in place, never copied.

## Step 4. Score the sample seams (CPU, overlaps step 3)  [ESTIMATED 3-8 min per seam; ~1-1.5 h for 20 (EMA 10 first); basis: the wiseft score loop, no timing banked]
`for s in 1560 3120 6239 9359 12478; do for a in R8_LEGAL R8_LEGAL_s1; do bash $K/x2x3_score_sample.sh ema$s $a; done; done` (then raw). Marker `ZZSCORED_r8sel_<tag>_<arm>`; assert on
`$X23/sample/scores/<label>/<label>.counts.json` `"status": "PASS"` (never the rc). Start only when `/proc` shows no GPU roll needs the CPU cores (the roll uses 6 threads;
`nice -n 19 ionice -c3` is already inside the script, and MemAvailable must be >= 35 GB as for `thor_pool`).

## Step 5. Selection, F_inf, plateau (dev box or Thor CPU, seconds)
Pull `$X23/sample/scores/` (CSV + counts.json only, <50 MB). Per snapshot the two-seed sample PDMS = `100 x mean(PDMS column)` of each seed's CSV (`navsim_bars8.read_scores_csv`).
Write `snaps.json` `{"ema": {"1560": [s0, s1], ...}}` and run `python nt_decide_rules.py select --json snaps.json`. It returns `chosen_step` (highest two-seed EMA mean, tie -> earlier), `F_inf`
(mean over the 5 EMA of |s0-s1|), `plateau_holds` (EMA 12,478 - EMA 6,239 <= max(2 F_inf, 1.0)). **The chosen step is final; RAW never chosen.** Keep `snaps.json` + the output as `SELECTION.json`.

## Step 6. K5, K6, K7 (the controls that must read their known values before ANY navtest read)
* **K7** (CPU, nice 19, Thor or dev box): `NT_TREE=... $PY nt_controls.py k7-trunk --theta-dec $THETA_DEC --snapshots $A1RUN/ckpt_ema_{1560,3120,6239,9359,12478}.pt --metrics $A1RUN/metrics.jsonl --grad-share-at 1000,6250,12450 --out $X23/K7.json`. Expect drift > 0; P-GRAD rows present (metrics has `gs_*` rows).
* **K6** (CPU): `$PY x2x3/nt_k6.py --out $X23/K6.json` on the chosen snapshot's CSV (`--csv`); self-pair delta exactly 0.0, CI [0,0]; shuffled pairing widens.
* **K5** (GPU, ~12 min ESTIMATED): `bash $K/x2x3_roll_sample.sh a1blind $A1RUN/ckpt_ema_<chosen>.pt R8_BLIND` then score it (step 4 form): PDMS must be **< STOP 67.57** (PREREG 6, K5). Clause 2: `X2X3_MUTATION=wrong_token bash $K/x2x3_roll_sample.sh a1wrongtoken $A1RUN/ckpt_ema_<chosen>.pt R8_LEGAL`, score it: **turn-cell PDMS must be below the unmutated chosen snapshot's turn-cell PDMS** (turn cell = tokens whose `nav_cmd` is TURN_L/TURN_R in the rows). G7: if `R8_BLIND` is refused on the navtrain split, **STOP** and report; do not substitute.
* K1-K4, K8 are pre-launch controls already on disk (CONTROLS_B_final ALL_OK; gate PASS token `nt/gate_009d1cbad678_nt-a1-s0/PASS_009d1cbad678.json`); preflight only re-asserts the files exist.
**GATE: navtest is read only if K0, K5, K6, K7 all passed (PREREG sec. 5/8). Any FAIL: STOP, write `X2_STOPPED.md` naming the control; no verdict.**

## Step 7. A1 smoke on the navtest launch path (GPU, ~6 min ESTIMATED)  [first run of the new launcher]
`bash $K/x2x3_navtest_read.sh a1 $A1RUN/ckpt_ema_<chosen>.pt $(md5sum ... | cut -c1-32) none SMOKE20` -> `ZZNAVTESTDONE_a1`, 20 rows x 2 arms, post-gate empty. `<chosen>` MD5: compute on Thor with `md5sum` (cat/md5sum are file reads). Any `ZZREFUSE_*` = STOP and fix the launcher; this is VALIDATION ONLY and its numbers are never quoted.

## Step 8. The ONE navtest read of A1 and of A0 (GPU)  [ESTIMATED 1.4 h each = 24,292 fwd x 0.19 s + overhead; 2.8 h both. Rows ~49 MB per arm MEASURED -> ~0.2 GB]
```bash
bash $K/x2x3_navtest_read.sh a1 $A1RUN/ckpt_ema_<chosen>.pt <md5> none FULL      # -> ZZNAVTESTDONE_a1   (inference seeds 0 and 1 = arms R8_LEGAL, R8_LEGAL_s1)
bash $K/x2x3_navtest_read.sh a0 $THETA_DEC dad4cb5b4fb316922b4e9a7e85cee8f8 none FULL   # -> ZZNAVTESTDONE_a0
```
Refused without the ACK, without md5 equality, on non-idle GPU, < 15 GB free, or if the post-gate finds a stand-in row, a partial seam, KPR != PASS or a non-LEGAL feed. **No second navtest read of A1** (PREREG 5) except A1r under 4.3.

## Step 9. Score on the Thor CPU backend (CPU, ~15-20 min per checkpoint ESTIMATED; basis: A-R8-NS1 ~45 min for 24 jobs / 6 arms, <= 4 at a time)
```bash
X=/home/nvidia/r8ns/navtest_read; NX=/home/nvidia/r8ns/code/navtest_read; O=/home/nvidia/r8ns/nt/x2x3/navtest/a1; B=$O/bridge_navtest; S=$O/scores_navtest   # repeat with a0
A="--arm R8_LEGAL=$B/seam_R8_LEGAL.npz --arm R8_LEGAL_s1=$B/seam_R8_LEGAL_s1.npz"
python3 $NX/r8nt_score.py jobs --prep $X/prep --scores $S --tag a1 $A --out $O/score_jobs.jsonl     # QQJOBS
cd $S && OMP_NUM_THREADS=6 nohup setsid python3 /home/nvidia/navsim-thor/code/thor/thor_pool.py --jobs $O/score_jobs.jsonl --state $O/pool_state.json > $O/pool.out 2>&1 < /dev/null &
# done when `tail -c 40 $O/pool.out` reads ZZ<n>-0-0-0-<GB>ZZ ; then
python3 $NX/r8nt_score.py finalize --prep $X/prep --scores $S --tag a1 $A --order-ref $X/controls/STOP_navtest.csv     # QQFIN: PASS, rows_jsonl_tokens 12146
```
Assert on `<S>/r8nt_a1_R8_LEGAL/..counts.json`, never on an rc. Label `r8nt_<tag>_<arm>` (the A-R8-NS1 pattern, e.g. banked `r8nt_s48852e_R8_LEGAL`). Floors (STOP, PRIOR_ha0p): **reuse** the banked
`r8nt_s48852e_PRIOR_ha0p` and `$X/controls/STOP_navtest.csv` (same 12,146 tokens, same backend, MEASURED); CV: `--arm CV=CV` once.

## Step 10. Pull to the dev box  [ESTIMATED 0.5 GB]
`ssh -n tanitad-thor 'cd /home/nvidia/r8ns/nt/x2x3 && tar -cf - navtest sample/scores' | tar -xf - -C <dev dir>` (Git Bash, relative paths). Keep `SELECTION.json`, `K*.json`, the logs.

## Step 11. The four metric families (dev box, CPU), mirroring A-R8-NS1 and PREREG sec. 3
Per-arm family block: `refcv7-standard-tests/navsim/code/families7.py` on each seam (as for the six banked refcv8 seams). **Paired, per family, never pooled:**
`FlyWheels/.../2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py --inputs <navtest_inputs.json.gz> --seam-a <A0 seam> --seam-b <A1 seam> --name-a A0_s0 --name-b A1_s0 --label "A1 minus A0 navtest s0" --out ...` for both seeds, and A1 - PRIOR_ha0p (`$X/full/bridge_navtest/seam_PRIOR_ha0p.npz`) both seeds.
Per family (PREREG 3): LONGITUDINAL speed / along-track / accel MAE (**distance keeping UNAVAILABLE, no lead track on the NavSim bridge, n = 0**); LATERAL heading, cross-track, **pair-masked** yaw rate, curvature (**the unmasked yaw rate is inadmissible on NavSim**);
TACTICAL trajectory-derived lat / lon decision agreement; **STRATEGIC: UNAVAILABLE, n = 0, stated per PREREG sec. 3 (`--no-strategic`; NavSim scores no strategic decision; the bridge has no strategic output). Never silently omitted**; ADE over the 8 poses. Controls P1/P2/P3 in each file must pass or it reads INCOMPLETE.
Also PDMS sub-scores NC/DAC/TTC/EP/C, the straight- and turn-command cells, and the PhysicalAI eval139 forgetting monitor from `metrics.jsonl` (reported, never gating). Tier stamp on every table: **T1-family, NAVSIM v1.1 open loop, Thor CUDA/Thor CPU**.

## Step 12. The verdict JSON (dev box; G4 builder needed)
**Spec for `x2_read.py` (to build, modelled on `wisemod2_read.py`):** load A1 (both seeds), A0 (both seeds), REFe's CSVs `refe_stage2_p2_full` and `refe_stage2_p2s1_full`, `refe_navtest_final_routefix` (PREREG 4.2 names them) through `navsim_bars8.read_scores_csv`; P = mean over inference seeds of A1's `100 x mean PDMS`; P_A0 likewise;
`navsim_bars8.pair_record(a, b, toks, clusters, cfg)` (single-stage, B 2000, seed 0, cluster `log_name`, sensitivity `nuplan_drive`, >= 8 clusters) for A1 - A0 -> `sep_log`, `sep_drive`; the plateau flag from `SELECTION.json`;
then `nt_decide_rules.verdict(P, P_A0, sep_log, sep_drive, plateau)` with `L_D = 84.5`; write `VERDICT_X2.json` with P, P_A0, the verdict, `needs_A1r_replicate`, D, D_M, residual, the three variances named (episodes/logs = the bootstrap; inference = F_inf; training = A1r if trained), and the A1 - A0 and A1 - PRIOR family rows. Controls: self-pair 0.0 / [0,0]; A0 sample 76.36/75.68 reproduced by K0.
If `needs_A1r_replicate` is True: the verdict is **PROVISIONAL**; the next lever is training A1r (G8, PI compute) and re-applying 4.1 to the two-seed mean. Per RULE ZERO a SENSORS/BACKBONE or BOTH verdict is a waypoint: the next arm named in PREREG 4.2 (port the PDM scorer / adopt REFe backbone / A2 E-FOV) is executed or its blocker named in the same report. UNDERTRAINED -> 4-epoch extension (PI compute).

## Step 13. X3 (after step 8's A1 read exists; the A1 arm uses the SELECTED snapshot)
| # | command | gate | cost |
|---|---|---|---|
| X3-0 identity control | `bash $K/x2x3_navtest_read.sh r8id $R8_EMA b4364029b68f29a33eeb4aebbbbd002b off SMOKE20` then (python3 on Thor) `python3 $K/x3_identity_check.py --new $X23/navtest/r8id_SMOKE20/bridge_navtest/rows_R8_LEGAL.jsonl --banked $X/full/bridge_navtest/rows_R8_LEGAL.jsonl --out $X23/X3_identity.json` and the same with `--mutate` (must exit 3) | `ZZX3ID_PASS` (max abs delta <= 1e-3, expected 0.0). FAIL = the banked unknocked rows are not reproducible on this wrapper: **STOP X3 and re-roll the unknocked refcv8 arm in the same wrapper (`... r8off $R8_EMA <md5> off FULL`, +1.4 h) and pair against that instead** | ~6 min GPU |
| X3-1 refcv8 knockout | `bash $K/x2x3_navtest_read.sh r8knock $R8_EMA b4364029b68f29a33eeb4aebbbbd002b on FULL` | `ZZNAVTESTDONE_r8knock`; `x3_knockout_record.json` in the out dir: `n_gates 4`, all `gates_after` 0.0 (the launcher asserts it: `ZZREFUSE_x3_record`) | 1.4 h GPU ESTIMATED |
| X3-2 A1 knockout | `bash $K/x2x3_navtest_read.sh a1knock $A1RUN/ckpt_ema_<chosen>.pt <md5> on FULL` | same | 1.4 h GPU |
| X3-3 score | step 9 with tag `r8knock` / `a1knock` | counts PASS | ~15-20 min CPU each |
Unknocked arms: refcv8 = banked `r8nt_s48852e_R8_LEGAL{,_s1}` (57.84 as quoted in D-REFC-DDGAP-1); A1 = step 8's `a1`. Read: paired log-cluster bootstrap (same `pair_record`) per seed and PDMS mean, the inference floor = mean |s0 - s1| per arm, then `nt_decide_rules.x3_outcome(cost, separated, floor)`; PREREG_X3 gives both outcomes' meaning. Families for X3 pairs (knocked - unknocked) as in step 11.
The knockout wrapper never edits the trainer or the banked bridge: it replaces the module attribute `refcv8_bridge.load_refcv8` in its own process.

## Totals (ESTIMATED; basis in each step)
| | GPU h | CPU h (overlappable) | Thor disk | wall (serial GPU) |
|---|---|---|---|---|
| X2: K0 + selection (EMA+RAW) + K5 + smoke + A1 + A0 | 0.6 + 2.7 + 0.2 + 0.1 + 2.8 = **6.4** (5.3 if RAW skipped) | ~3 | ~0.7 GB | ~7-8 h |
| X3: identity + 2 knockouts | 0.1 + 2.8 = **2.9** (+1.4 if the identity fails) | ~0.7 | ~0.4 GB | ~3 h |
| **both** | **~9.3 GPU-h** | **~3.7** | **~1.1 GB new** (needs >= 15 G free by the launcher's gate; 25 G measured free) | **~10-11 h** |
Disk basis: MEASURED file sizes of the banked A-R8-NS1 read (rows 49 MB/arm, seams 5.2 MB). Nothing large is copied: checkpoints are read in place; all outputs go under `/home/nvidia/r8ns/nt/x2x3/`.
After the reads, and only once the numbers are banked (pushed + verified), delete this runbook's own scratch (`$X23/sample/<tag>/bridge/rows_*.jsonl`, `$X23/navtest/*/bridge_navtest/rows_*.jsonl` after the dev-box pull is sha256-verified) per the standing delete rule; log path + size in the handoff.

## Decisions the Master Mind must make before the go
1. **Order vs the E3 read roll** (`stack/ops/r9e3_read`, also GPU-gated by the same lock): "first free GPU" is ambiguous when E3 finishes. Recommend X2 first through step 6 (it is the larger open claim and its controls are cheap), but this is the MM's call.
2. **G5**: what verdict if P >= 84.5 and A1 - A0 is not separated at both clusters (PREREG 4.1 has no row)? Rule it now, before any number.
3. **RAW snapshots** (2.7 h vs 1.6 h): PREREG 5 says all are read and RAW is reported beside. Recommend: run EMA first, RAW last, and do not hold the navtest read for RAW.
4. **A1r** (31 Thor-h): only if 4.3 triggers; PI compute decision after the read.
5. X3 A1 arm waits on the X2 selection (sequential), unless the MM prefers the final EMA-12,478 (a deviation from "A1's chosen snapshot" that the prereg would have to state).
