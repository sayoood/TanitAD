# PREREG ADD160 — A5 follow-ups of the World Understanding Audit: (A) use attribution at T1-kin, (B) a size-matched near control on the lead windows

Frozen 2026-11-29 before any rollout, masked forward or read of either part. Basis: card ADD155 (rows 221-223) and its amendments; row 223 names A5 USED at T0 at all three seeds (+0.388 / +0.416 / +0.293 m/s) and AM2 names `A5-CENTRE-NOT-EXCLUDED` (+0.163 / +0.143 / +0.067, seed 2 interval [-0.012, +0.148]). Coordinator 2026-11-29: box 2 free, the Phase A follow-ups in this order: (1) A5 at T1-kin/hb0.2 on RH_s0..s2, (2) the seed-2 centre control, (3) the TRAIN-split read beside. Part (3) is a separate card, ADD161. Rows: 235 (part A), 236 (part B), hold 164. Zero training. Models: RH_s0, RH_s1, RH_s2 (`rhacc10k/inputs/RH_s<k>/ckpt_last.pt`, sha256 351bb5f2… / c387f4ce… / 0ba5d78e…, asserted at load). Inference inputs stay vision plus the model's own ego state (labels and the agent join only choose WHICH cells are masked; nothing privileged reaches the model).

## Part A — A5-T1: does masking the lead in the camera tokens change the model's OWN driving at T1-kin?

**Rollout of record:** row-a settings of card ADD139 (`H_R0K`: the model alone, form R0, readout causal_g with gain 0, `--kappa-max 0.2 --path-exec`, replan 10 steps = 2.0 s, `--nav deadreckon --scene logged --schedule periodic --limit causal`, `--dump-ticks --dump-heads --no-analyze`, box-2 GPU), the pinned tool `v8f_t1_eval.py` 61e140ed… run through the study wrapper `v8f_t1_eval_reader_rule_rzgfh.py` 373ffe72…, both unedited, on the 2,399 windows of `eval_grid_windows.json` (141 clips). Box 2 only, one job at a time, BOX2_BUSY taken by `rhacc10k/chain/chain_rhacc.sh`, everything inside `D:\tanitad\`.

**The seam (new code, the only one):** `wua/a5t1/a5t1_mask.py` imports the study wrapper by path and replaces `T.build_item` of the pinned module it loads with a function that calls the original and then masks `it["feats"]` (a copy; the shared clip array is not touched). Nothing else is replaced.

**Arms, per model seed k in {0, 1, 2}:** `A5T_M0` (the seam with an empty cell list), `A5T_ML` (LEAD cells), `A5T_MC` (CONTROL cells). 9 runs, about 25 box-2 minutes (MEASURED: an H_R0K run took 148 s).

**Which cells, per logged frame f of clip c** (`wua/a5t1/a5t1_cells.py`, from `wua/a5/wua_a5.py`'s functions imported unedited: the cylinder camera model, the per-clip mount, the 4 x 10 cell grid, the LEAD = nearest agent with x in (0, 40] m and |y| <= 2.0 m at raw frame 2f, all 8 corners in front of the camera, the CONTROL block = mirrored and shifted outward until clean of the lead and of every other agent within 50 m): frame f is MASKABLE when that rule returns both sets (`frame_cells` reason `ok`). Every tick's batch holds the 16 history frames j-15 .. j (`hmax` 16); each maskable frame gets ITS OWN LEAD cells (arm ML) or CONTROL cells (arm MC), set to the cell's mean token over all eval-141 frames (`C:/Users/Admin/wua_work/a5/cellmean.npy`, sha256 2ba1d719…, the A5 fill); a frame that is not maskable stays as logged in every arm. Unlike A5 at T0, no join lead flag is required and there is no fallback to another frame's cells. The camera frames are logged, so the agents' logged positions are where they appear in those images, whatever the ego executes.

**Touched windows:** a window is TOUCHED when at least one of the frames its three ticks read (t0-15 .. t0+20, clipped to the clip) is maskable. Only touched windows can differ between arms.

**Primary metric (per touched window i):** executed speed v(t) = |p(t) - p(t-1)| / 0.2 s along the dumped own-executed path (`cl` of the dump, 30 steps). e_L(i) = mean over the 30 steps of |v_ML - v_M0|, e_C(i) the same for MC; m_i = e_L(i) - e_C(i). Statistic = mean over touched windows; interval: episode-cluster bootstrap over clips, B 2,000, `np.random.default_rng(0)` (the A5 weights `wua_a5.boot_weights`), 2.5 / 97.5 percentile, per seed.

**Name (both outcomes committed now):** `A5T1-USED` if the lower bound > 0 at all three seeds; `A5T1-NOT-USED` if the interval contains 0 at one seed or more; a case neither covers (some interval entirely below 0 while none contains 0) is reported as `UNNAMED-BY-CARD` with its seed. HYPOTHESIS: `A5T1-USED` (T0 read USED at all three seeds). If `A5T1-NOT-USED`, the next lever (Rule Zero) is named from part A's beside cells: whether the T0 speed change is absorbed by the readout's bound or by the 2.0 s cycle.

**Four families (beside, each reported, none pooled):** pairs ML - MC (the attribution), ML - M0 and MC - M0, read by the family rule of `rhacc10k/read/read_rhacc10k.py` 0a4408b1… imported as a module, unedited: headway `headway_read_r2.py` and families `q3_read_r3.py --same-sign` (landed, unchanged, subprocess, spread arm = A5T_M0 over the three seeds), STRATEGIC by its `strategic_engine` (route goal at 30 / 50 / 80 m, third tick). LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC all four, paired episode-cluster bootstrap pooled over the three seeds. Beside name for ML - MC: `A5T1-LON-MOVES` if LONGITUDINAL reads BETTER or WORSE, `A5T1-LON-INERT` if NOT-SEPARATED, `A5T1-LON-MIXED` if MIXED. Beside numbers: the signed mean v_ML - v_M0 and v_MC - v_M0 at 2, 4, 6 s on touched windows; the headway cells U / C / F of ML - MC.

**Controls (each must read its known value, or part A is INVALID and names are withheld):**
* **kA1 identity of the seam:** A5T_M0's dump files equal the banked `rhacc10k/pull/H_R0K_s<k>` dumps (`cl`, `ol`, `fl` arrays) with max |difference| <= 1e-6 m at every seed (same box, tree, inputs; inference is deterministic, ADD155).
* **kA2 untouched windows:** on every window that is NOT touched, ML and MC equal M0 with max |difference| <= 1e-6 m.
* **kA3 the seam masks what it says:** a synthetic test (`a5t1_mask.py selftest`) on one built item: an empty list returns the item's feats bit for bit; a list of cells changes exactly those cells of exactly those frames to the fill, and the shared clip array is unchanged.
* **kA4 counts:** the seam's log counts, per arm, the items built and the frames and cells masked; M0 masks 0 cells; ML and MC mask the same frames (their touched sets are equal).
* The readers' own controls (q3's swapped pair reads minus D and its planted regression; the strategic engine's controls) pass, as in rows 210-218.

Tier: T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance. Intervals answer another draw of episodes; the three seeds carry training variance; inference variance none.

## Part B — C-NEAR: is the T0 use effect lead-specific against a block of the same size beside the lead?

**Why:** the A5 CONTROL block is mirrored about the image centre and moved outward; AM2's speed-matched no-lead windows left seed 2 open. A block of the lead's own size, in the lead's own rows, placed as near to the lead as is clean, on the SAME windows, controls the scene, the speed and the image region at once.

**Set and read:** the 323 kept A5 windows (48 clips; `C:/Users/Admin/wua_work/a5/SEL.pkl`), T0, one `forward_infer` per window and variant, `wua_a5.speed2s` (planned speed at 2.0 s), mean-token fill, all 16 history slots, dev-box CPU (`CUDA_VISIBLE_DEVICES=-1`), tool `wua/a5t1/a5_near.py` importing `wua_a5` unedited.

**NEAR block, per history slot:** from that slot's LEAD cells L (as in SEL.pkl), the block L shifted horizontally by s columns as one block, s in {±1, ±2, …, ±9}, valid when every column stays in 0..9, it shares no cell with L and no cell with any other agent within 50 m (the A5 occupied rule, on that slot's own frame); the valid s with the smallest |s|; a tie goes to the block whose mean column is nearer 4.5, then to s > 0. A slot with no valid s takes the current frame's NEAR block; a window whose current frame has none is excluded and counted.

**Metric:** n_i = |dv(LEAD)(i)| - |dv(NEAR)(i)|, mean over windows, episode-cluster bootstrap over clips (B 2,000, rng 0), per seed. **Name:** `A5-LEAD-SPECIFIC-NEAR` if the lower bound > 0 at all three seeds; `A5-NEAR-NOT-EXCLUDED` otherwise. Beside: signed dv(NEAR), the mean |column shift|, the share of windows whose NEAR block is nearer column 4.5 than the A5 CONTROL block, and the same read under zeroing.

**Controls:** kB1 an empty cell list gives dv exactly 0.0 (bit-identical traj30) on every window; kB2 the LEAD variant reproduces A5's banked dv(LEAD) per window (`RESULT_A5_s<k>_arrays.npz`) with max |difference| <= 1e-6 m/s; kB3 a synthetic test of the shift rule (a known lead block, a known occupied cell). A failing control makes part B INVALID.

Tier T0 (world-model and planner diagnostic on logged frames, never driving performance). Four families do not apply to part B (no rollout).

## Limits (stated before data)

One corpus (eval-141; 139 clips with agents and extrinsics); the cell mapping rests on the cylinder, mount and pooling assumptions of IMPL_A5 (its c10 manipulation check passed); the mean-token fill is out of distribution for the adapter to an unknown degree; at T1-kin the lead does not react and the camera is logged, so a masked lead that the ego then approaches is still the logged image; the lead is the nearest in-corridor agent, any class. Box-2 copies of the run folders are deleted after a pull verified by sha256 lists; the dev-box pulls stay until banked.
