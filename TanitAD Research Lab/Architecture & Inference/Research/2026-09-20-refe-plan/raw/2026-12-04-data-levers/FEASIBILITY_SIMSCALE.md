# FEASIBILITY_SIMSCALE: cost and route of a targeted SimScale subset for REFe (read-only, 2026-12-04)

Evidence classes: **M** MEASURED (probe today, source named) / **P** PUBLISHED (cited) / **E** ESTIMATED / **U** UNVERIFIED / **I** INHERITED (not re-verified).
Metadata only. HF tree API, README, GitHub text files, the 10 per-round `*_sensor_blobs_hist.json` index files (0.5-1.8 MB each). **One exception, disclosed:** a 256 KB HTTP range probe of the head of `simscale_pdm_v1.0-4_sensor_blobs_hist_32.tar.gz` (to read tar member names), deleted at once. No shard, pickle, reward file or sensor file was downloaded. No token used. Code: `probe_simscale_tokens.py` (same folder).

## 0. Headlines for the PI decision
1. **"237K scenes" is NOT 237K distinct scenes.** M: the five planner-based rounds (`pdm_v1.0-0..4`) hold 65,026 + 55,471 + 46,261 + 38,412 + 32,202 = **237,372** scenes, which equals the paper's "237K" (P, DriveZero Sec. 3.2 / Table A12, "100K navtrain + 237K SimScale scenes"; that the paper means exactly the pdm rounds is E). But the rounds are **nested**: every round-k+1 base token is also in round k (M, set test), so there are only **65,026 distinct base navtrain tokens** (1,140 of navtrain's 1,192 logs, M). Scene id = `<base token>-00<round>`; the same real scene is re-simulated once per round.
2. **Sensor data cannot be subset by scene, log, camera or frame at the HF level.** Hist data is stored as ~9.4 GB `tar.gz` shards of 1,000 scenes in token-hash order (M). Any subset costs whole-shard egress; selection happens while streaming (`curl | tar -xz` with a member filter). Target-type filtering saves disk, not bandwidth.
3. **The three failing scene types are not a rare slice.** They are ~62 % of SimScale scenes (E, from a 7,256-token overlap sample, CI [0.585, 0.648]), almost the same as their 63.5 % share of navtrain. Targeting by type removes only ~38 % of the scenes, so the cost lever is how many shards are pulled, not which types.
4. **Our teacher harness cannot roll SimScale scenes as is** (needs a nuPlan DB per log; see Q4). Cheapest label route first: SimScale's own pseudo-expert future + our metric-cache scorer labels.
5. **Recommendation:** pull 20 shards of `pdm_v1.0-0` (about 191 GB egress incl. metadata, ~6.4 GB kept) onto a pod, as a pre-registered dose/replicate/matched-control experiment (Q6). Do not pull a full round or the 2.2 TB before it reads.

## Q1. Layout (M unless stated)
- Repo `OpenDriveLab/SimScale` (3.73 TB). Per round folder `SimScale_data/synthetic_reaction_{pdm,recovery}_v1.0-{0..4}/` holds: `*_meta_datas.tar.gz`, `*_sensor_blobs_hist.json` (shard -> scene-id list), `*_sensor_blobs_fut.json` (fut sensors point to the mirror), and a folder `*_sensor_blobs_hist/` of shards `..._hist_<i>.tar.gz`.
- Mirror `OpenDriveLab-org/SimScale`: tree shows only `*_sensor_blobs_fut` (checked for pdm-0). **Hist is not in the mirror.** Fut is not needed ("hist alone suffices", P README).
- Shard = **1,000 scenes**, contiguous in sorted token-hex order (pdm-0 shard 0 = `0000be0b..` to `03dc19e4..`; last shard 26 scenes). Token hex is a nuPlan hash, so a shard is a quasi-random sample of base tokens (U: type balance per shard not tested).
- Shard size min/median/max (pdm-0, 66 shards): 0.24 / 9.38 / 9.43 GB. **9.37 MB per scene** (609.1 GB / 65,026), flat across rounds (9.27-9.41 MB).
- Inside a shard (range probe, M): `SimScale/<round>/sensor_blobs_hist/<token>-00<r>/<CAM>/<file>.jpg`; first jpg 294,916 B. 9.37 MB / 0.295 MB = ~32 images per scene = 8 cameras x 4 history frames (E; README says 2 s history at 2 Hz). The 4 REFe cameras (CAM_F0/L0/R0/B0) are 4 of the 8 dirs (CAM_B0 seen, others U); the current frame is the last of 4 (file names are hashes, so which file is current must come from the meta pkl `cams[*].data_path`).
- **Useful unit** (4 cams, current frame): 4 x 0.295 MB = **1.18 MB/scene at source** (E, one measured jpg), **~0.32 MB/scene** after resize to 960x512 and jpeg q~90 (E, scaling of the 159-303 KB 1920x1080 jpgs in FEASIBILITY_LEVEL2). Raw uint8 960x512x3x4 = 5.9 MB/scene (arithmetic).
- Bytes per useful byte: 9.37 / 1.18 = **7.9x** at source (29x vs the resized jpg). A tar.gz is not seekable, so per-camera or per-frame download does not exist.
- Per-round table (M, from the HF tree and the hist json files):

| round | scenes | shards | hist GB | meta tar GB | rewards pkl GB |
|---|---|---|---|---|---|
| pdm-0 | 65,026 | 66 | 609.1 | 3.32 | 19.3 |
| pdm-1 | 55,471 | 56 | 518.3 | 3.12 | 16.5 |
| pdm-2 | 46,261 | 47 | 430.6 | 2.55 | 13.7 |
| pdm-3 | 38,412 | 39 | 356.6 | 2.09 | 11.4 |
| pdm-4 | 32,202 | 33 | 298.5 | 1.74 | 9.6 |
| **pdm total** | **237,372** | 241 | **2,213** | **12.8** | 70.5 |
| recovery-0..4 | 44,866 / 35,900 / 27,872 / 21,677 / 16,973 = 147,288 | 148 | 1,382 | 8.4 | 43.7 |

README "Logs" column (9.9 GB for pdm-0) is metadata size, not a log count; README sizes are GiB-ish (569 vs 609.1 GB measured). Recovery set is a subset of pdm-0's base tokens (42,487 of 44,866 shared, M).

## Q2. Mapping scene -> base navtrain scene (M)
- Scene filter yamls (`navsim/planning/script/config/common/train_test_split/scene_filter/synthetic_reaction_*.yaml`, 1.4-5.5 MB text) list `log_names` as `<base log>-<16-hex token>-00<r>`. The hex token equals the base navtrain token (checked: `0a678d2136b35b56` is the first pdm-0 entry and a key of our `frame_index_564.json` under the same base log). The hist json tokens equal the yaml tokens exactly (65,026 = 65,026).
- pdm-0: 65,026 distinct base tokens in 1,140 logs, all 1,140 in navtrain's 1,192 logs (navtrain.yaml). Max 794 scenes in one log.
- In the metadata pkl, `SceneMetadata` carries `corresponding_original_scene` and `corresponding_original_initial_token` (`navsim/common/dataclasses.py:306-314`, P/M code read), plus `map_location`. So the mapping is also in the meta tar. Not needed for targeting because the yaml name already encodes it.
- Pseudo-expert families: `pdm` (planner-based, 5 rounds, 237,372) and `recovery` (5 rounds, 147,288). Per-round counts in the Q1 table. Whether round r differs from round r-1 by a deeper reaction chain or a re-seeded sim: U (README says only "Sim. Round").

## Q3. Targeting by failing type (E, computable from our own navtrain metadata, no download)
Types from `SELECTOR_LAB.md` (cmd x speed at t0: STRAIGHT/TURN x STOP <0.5, SLOW [0.5,4), MID [4,9), FAST >=9 m/s). Failing set = STRAIGHT/MID, TURN/MID, TURN/SLOW (70 % of C1 navtest regret there: 37+19+14, M, SELECTOR_LAB).
Method: the 11,813-token navtrain T0 sample (`datascale/run1/index_185_sealed.csv` + `F:/safehead_cache/dump/*.dump.npz`, cmd and ego speed) intersected with SimScale base tokens. 7,256 of 11,813 (61.4 %) are in pdm. Caveat: the 185-log sample's selection rule is U, and the type is that of the BASE token; the synthetic scene's own t0 speed/command may differ (U; needs the meta tar).

| subset | T0 tokens in it | target-type share [log-cluster bootstrap 95 %, 2,000 draws, 185 logs] | est. target scenes |
|---|---|---|---|
| pdm-0 (=all pdm base tokens) | 7,256 | 0.618 [0.585, 0.648] | ~40,200 |
| pdm-4 | 3,541 | 0.595 [0.556, 0.632] | ~19,200 |
| pdm all 5 rounds | | ~0.62 | ~146,600 of 237,372 |
| recovery-0 | 5,035 | 0.632 [0.602, 0.662] | ~28,400 |
| navtrain T0 itself | 11,813 | 0.635 | |

Inclusion rate by type, pdm-0 (E): STRAIGHT/STOP 0.77, STRAIGHT/SLOW 0.69, STRAIGHT/MID 0.68, TURN/SLOW 0.61, STRAIGHT/FAST 0.52, TURN/MID **0.47**, TURN/FAST 0.36. Round selection under-samples TURN/MID, a failing type. Composition of pdm-0 by type: STRAIGHT/MID 30.2 %, STRAIGHT/SLOW 19.2 %, TURN/SLOW 17.1 %, TURN/MID 14.5 %.
Full-population targeting needs the base types of all 65,026 tokens. Minimal download: the pdm-0 meta tar **3.32 GB** (contains frames 0-11 with `driving_command` and ego status for each synthetic scene; it also is the metric-cache input, so it is needed anyway). Alternative: the OpenScene trainval metadata stream ~7.05 GB (I, FEASIBILITY_LEVEL2).

## Q4. Labels and the teacher route
- SimScale ships (P/M listing): the pseudo-expert future inside the meta pkl (4 s at 2 Hz; PDM or recovery planner) and `SimScale_rewards/simscale_16384_{pdm,recovery}_v1.0-r.pkl`, 114 GB total (19.3 GB for pdm-0): PDM sub-scores of a **16,384-trajectory GTRS vocabulary** per scene (E from the file name and the GTRS-Dense recipe; contents U, not opened). Those scores are for the vocabulary, not for our 64 student proposals, so they do not replace per-proposal metric-cache labels. No DriveRL-teacher labels are shipped (the paper relabels itself).
- What a SimScale scene needs for the NAVSIM route (`mc_build_hc40.py`, `navsim.planning.metric_caching.caching.cache_scenarios`): a `<log>.pkl` OpenScene-format scene dict. The SimScale repo is a NAVSIM fork whose `Scene.from_scene_dict_list` / `NavSimScenario` already handle synthetic scenes (dataclasses.py:514 "NOTE synthetic data", `lidar_path` may be empty). Frame dict fields read: `map_location`, `roadblock_ids`, `traffic_lights`, annotations, ego status, `driving_command`, cams (code read, M).
- **Map: not in the metadata.** It is referenced by `map_location` and read from the external nuPlan maps (`NUPLAN_MAPS_ROOT`, `nuplan-maps-v1.0`; dataclasses.py:438-441). We already hold them at `F:/Archive/devbox-C/navsim/data/maps` (I, from mc_build_hc40.py). Synthetic scenes come from nuPlan, so the same maps apply (E).
- Cost per token on this route (I, FEASIBILITY_LEVEL2): metric cache 2.36 + label 1.20 = **3.56 CPU-s/token**, plus a student forward 1.71 s/token for the proposals to score (I). For 12,400 scenes: 12.3 CPU-h + 5.9 GPU-h (E).
- **Teacher rollout route (DriveZero's recipe): blocked until an adapter exists.** Our `build_teacher_rollouts.py` (twin-bank-3c) drives the nuPlan simulator with `DriveRLNuPlanPlanner` and nuPlan DB queries (script lines 147-165 mention memoised "nuPlan DB queries"); a synthetic scene has no nuPlan DB. The adapter would build the DriveRL input from the pkl via `NavSimScenario` (exists in the repo). Whether the planner, controller and log-replay agents run on it: U. Teacher cost per rollout on our rig: U (no number found in the repo docs I grepped).
- Fallback label route (cheap, different recipe): SimScale pseudo-expert future poses (8 poses at 2 Hz, interpolate to our 20 at 5 Hz) as the WTA target, plus metric-cache scorer labels. This tests SimScale data under SimScale's own supervision, a confound against the DriveZero claim (state it in any report).

## Q5. Three sized options (egress = whole shards, E at 100 MB/s per pod download, U; 30 MB/s shown as the pessimistic case)
Pull route: pod-side, `curl -L ... | tar -xz --wildcards '*/CAM_{F0,L0,R0,B0}/*'` per shard, 2-4 shards in parallel, delete nothing needed afterwards because no tarball is stored; peak transient disk is the kept data only. Free disk on this machine (C 38, E 24, F 32 GB, I) cannot hold even option A at source resolution.

| option | scenes (target-type est.) | egress GB (hist + meta) | kept, 4 cams current, 960x512 jpg (E) | kept at source jpg (E) | wall-clock @100 MB/s | @30 MB/s |
|---|---|---|---|---|---|---|
| **A0** 10 shards pdm-0 | 10,000 (6,180) | 93.8 + 3.3 = **97** | 3.2 GB | 11.8 GB | 16 min | 54 min |
| **A** 20 shards pdm-0 (recommended) | 20,000 (12,360) | 187.5 + 3.3 = **191** | **6.4 GB** | 23.6 GB | **32 min** | 1.8 h |
| **B** full round pdm-0 | 65,026 (40,200) | 609.1 + 3.3 = **613** (+19.3 rewards optional) | 20.8 GB (12.9 GB if target-only) | 77 GB | **1.7 h** | 5.7 h |
| **C** paper's 237,372 (pdm 0-4) | 237,372 (~146,600) | 2,213 + 12.8 = **2,226** | **76 GB** | 280 GB | **6.2 h** | 20.6 h |
| (recovery 0-4, extra) | 147,288 | 1,382 + 8.4 | 47 GB | 174 GB | 3.9 h | 12.9 h |

Add CPU for label building (3.56 CPU-s/token, I): A 19.8 CPU-h for all 20K (12.3 for target-only), B 64 CPU-h, C 235 CPU-h; gunzip of 9.4 GB shards takes ~1-2 CPU-min each (E), 20 shards = 20-40 CPU-min. Pod CPU quotas are 7.65 (A40) / 15.3 cores (LoRA pod) (I, memory notes), so label building for B or C is days on one pod. Pod volume quota for C (76 GB + features) is U.

## Q6. Smallest experiment that measures the effect, outcomes fixed in advance
**Why not A0 or a "targeted 6K":** adding ~6% more scenes cannot be read. The paper's +0.5 PDMS (94.8 to 95.3, P) came with 2.4 sim scenes per real scene; our rig's run-to-run floor is not measured here (U), and a separated paired CI from one seed is necessary, not sufficient (`H-ESTIM-SEED-1`).

**Design (MM to confirm and pre-register):** pull option A (20 shards of pdm-0), keep 7,600 target-type scenes and 7,600 randomly chosen NON-target-type scenes (matched count; selection rule fixed before looking at any score; the types come from the meta tar). Fine-tune from C1 for a fixed step budget, same steps and LR schedule in every arm:
- R0: real navtrain only (baseline)
- R0': same flags, different seed (replicate = noise floor)
- ST: real + 7,600 target-type SimScale scenes
- SN: real + 7,600 non-target SimScale scenes (is it the type or just more OOD data?)
Labels: first the cheap route (pseudo-expert future + metric-cache scorer labels); teacher relabel only if the adapter passes a fidelity control. Read: navtest PDMS, per-family (four families, binding rule), paired log-cluster bootstrap; primary cell = the three failing types (7,513 navtest tokens, M SELECTOR_LAB: 3,869+2,009+1,635), tier T0 stamped.

**Outcome 1 (go to B):** ST minus R0 >= +0.30 PDMS on the failing-type cell with CI-lo > 0, AND the effect exceeds 2x |R0' minus R0| on that cell, AND ST minus SN has CI-lo > 0 (type targeting matters). Then request a PI go for B (613 GB egress, ~1.7 h at 100 MB/s) and the teacher adapter.
**Outcome 2 (SimScale not the lever at this dose):** ST minus R0 within the replicate floor, or SN >= ST. Then report: SimScale fails its bar at a 15% sim dose; the next lever is named from SELECTOR_LAB (checker/veto, which needs a checker error below ~10 % miss to pay), not more data. A mixed result (ST up, SN equal) is reported as non-targeted benefit and sized as B-vs-A.
The thresholds (+0.30, 2x) are my proposal, not a committed bar; the PI or MM sets them before any score is read.

**Cost of the experiment:** egress 191 GB (~32 min to 1.8 h), kept 6.4 GB, labels ~20 CPU-h plus ~9.6 GPU-h of student forwards for 20K scenes (E: 20,000 x 1.71 s), then 4 fine-tunes. Needs a PI go for the 191 GB download.

## Not done / UNVERIFIED
- Meta pkl contents (synthetic-scene t0 speed vs base token's; reward pkl contents; fut/hist camera set beyond CAM_B0): not opened (size rule).
- Download rate from HF to a pod: not measured; 100 and 30 MB/s are assumptions (the only internal figure is ~118 MB/s pod to HF upload, I, AGENT_OPERATING_STANDARD).
- Resolution of the synthetic images (1920x1080 assumed from file size ~295 KB).
- Shard-level type balance; whether the round-to-round re-simulation differs.
- Licence (not a blocker per programme rule): data is CC-BY-NC-SA 4.0 (nuPlan-derived), repo Apache-2.0 (P, README).

## Deliverable manifest
| artifact | where | copies |
|---|---|---|
| FEASIBILITY_SIMSCALE.md | repo-external: `E:/Projects/TanitAD-artifacts/simscale/` | one (not staged, per brief) |
| probe_simscale_tokens.py | `E:/Projects/TanitAD-artifacts/simscale/` (needs per-round `h_*.json` index files; refetch from HF `.../simscale_<fam>_v1.0-<r>_sensor_blobs_hist.json`) | one |
| Scratch (deleted at end, see hand-back) | session scratchpad | none |
