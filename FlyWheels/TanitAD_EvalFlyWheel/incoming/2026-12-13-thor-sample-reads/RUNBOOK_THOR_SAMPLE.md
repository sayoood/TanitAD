# RUNBOOK: the two navtrain-SAMPLE reads on Thor (X-TAC, SCR-REWEIGHT stage A)

Prep only. Nothing here was launched; the Thor DRY run is the only thing executed there. Kit on Thor: `/home/nvidia/r8ns/nt/thor_kit2/` (copied, never written into `r10read_kit`). Outputs: `/home/nvidia/r8ns/nt/thor_read/{xtac,scrrw}/` (new). **Assert on markers and artifacts, never on an rc.** Both reads use ONLY the registered navtrain selection sample (2,089 tokens, 30 logs). **Navtest is never opened** (a test pins that no runner names the navtest inputs or smoke tokens).
Binding text: the two SEALED cards + `AMENDMENT_XTAC_THOR.md`, `AMENDMENT_SCRRW_THOR.md` (both SEALED 2026-12-13; neither changes a bar).

## 1. Layout (what is shared with the first Thor kit, what is new)
| in `thor_kit2/` | origin |
|---|---|
| `thor_common.sh`, `thor_queue.sh`, `thor_prep.sh`, `x2x3/x2x3_env.sh`, `r10_reach.py` | **byte copies** of the first kit (git blobs `8d14816b`, `db575d84`, `fbcb4e9d`, `979abeb7`, `de3b3b0a`); `thor_common.sh` sources the kit's own `thor_env.sh` through `THOR_KIT` |
| `thor_env.sh` | new (same variable names as the first kit's; jobs `xtac` / `scrrw`) |
| `thor_prep2.sh` | new: md5 list, attribution-tree sha256 verification, REFe blob check, reach check |
| `thor_xtac.sh` | DERIVED from `2026-12-11-xtac/pod/xtac_chain.sh` by 19 named edits (`code/build_thor_sample_scripts.py`) |
| `thor_scrrw_dump.sh`, `scrrw/roll_scr.sh` | DERIVED from `pod_scr_dump.sh` (14 edits) and `roll_scr.sh` (2 edits) |
| `thor_run_queue2.sh` | the second queue driver |
| `xtac/`, `scrrw/`, `x2x3/x3_identity_check.py`, `r10_reach_attr.py`, `blobs/` | byte copies of the cards' landed code (blob ids in `MANIFEST.tsv`) |
| `trees/scrrw_3ef9b2a93ecb.tar.gz(.sha256)` | NOT in git (24 MB, reproducible: `dev/scr_attr_tree_pack.py`); sha256 `735494f9...` |

## 2. MM actions before the launch (no script does these)
1. DONE 2026-12-13: both amendments sealed.
2. Write `/home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_XTAC.txt` (X-TAC) and `/home/nvidia/r8ns/nt/GO_SCRRW.txt` (SCR-REWEIGHT stage A, the PI's own words per card sec. 11 Q3). No script writes either; each runner tests `[ -s file ]` as the FIRST thing after the trainer check (a LIVE run without it prints one refusal and exits 10 before anything is created; tested).
3. Nothing else: the kit installs the attribution tree and the per-arm battery dir itself (idempotent, refuses to overwrite).

## 3. Dry run (any time, bash only, writes nothing, loads nothing)
`bash /home/nvidia/r8ns/nt/thor_kit2/thor_run_queue2.sh --dry` prints every refusal (`DRY_WOULD_REFUSE`), every wait (`DRY_QUEUE`) and every planned prep step (`DRY_PREP`), ends `ZZTHORQ2_DRY_END would_refuse_total=<n>`. Each runner also runs alone with `--dry`. Read-only path probe: `bash .../thor_paths_check2.sh`. Captured output: `results/thor_dry_run_2026-12-13.txt`.

## 4. Launch (MM; ONE driver, detached)
**Armed form (MM 2026-12-13):** prefix `THOR_Q2_WAIT_Q1=1 THOR_QUEUE_MAX_S=345600`; it then waits for `thor_start_reads.sh`, the first queue, the three chains and every trainer, and starts by itself. Do not edit the kit on Thor while it waits (bash reads a script as it runs).
`mkdir -p /home/nvidia/r8ns/nt/thor_read && cd /home/nvidia/r8ns/nt/thor_read && nohup setsid bash /home/nvidia/r8ns/nt/thor_kit2/thor_run_queue2.sh > thor_run_queue2.out 2>&1 < /dev/null &` (launch as its own statement, ssh with `ServerAliveInterval=30`).
The queue **refuses** (never races) while: a trainer / supervisor process lives (`ZZREFUSE_trainer_running`), any of `r10s3_{wp10,hier_aux,e5}_chain.sh` lives (`ZZREFUSE_chain_running`), the first queue `thor_run_queue.sh` or one of its steps lives (`ZZREFUSE_queue1_running`), another instance of itself lives (`ZZREFUSE_queue2_running`). `THOR_Q2_WAIT_Q1=1` makes it wait for all of these instead of refusing (poll 60 s, default max 36 h). Then: step 1 X-TAC, step 2 SCR-REWEIGHT stage A; independent of each other (a missing go for one does not stop the other). Each roll takes Thor's own GPU lock (`x2x3_gpu_protocol`: blocking `flock -o` on `/home/nvidia/refcv7_post/thor_gpu.lock`, then refuses if any compute app is on the GPU).
**Four-minute rule:** a job longer than ~4 min is run detached; the agent that launched it writes a HANDOFF.md and ends. Both runners resume per stage (`stage/*.done`, `nt_stage`-style markers).

## 5. Markers
X-TAC: `ZZXTACID_PASS`, `ZZXTACID_MUTATE_RED`, `ZZXTROLLED_<tag>`, `ZZXTSCORED_<arm>`, `ZZXTAC_C1_BACKEND thor_own_replicate`, `ZZXTACREAD` (the verdict line), `ZZXTAC_ALL_DONE backend=thor`. SCR: `ZZATTRTREE_OK`, `ZZTHORMD5_OK`, `ZZSCRID_PASS`, `ZZSCRID_MUTATE_RED`, `ZZSCRDUMPCHECK_PASS`, `ZZSROLLED_sr21837_R8_LEGAL(_s1)`, `ZZSCRSCORED_s0/s1`, `ZZSCR_DUMP_ALL_DONE backend=thor`. Done markers are also appended to `<job>/THOR_MARKERS.txt`.

## 6. After the runs (dev box, CPU)
X-TAC: the verdict is written on Thor (`thor_read/xtac/verdict/XTAC_VERDICT.json`); pull it. SCR: pull `thor_read/scrrw/dump/{roll_sr21837/bridge/fan_*.npz,seam_*.npz,scores_s0,scores_s1}` md5-checked and run `scr_core.py fit-eval` per `2026-12-13-scr-reweight/RUNBOOK_SCR.md` sec. 4 (host and key from the environment; this kit hard-codes none). The fans on Thor are the only copy until pulled and verified.

## 7. Cost on Thor (details and sources in the amendments)
Measured Thor rate for the sample, refcv8 family, 2,089 tokens: **396.1 s per inference seed** (0.179 s per scene forward), `/home/nvidia/r8ns/navtrain_sel/ema40000/bridge/seam_R8_LEGAL.manifest.json` `seconds_this_launch` (`_s1`: 396.0 s). No A1 / R10-SCR / tapped navtrain-sample roll is banked on Thor. ESTIMATED: SCR stage A ~35-50 min wall; X-TAC ~2.5-3 GPU-h + ~1.5-2 h scoring (serial: ~4-5 h wall). Free disk: 23 GB at 2026-12-13; the runners refuse below 15 GB; the SCR fans are ~28 MB per seed, the X-TAC dumps are small.

## 8. What the pod had that Thor lacks (and the replacement)
* `pod_gpu_stage.sh` PRIORITY file -> Thor's GPU lock (as the first kit), plus the queue rule above.
* `refe/` vendored directory -> Thor's `r10_code/` (blob-checked; see the SCR amendment sec. 1).
* The pod's attribution tree -> rebuilt here from the mirror, **verified two ways** (2,380 git blobs and the landed 2,380-line sha256 list; dev-box check at packing time: set and every sha256 equal).
* The pod's attribution-read records -> reach re-run on Thor; EQ-A1XC dropped (SCR amendment sec. 2).
* A1's banked pod sample rows (C1) -> the Thor OWN replicate (X-TAC amendment sec. 2).

## 9. Cleanup (standing rule; literal paths, log path + size)
Dev box: `C:/Users/Admin/thorport/{_kit2,_stage_trees,_pytest*.out,enum_sites.py}` are this agent's scratch (deleted at the end, see the hand-back). Thor: the kit dir `thor_kit2/` stays until both reads are banked; per-arm `roll_*` dirs after the pulled copies are md5-verified.
