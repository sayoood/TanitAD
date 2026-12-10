# RUNBOOK_SELFIX: the R10-SCR-SELFIX read on B_POD (zero-training selector fix, two arms). Prep only; nothing here was launched.

Card: `PREREG_R10SCR_SELFIX.md` (SEALED; this kit never edits it). This is the attribution read's RUNBOOK (`../2026-12-10-r10scr-attr/RUNBOOK_ATTR.md`, itself the arm read's `../2026-12-07-r10-arm-read/RUNBOOK.md`
with rulings D1-D8(e)) with EXACTLY these differences: the rank mode, per arm: **`sv` = G = `TANITAD_R10_EVAL_RANK=veto`, `sp` = P = `ep_geom`**; tag `sv` / `sp`; run dir `/workspace/r8ns/nt/r10read/r10scr_selfix_<arm>/`;
ONE patched tree `tree_r10_r10scr_3ef9b2a93ecb_selfix` for both arms. The comparator `attr` is NEVER re-rolled: it is the banked attribution read (`../2026-12-10-r10scr-attr/results/read/`). **Assert on markers and artifacts, never on an rc.**

## 0. Preconditions
* Everything the attribution read needed holds already (A1X-C's read `ZZK0POD_DONE`, the arm tree `tree_r10_r10scr_3ef9b2a93ecb` installed and verified, `batt_r10_r10scr_3ef9b2a93ecb`, `r10_md5_r10scr.txt`, `r10_reach.py`, `eq_a1xc.py` in the pod kit dir).
* **Go file** `/workspace/r8ns/nt/AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt`: its own file, written by the MM with the PI's own go words for THIS read (~4 GPU-h, card sec. 6). One file covers both arms. No script of this kit writes it.
* The sealed card, the extended switch and its test landed in the repo: `stack/tanitad/refs/refcv10_scorer.py` (blob in `pod/r10_env_selfix.sh`), `stack/tests/test_r10_scorer_eval_rank_switch.py`.
* ⛔ `EP_GEOM_FLOOR_M = 5.0` (NAVSIM's `progress_distance_threshold`) is **not verified from this repo** (HANDOFF MM question Q1). Arm P refuses (`ZZREFUSE_progress_threshold`) until the pod's navsim source is found and quotes exactly that value file:line.

## 1. Ship the kit (MM; small files; LF)
Pod kit dir `K=/workspace/r8ns/x2x3kit/r10/`: copy `pod/*.sh` of this kit; `code/r10_reach_selfix.py`, `code/quote_progress_threshold.py`; `payload/refcv10_scorer.py` -> `$K/selfix_payload/refcv10_scorer.py`;
`thor/r10scr_selfix_tree_sha256.tsv` -> `$K/r10_selfix_tree_sha256.tsv`. Rebuild check on the dev box, must print nothing:
`python code/build_selfix_scripts.py --attr-kit ../2026-12-10-r10scr-attr --out . --check`.
Then (MM action, pod CPU only): `bash $K/r10_selfix_tree_install.sh --dry`, then without `--dry`. It copies the arm tree to `tree_r10_r10scr_3ef9b2a93ecb_selfix`, overwrites the ONE file, verifies the payload (sha256 AND git blob), every one of the
2,380 files by sha256 against the list (the patched file against the payload), the exact file set, and renames into place. Marker `ZZR10SELFIXTREE_OK files=2380`. Refusals by name:
`no_arm_tree_commit`, `target_exists`, `arm_tree`, `no_payload`, `no_sha256_list`, `payload_sha256`, `payload_blob`, `patch_file_not_in_list`, `copy`, `patch_copy`, `tree_missing`, `tree_sha256`, `tree_not_verified`, `tree_extra_files`, `rename`.
Set `R10_NAVSIM_SRC_ROOTS` (colon-separated dirs holding the pod's navsim source) in the driver environment if the default `$NX:$NT/nsexp` does not (the quote tool also tries `import navsim`).

## 2. Per arm A in {sv, sp}: EQ-A1XC in A's mode, then the read (pod GPU + CPU). Run sv first, then sp, in sequence (shared A5000 pod; never beside another GPU job).
**2a.** `bash $K/pod_r10_selfix_eq.sh A --dry` (must list no D8 refusal), then
`cd /workspace/r8ns/nt/r10read/r10scr_selfix_A; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_r10_selfix_eq_A bash $K/pod_r10_selfix_eq.sh A > pod_r10_selfix_eq.out 2>&1 < /dev/null &`.
A1X-C's `ckpt_ema_21837.pt` is re-rolled on SMOKE20 with A1's bridge config under the patched tree, `TANITAD_R10_EVAL_RANK=<mode of A>` exported (A1X-C has no heads: every mode is the identity); PASS = max abs <= 1e-4 m at both seeds ->
`r10scr_selfix_A/eq_a1xc/EQ_A1XC.json` with `"tree_commit": "<c40>_selfix_<blob8>"` and marker `ZZR10EQ_PASS_R10SCR_SELFIX_<A>`. FAIL (`ZZR10EQ_FAIL_...`, exit 21): the patched tree moves A1X-C's own plan; stop.
**2b.** `bash $K/pod_r10_selfix_nt.sh A 21837 --dry` (must end `ZZDRY_END`, no selfix refusal), then the same `nohup setsid ... pod_gpu_stage.sh pod_r10_selfix_nt_A bash $K/pod_r10_selfix_nt.sh A 21837 > pod_r10_selfix_nt.out ...`.
New refusals vs the attribution read: **`ZZREFUSE_bad_selfix_arm`**, **`ZZREFUSE_eval_rank_not_veto`** / **`ZZREFUSE_eval_rank_not_ep_geom`** (`code/r10_reach_selfix.py`; `r10_reach_selfix.json` must be a PASS: env is the mode, model in eval, the model's `_r10s` is the patched tree's and lists both
new modes, the loader stamp says the mode, and the real selector + `e9_rank` choose an INDEPENDENTLY recomputed argmax on a seeded batch where the pick differs from `blended`'s), and for P only **`ZZREFUSE_progress_threshold`**
(`code/quote_progress_threshold.py` wrote `progress_threshold.json` with `"match": true`: every `progress_distance_threshold` assignment found in the pod's navsim source equals `$R10_SELFIX_EP_FLOOR_M`; the quote also feeds the reach check `floor_matches_quote`).
The arm read's own reach file `r10_reach.json` (evaluated with the variable REMOVED) refuses as `ZZREFUSE_lever_unreachable`. Every other refusal is the arm read's (`arm_tree` = the `_selfix` tree, `arm_config`, `arm_batt`, `arm_eval_override_*`,
`eq_a1xc_not_pass` = the EQ record must name the `_selfix` tree id, `no_go_ack` = the SELFIX go file, ...).
Markers: `ZZROLLED_A_SMOKE20`, `ZZROLLED_A_FULL`, `ZZSCORED_r8nt_A_R8_LEGAL`, `ZZSCORED_r8nt_A_R8_LEGAL_s1`, **`ZZR10NT_ALL_DONE_R10SCR_SELFIX_<A>`**. Assert `navtest/A/scores_navtest/r8nt_A_<seed>/*.counts.json` `"status": "PASS"` and `"rows_jsonl_tokens": 12146`.
The roll also writes `navtest/A/selfix_stats.json` at process exit (veto / fallback / floor counters, pooled over both seeds; beside items only).

## 3. Read (dev box, CPU)
`export READKIT=<export> STEP=21837 A1XC_SELECTION=<SELECTION_A1XC.json> GLIVE_GATE_DIR=<the arm read's> GLIVE_SMOKE_TS=<..> CUDA_VISIBLE_DEVICES=-1`, then for A in sv sp: `bash dev/r10_selfix_pull_read.sh pull A`; then
`bash dev/r10_selfix_pull_read.sh all_read` (= per arm `diag`, `families`; then `read`). It reuses what the earlier reads banked (the attr scores + verdict from this repo, the attr seams from `ATTR_W`, A1X-C's control pull, F_inf, the run record + G-LIVE).
**Output `R10_R10SCR_SELFIX_VERDICT.json`**: `selfix` (read-level outcome SELFIX-PASS | SELFIX-NONE, per-arm PASS | ADVERSE | NULL rows with the clause-by-clause reading, the winner, the named next arm), `arms.sv` / `arms.sp` (D_X per seed paired vs attr, the
PDM sub-scores NC DAC TTC EP C, CAP slices, arm minus A1X-C, four families arm minus attr, selected-plan length, veto / fallback / floor rates, every separated-worse row), `controls`.
Exit 0 OK, 3 a control failed or was not supplied (no verdict may be quoted), 2 refused. Controls per arm (card sec. 4): K6 self-pair 0 and the shuffled pairing widens, K0-POD, scorer count guards on every score set, EQ-A1XC in the arm's mode, the per-mode reach check, `switch_reached_the_roll`;
shared: the attr re-read check (the banked attr scores equal its banked verdict within 5e-4 per seed).

## 4. Cleanup (standing delete rule; by literal path, log path + size; only after the numbers are banked and verified)
Pod: `.../r10read/r10scr_selfix_A/navtest/A/bridge_navtest/rows_*.jsonl` after the dev-box pull is md5-verified; the selfix tree `tree_r10_r10scr_3ef9b2a93ecb_selfix` (re-creatable from this kit and the arm tree) once the read is banked and no further selfix read is planned.
Nothing in this kit deletes anything.

## Tests (dev box CPU)
`R10_EXPORT=<export of the tip> CUDA_VISIBLE_DEVICES=-1 python -m pytest tests -p no:cacheprovider --basetemp=<dir on C:>` from this kit dir (needs the arm-read kit's tests dir for its fake-pod harness and stand-in generator, and A1's pinned instruments:
`2026-12-02-nt-a1-navtest-read/code`, `2026-12-04-capscorecard/fixtures`, `2026-10-19-refcv8-navsim/code`). Stack side: `stack/tests/test_r10_scorer_eval_rank_switch.py` (whole file).
