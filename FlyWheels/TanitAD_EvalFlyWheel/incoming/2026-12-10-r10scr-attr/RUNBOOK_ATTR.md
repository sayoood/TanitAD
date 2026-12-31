# RUNBOOK_ATTR: the R10-SCR attribution read on B_POD (selector vs decoder). Prep only; nothing here was launched.

This is the arm-read RUNBOOK (`../2026-12-07-r10-arm-read/RUNBOOK.md`, rulings D1-D8(e) in `MM_RULINGS_R10READ.md`) with EXACTLY two differences: tag `ra` (run dir `/workspace/r8ns/nt/r10read/r10scr_attr/`) and
`TANITAD_R10_EVAL_RANK=blended` (exported by `pod/r10_env_attr.sh`). Read it first; only the deltas are written here. Card draft: `PREREG_R10SCR_ATTR.md` (the MM seals it). **Assert on markers and artifacts, never on an rc.**

## 0. Preconditions
* The arm read's own preconditions all hold already (A1X-C's read done, `ZZK0POD_DONE`, the arm tree `tree_r10_r10scr_3ef9b2a93ecb` installed and verified, the per-arm battery dir `batt_r10_r10scr_3ef9b2a93ecb`,
  `r10_md5_r10scr.txt` with the checkpoint / config / override files md5-paired, `r10_reach.py` and `eq_a1xc.py` in the pod kit dir). The attr read REUSES them; it never rewrites them.
* **Go file** `/workspace/r8ns/nt/AMENDMENT_ACK_R10READ_R10SCR_ATTR.txt`: its own file, written by the MM with the PI's own go words for THIS read (~1.8 GPU-h). No script of this kit writes it.
* The sealed `PREREG_R10SCR_ATTR.md` (MM) and the switch landed in the repo: `stack/tanitad/refs/refcv10_scorer.py` (deliverable 1) and its test.

## 1. Ship the kit (MM; small files; LF)
Pod kit dir `K=/workspace/r8ns/x2x3kit/r10/`: copy `pod/*.sh` of this kit; `code/r10_reach_attr.py`; `payload/refcv10_scorer.py` -> `$K/attr_payload/refcv10_scorer.py`;
`thor/r10scr_attr_tree_sha256.tsv` -> `$K/r10_attr_tree_sha256.tsv`. Rebuild check on the dev box, must print nothing:
`python code/build_attr_scripts.py --arm-kit ../2026-12-07-r10-arm-read --out . --check`.
Then (MM action, pod CPU only): `bash $K/r10_attr_tree_install.sh --dry`, then without `--dry`. It copies the arm tree to `tree_r10_r10scr_3ef9b2a93ecb_attr`, overwrites the ONE file, verifies the payload (sha256 AND git blob),
every one of the 2,380 files by sha256 against the list (the patched file against the payload), the exact file set, and renames into place. Marker `ZZR10ATTRTREE_OK files=2380`. Refusals by name:
`no_arm_tree_commit`, `target_exists`, `arm_tree`, `no_payload`, `no_sha256_list`, `payload_sha256`, `payload_blob`, `patch_file_not_in_list`, `copy`, `patch_copy`, `tree_missing`, `tree_sha256`, `tree_not_verified`, `tree_extra_files`, `rename`.

## 2. EQ-A1XC on the patched tree, then the read (pod GPU + CPU)
**2a.** `bash $K/pod_r10_attr_eq.sh --dry` (must list no D8 refusal), then
`cd /workspace/r8ns/nt/r10read/r10scr_attr; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_r10_attr_eq bash $K/pod_r10_attr_eq.sh > pod_r10_attr_eq.out 2>&1 < /dev/null &`.
A1X-C's `ckpt_ema_21837.pt` is re-rolled on SMOKE20 with A1's bridge config under the patched tree, `TANITAD_R10_EVAL_RANK=blended` exported (A1X-C has no heads: the override is the identity); PASS = max abs <= 1e-4 m at both seeds ->
`r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json` with `"tree_commit": "<c40>_attr_426dfd7e"` and marker `ZZR10EQ_PASS_R10SCR_ATTR`. FAIL (`ZZR10EQ_FAIL_R10SCR_ATTR`, exit 21): the patched tree moves A1X-C's own plan; the read may not be paired; stop.
**2b.** `bash $K/pod_r10_attr_nt.sh 21837 --dry` (must end `ZZDRY_END` with no attr refusal), then the same `nohup setsid ... pod_gpu_stage.sh pod_r10_attr_nt bash $K/pod_r10_attr_nt.sh 21837 > pod_r10_attr_nt.out ...`.
New refusal vs the arm read: **`ZZREFUSE_eval_rank_not_blended`** (`code/r10_reach_attr.py`; `r10_reach_attr.json` must be a PASS: env is `blended`, model in eval, the model's `_r10s` is the patched tree's, the loader stamp says `blended`, and the real selector ranks by
`blended`). The arm read's own reach file `r10_reach.json` (evaluated with the variable REMOVED: heads built, decoder emission, selector wiring, default mode ranks by heads) refuses as `ZZREFUSE_lever_unreachable`. Every other refusal is the arm read's
(`arm_tree` = the `_attr` tree, `arm_config`, `arm_batt`, `arm_eval_override_*`, `eq_a1xc_not_pass` = the EQ record must name the `_attr` tree, `no_go_ack` = the ATTR go file, ...).
Markers: `ZZROLLED_ra_SMOKE20`, `ZZROLLED_ra_FULL`, `ZZSCORED_r8nt_ra_R8_LEGAL`, `ZZSCORED_r8nt_ra_R8_LEGAL_s1`, **`ZZR10NT_ALL_DONE_R10SCR_ATTR`**. Assert `navtest/ra/scores_navtest/r8nt_ra_<seed>/*.counts.json` `"status": "PASS"` and `"rows_jsonl_tokens": 12146`. One read.

## 3. Read (dev box, CPU)
`export READKIT=<export> STEP=21837 A1XC_SELECTION=<SELECTION_A1XC.json> GLIVE_GATE_DIR=<the arm read's> GLIVE_SMOKE_TS=<..> CUDA_VISIBLE_DEVICES=-1`, then `bash dev/r10_attr_pull_read.sh pull`, `... all_read` (= `diag`, `families`, `read`).
It reuses what the arm read banked (heads scores, A1X-C's control pull, F_inf, the run record + G-LIVE); it never re-pulls them. **Output `R10_R10SCR_ATTR_VERDICT.json`**: `attribution` (outcome, R, both clauses, recovered fraction, named next arm),
`attr_vs_heads` (paired PDMS, NC/DAC/TTC/EP, CAP slices), `attr_vs_a1xc` (the arm-read machinery unchanged: paired, sub-scores, four families, CAP slices; its R10-SCR outcome row decides nothing here), `beside_deciding_nothing`
(EP, selected-plan length, families), `controls`. Exit 0 OK, 3 a control failed or was not supplied (no verdict may be quoted), 2 refused.

## 4. Cleanup (standing delete rule; by literal path, log path + size; only after the numbers are banked and verified)
Pod: `.../r10read/r10scr_attr/navtest/ra/bridge_navtest/rows_*.jsonl` after the dev-box pull is md5-verified; the attr tree `tree_r10_r10scr_3ef9b2a93ecb_attr` (re-creatable from this kit and the arm tree) once the read is banked and no further attr read is planned.
Nothing in this kit deletes anything.

## Tests (dev box CPU)
`R10_EXPORT=<export of the tip> CUDA_VISIBLE_DEVICES=-1 python -m pytest tests --basetemp=<dir on C:>` (needs the arm-read kit's tests dir for its fake-pod harness and stand-in generator, and A1's pinned instruments).
