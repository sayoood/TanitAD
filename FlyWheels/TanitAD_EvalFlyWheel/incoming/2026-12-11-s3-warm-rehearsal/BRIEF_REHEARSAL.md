# Brief: refcv10 S3, the union WARM-RESTART rehearsal on A1's REAL ckpt.pt (MM 4a3d05, 2026-12-11)

## Why this exists
The launch gate's G-LIVE smoke is FRESH: it never loads A1's checkpoint (`launch_gate.py` `job_smoke`: "FRESH: an old ckpt.pt would resume").
So the S3 union warm restart (`stack/tanitad/refs/refcv10_s3_resume.py`, called by `stack/scripts/refc_v3_train.py` ~:11641-11660 and the EMA
extension ~:12253) and `--r10-reseed` (`stack/tanitad/train/r10_s3_run.py`) would first run at the real Thor fire. Your job: run that exact path,
through the TRAINER'S OWN code, on A1's real `ckpt.pt`, on the dev box CPU, before the fire.

## Operating rules (binding)
1. No git commit/push/stash/branch switch. Your working tree is `C:/Users/Admin/s3rehearse/tree/` (the S3 code: `TIP.txt` says which commit +
   overlay). A1's real checkpoint is `C:/Users/Admin/s3rehearse/a1/ckpt.pt` (READ ONLY; md5 must start `ab27768c`; never modify or delete it).
   You own NEW files only: `stack/scripts/r10_s3_warm_rehearsal.py` and `stack/tests/test_r10_s3_warm_rehearsal.py`. Edit no existing file; if
   the trainer or WP5 code is wrong, STOP and describe the defect with file:line (the MM fixes and lands it).
2. NO ssh/scp/network. CPU only: `CUDA_VISIBLE_DEVICES=-1`, `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I`. ⛔ Never pipe a script into
   `python -`: write a .py file. ⛔ Kill only processes you started (check creation time); leave none running. Deletions only inside
   `C:/Users/Admin/s3rehearse/tree/` and by literal path. ⚠ C: has ~6 GB free and the dev box has a commit limit: ONE python process at a time,
   batch 1, check `df -BG /c` first and stop below 4 GB. Tests: `-p no:cacheprovider --basetemp=C:/Users/Admin/s3rehearse/tree/bt`, whole files.
3. Hand back in at most 300 words + a manifest (`git hash-object --no-filters` blobs) + the exact commands with pass/fail counts.

## The work
`r10_s3_warm_rehearsal.py --ckpt <A1 ckpt.pt> --arm h|f [--reseed N] --out <json>`:
1. Build R10-H's argv from the profile (`launch_gate.R10S3_L8_VALUES` / `R10S3_L8_FLAGS` on `stack/ops/runs.d/nt-a1x-cont-s0.argv.json`, the way
   `tests/test_r10_s3_gate.py` builds it), remapping Thor data paths to local placeholders ONLY where the model build does not read them. Build the
   model + optimiser + EMA with the trainer's OWN functions (never a re-implementation: a replay must mirror the trainer build). F: `--r10-hier-feed
   const` with a SYNTHETIC const table of the right shape, stamped `synthetic` in the record (WP10 builds the real one).
2. Run the trainer's own warm-restart path on A1's state: `needs_warm_restart`, `warm_resume`, `extend_ema_state` (and `check_context`).
3. Assert and record: (a) every A1 tensor loads BIT-EXACT (count + max abs diff 0.0); (b) the missing keys equal EXACTLY the admitted levers'
   declared prefixes (list them, count params; the SPEC estimates the TGP at ~0.6 M); (c) the strategic modules (`core.strategic.`, `str_goal_head.`,
   `gstr_embed.`, `gstr_film.`, `nav_to_str.`) are strict-loaded from A1 (A1's zero-gradient record shows they all trained); (d) Adam state carried
   for every A1 param (exp_avg / exp_avg_sq equal, step = A1's), NO state for the new params; (e) the EMA extended with exactly the new keys.
4. `--reseed 1`: `reseed_data_position` / `reseed_rng_state` on A1's recorded data position: the permutation differs from seed 0's, the step and
   `--seed` are unchanged, and a second call is deterministic.
5. ONE forward + backward on a synthetic batch (batch 1; the smallest image size the build accepts): every loss term finite; non-zero gradient on
   the TGP and strategic groups and on `phi_tac` in H; in F the planner-to-`phi_tac` path reads EXACTLY 0.0 (WP9's control groups). Name the
   control that must read exactly 0.0 in H too.
6. RED arms that must REFUSE: delete one A1 key from the loaded state; add one undeclared key; a half-warm state (one TGP key present).
Test file: runs steps 2-6 on a TINY build with a tiny synthetic "A1-like" checkpoint (so the suite needs no 1.5 GB file), plus the RED arms.
The real-ckpt run is a script invocation whose JSON you bank under `C:/Users/Admin/s3rehearse/out/`.
