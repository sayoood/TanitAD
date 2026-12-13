# HANDOFF READS B2 (2026-12-13) -- ADD185 AM2 read kit, box-2 arms. Folder F:/TanitAD-scratch/v8proof/a185/b2port/reads/
Built by counted replacements from a185/reads (`python -I make_reads_b2.py`, + assemble_edits_b2.py); a185/reads and every installed file untouched. NOT installed, nothing launched, box 2 not touched.
Tests: whole folder **56 passed** (`cd reads; python -m pytest -q -p no:cacheprovider --basetemp=C:/<own dir>`; use the tanitad venv); `bash -n` on all 5 scripts in the suite; planted mutations (wrong pair, wrong floor rule, pod floor, pod control as box-2 control, V2T for V2TB, pod V2T log for V2TB, wrong machine pairs) read differently.

## Run map as built
C0R0B_s0 9047, V2DB_s0 9042, C0R0Bb_s0 9048, V2DBb_s0 9043, V2TB_s0 9049 (labels A185B2_<RUN>; wua slots 9044-9046 reserved). Pairs V2DB-C0R0B, V2DBb-C0R0Bb; floor pair C0R0Bb-C0R0B; bar 4 floor = max(0.257, |A4 L2 k5 floor pair|) (unread -> PENDING, never the constant); STILL-SHORT vs V2TB_s0 (A4 + its train log). Card names/rows/order unchanged.
Machine check (beside, said FIRST in VERDICT_A185B2.md): C0R0B-C0R0, C0R0Bb-C0R0b, V2TB-V2T on A4 L2 k5, A3, four families; do-not-pool sentence fires if a CONTROL pair |d| > floor pair |D| (strict). Reader controls on the pod dumps (c* 0.169 / 0.170, NEG3, r3) unchanged.

## Install (cp -n; from F:/TanitAD-scratch/v8proof/a185/b2port/reads, V=F:/TanitAD-scratch/v8proof)
next_arms/: pull_b2.sh run_b2_reads.sh run_reads_b2.cmd watch_b2_reads.sh run_assemble_b2.sh adam_sat_b2.py
anticopy/read2/: ac_reads_driver_b2.py assemble_b2.py card_b2.py read_acfam_b2.py b2_cfg_export.py
anticopy/b2fam/: box2_b2_queue.py mk_b2_sha.py drive_b2.sh a185b2_q.cmd run_drive_b2.cmd
anticopy/b2/read/: wua_b2.py
e.g. `for f in pull_b2.sh run_b2_reads.sh run_reads_b2.cmd watch_b2_reads.sh run_assemble_b2.sh adam_sat_b2.py; do cp -n $f $V/next_arms/; done` (same for the other three folders).

## Run (after A185B2_CHAIN.DONE on box 2)
1. `bash $V/next_arms/pull_b2.sh` -- box 2 (light ssh/sftp, read only) -> C:/Users/Admin/v8proof_runs/A185B2_<RUN>, sha vs Get-FileHash on box 2 and ckpt vs RUN_RECORD, PULLED.txt, HF bank `actcons_v2d_b2/<RUN>`; ends `PULL_BANK_DONE`; exit 2 while CHAIN.DONE is absent.
2. `bash $V/next_arms/run_b2_reads.sh` -- writes/verifies A185B2_SHA.json, launches reads driver + box-2 rollout driver (WMI 0x08000200; pids next_arms/b2_reads.pids). The rollout driver ships NO checkpoint (queue, sha table, job file only), waits 15 free minutes on BOX2_BUSY, `--dry` on box 2 must say `5 runs listed ... checkpoints missing: 0`, runs `chain_rhacc.sh a185b2_q rhacc10k`, pulls the 5 dump folders, deletes only those box-2 dump copies (logged in anticopy/b2fam/DELETIONS_A185B2.log).
3. `bash $V/next_arms/watch_b2_reads.sh` as a background task (EVENT A185B2READS_{STOP,DEAD,ALLDONE}).
4. After `A185B2_READS_DONE.txt` and `ZZA185B2-DONE`: `bash $V/next_arms/run_assemble_b2.sh` -> C:/Users/Admin/v8proof_reads_a185b2/RESULT_A185B2.json, VERDICT_A185B2.md.
C: has ~11 GB free; the reads need ~2 GB (87 MB ckpt + ~0.2 GB extraction per run); driver stops itself under 5 GB.

## Conflicts / gaps found (card followed)
1. NO CARD ROW for "V2DB_s0 passes bars 1, 2, 3, 5, fails bar 4, STILL-SHORT quiet". The pod card never reached it (constant floor); AM2's data-dependent floor makes it arithmetically reachable (floor pair ~> s - control). Reads UNCLASSIFIED (explicit, "coordinator reads the bars"); pinned in test_b2_rules.py (enumeration: all other states named).
2. AM2 "a control pair": implemented as the two control pairs; V2TB-V2T is reported beside with its own flag, not in the condition. Say if you want it in.
3. PROBES_B2PORT.json has no per-arm level/target keys: those two build checks dropped; the same facts stay checked from each run's selfcheck. V2TB's W is checked there (= 4.8329e-06).
4. No V2TBb run exists: the beside pair V2Db-V2Tb is dropped; V2DB-V2TB (box 2) replaces V2D-V2T; V2DB-U2D10 stays but is cross-machine (flagged).
5. Inherited: the 0.170 control of the pod C0R0b_s0 at L2 is only "exists and finite" (as in ADD185).

Own temp deleted (literal paths): reads/__pycache__ (32 KB), C:/Users/Admin/b2reads_tmp (9.1 MB: pytest basetemp, enum_probe.py), /tmp/fixcount.py (1 KB).

## AM3 (coordinator, 2026-12-13)
edits_am3.py was applied on top of the generated files; do NOT re-run make_reads_b2.py or edits_am3.py. 57 tests pass.
