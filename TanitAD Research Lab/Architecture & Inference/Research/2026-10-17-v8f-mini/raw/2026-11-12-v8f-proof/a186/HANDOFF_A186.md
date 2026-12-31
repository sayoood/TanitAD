# HANDOFF ADD186 (build and test only; nothing installed, shipped or launched)

Card: F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD186.md (frozen; wins over the brief). Folder: F:/TanitAD-scratch/v8proof/a186 (code/, reads/).

## Test counts (python from venvs/tanitad, pytest -p no:cacheprovider)
- code/: 25 passed (chain 24 + one forbidden-word scan over the whole a186 folder)
- reads/: 49 passed (card 7, assembler 25, read-kit 17)
- Planted-fault checks in the chain tests: wrong W on one arm, swapped seeds, extra argv difference, changed tree file, other torch, swapped W/dose, ADD185's W on an arm. Mutation check done on a copy: dropping the torch compare, the tree compare, the W literal compare or the seed compare each turns a test red.

## Row 9 (UNCLASSIFIED) list from the enumeration test
EMPTY: 0 of 2,116 reachable dose pairs (row counts 2:91, 3:1296, 4:504, 5:12, 6:45, 7:167, 8:1; row 1 tested apart). KNOWN_ROW9 = [] is pinned.

## Install list (nothing installed yet)
Chain (box 2): `python -I code/ship_a186.py` or `bash code/ship_a186.sh` copies b2_a186_chain.py, PROBES_A186.json, expected_tree.json, src_argv/* to D:/tanitad/a186/code (sha-checked). `--list` shows the plan. Needs ADD185's D:/tanitad/a185b2 in place (tree, inputs, RH_s0, probe, PASS, RUN_RECORDs, A185B2_CHAIN.DONE).
Read kit (dev box), under $A186_KIT (default F:/TanitAD-scratch/v8proof); copy from a186/reads:
- next_arms/: pull_a186.sh, run_a186_reads.sh, run_reads_a186.cmd (CRLF), watch_a186_reads.sh, adam_sat_a186.py
- anticopy/read2/: ac_reads_driver_a186.py, read_acfam_a186.py, a186_cfg_export.py, assemble_a186.py, card_a186.py, build_hw2root_a186.py, run_assemble_a186.sh
- anticopy/b2fam/: box2_a186_queue.py, mk_a186_sha.py, drive_a186_fam.sh, a186_q.cmd (CRLF), run_drive_a186_fam.cmd (CRLF)  (check_cmd.py is the installed one, not copied)
- anticopy/b2/read/: wua_a186.py
- a186/code/PROBES_A186.json must sit at $A186_KIT/a186/code/ (the assembler reads the W strings there).
- card_a186.py is imported by assemble_a186.py from its own folder; keep them together. run_assemble_a186.sh sits beside the other assemble scripts (adjust the cd if you place it elsewhere; its paths use $V/anticopy/read2).
- The files under reads/src/ and make_reads_a186.py/.log are build inputs and need no install.

## Run order
1. Chain: `bash code/drive_a186.sh` (dev-box lock BOX2_BUSY.txt, polls ssh, survives a failed ssh, stops after 24 in a row). Box-2 run: `--selftest`, `--dry DEST --parent-pulled DIR`, `--preflight` exist. Budget 5 GPU-h; marker A186_CHAIN.DONE. The chain refuses to start when tree, cache manifest or torch differs from ADD185's records.
2. `bash $A186_KIT/next_arms/pull_a186.sh` (read-only on box 2; bank to HF actcons_v2ef/<RUN>)
3. `bash $A186_KIT/next_arms/run_a186_reads.sh` then `watch_a186_reads.sh`; wait for A186_READS_DONE.txt and ZZA186-DONE
4. `bash $A186_KIT/anticopy/read2/run_assemble_a186.sh` -> RESULT_A186.json, VERDICT_A186.md in C:/Users/Admin/v8proof_reads_a186
Kit on C: when F: is down: copy the kit, set A186_KIT=/c/<dir> and A186_KIT_WIN=C:/<dir> (python and cmd read A186_KIT; cmd also A186_KIT_SH).

## Gaps and choices where the card could not be followed to the letter
1. Torch pin: ADD185 recorded NO torch version (RUN_RECORD and PASS hold none). The pin 2.11.0+cu128 (CUDA 12.8, python 3.13.13) is a MEASUREMENT taken now by a read-only ssh to box 2 (dist-info dated 2026-10-17, before the 2026-12-13 runs). It is stored as torch_add185 in PROBES_A186.json; it is not a recorded ADD185 value.
2. Card readings I fixed: "bar 2 fails at a dose" = fails on EITHER arm of the dose; "bar 2 kept" in rows 5/6 reads the seed-0 arm; "response reached" = s/c* >= 0.5 on the seed-0 arm; any pending dose gives PENDING unless a control failed (row 1).
3. Dropped from ADD185's kit as not in this card: own-probe reads, co-movement and seed-100-baseline beside items, machine-check (MACH) pairs, U2D/V2T arms.
4. The headway call is the two-seed read (hw2root of renamed copies); the assembler prints "read" only when controls.ALL_PASS is True (tested: false, absent and non-boolean all print NOT READ).
5. Not run here: nothing reads real data; the drive, pull and read scripts are checked by `bash -n`, content tests and the queue --dry on a synthetic folder only. adam_sat_a186.py and the cfg export were only parsed/compiled and checked textually, not executed on checkpoints.
6. The dry run of the chain wrote its output to own temp (deleted). make_a186chain.py reads the ADD185 chain from F:/TanitAD-scratch/v8proof/a185/b2port/code (env A186_PARENT_CHAIN); the parent copy was removed from a186/code.

## Deletions (own temp, literal paths)
- C:/Users/Admin/a186_tmp (about 18,765 KB: dry/, mut/, pt, pt3-pt7, ptm, enum.json, chk.py) -- deleted at the end of this job, re-creatable
- F:/TanitAD-scratch/v8proof/a186/code/parent_b2_a185_chain.py -- removed (a copy of ADD185's chain, whose original still exists)
