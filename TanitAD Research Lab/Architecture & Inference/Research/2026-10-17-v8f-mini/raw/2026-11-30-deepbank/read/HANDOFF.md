# DEEPBANK read port: HANDOFF (2026-11-30)

State: code + tests done (test_db_read.py: 86 passed, 3 skipped on the 12 GB memory guard, 0 failed). Identity stage built
(identity/stage: T6 = renamed copy of lever 3's D9K dumps; D3K, D9K, RH junctions to lever 3, read-only).
NOT RUN (memory): the identity read, its mutant, and the 3 engine tests. Free commit was 2.8-3.3 GiB; the frozen readers alone
were killed by my own guard at 0.92 GiB (start 3.21 GiB), so the readers need more than ~2.3 GiB. Lever 3's own gate for these steps is 12 GiB.

## Next command (memory it needs: start >= 12 GiB free commit, as lever 3's read_seq used; the aged engine read took 175 s there)
    cd F:/TanitAD-scratch/rollhist/deepbank/read
    C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I db_identity_run.py --steps aged,frozen,decide,names,compare
  (stage already done; add "stage" to --steps to redo it). Exit 0 = every compared field exact. rc 3 = refused on memory (no loop, no wait).
  Then the MUTANT (must end RED, compare rc 1):
    C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I db_identity_run.py --mutant swap-pair --steps stage,aged,compare
  Then re-run the whole test file with free commit >= 12 GiB so the 3 engine tests run:
    C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp F:/TanitAD-scratch/rollhist/deepbank/read/tmp_pytest -rs test_db_read.py

## Once C:/Users/Admin/lever3/runs/T6_s0 and T6_s1 /train/ckpt_last.pt exist
    C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I db_read_seq.py      (pytest, 4 rollouts aged-first, stage, aged read, frozen, decide, names -> read/NAMES.json)
  Do not run it before the identity control is green and the GPU/commit is clear (rollouts are CPU, 12 GiB gate).

## Temp left (not deleted): identity/stage (~115 MB renamed copies + junctions), identity/frozen (partial), identity/*.log, selfcheck/, tmp_pytest/
