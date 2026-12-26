# HANDOFF: ENS-SCORE read pipeline (REFe-line agent, 2026-12-01 ~17:25Z)

## State
- `ens_read.py` written and run (core, no pass-1) on ENS1: M1 reproduces the MM's number exactly (ENS1 - C1 = -0.0187 [-0.1158, +0.0825], max|diff| 0 vs `m1_csv_ENS1_vs_C1.json`).
  Stamp is PROVISIONAL: only CTRL-T(b) and CTRL-PASS1-ROWS are PENDING (they need pass-1). All other controls PASS (22). R is PENDING (ENS1r has no CSV).
- Outputs so far: `out/read_ENS1.json`, `out/report_ENS1.txt`, `out/VERDICT_ENS1.txt` (tactical + strategic already inside: `out/tactical_ens1.json`, `out/strategic_ENS1_vs_C1.json`, `out/strategic_ENS1_vs_C0.json`).
- Detached chain `run_ens_read.sh ENS1` (WMI pid 13960, started 17:19Z) is at step `score` (pass-1 rescoring of ENS1 + C1 + human, 2 procs).
  It is WAITING in cgate for commit-free >= 7000 MB (box showed ~5.1-5.6 GB free; MM jobs hold the rest). It waits up to 6 h, then fails with `score.FAILED`.
  Pass-1 took ~22 min in the C1r read once running.
- Chain log: `out/ens_read_chain.log`; step logs `out/logs_ens1/*.log`; markers `out/markers_ens1/*.DONE`.

## Remaining steps in the chain (automatic)
score -> id_ENS1, id_C1 (CTRL-T b) -> families (p5c_families ENS1:C1) -> `ens_read.py --arm ENS1` (rewrites the three outputs above with families + all controls).

## Exact next steps
1. If `out/markers_ens1/score.FAILED` appears (cgate timeout), relaunch: `export CMDFILE='E:\Projects\TanitAD-artifacts\ensscore\read\run_ens_read_ENS1.cmd'; powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt` (resumes by markers; a lower floor needs an edit of the `step score 7000` line: do it only when no chain is running).
2. When `refe_stage2_ensmin_ens1.csv` has 12,148 lines: copy `run_ens_read_ENS1.cmd` to `run_ens_read_ENSMIN.cmd` with arg `ENSMIN` and stdout `chain_stdout_ENSMIN.log`, launch the same way. (Without the CSV the script prints SKIP and exits 0.)
3. When ENS1r's harness CSV exists (and `work/ens_ens1r/ctrl_ENS1r.json`): same with `ENS1r`; then re-run only the read for ENS1 so R is filled: `PY -I ens_read.py --arm ENS1 --p5c-dir <EV>/p5c --out-dir out` (cheap, ~30 s, PYTHONPATH not needed).
4. Delete `out/tmp` (this agent's TMP for the chain) when all chains are done.
- ENS-MIN: its proposals.npz has no `pick20`, and none can exist (the ENS1 dump keeps a 20-pose plan only for the picked proposal). `convert` accepts a dump without pick20 (plans8 form, transparent frame at dt 0.5, not the registered form). The script therefore converts BOTH arms of the ENS-MIN pass without dumps (like-for-like); tracked frame (the judged one) is unaffected. Printed in the report as a note.
- ENS-MINr (R for ENS-MIN) has no builder (needs the ENS1r dump + a harness pass): printed as PENDING.

## Disclosures
- "Unsafe-as-planned" (M5): the text of D-REFE-HEADATTR-1 was not found (tip export, E: checkout, mirror grep). `ens_read.py` prints a labelled STAND-IN definition (pick has NC, DAC or TTC < 1 while a proposal with all three == 1 exists). Replace with the card's definition if it differs.
- A mechanics rehearsal of the ENS-MIN path (ENS1 CSV as stand-in, labelled REHEARSAL) printed ENS-MIN's table-derived descriptive numbers (switch counts, selection quality) once; the rehearsal outputs were deleted. No ENS-MIN number was chosen or interpreted.

## Deletions logged (this agent, literal paths)
- `E:/Projects/TanitAD-artifacts/ensscore/read/out_rehearsal/{VERDICT_ENSMIN.txt,read_ENSMIN.json,report_ENSMIN.txt}` and the empty dir (own rehearsal output, re-creatable; ~25 KB).
- `E:/Projects/TanitAD-artifacts/ensscore/read/__pycache__` (py_compile / import cache, regenerable).
