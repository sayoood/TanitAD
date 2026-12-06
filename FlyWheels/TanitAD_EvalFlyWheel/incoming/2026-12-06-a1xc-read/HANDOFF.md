# HANDOFF: A1X-C read kit (prep only; nothing launched, no GPU used)

State 2026-12-06: A1X-C done on Thor (summary.json done true, 24956, zerograd PASS). Kit built and staged under `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-06-a1xc-read/`; plan `A1XC_READ_PLAN.md`, commands `RUNBOOK.md`.
Verified: 25 pytest pass (`pytest --basetemp=C:/...`, needs `A1READ_CODE` + `PYTHONPATH=<taniteval export>` outside the repo layout); dry run on CPU with real banked CSVs `ALL_OK` (`results/dry_run/`); path probes pod/Thor/dev `missing=0`.
NOT verified: the pod/bash scripts were `bash -n` checked only (never run, kit not on the pod); `mk_a1xc_md5.sh --write`; families phase; distance keeping and STRATEGIC cannot be computed (work items).

Next exact step (MM): decide (1) pod vs Thor (recommend pod B_POD), (2) `--r2 apply|raw`, (3) write `AMENDMENT_ACK_A1XC.txt`. Then RUNBOOK section 0 -> 1: ship `pod/*.sh` to `/workspace/r8ns/x2x3kit/a1xc/`, append `thor/a1xc_items.tsv` to Thor's `podxfer/items.tsv`, start `xfer_stream.sh XCE` (~26 min), `KINDS=ema` selection (~2.8 h), `dev/a1xc_pull_read.sh select`. If `navtest_read` is false the outcome is NO-SAMPLE-GAIN and nothing else runs.
Check a job with a script, not turns: `bash pod.sh 'grep -E "ZZSEL_ema_DONE|ZZREFUSE|ZZCTRL_ALL_PASS|ZZNT_ALL_DONE" /workspace/r8ns/nt/x4c/*.out'`.
Do not: change the snapshot set, selection, plateau rule or outcome map after any A1X-C read; read navtest before `ZZCTRL_ALL_PASS`; pair Thor-rolled arms with the banked B_POD rows.
