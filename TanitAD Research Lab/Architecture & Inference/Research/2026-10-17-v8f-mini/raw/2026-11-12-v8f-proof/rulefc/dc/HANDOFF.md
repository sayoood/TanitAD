# HANDOFF — card ADD159 (DEBIASCLOSE10K)

State: card frozen 9e5a709e; queue 3038fbc8 shipped (box-2 preflight ok); driver rhacc10k/chain/drive_debiasclose.sh (out drive_debiasclose.out) runs chunks c1-c3, pulls each run into rulefc/hk/pull or pullp30 (sha-verified, box-2 copy deleted), then reads_debiasclose.sh (out reads_debiasclose.out; result rulefc/dc/DEBIASCLOSE10K_RESULT.json).
If the driver dies: check which HBX/V1X runs are in hk/pull, hk/pullp30 and which are still on box 2; a box-2 run folder without RUN_DONE.json stops the queue; resume with --skip-runs.
Next when ZZDCREADS-DONE: every rc 0 and controls_all_pass, d0 PASS; rows 233 (DX name + consequence, four families, tier, CIs) and 234 (reader-run floor RV, RB) in GAC_ROWS_162.md; hold 162; ls-remote; message the coordinator local_d1b9de00-7d76-4030-8bc5-507afd36195b.
Keep until the read is done: rulefc/hk/pull, pullp30 (E1, V1, HB, RLcA_P0 partners), rulefc/hk/table/*.npz. ADD154 runs banked on HF runs/headconst/ (rulefc/hk/BANK_VERIFY.json).
