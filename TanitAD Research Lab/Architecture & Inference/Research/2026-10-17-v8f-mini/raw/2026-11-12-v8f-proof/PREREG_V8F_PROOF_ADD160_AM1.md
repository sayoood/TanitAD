# ADD160 Amendment 1 — part B rerun at A5's run settings (written after part B's first run, before its rerun)

**What happened (MEASURED, `C:/Users/Admin/wua_work/a5t1/near/RESULT_NEAR.json`, first run):** control kB2 (the LEAD variant reproduces A5's banked dv(LEAD) per window within 1e-6 m/s) read 9.92e-6, 9.54e-6 and 9.57e-6 m/s at seeds 0, 1, 2: **part B is INVALID as committed**, and its name is withheld. kB1 (empty mask, bit-identical traj30) passed at all three seeds. The first run's metric values are reported beside, deciding nothing.

**Cause (HYPOTHESIS, from the two runs' settings):** the first run used `--batch 16 --threads 6`; A5's banked run used its defaults `--batch 32 --threads 4` (`wua/a5/wua_a5.py` lines 507-508; its log advances in steps of 32). A different batch split and thread count change the float32 reduction order of `forward_infer`, and the planned speed's float32 resolution near 10 m/s is of the order of 1e-6 m/s, which is the size of the miss.

**Amendment:** part B is rerun once with `--batch 32 --threads 4` (the same windows in the same order, the same variants in the same order as A5). Nothing else changes: the NEAR rule, the metric, the bootstrap, the name rule, and the kB2 bar of 1e-6 m/s, which is not moved. If kB2 still fails, part B stays INVALID, and the reported cause is that hypothesis, refuted.
