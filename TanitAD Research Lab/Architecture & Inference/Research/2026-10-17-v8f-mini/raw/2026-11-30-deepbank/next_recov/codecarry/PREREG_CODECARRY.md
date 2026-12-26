# PREREG: does the along head read the speed gap from the true tactical code? (diagnostic beside H-ST-BS-1 and H-ST-BS4-1, MM, 2026-12-14)

Frozen before any number of this read. CPU replays only, no training, no name of another pre-registration changes.

## Why (MEASURED, known before this file)
* `dvkey/RESULT_DVKEY_{BS,BHD,BS4}.json`: at the first scored call the head says g_eval 0.055 / 0.041 of the gap (BS4), 0.036 / 0.033 (BS). Registered name
  BLOCKED on all three pairs: control K2 (one shuffle, bar 0.10) read -0.125 / -0.234 / -0.149 on seed 0. K0, K1, K3 pass. `dvkey/K2_NULL.json`, `K2_INFLUENCE.json`:
  the shuffles centre on 0 (means 0.002 to 0.008, sd 0.05 to 0.06); 4 to 8 % of single shuffles miss the bar; the three arms share one draw.
* `bs4r/HEADFIT_*.json`: on training rows the head reads g_fit 0.724 (BS4_s0), 0.657 / 0.641 (BS), with `model.loss(p_gt=0.5)`.
* Read from source (`v8f_mini.py` `_forward`, `_code_gt`): with probability p_gt a training row hands O the TRUE tactical code in place of T's own. That code holds
  `v_a_ms`, `lon_v_target_ms`, `v_end_ms`, `v_lo_ms`, `v_hi_ms` of the LOGGED drive. The DAgger swap rebuilds the ego inputs, and of the labels only `lab_s.rc`
  (`v8f_dagger.py` LABELS_RE_EXPRESSED), so on a swapped, teacher-forced row the code minus the own speed IS the gap. Inference never has that code. Training used p_gt 0.2.
* The training pool is 14,512 clips and 985,048 windows per seed, with about 75,000 swapped rows per arm: learning windows by heart is unlikely to explain g_fit.

## Measurement (`codecarry.py`)
The banked aged argv of an arm is replayed as in PREREG_DVKEY. At the first scored call of each window the same batch is run again with only O's code changed
(`_forward(code_override=...)`), and dv_hat is recorded per condition:
| condition | code O reads |
|---|---|
| OWN | T's own prediction (what drives) |
| OWN2 | the same code handed in through `code_override` (control) |
| GTALL | the true code |
| GTSPEED | own code, the 8 `lonspeed` cells true |
| GTVA | own code, only `v_a_ms` true |
| GTREST | true code, the 8 `lonspeed` cells own |
| SHUF | the true code of a window of ANOTHER clip of the batch |
| LABELS | the trainer's path at p_gt 1.0 (true code and true route checkpoints) |
Arms BS_s0, BS_s1, BS4_s0, BS4_s1; all aged windows with a label at that row (n reported). Statistics as PREREG_DVKEY (g through the origin, Pearson, skill);
95 % intervals: episode-cluster bootstrap, B 2000, rng 0, paired between conditions (episode question only; one training run per seed).

## Names (per arm pair, seeds 0 and 1), G = g(GTALL) - g(OWN)
| name | condition |
|---|---|
| CODE-CARRIES | G >= 0.25 with its interval above 0.10, AND Pearson(GTALL) - Pearson(SHUF) >= 0.20, on both seeds |
| CODE-NOT | G < 0.10 on both seeds |
| CODE-PART | otherwise |
Reported beside, names nothing: the share of G that GTSPEED and GTVA alone give; GTREST; LABELS.

## Controls (a failure makes the name BLOCKED)
* C0 the (ci, t0) order and dv equal `dvkey/out/<arm>_key.npz`, dv to 1e-6, and OWN equals its banked dv_hat to 1e-3 m/s at every window.
* C1 OWN2 equals OWN to 1e-6 m/s at every window.
* C2 dv_hat := dv_tgt reads g 1.0 and skill 1.0, dv_hat := 0 reads 0.0, exactly.
* C3 the true `v_a_ms` is the logged speed at the code's row: median |v_a - logged v| <= 0.10 m/s (else the reading "the code holds the logged speed" does not apply).

## Meaning (committed)
* CODE-CARRIES: what the head learned in training comes from a label it does not have when driving. Then neither a larger W, nor more windows, nor a new head input is the
  first lever; the first lever is to supervise the head only where O reads T's OWN code (the term's mask leaves out teacher-forced rows, or swapped rows get p_gt 0). That is a
  new training arm: a PI card, after a CPU probe of whether O's read h under its own code holds the gap on held-out clips.
* CODE-NOT: the code is not the carrier. Next CPU read: the same aged replay on 141 TRAINING clips (clips against row construction).
* CODE-PART: both, in that order.
It never changes the name of H-ST-BS-1, H-ST-BS4-1 or PREREG_DVKEY.

## Stated guess (HYPOTHESIS)
CODE-CARRIES on BS4 (g(GTALL) 0.4 to 0.9) and on BS (0.3 to 0.8); GTSPEED gives more than half of G.
