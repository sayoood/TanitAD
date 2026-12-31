# DECISION: the pose clock of E3's W1 / W2 read (MM 4a3d05, 2026-11-30 ~04:00Z, BEFORE any E3-final number)

Register row: `H-R9-W12-CLOCK-1`. This is the same class as `H-R9-W5-FLOORCLOCK-1`: an E3 bar whose comparison arm sat on the other pose clock.

## 1. Finding (MEASURED, 0 GPU, dev box; notes `hold_r9_w12_clock/agent/`, outputs `F:/refcv9_e3/w12_clock/`)

* **As configured, E3's W1 / W2 read REFUSES.**
  * refcv9's S6 dumps are on the CORRECTED pose clock (`r9e3_roll.sh:60` refuses `R8_NO_POSE_SYNC`).
  * The baseline is refcv8 EMA-48,852 + H2cn (`R8-SHIP-H2CN-1`, arm `H2CN_DEPLOY8`), and it is on the UNSHIFTED clock:
    * its GT dump is `refcv8_eval_archive/battery/step48852ema_pf/s6_s<S>` (`r9e3_floor.py:22-23`);
    * its plans `DEPLOY8_POS_step48852ema_pf_s<S>.npz` were built with `R8_NO_POSE_SYNC=1` (`run_ship_r8_sub.sh:13`, `h2cn_freeze.py:18`, `chain_l1c.sh:16`).
  * `r9_e3_w12.py:_align` refuses a GT difference above 1e-4 m.
* **Measured on E2 K2DC02's corrected-clock S6 dump** (DEV, 70 episodes, 1,848 windows, all present in the baseline; seed 0, and seed 1 identical):
  * GT `g` differs by up to **0.717 m**: median window max 0.031 m, 90th percentile 0.144 m, 99.0 % of windows above 1e-4;
  * v0 differs by up to **0.090 m/s**.
* **No W1 / W2 run has ever paired a corrected-clock refcv9 dump with this baseline.** Only pytest temp dirs exist.

## 2. Options weighed

| option | verdict | why |
|---|---|---|
| (a) re-apply refcv8's frozen H2cn to a corrected-clock refcv8 roll | rejected | ~2 GPU-h plus a fork of `ship_r8_sub_forward.py`, and the stage was FITTED on the unshifted clock: still a clock hybrid, only a costlier one |
| (b) raw refcv8 on the corrected clock as the baseline | ⛔ rejected | it replaces the registered baseline with an EASIER one (FD 0.151 vs 0.069): a moved goalpost |
| (d) refit refcv8's stage on the corrected clock | rejected | its fit rows are gone (`H-R9-W5-LEVER-1` build), and a refit is not the shipped stage |
| (c) both arms on the corrected GT, the baseline's registered plans unchanged | **ADOPTED, with the bias guard below** | the baseline stays the shipped system's own outputs; only the GT it is judged against moves to the true clock, the same for both arms |

## 3. The decision

1. **Same GT for both arms.** The W1 / W2 reader takes the baseline's GT `g` and v0 from the refcv9 (a) dump on the paired windows. The baseline's PLAN stays the banked `H2CN_DEPLOY8` npz.
   * The window sets must still match exactly.
   * The population mask stays the registered, model-independent `S6_compliant`.
   * A new reader flag, `--b-gt-from-a`, does this. With the flag off, the reader is unchanged and still refuses.
2. **The clock-bias guard.** Scoring the baseline's plans on the corrected GT moves its rates a little.
   * MEASURED on E2 K2DC02's windows: FD 0.0680 → 0.0690, MD 0.476 → 0.477; seed 1 MD 0.473 → 0.477.
   * The reader measures this per row and per seed AT READ TIME on eval139's windows: `bias` = the baseline's rate on the corrected GT − its rate on its own GT.
   * The verdict reads the paired CI shifted by **max(0, bias)**. That is the conservative direction for both rows, which are lower-is-better:
     * a baseline that the GT swap made worse can never manufacture W1's "separated lower" or W2's "not separated worse";
     * a bias that makes the baseline better is not credited.
3. **Nothing else moves.** These stay exactly as written: W1 = FD separated lower than refcv8 + H2cn; W2 = MD not separated worse; the estimator (paired episode-cluster bootstrap over eval139 episodes, B 2000); seeds 0 and 1; T1.
4. **Read-time inputs, named so the read cannot start without them:**
   * `R9E3_W12_B_DUMP_ROOT = C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf`;
   * `R9E3_W12_B_PLAN_DIR` = the `H2CN_DEPLOY8` dir;
   * `R9E3_BATTERY_CODE` (the default battery-code dir is absent from a stack/taniteval/tools export).

## 4. Evidence class

* The clock differences and rates above: MEASURED on DEV, 70 episodes; one model's windows (E2 K2DC02); T1.
* The bias at E3's read: MEASURED then, on eval139. The E2 numbers only show its scale, and no bar reads them.
