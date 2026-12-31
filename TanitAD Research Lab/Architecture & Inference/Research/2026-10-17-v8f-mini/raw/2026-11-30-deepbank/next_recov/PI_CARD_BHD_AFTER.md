# PI card: after B-hd read HD-NO-EFFECT + HEAD-SILENT, run B-s? (MM, 2026-12-10)

## What the read says (MEASURED, `next_recov/bhd/RESULT_BHD.json`, PREREG_L2_BHD sha 7705a553)
Tier T1-kin/hb0.2, aged P30, readout K, own-pose cells; paired episode-cluster bootstrap over 141 episodes, B 2000, seeds pooled
(episode question only, H-ESTIM-SEED-1). Controls P0, C1-C5 all PASS; C1: the re-rolled T9 control reproduces the dose read's
per-seed D_T9 exactly (-0.5472 / -0.5363 m, difference 0.0).

| | value | 95 % CI | seed 0 / seed 1 | name |
|---|---|---|---|---|
| D_HD = BHD - T9r, aged along excess | +0.0146 m | [-0.0529, +0.0814] | +0.0122 / +0.0170 | **HD-NO-EFFECT** (CI inside +/-1.0 m) |
| r = median abs(dv_hat) / median abs(dv) | 0.0187 / 0.0213 | | | **HEAD-SILENT** (< 0.05 both) |

* The head points the right way but says about 2 % of what is needed: mean dv_hat +0.020 / +0.044 m/s against -mean dv
  +0.466 / +0.222 m/s; median abs(dv) 1.36 / 1.35 m/s. L2B at dose 0.1 read r 0.014 / 0.010: five times the dose barely moved it.
* Beside (names nothing): the plan keeps its speed gap, beta on dv * t_k 0.924 (BHD) / 0.931 (T9r) / 0.947 (L2B), R2 0.67;
  BHD - T6 = -0.527 m [-0.825, -0.246], i.e. T9's own dose effect, unchanged by the head.
* Four families BHD - T9r, aged and fresh: LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC (aged; fresh arcs 30 / 50 / 80 m) all
  NOT-SEPARATED. Fresh guard: none separated worse (9 cells). One aged cell has an interval excluding 0, heading error -0.86 deg
  [-1.81, -0.21], but below its seed floor 3.61 deg, so it is not a finding.
* Stated guess before data: HEAD-PARTIAL, D_HD -0.1 to -0.6 m. The name HD-NO-EFFECT matched; the head name and the sign of D_HD
  did not.
* One fix during the read: `bhd_read.py` crashed at its last step on an import under `python -I` (its own folder is not on the
  path). One line added that folder; the analysis code is unchanged; relaunch skipped every finished step.

## What it means (committed in PREREG_L2_BHD before data)
"The plan loss does not train the head even at dose 0.5: next B-s, the head's own supervised loss toward the recovery speed
(needs a PI go)."

## B-s is built and tested (CPU only, nothing trained): `next_recov/bs/SCOUT_BS.md`
* Loss `along_sup = w * mean smooth_l1(dv_hat, dv_tgt)` over the DAgger-swapped rows, dv_tgt = logged speed minus the row's own
  speed at NOW, which is exactly -dv of the read (`offset_replay.py:61` -> `pre_offsets`). A label only; never a model input.
* 24 tests pass; at w 0.0 the trainer equals the L2B trainer bit for bit; 7 of 7 mutants caught; files banked in
  `next_recov/bs/banked/` (trainer sha 53c953b9, test sha 9be49cfa; the first landed version of this line had the two swapped,
  found by the kit12 agent and checked by the MM with sha256sum on both files, 2026-12-10).
* Size at w 1.0 (ESTIMATED from the T9r records): about 1.45 at dv_hat 0, about 6 % of BHD's last total loss (22.7).

## Options (each 2 arms on the dev box, ~35 min training each, then the CPU read; T9r's rollouts are reused as the control)
| # | arm | what it tests | cost | needs |
|---|---|---|---|---|
| 1 | **B-s (recommended)**: BS_sK = T9_sK argv + `--along-head on --w-along-sup 1.0 --along-sup-windows swap` | can the head learn the recovery speed when told directly, and does that lower the aged along excess beyond T9? | ~0.7 GPU-h + kit + read | your go: a new loss term |
| 2 | B-s on all windows (`--along-sup-windows all`: logged rows learn dv 0) | the same, with the head also taught to stay quiet on the logged path | same | your go |
| 3 | not now | | | |

Design choice I would pre-register with option 1: the new term also trains O's trunk (as built), because the lever is the
target signal; a head-only (`h.detach`) arm is the attribution follow-up if B-s lowers the excess.

Next steps on a go: freeze PREREG_L2_BS (primary D_S = BS - T9r, names S-LOWERS / S-NO-EFFECT / S-RAISES / UNRESOLVED /
BLOCKED, the same bar 1.0 m and F 0.248 m; secondary r with the same bars), build kit12 from kit11 (G-DVB entries for both
flags, smoke probe extended, a real-bank check that the bank's own speed equals the read's own speed), launch gate, train, read.
