# E-P3 read: frozen DINOv3 ViT-L/16 vs A1's trunk (refcv10 P6). Read by the MM, 2026-12-06, under the rule in README.md

**Rule (README.md, written 2026-12-05 23:57Z, before the probe trained at ~00:19Z on 12-06).** P6 is supported iff the paired delta (DINOv3 - A1)
is >= +0.03 AUROC on BOTH targets AND each lower CI bound is > 0. Otherwise P6 is NOT supported: keep A1's trunk.

**Result (MEASURED, `results/EP3_RESULT.json`; tier: T0-style probe on frozen features, labels from the NAVSIM PDM metric cache, navtest
non-reactive; not a driving number).** Train 2,089 tokens / 66,577 queries; test 6,073 tokens / 218,263 queries. Estimator: log-cluster bootstrap.

| target | A1 AUROC | DINOv3 AUROC | paired delta [95 % CI] | clears +0.03 with CI-lo > 0? |
|---|---|---|---|---|
| y_drivable | 0.847 [0.832, 0.862] | 0.938 [0.928, 0.947] | **+0.090 [+0.080, +0.100]** | yes |
| y_occupied | 0.768 [0.752, 0.782] | 0.786 [0.765, 0.804] | **+0.018 [+0.004, +0.032]** | **no** (below the margin) |

Controls: shuffled-feature arms 0.598 / 0.546 (A1) and 0.595 / 0.562 (DINOv3), so the probes read features, not label structure alone.
Geometry-only floor 0.672 / 0.632.

**Verdict as written: P6 NOT supported. Keep A1's trunk.**

**Deviation from the README (stated, not hidden).** The README fixed the bootstrap at B = 2000; `code/ep3_probe.py:12` ran B = 1000.
This cannot change the verdict: the occupied delta (+0.018) is below +0.03 whatever its interval.

**What this does NOT show.** It does not show that DINOv3 would drive better, or worse. It is a probe on frozen features, one training seed of A1,
and an MLP probe fixed in advance.

**Post-hoc observation (HYPOTHESIS, not a claim).** The drivable gap is large: +0.090 AUROC, an interval far from 0. A1 has never been supervised
on drivable area (its 8-class SAM3 map head is dead under `--map-min-coverage 0.0`, PREREG_R10BEV sec. 7 item 10). That points at a SUPERVISION
deficit, which R10-BEV and R10-WPS target directly (both built, labels on Thor), rather than a backbone deficit.
The cheapest read of this hypothesis is to re-run this exact probe (same code, same tokens, same rule) on the R10-BEV / R10-WPS arms' trunks
after they train (~0.5 GPU-h each, ESTIMATED from this run's wall times). If the drivable delta to DINOv3 shrinks toward the margin, supervision
was the lever. Not pre-registered yet.
