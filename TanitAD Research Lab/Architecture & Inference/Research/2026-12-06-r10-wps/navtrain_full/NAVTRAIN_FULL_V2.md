# R10-WPS navtrain store v2: the drv-v2 full rebuild (2026-12-06)

**What it is.** The full navtrain label store rebuilt with `drv_def` pdm_dac_cellcentre/2 (cell centre strictly inside a ROADBLOCK, INTERSECTION or CARPARK_AREA polygon, holes respected; see `../DESIGN.md` correction and `../pdm_parity/PDM_PARITY_V2.md`). It replaces `r10_wps_navtrain.zip` (md5 ceb7b71e..., drv 0.99059 agreement with PDM, no `drv_def`). The reader refuses a store without `drv_def`, and the launch pins the new md5.

**Where it ran.** The shared A5000 pod, CPU only, nice 19, 2 workers, `v2/pod_drv_v2_chain.sh` step 3 (START 2026-12-06T04:52Z, DONE 05:15:23Z, rc 0). Same token table (99,400 rows) and logs as the first build.

**Result (MEASURED, `r10_wps_navtrain_v2.zip.build.json` in this folder).**

| field | value |
|---|---|
| store md5 | **a47f58b5a04e81a23cb1480df5814daf** |
| bytes | 1,023,049,953 (10,292 per token) |
| tokens built | **99,400 of 99,400**, n_failed **0** |
| agent boxes | 29,461,191 (k_max 278), identical to the first store |
| drivable cells | 1,603,007,108 (first store 1,631,439,145: -1.74 %, the fat-edge cells and connector polygons removed) |
| ego-path audit | **593,567 of 593,567 drivable, 0 occupied** (fractions 1.0 / 0.0, as run 1) |
| polygons with holes handled | build.json reports 0 (field `polygons_with_holes_handled`; the first build counted 355 ignored; whether the v2 counter counts them is UNVERIFIED) |
| CPU-s per token | 0.027 (cpu 2,685 s, wall 1,368 s; the first build: 388 s with 3 workers) |

**Parity.** PASS on 2,089 fresh tokens, agreement 1.0 over 64,174,080 cells, 0 disagreements (`../pdm_parity/PDM_PARITY_V2.md` sec. 2-3). Control (f): the full store's `drv` for those tokens is bit-identical to the tested store.

**Copies.** pod only: `/workspace/r8ns/navtrain_full/wps/r10_wps_navtrain_v2.zip` (the old store stays beside it). NOT copied to Thor: that is the Master Mind's step, and the pin expects `/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip`. Not in git; rebuildable from the logs, the token table and the landed builder in ~23 min on the pod.

**Does NOT settle.** No head has trained on it; the arm still needs a launch-gate PASS (G-LIVE, G-DVB). The ego-path audit shows the labels agree with the ego's own path, not that the boxes are right.
