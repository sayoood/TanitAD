# R10-WPS navtrain store: the full build (MM, 2026-12-06)

**What it is.** The refcv10 P1 R10-WPS label store over the trainer's whole navtrain token table. It holds, for each token, the NAVSIM
scene at the window's t0: the drivable mask plus the future agent boxes at the 8 labelled frames. The trainer reads it with
`--r10-wps-labels <path>` and `--r10-wps-labels-md5 <md5>`.

**Where it ran.** The shared A5000 pod, CPU only, nice 19, 3 workers, `pod_wps_build.sh full` (the script landed beside the pilot in
`../navtrain_pilot/`). Code: a stack export of e5ded368 plus the landed `make_loader` fix (`frame_interval=1`, 4f976170).
Logs: the 1,310 navtrain logs copied from Thor, all sha256-matched (1,310/1,310). Token table: the trainer's own `token_table_nt.json`,
99,400 rows, md5 24005dd615447c0a2ffbf0306a78f79f.
START 2026-12-06T03:39:03Z, END 03:45:31Z, rc 0, wall 388 s.

**Result (MEASURED, `r10_wps_navtrain.build.json` in this folder).**

| field | value |
|---|---|
| store md5 | **ceb7b71efd25380668620c55f7fab147** |
| bytes | 1,023,049,813 (10,292 per token) |
| tokens built | **99,400 of 99,400** |
| failed | **0** |
| agent boxes | 29,461,191 (k_max 278 per frame) |
| drivable cells | 1,631,439,145 |
| ego-path audit | **593,567 of 593,567 drivable, 0 occupied** |
| polygons with holes ignored | 355 |
| classes dropped | none |
| CPU-s per token | 0.0105 (wall 375 s) |

The pilot ESTIMATED ~70 CPU-min and ~1.1 GB. The real build took 17.4 CPU-min and 1.02 GB. The pilot's 0.042 CPU-s per token is
4x the full build's 0.0105; the cause was not measured.

**Copies.**
- pod: `/workspace/r8ns/navtrain_full/wps/r10_wps_navtrain.zip`
- Thor: `/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain.zip`, md5 re-read on Thor = **ceb7b71e...** (match); streamed in 122 s at
  nice 19 / ionice idle while A1X-C trains.

The 1.0 GB store is NOT in git. It can be rebuilt from the logs, the token table and the landed builder in ~7 min on the pod.

**What it does NOT settle.**
- No head has trained on it yet. The R10-WPS arm still needs a launch-gate PASS: G-LIVE on real data and G-DVB on the four flags.
- The ego-path audit shows that the labels agree with the ego's own path, not that the boxes are right. The box check is the 16/16
  bit-identical control in `../navtrain_pilot/NAVTRAIN_PILOT.md` plus the P1 agent's navtest real-data check.
