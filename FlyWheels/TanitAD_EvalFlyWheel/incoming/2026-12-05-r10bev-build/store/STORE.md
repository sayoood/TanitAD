# R10-BEV navtrain label store (open item R10B-LABELS): built and staged on Thor (MM, 2026-12-06)

**What.** The NAVSIM BEV-semantic label store for the R10-BEV arm (PREREG_R10BEV, sealed): one uint8 map per trainer token, 7 TransFuser classes,
planner frame 60 m x +-16 m at 0.25 m (PREREG sec. 8 S3 (1)), keyed by the trainer's clip ids through `token_table_nt.json`.

**Where it ran.** The shared A5000 pod, CPU only, nice 19, 2 workers, `pod_bev_build.sh` (in this folder): a 200-token pilot, then the full store
only if the pilot exited 0 with 0 failures. Code: the stack export used for the R10-WPS store (e5ded368 + the landed `make_loader`
frame_interval fix, 4f976170). That tree's files are CRLF-converted; e.g. `bev_raster.py` is md5-identical to the tip after stripping CR.
Logs: the 1,310 sha256-verified navtrain logs. Token table: 99,400 rows, md5 24005dd615447c0a2ffbf0306a78f79f. Maps: nuplan-maps-v1.0.

**Result (MEASURED, the build.json files here).**

| run | tokens built | failed | md5 | bytes | wall | CPU-s/token |
|---|---|---|---|---|---|---|
| pilot (first 200 rows) | 200 | 0 | ef8ca231cb3e7fd7959114be283adafe | 275,946 | 15 s | 0.059 |
| **full** | **99,400 of 99,400** | **0** | **25dad256e424e31b4ec2a27018c793c3** | 122,720,721 | 2,067 s | 0.026 |

The log carries 2,422 `RuntimeWarning: invalid value encountered in cast` lines from `nuplan/common/maps/nuplan_map/utils.py:413`. That is the
devkit's own map filter casting NaN ids; no traceback, no failure.

**Staged on Thor.** `/home/nvidia/r8ns/nt/labels/r10_bev/r10_bev_navtrain.npz` (+ `.build.json`), copied at nice 19 / ionice idle; md5 re-read on
Thor = 25dad256... (match). The pod copy stays at `/workspace/r8ns/navtrain_full/bev/`.

**Argv (CORRECTED 2026-12-06, same day).** The argv in git KEEPS its two `@@FILL:` markers. `stack/scripts/r10bev_provider.py:15` fills them at launch
from the env `R10BEV_LABELS` / `R10BEV_LABELS_MD5`, and `tests/test_r10_bev_gate.py::test_the_r10bev_argv_is_a1xc_plus_exactly_the_lever` pins the
markers. The MM first landed the argv with the values filled in (5e85476f); that turned the test RED on the tip. It was reverted to the previous blob in the next commit.
At the launch: `R10BEV_LABELS=/home/nvidia/r8ns/nt/labels/r10_bev/r10_bev_navtrain.npz R10BEV_LABELS_MD5=25dad256e424e31b4ec2a27018c793c3`.
`--w-r10-bev-sem` / `--r10-bev-w-bounds` remain `PENDING-CALIBRATION` (S2.2 needs A1's checkpoint on a GPU).

**Not settled.**
- The open item `R10B-LABELS` in `launch_gate.py` is still open. The profile text also says "99,824 train tokens", while the trainer's table holds 99,400 rows
  (MEASURED, md5 above). The coverage that decides is the mint's G-LIVE read (`r10_bev_n_labelled` == the batch on every row; floor 0.999 of windows).
- Label fidelity: devkit parity was 0 mismatches at v1.1 and v2.0 on real navtest tokens (`D-R10BEV-THOR-1`); this build adds no new fidelity read.
