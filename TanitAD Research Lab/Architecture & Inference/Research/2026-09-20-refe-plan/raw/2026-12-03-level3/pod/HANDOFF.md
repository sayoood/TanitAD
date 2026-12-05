# HANDOFF Level 3 pod smoke (2026-12-03). SMOKE MEASURED (A5000 24 GB, shared pod)
Results: `SMOKE.json` (both runs), `SMOKE_ck1.json`, `SMOKE_nock.json`. Pod: /workspace/refe/{code,smoke,labels,venv,logs}.
## State
- venv /workspace/refe/venv (system-site torch 2.8.0+cu129 unchanged, cuda True) + opencv-python-headless 4.11.0.86 (--no-deps). Dev box cv2 is 4.11.0 (JPEG decode/resize may differ at the bit level: not checked).
- Code = import closure of l3_train.py (31 files, /workspace/refe/code), from mirror origin/agent/arch-inf-20260803 + level2/level3 build files, no edits.
- Backbone: NOT needed. C1 is a FULL-format ckpt; REFe(cfg) builds without disk weights; load_c1 ran with REFE_BACKBONE_ROOT = empty dir (OK, 8.6 s).
- Labels: Pool runs UNCHANGED on a compact npz (`pod/make_table.py`): keys token, props, logits, pick, tr_nc..tr_ddc, tr_pdms, source dtypes, no cast; index file/sha256 columns point at the table. Full table labels7760.npz 145,580,292 B sha256 874263af2b8bdd61813a8b4afed03a20c4c338592510e9a5cd3edf54ed80008a, UPLOAD RUNNING (detached, ~0.036 MB/s, ~65 min from 21:31Z) to /workspace/refe/labels/labels7760.npz.part. Done marker (local): scratchpad up2.done. When complete: `mv labels7760.npz.part labels7760.npz; sha256sum` must equal the above; then `python labels/make_pod_index.py /workspace/refe/index_l2.csv /workspace/refe/labels/labels7760.npz /workspace/refe/index_pod_l2.csv` (frames -> /workspace/refe/frames/<log>/<CAM>/<name>, the other stream's folder: verify all 31,040 files exist first).
## Next
Launch real run = HANDOFF(build) command with --index index_pod_l2.csv, paths on pod, under flock gpu.lock, <=1 h resumable units NOT yet supported by l3_train (no resume): decide. Needs a launch-gate PASS token (not minted; gate not landed).
