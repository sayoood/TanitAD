# HANDOFF ADD176 AM3 build (written 2026-12-06)
Card `PREREG_V8F_PROOF_ADD176_AM3.md` sha256 7cd92d118a5afa95... (frozen, unedited). Nothing launched, no pod GPU touched, nothing committed.

## Files (sha256 equal on dev box `F:/TanitAD-scratch/v8proof/add176/` and pod `/workspace/v8proof/add176/code/`)
* add176_predecode.py 214c47f7c8f32741b9124243cdf63f5851f1c033392df1279703079be3ac68ee
* add176_encode3.py 26951451c5fe93de99384c32e3a833101d20a6e65ff6da0a108d031d65c19e21
* add176_full3.py ed7329dd525807eed68b4cb8add9e559421b8c91dcf61d1864312b11f38a3daf
* tests/test_add176_am3.py 8a559573d64d52073f947301bf68aa470ced0c07a21e69d4e945e8e0f8d4b7a0 (pod: code/tests/)
* PREREG_V8F_PROOF_ADD176_AM3.md 7cd92d118a5afa9513f86becf80b8abb3192bb633bff91649924935b500bb9ea (pod copy in code/, a copy only; the driver looks in add176/ then code/)
* watch_full3.sh (dev box only, like watch_full2.sh; counts `add176_full3.py`)

## Tests
Dev box (venvs/tanitad python): AM3 file 10 passed; whole add176 tests folder 85 passed (75 old + 10). Pod (venv python, PYTHONPATH=add176/pylibs, CUDA_VISIBLE_DEVICES=-1): AM3 file 10 passed; whole folder 85 passed.
Note: dev box tests need OMP_NUM_THREADS=2 (the box was saturated by other sessions).

## Design points
* Predecode disk: pod `/` and `/workspace` are the same overlay (st_dev equal, 226 GB free at build time), so there is no faster local disk; `/dev/shm` is RAM (24 GB) and counts against the container memory limit. Folders: `/workspace/v8proof/add176/work/full/predecode/<block|c1r3>`, deleted per block by literal path (logged in DELETIONS.log) after both encodes.
* Disk check: predecode refuses (rc 3, driver STOP) when free < estimated block bytes + 50 GB; bytes per frame is measured in c1r3 and recorded (STATE.json `c1r3.bytes_per_frame`).
* State: `c1r3` (per-step records, `ok`, `pairs`, `gpu_s_rate`), `enc3_gpu_s`, `enc3_clips`. A recorded c1r3 is reused; a step recorded as failed is a STOP that a relaunch refuses to retry. full2's `c1r2` state is not touched.
* AM3_LAUNCH.json is written at start (before c1r3 and block 1) with sha256 of predecode, encode3, full3 and the card.
* Not run: c1r3 and everything in full3 (no CPU/GPU smoke of the driver itself; its pure helpers are tested, its pod flow is untested end to end).

## Launch (detached, as full2)
Before it: `full/STOP.txt` from the AM2 stop exists. Read it, set it aside (`mv full/STOP.txt full/STOP_<ts>_am2_gpu_rule.txt`), delete `/workspace/v8proof/add176/STOP` if present, add the SHARING.md line, then:
`bash F:/TanitAD-scratch/v8proof/pod/pssh.sh "cd /workspace/v8proof/add176 && PYTHONPATH=pylibs nohup setsid nice -n 10 /workspace/v8proof/venv/bin/python code/add176_full3.py < /dev/null > full/full3.out 2>&1 &"`
Watch: `bash F:/TanitAD-scratch/v8proof/add176/watch_full3.sh` (background). Stop: `touch /workspace/v8proof/add176/STOP`.

## Deletions
Dev box and pod pytest basetemps of this build (own, literal paths), logged in `DELETIONS.log`. Nothing else deleted.
