# HANDOFF P9-EXIT-VLM RUN (2026-12-06 ~10:35 local): weights + uploads DONE, dry run QUEUED on the pod GPU flock. NOT sealed, NOT launched.
(Written at the end of an agent turn per the token rule: the dry run waits behind other jobs' flock holds; ruled's edge_infer held it 42+ min at hand-off.)

## Done (MEASURED)
* Weights: `Qwen/Qwen3-VL-8B-Instruct`, Apache-2.0, anonymous, HF_HUB_DISABLE_XET=1, 17 GB at pod:/workspace/p9vlm/qwen3vl8b; revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b; per-file sha256 in pod:/workspace/p9vlm/weights.sha256.
* Venv: pod:/workspace/ruled/venv (transformers 5.17.0, torch 2.8.0+cu128, PIL, accelerate 1.15; cuda True) used READ-ONLY, nothing installed. No HF token on the pod.
* Uploaded + verified: pod:/workspace/p9vlm/frames (8,448 jpg; sha256 sample e00016_f0 / e02058_f3 match local), out/events_vlm_LOCAL_ONLY.npz (sha256 a1683715... match), code/ (p9vlm_*.py, pod_chunk.sh, dry.sh, dry_summary.py, p9vlm_score.py). pod:/workspace/p9vlm/up_frames.tar (217 MB) is a leftover of mine: delete it when the frames are confirmed in use (local copy is the source).
* SHARING.md note appended (own folder, ~7 GPU-h ESTIMATED, flock + PRIORITY yield, STOP file /workspace/p9vlm/STOP).
* Code changes vs the landed 77888f04: `p9vlm_run.py` gets --lock none|devbox, --budget-s, --yield-file, and `--arm noq` now defaults to the same 300 events as shuffle; NEW `pod_chunk.sh` (15-min chunks, each under flock, yields to PRIORITY_refcv9 / STOP, loops until STATUS DONE); NEW `p9vlm_score.py` (V0-V5 + diagnostics; self-tested on synthetic records). Tests 10 passed. PREREG_P9_EXIT_VLM.md = the draft with the model, revision and prompt md5 (ac80de95cda3c281834f915ee874b541) FILLED and a `DRYRUN_RECORD_PLACEHOLDER` section 1a; UNSEALED.
  (repo-relative: TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/p9_exit/ ; local copy under C:/Users/Admin/p9vlm_work/repo/)

## Running now (pod, detached)
* `code/dry.sh` waits for `flock /workspace/locks/gpu.lock` + no compute app, then runs the 20 sealed dry-run ids (main arm, 40 passes) -> out/dry/results_main.jsonl, out/dry_run.log, out/dry_vram.txt (nvidia-smi total used MiB every 2 s; others' 10.5 GB is in it), out/dry_driver.txt (ZZDRY_start / ZZDRY_end). A second watcher then writes out/dry_summary.json + dry_summary.txt (mass median, s/pass, calls, peak total VRAM).
* Check: `bash C:/Users/Admin/ep23_work/pod.sh 'cat /workspace/p9vlm/out/dry_driver.txt; cat /workspace/p9vlm/out/dry_summary.txt; tail -5 /workspace/p9vlm/out/dry_run.log'`
* UNTESTED ON GPU: p9vlm_run.py (processor.apply_chat_template with PIL images, letter first-token ids). If it raises, fix the call (format-only; log it), re-run dry.sh. Needs ~18 GB free VRAM: if ruled etc. leave less, it waits on the flock/compute-app check, it will not OOM others.

## Exact next steps (fresh agent)
1. Read dry_summary: need mass_median >= 0.5 (else a format-only prompt fix; then recompute the prompt md5, see PREREG section 1) and s_median. Read NO bar. Wall estimate: passes = 4,224 + 600 + 600 = 5,424; time = 5,424 x s_median (+ ~1 min model load per 15-min chunk).
2. Put the dry-run numbers in PREREG_P9_EXIT_VLM.md section 1a (replace DRYRUN_RECORD_PLACEHOLDER), then seal: `python -c "import sys;sys.path.insert(0,'<p9_exit dir>');import p9vlm_lib as L;print(L.seal_file('<...>/PREREG_P9_EXIT_VLM.md'))"` (venv python C:/Users/Admin/venvs/tanitad/Scripts/python.exe); verify with L.verify_seal. Nothing from the full set is scored before this. Copy the sealed md + .sha256 into the repo layout above.
3. Upload the final code if changed, then launch DETACHED on the pod (three chunk drivers in sequence, one script):
   `cd /workspace/p9vlm; cat > full.sh <<'X'
#!/bin/bash
for A in main shuffle noq; do code/pod_chunk.sh /workspace/p9vlm/out/events_vlm_LOCAL_ONLY.npz /workspace/p9vlm/frames /workspace/p9vlm/out/full $A; done
echo ZZFULL_ALLDONE > /workspace/p9vlm/out/full/STATUS_FULL.txt
X
   chmod +x full.sh; (setsid nohup ./full.sh > full.nohup 2>&1 < /dev/null &)`
   Status: out/full/STATUS_main.json (done/total/elapsed/state DONE), out/full/STATUS_driver_<arm>.txt (ZZCHUNK_start/end, ZZWAIT_*), out/full/run_<arm>.log. Stop: touch /workspace/p9vlm/STOP.
4. When all three STATUS say DONE: pull out/full/results_*.jsonl (~1 MB) and run the scorer (sealed bars V0-V5, regression arm V5 included):
   `python p9vlm_score.py C:/Users/Admin/p9vlm_work/out/events_vlm_LOCAL_ONLY.npz <dir with results_*.jsonl> <out>/p9vlm_score.json`
   V0 also needs `grep -c "THROUGHPUT STOP" out/full/run_main.log` = 0. V5 RED voids every other bar. Then write P9_VLM_RESULT.md, the 40 control strips (`L.control_ids(calls)`, key file separate, local only), land per PREREG section 4.
5. Cleanup at the end (own temp): pod up_frames.tar, pod frames dir only if no further arm needs it (keep until verdict); weights 17 GB are re-downloadable (delete after verdict, not before); local C:/Users/Admin/p9vlm_work/out/up_frames.tar (217 MB) and out/up_code/ copies.

# UPDATE 2026-12-06 ~10:50Z (supersedes the "NOT sealed / NOT launched" header and steps 1-3)
* Dry run DONE (10:34Z, 41 s): mass median 0.99998, 0.34 s/pass median, peak 17,415 MiB, 1/20 EXIT calls, no bar read. Recorded in PREREG section 1a.
* SEALED: PREREG_P9_EXIT_VLM.md sha256 dac2093fd4237f1b8745994a60f05c6ad64ed7dbdcdf9cfb04fb1a55381c13ca (+ PREREG_P9_EXIT_VLM.sha256), verify_seal OK. Local: repo/.../p9_exit/.
* LAUNCHED 10:5xZ: pod:/workspace/p9vlm/full.sh (main -> shuffle -> noq via pod_chunk.sh). STATUS: out/full/STATUS_main.json, STATUS_driver_<arm>.txt, STATUS_FULL.txt (ZZFULL_ALLDONE). Stop: touch /workspace/p9vlm/STOP.
* Expected finish: 5,424 passes x ~0.34 s ~= 31 min of GPU (the 7 h ESTIMATE was 13x too high) plus ~15 s model load per chunk; wall time depends on flock waits behind ruled/v8proof jobs.
* Remaining for a fresh agent: steps 4-5 above (pull results, run p9vlm_score.py, write P9_VLM_RESULT.md, strips, cleanup). Also land the sealed prereg + code (nothing staged: no checkout).
