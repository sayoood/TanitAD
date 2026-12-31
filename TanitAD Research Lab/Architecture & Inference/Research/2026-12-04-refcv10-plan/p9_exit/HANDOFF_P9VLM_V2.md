# HANDOFF P9-VLM V2 (2026-12-06 ~15:10Z): SEALED and LAUNCHED (supersedes the earlier "queued/unsealed" version).
* Dry run done 15:02Z: mass median 0.99999, 0.423 s/pass median; est. 9,648 passes = 1.13 GPU-h (cap 2). cf vectors frozen: cf_vectors_v2.json md5 c7f477860d91640d7b505b4e32997b64.
* SEALED: PREREG_P9_EXIT_VLM_V2.md sha256 54d61f51bef4b2388f5247b1ac517436c24eb6e216587dbd052a0333910ef03b (+ .sha256), verify_seal OK. Local: C:/Users/Admin/p9vlm_work/repo/TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/p9_exit/ (also cf_vectors_v2.json there; not yet landed in git).
* LAUNCHED detached: pod:/workspace/p9vlm/full_v2.sh (main then shuffle, --design v2, pod_chunk.sh, 15-min chunks under flock; waiting behind other GPU jobs at launch).
* STATUS: pod:/workspace/p9vlm/out/full_v2/STATUS_main.json, STATUS_shuffle.json (state DONE), STATUS_driver_<arm>.txt; DONE MARKER: out/full_v2/STATUS_FULL.txt = `ZZFULLV2_ALLDONE`. Stop: touch /workspace/p9vlm/STOP.
* Check: bash C:/Users/Admin/ep23_work/pod.sh 'cat /workspace/p9vlm/out/full_v2/STATUS_FULL.txt; cat /workspace/p9vlm/out/full_v2/STATUS_main.json'
* Score: pull out/full_v2/results_{main,shuffle}.jsonl to a local dir D, then
  C:/Users/Admin/venvs/tanitad/Scripts/python.exe <p9_exit>/p9vlm_score_v2.py C:/Users/Admin/p9vlm_work/out/events_vlm_LOCAL_ONLY.npz D <p9_exit>/cf_vectors_v2.json D/p9vlm_v2_score.json
  V0 also needs `grep -c "THROUGHPUT STOP" out/full_v2/run_main.log` = 0. Report beside v1, never instead. V5 RED voids all other bars.
* Cleanup after verdict: pod up_frames.tar; local out/dry_v2; frames/weights stay until verdict.
