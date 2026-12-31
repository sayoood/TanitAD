# HANDOFF_THOR_CAL (2026-12-06)
Tree: Thor /home/nvidia/r8ns/nt/launch_tree_34619d278574/ (COMMIT = 34619d2785744b12cfcbff9fd33781ae1f21fc5c). The branch tip is NOT the expected 71917c22: refs/heads/agent/arch-inf-20260803 reads 34619d27 ("v8f-mini DEEPBANK ..."). 71917c22 still exists as an object in the mirror.
Blob check: sha256 of all 3,652 files (stack + taniteval), local export vs Thor: IDENTICAL (covers all named files).
Inputs verified on Thor: ckpt nt-a1-s0/ckpt.pt stores step 12478 (CPU mmap read); BEV md5 25dad256... and WPS md5 a47f58b5... match.
End condition: sup_refcv7.sh:158 DONE_MARKER=${OUT_DIR}/summary.json; :224-227 finished = "done": true AND "zerograd_gate"; :68-75 ZEROGRAD_FAIL.json also accepted (run complete, supervisor exits 6, no marker); plus no python refc_v3_train.py / bash sup_refcv7.sh nt-a1x-cont-s0 alive; plus GPU util < 5 % on 3 reads 60 s apart.
Waiter: /home/nvidia/r8ns/nt/r10_cal/thor_r10_cal_waiter.sh; pid in waiter.pid; flock waiter.lock; STATUS; waiter.log. Outputs: r10bev_cal_record.json, r10wps_cal_record.json, bev_cal.log, wps_cal.log, preflight_shm.txt, bev_work/, wps_work/.
Check: ssh tanitad-thor-wifi 'cat /home/nvidia/r8ns/nt/r10_cal/STATUS'. Done when STATUS has ALLDONE. Then the MM follows the runbooks' "After it ends" (bank records by sha256, launch_gate pin edits, delete work dirs).
Note: /dev/shm at launch: 11.8 GB used, 409 entries (training's own and others; not touched). Thor disk 27 GB free.
