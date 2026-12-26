# HANDOFF: REFe Level-2 pod frames (podframes agent, 2026-12-03)
State: pod-side fetch launched detached 21:20Z (nice 10, 3 workers, curl|tar stream, archives never stored). 38 OpenScene camera archives, 175.2 GB stream (archive_map.json), 31,040 needed files.
Pod paths: /workspace/refe/{fetch/fetch_frames.py, fetch/archive_map.json, fetch/DONE|FAILED, fetch/frames_sha256.tsv, frames/, index_l2_pod.csv, index_l2_pod.sha256, logs/fetch_frames.log}
Check: `grep -E "INCOMPLETE|ERROR|RESULT" /workspace/refe/logs/fetch_frames.log; ls /workspace/refe/fetch` (DONE = all present + sha256 listed + index written).
Resume (idempotent): `cd /workspace/refe/fetch && setsid nohup nice -n 10 python3 fetch_frames.py --workers 3 >/workspace/refe/logs/fetch_frames.stdout 2>&1 </dev/null &`; `--verify-only` re-hashes only.
Next: pull fetch/frames_sha256.tsv (small) to the dev box, run `python verify_sample.py <tsv>` (300 random, seed 20261203; --all for every file). Then MM banks scripts.
Dev-box scripts: E:/Projects/TanitAD-artifacts/level3/podframes/{fetch_frames.py,archive_map.json,verify_sample.py,HANDOFF.md}
Open note: log->archive map came from F:/safehead_cache/meta/trainval_0-199.json (no conflicts with the two earlier plans).

UPDATE 21:40Z: DONE. 31,040 files, index_l2_pod.csv sha256 7d7aa05e79bcf071ea5c393ea3a814434696b10410ab59d12992114cdcb33dbb. verify_sample 300/300 match (VERIFY_SAMPLE.json). Full local compare (--all) was started in background -> VERIFY_ALL.json (+verify_all.out) if it finished.
