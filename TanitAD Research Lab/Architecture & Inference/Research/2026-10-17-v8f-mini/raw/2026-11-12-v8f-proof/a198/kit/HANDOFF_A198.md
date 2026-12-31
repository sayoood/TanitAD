# HANDOFF A198 (builder) -- STATE: BUILT + SHIPPED, NOTHING LAUNCHED
Kit (dev box) C:/Users/Admin/v8proof_a186_drive/a198/kit/ ; shipped to box 2 D:/tanitad/a198/kit/ (+ job cmds in D:/tanitad/a198/, empty D:/tanitad/a198/checks/).
BLOCKED ON: c1. The chain refuses (fail closed) until D:/tanitad/a198/checks/c1_cpu_a198.json holds "PASS": true. After the coordinator's c1 passes:
  sftp -b C:/Users/Admin/v8proof_a186_drive/a198/kit/ship_c1.sftp tanitad-box2     (puts a197/diag/c1_cpu_a198.json)
Check: ssh tanitad-box2 "D:\tanitad\venv\Scripts\python.exe -I D:\tanitad\a198\kit\b2_a198_chain.py --preflight"   (prints "R argv equals ..." True)
Launch: ssh tanitad-box2 "powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\a198\job_a198.cmd -Log D:\tanitad\a198\job.log"
Watch: bash C:/Users/Admin/v8proof_a186_drive/a198/kit/watch_a198.sh 'ARM DONE|STOP' 720
Order: A (card sha, c1 file, c4 on the reused a197 tree, tokens inputs) -> R dump, R_CLAMP dump (a193 tree; R_CLAMP = a196 tool sha 3131b096 --o-speed-feat-clamp 19.4) -> per seed: bank (s0 HIER = a197 bank, c2 recomputed) -> DAGC gate/train/c3/dump -> drop bank shards -> FLAT side. Resumable. End: A198_CHAIN.DONE + CONTROLS.json.
Reader: read_a198.py (args as READ_A198_ARGS.txt). Result names need |D| > F1 / F2. Pull a198 (t1/, CONTROLS.json, checks/) before reading.
Box-2 deletions (logged D:/tanitad/a198/DELETIONS.log): a198-built bank shards after each dump; a197/bank/HIER_s0 shards after the seed-0 HIER side (bank.json, PROVENANCE kept). D: free was 4.09 GB at build time.
