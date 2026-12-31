# HANDOFF AXC1D reads (build agent, 2026-12-06). Card PREREG_V8F_PROOF_ADD178.md (sha256 90cca596..., unedited). Nothing committed, staged or pushed. No AXC1/AXRK4 file, headread.py, headread_ctx.py, card or pinned file edited; new files only.
Cloned from the AXC1 read stack (HANDOFF_AXC1_READS.md). check_cmd.py reused unchanged. The three detached jobs are RUNNING; reads, watcher and assembler are NOT run (coordinator).

## Design (what differs from AXC1)
* Names: AXC1D_s{0,1}, markers AXC1D_*, ZZAXC1D-*, axc1d_reads.pids, pod run_axc1d, HF `auximag/AXC1D_s{0,1}/`, box-2 files axc1d_q.cmd / box2_axc1d_queue.py / AXC1D_SHA.json, job name axc1d_q.
* Pseudo seeds 9017/9018 (appended to the ORDER after AXC1's 9015/9016; test greps every other read file: no use of 9017/9018).
* Pairs: AXC1D-CTL (deciding), beside: AXC1D-RKHI (bar 4 and headway C), AXC1D-AXC1 (depth lever alone), AXC1D-AXRK4. Dose-ref slot 1 = AXC1, slot 2 = AXRK4. Card key "ADD178". Floors from the same CTLb/CTL (hw_floor2 reused). name_written stays null.
* Head read: ctx 1 (headread_axc1d.py, headread.py unedited), then ctx 3 beside through new wrapper headread_ctx_axc1d.py (headread_ctx.py registers only AXC1's seeds). summarise_headread_axc1d.py defaults: arm AXC1D, dose-ref AXC1, dose-ref2 AXRK4 (ctx-1 and ctx-3 blocks).
* Assemble: `bash next_arms/run_assemble_axc1d.sh` (5 steps; headway pairs AC_AXC1D:AC_{CTL,RKHI,AXC1,AXRK4}); watcher `bash next_arms/watch_axc1d_reads.sh` (EVENT STOP/DEAD/ALLDONE).
* Outputs: READ_A3A4_AXC1D.json/.md, fam/read/acfam_axc1d, hw_axc1d, RESULT_ACFAM_AXC1D.json + VERDICT_ACFAM_AXC1D.md, HEADREAD_SUMMARY_AXC1D.json/.md.
* Jobs/logs: reads C:/Users/Admin/v8proof_reads/driver_axc1d.out + driver.log, done AXC1D_READS_DONE.txt / STOP.txt naming AXC1D; head read next_arms/headread/run_AXC1D_s*.log, run_ctx3_AXC1D_s*.log, HEADREAD_AXC1D.done / _CTX3.done / .STOP; box 2 anticopy/b2fam/drive_axc1d.out (ZZAXC1D-DONE / -STOP).

## Files (sha256), all under F:/TanitAD-scratch/v8proof/
| file | sha256 |
|---|---|
| `anticopy/b2/read/wua_axc1d.py` | 4a9ba2590a1d95b16d466fe0751a0bdeb2f4b4a1d01743b3eb97a036b4b5e465 |
| `anticopy/read2/ac_reads_driver_axc1d.py` | c2470e33bd979a21431647025825549a4054476a669677bb890f0d85102b3db1 |
| `anticopy/read2/assemble_reads_axc1d.py` | 9eb409c2e6bf8a6e0dcf20ada4477994cf7ea4c4323b2588bd02530f491ef150 |
| `anticopy/read2/read_acfam_axc1d.py` | 3c80f41477a22065412eec15433bd0c63ac6b74355a1063c12a4588315dc3a78 |
| `anticopy/b2fam/read/assemble_acfam_axc1d.py` | 5650fe4af8dca44bc0ff65902d8e068af46f201be3984b1ac0d1ed9426b22b8e |
| `anticopy/b2fam/box2_axc1d_queue.py` | 8293fa80bc9a960e210b1d2260a655b10891ccb358d4cc530b39cd7a702e701e |
| `anticopy/b2fam/mk_axc1d_sha.py` | 84ae772ad5f0ee28e2ae61681eeadc70fd2b1931458f865e0d6e4c5ae7ed79d0 |
| `anticopy/b2fam/drive_axc1d.sh` | 2eaf4648b1fd701bdd945e3f29cbba01685ecb8831a9948ffde745a287dc95f0 |
| `anticopy/b2fam/run_drive_axc1d.cmd` | e3364820e905d1aa096ce0f86defaaae090267d5edb0d99b489560c0f07cc249 |
| `anticopy/b2fam/axc1d_q.cmd` | 2e93a0d495814bfbebec6cd53776462479bb3fde87d37a9060fff2327554a200 |
| `next_arms/pull_axc1d.sh` | dbf00e3e141a259729cdc692f05d217f01f84e5afd4cd60248b6c46b2e81299f |
| `next_arms/run_headread_axc1d.sh` | ce48c595cc0a454fe9ad6d1a36b727bdad2a01777fb8c76f420cd83111cb9bee |
| `next_arms/run_headread_axc1d.cmd` | 28f73e457740f605e1e32ce8e723073f1877d422d7d5f73bb534c32b401e008c |
| `next_arms/run_reads_axc1d.cmd` | 48711671a133ddf7d773cd094f8f8d1c252904e935021e19458e628f7dbf0942 |
| `next_arms/run_axc1d_reads.sh` | 416510748539ceecdb73a4a3ed1fc2d80e369373b7671db2bcb931c1462d348e |
| `next_arms/watch_axc1d_reads.sh` | 82980b05e49a1669314de2339813005f480506f2ddcda6443582c3609f4399c8 |
| `next_arms/run_assemble_axc1d.sh` | 9c3de58c46272e8ea380f11a8cb80cbac8023ba415ad6127205031143cc5f12f |
| `next_arms/headread/headread_axc1d.py` | 2117b7c4088e726cdc9338518c99f826f2902326eb5819e867cea6962ff51b06 |
| `next_arms/headread/headread_ctx_axc1d.py` | d00ec072589201557808aee8594c1c89898d75ea1f4fac51bfd7f66d67222bae |
| `next_arms/headread/summarise_headread_axc1d.py` | e5b36cfb023fa9cb85052466677350e5fba78e5ecf0f0d39ad2ff8f324c50795 |
| `next_arms/test_assemble_axc1d.py` | f59c18372b6705078f04ae3633f8772d3ae4a5d2e64ebfe6b4cd3e54f07a6ae6 |

## Tests
`next_arms/test_assemble_axc1d.py`: 60 passed (about 47 s), run whole, `-p no:cacheprovider`, `--basetemp E:/Projects/TanitAD-artifacts/axc1d_reads/tmp/bt`. AXC1 stands in for AXC1D (dose refs AXRK4, AXRK) and the banked AXC1 A3/A4 (bars 1,2,4, floor, deltas, both contrasts, controls; r2_c9 tolerance for later-banked runs kept), family cells and bar 3, RESULT_ACFAM (bars, headway cells, floor) and head-read summaries (ctx 1 and ctx 3 blocks) reproduce exactly. Extra: AXC1 as the reference slot equals the raw AXC1-minus-AXRK4 files; defaults name the AXC1D slot; seeds 9017/9018 unused elsewhere; both head-read wrappers register them; swapped reference/pairs/bases and injected headway cell (named pair moves bar 3, beside pair does not) go red; all four .cmd files pass check_cmd.py (printable ASCII + CRLF + literal backslash path), the corrupted-file regression goes red; queue dry-run lists 2 runs; sha-table tool; rot13 banned-word, address and bash -n / compile checks on every new file. First run found 2 real defects of mine (a pseudo-seed assert whose AXC1 names were over-substituted); fixed, rerun green.

## Launch evidence (`bash next_arms/run_axc1d_reads.sh`, no --wait)
* pull_axc1d.log: PULLED rows for both runs (8 files each, sha256 equal to the pod's sha256sum; train ckpt prefixes 363ae765966fe9e3 / 1a6296d5ed1fc1aa = RUN_RECORD; stripped cbaef9a1b56bbf7c / cafa2ce33268d200). BANKED rows: 16 lines "banked+verified auximag/AXC1D_s*/..." (hub sha256 verified, HF_HUB_DISABLE_XET=1), BANKED.txt equals PULLED.txt row by row; PULL_BANK_DONE.
* AXC1D_SHA.json written from the pulled stripped checkpoints (cbaef9a1..., cafa2ce3...); `ZZAXC1D-LAUNCHED 2026-12-06T21:44:27Z reads=52064 headread=51196 fam=52184` (next_arms/axc1d_reads.pids); all three pids alive after the 30 s check and again about 2 min later.
* reads driver: i1_AXC1D_s0/s1 rc 0, extract_AXC1D_s0/s1 running (driver.log). head read: waiting for imag_near_AXC1D_s*.done (expected). box-2: drive_axc1d.sh started, AXC1D_SHA.json OK 2, no BOX2_BUSY.txt present, counting its 15 free minutes before shipping.

## Not done
* No read has finished; no watcher, no assembler, no result read. Nothing staged/committed. C: free 18 GB at the end, E: 3 GB (tests used C: temp, removed by the module).
* Temp: E:/Projects/TanitAD-artifacts/axc1d_reads/tmp (gen script, pytest logs, basetemp, launch.out) deleted by literal path at the end; log below.
* Deletions: E:/Projects/TanitAD-artifacts/axc1d_reads/tmp (about 5.1 MB: gen.py, pytest1.out, pytest2.out, launch.out, shas.txt, bt/) and the then-empty E:/Projects/TanitAD-artifacts/axc1d_reads, removed by literal path.
