# HANDOFF AXC1 reads (preparation agent, 2026-12-06). Build and test only: no read was run on AXC1 data (none exists), nothing committed or pushed, no pod, run_axc1 folder or GPU touched.
Card: PREREG_V8F_PROOF_ADD177.md (sha256 3af6e663..., unedited). Pattern: the AXRK4 read stack (HANDOFF_AXRK4_READS.md, ASSEMBLE_AXRK4.md). All files are new; no AXRK4 file, headread.py, card or pinned file was edited.

## The one command (after AXC1_CHAIN.DONE exists on the pod)
`bash F:/TanitAD-scratch/v8proof/next_arms/run_axc1_reads.sh --wait`  (without --wait it exits 2 while the marker is absent)
It runs pull_axc1.sh (pod -> dev box by hash, read-only on the pod; PULLED.txt; writes anticopy/b2fam/AXC1_SHA.json from the pulled stripped checkpoints; banks `auximag/AXC1_s{0,1}/` on the private HF repo, XET off, hub sha256 verified, BANKED.txt checked row by row against PULLED.txt), then launches three detached jobs (WMI, CreateFlags 0x08000200; pids in next_arms/axc1_reads.pids; refuses a second launch):
| job | script | log | done / failed |
|---|---|---|---|
| A3/A4 reads (pseudo seeds 9015/9016) | run_reads_axc1.cmd -> ac_reads_driver_axc1.py | C:/Users/Admin/v8proof_reads/driver_axc1.out, driver.log | C:/Users/Admin/v8proof_reads/AXC1_READS_DONE.txt / STOP.txt naming AXC1 |
| head read (ctx 1 = headread.py unedited, then beside ctx 3) | run_headread_axc1.cmd -> run_headread_axc1.sh | next_arms/headread/run_AXC1_s*.log, run_ctx3_AXC1_s*.log | HEADREAD_AXC1.done and HEADREAD_AXC1_CTX3.done / .STOP |
| box-2 families (waits for BOX2_BUSY.txt absent 15 min) | run_drive_axc1.cmd -> drive_axc1.sh | anticopy/b2fam/drive_axc1.out | ZZAXC1-DONE / ZZAXC1-STOP |
Watcher (run as a background task): `bash next_arms/watch_axc1_reads.sh` prints one EVENT line (STOP, DEAD or ALLDONE). Then `bash next_arms/run_assemble_axc1.sh` (five steps, outputs READ_A3A4_AXC1.json/.md, fam/read/acfam_axc1, hw_axc1, RESULT_ACFAM_AXC1.json + VERDICT_ACFAM_AXC1.md, HEADREAD_SUMMARY_AXC1.json/.md).

## Design points
* Pairs: AXC1-CTL (deciding), AXC1-RKHI, AXC1-AXRK4 (form at equal dose), AXC1-AXRK (form plus dose) beside; floors from the same CTLb/CTL runs (hw_floor2 reused); bar 4 vs RKHI at RH_s0. Bar 3 in assemble_acfam_axc1.py counts the headway cells U/C/F of AXC1-CTL as well as the family cells, as ADD177 section 5 words it (AXRK4's assembler counted families only); the families-only form stays as `bar3_families_only`. No card name is written (`name_written` null).
* A3/A4 JSON keeps the key `ADD174` (`AXC1_vs_RKHI_bar4`), as the summariser and assembler read it.
* Box-2 ship verifies content, not only sha: check_cmd.py on the local job file before shipping and on the copy fetched back from box 2 (printable ASCII plus CRLF only, literal backslash path present); the queue is run with --dry on box 2 and must list 2 runs with 0 checkpoints missing. The ssh alias is read from the local ssh config at run time, no address, port or id is written in any file. The .cmd files were made from acfam_q.cmd / run_drive.cmd bytes (CRLF) by substitution.
* AXC1_SHA.json does not exist yet by design; it is written by the pull step from the pulled files.

## Files (sha256)
| file | sha256 |
|---|---|
| `anticopy/b2/read/wua_axc1.py` | 90d5bbb121b5a91ef472e68f324ec45edbd998671275b07fe354733578512b99 |
| `anticopy/read2/ac_reads_driver_axc1.py` | 47cf15655b25860ad16bede8aa29c2598f9c7d22e14d38e5bb003dd34f9d0661 |
| `anticopy/read2/assemble_reads_axc1.py` | 2d4ed93290874d7b8f288be1cd5dfec6356d4eb364d4eb0a08a7aca11eeb774a |
| `anticopy/read2/read_acfam_axc1.py` | 034df9050cd8b3b49751ba86118cfef155873f2e5d92d0582536a387e7bc1a1d |
| `anticopy/b2fam/read/assemble_acfam_axc1.py` | cd519ddf88c25d99c27513f00f357185c38815b7a357119ecb3da35e1d774ff8 |
| `anticopy/b2fam/box2_axc1_queue.py` | 0f1623119da2e887d488af71a4e154a531aaeda87d6ccb52f52c945030e3ac0f |
| `anticopy/b2fam/mk_axc1_sha.py` | dea685c28c8f2d4376ada217235e0a36496af37426dc8283b2d39af7b5fcc912 |
| `anticopy/b2fam/check_cmd.py` | 35d302b87551871dd69ee299288250edd252c5ece362fc02e0d678b274fad69f |
| `anticopy/b2fam/drive_axc1.sh` | 51ad4c7f9a9b78c3d3df3dede56b47a32fb006ef857e6efc2ad2ed54184129ec |
| `anticopy/b2fam/run_drive_axc1.cmd` | 6cbedfbc71837b387b57dd5dd3e7ab4842e1021182935539652774b3bae58fdc |
| `anticopy/b2fam/axc1_q.cmd` | 6cfabf2925350153396a084a98bc431e0a0c8456103e7e8cf519474dd47b16e5 |
| `next_arms/pull_axc1.sh` | d5390c6888dff29b575c2148c197d8e5a3ad755ede8efa1a4b53b8b056c95024 |
| `next_arms/run_headread_axc1.sh` | 0e0464d59d0f1ed1cea09e99d85c27dd1d5905ac328c5ce9691832bb4fea12ef |
| `next_arms/run_headread_axc1.cmd` | 4953ec6f6a9f09a05373380985a6454a5e06761484d91e23baf5594b52015cc9 |
| `next_arms/run_reads_axc1.cmd` | f36313fb14ea5cde939ddbdf11c8cf0da2864e0e9b799da6468b8d7557af49dd |
| `next_arms/run_axc1_reads.sh` | 1869805656bec4a72bbd6518c6abafbe895b843165830021b0c70451889b4218 |
| `next_arms/watch_axc1_reads.sh` | 11994b0464c3b89abcdee8605a15348e43005340860079112ef0ac0f73a114c3 |
| `next_arms/run_assemble_axc1.sh` | b70527c90e9691e701273be5b511de09bb647d59520dcf316b85fd13d22dde4c |
| `next_arms/headread/headread_ctx.py` | 5289ee8a7dc7c60ba5a3f885499427a853b50a04e4fe3fd7030c2dcb926f6b17 |
| `next_arms/headread/headread_axc1.py` | f3ba5cf40900ea65acf0559d9503592ebd79f8387d98bde92d3689f2810ded7f |
| `next_arms/headread/summarise_headread_axc1.py` | 7a6ae98b826d5e130499a28dbfcda055dbf0eca8106e847e04881e13df7200d6 |
| `next_arms/headread/test_headread_ctx.py` | 2758f09d7d62781d5621edc8fe585f317f9afc7f9bc7effe435290bbfd9876d5 |
| `next_arms/headread/NOTE_ADD177_CTX3_HEADREAD_DRAFT.md` | d6f171a125fe6d6636a5cb226fc5a7b41160c615f278fdaf99c9fea6c0780c35 |
| `next_arms/test_assemble_axc1.py` | 5c34d47acaedddf28b009a686adcadcff7184713e381e8dca4ed6f64c4bc3f95 |

## Tests
* `next_arms/test_assemble_axc1.py`: 58 passed (about 65 s). AXRK4 stands in for AXC1 (dose refs AXRK, AX1) and the banked AXRK4 A3/A4, family cells, floor, headway cells, bars and controls reproduce exactly; deliberate regressions (swapped reference, swapped pairs, injected headway cell on the named pair moves bar 3 and on a beside pair does not, swapped head-read bases, corrupted .cmd, bare LF, tampered checkpoint byte, unlisted queue keys) go red; .cmd bytes contain only printable ASCII and CR/LF with the literal backslash path; banned-word, address and shell/python syntax checks on every new file.
* `next_arms/headread/test_headread_ctx.py`: 7 passed (identity ctx 1 vs banked AXRK_s0 including states arrays; ctx 3 and ctx 2 differ; first step equal across contexts; ctx 3 differs from banked). `test_headread.py` (existing, 14): passed.

## ctx-3 head read (card Q3; beside, decides nothing; T0 MEASURED; clip-cluster bootstrap B 2,000; 47 clips / 967 rows)
Note draft for the coordinator to freeze: next_arms/headread/NOTE_ADD177_CTX3_HEADREAD_DRAFT.md. Identity: headread_ctx.py --ctx 1 on AXRK_s0 equals the banked headread.py result exactly (out_ctx1/). Outputs: next_arms/headread/out_ctx3/<RUN>/HEADREAD_<RUN>.json. Per cell: imagined minus copy [95 percent CI] at ctx 3 (banked ctx 1 in brackets after the bar); control (a) = head R^2 on encoded true-future states [CI] (context free).
| arm, cell | s0 ctx 3 | s1 ctx 3 | control (a) s0 | control (a) s1 |
|---|---|---|---|---|
| AXRK4 L1 k10 | +0.078 [-0.025, +0.197] (ctx 1 -0.011) | -0.027 [-0.187, +0.129] (ctx 1 -0.317, separated worse) | 0.513 [+0.313, +0.665] green | 0.445 [+0.215, +0.616] green |
| AXRK4 L2 k5 | +0.202 [-0.016, +0.409] (ctx 1 +0.216 [+0.003, +0.435]) | +0.367 [+0.192, +0.576] (ctx 1 +0.341) | 0.325 [+0.135, +0.470] green | 0.129 [-0.101, +0.304] red |
| AXRK L1 k10 | +0.148 [-0.012, +0.335] (ctx 1 -0.021) | +0.163 [+0.011, +0.313] (ctx 1 -0.035) | 0.445 [+0.227, +0.604] green | 0.417 [+0.204, +0.576] green |
| AXRK L2 k5 | +0.442 [+0.169, +0.724] (ctx 1 +0.453) | +0.583 [+0.314, +0.901] (ctx 1 +0.580) | 0.053 [-0.234, +0.263] red | -0.127 [-0.462, +0.115] red |
Reading under NOTE section 2 (labels, not decisions): at ctx 3 no cell reads IMAGINES at both bases where control (a) is green at both (AXRK4 L1 COPIES; AXRK L1 s0 interval spans 0, s1 lower bound +0.011, so SEEDS-DISAGREE; L2 cells INSTRUMENT-LIMITED, control (a) red at one or both bases). The move from ctx 1 to ctx 3 shifts L1 imagined-minus-copy upward in 4 of 4 base cells (AXRK4 s0 +0.09, s1 +0.29; AXRK s0 +0.17, s1 +0.20); L2 is unchanged to within 0.03. Instrument controls all pass at ctx 3 except the instrument's own control-a point flag at L2, which is red at ctx 1 as well (identical); AXRK_s1 therefore shows controls_all_pass False in both.
The AXC1 head read at ctx 3 (same checkpoint, beside) runs automatically after the ctx-1 read in run_headread_axc1.sh; summarise_headread_axc1.py prints ctx 1 (card) and ctx 3 (beside) blocks per cell.

## Not done
* No run on the pod side, no pull, no bank, no box-2 contact: the pull/ship/queue code paths of AXC1 were not exercised end to end (they follow AXRK4's, with the new content checks; tested only through the unit tests, a local queue dry-run with a stand-in sha table and bash -n).
* Nothing committed or pushed; AXC1_SHA.json, axc1_reads.pids and all AXC1 outputs do not exist yet.
* Temp: created and removed by literal path next_arms/run_watch_axc1.cmd (a 11-byte placeholder of mine, deleted in the same call); the scratchpad run script run_ctx_reads.sh and test outputs are in the session scratchpad (not deleted). Tests clean their own temp folders.
* The ctx-3 note is a DRAFT; the coordinator freezes its sha256 before any AXC1 read.
