# HANDOFF A181 (card ADD181 ACTCONS-U2-DOSE), written 2026-12-08 by the coordinator

## State
* PI go 2026-12-08 verbatim "Yes, run ADD181" on a 2,400 GPU-s line.
* Card `PREREG_V8F_PROOF_ADD181.md` FROZEN 21:17Z, sha256 7efb12dd0ce05b40ffd80ffe5a31eb56a41357833fa82cbf3f9fe3d62b63ab67 (freeze181.py). Seeds 9036/9037 free (0 of 325 cards).
* Arms U2M77_s0 (W 0.000128372) and U2D3_s0 (W 5.55723e-05); probe PROBE180_U2_RH_s0.pt 03c9abe3 (pod a180/probe); tree a180/tree_a180 reused.
* Build: a181_chain.py (make_a181.py from a180_chain.py, + W-ratio control 2.31), test_a181_chain.py 7 pass, dry_add181, PROBES_ADD181.json.
* Hold 193 (card + build + row 266 OPEN) LANDED 6114a74b, ls-remote verified.
* ship181.sh: ZZ SHIP181 OK 7 files sha-equal, selftest import ok.
* Chain launched 21:19Z, pid 3019164 (run_a181/chain.pid); render equal to dry_add181. Watcher watch_a181.sh (background).
* GPU lock is shared with a Ruled 8-min unit and ADD176 AM3 per-block jobs; the smoke queues under the flock.

## Next steps
1. SMOKE_DONE -> check the pace projection vs 2,400; re-arm `watch_a181.sh --skip-smoke`.
2. STOP -> read run_a181/STOP.txt, fix, relaunch (set the STOP aside first).
3. DONE -> pull/bank (sed pull_a180.sh -> pull_a181.sh: RUNS="U2M77_s0 U2D3_s0", marker A181_CHAIN.DONE, HF prefix actcons_u2dose/<RUN>; NO `&` inside a background call), verify vs pod sha;
   reads (pattern run_a180_reads.sh, level 2 only: seeds 9036 U2M77, 9037 U2D3; reader_ceiling_a180.py --level 2; own_probe_read180.py beside; dose curve s(W) over {0, W/3, 0.77W, W});
   assemble against card section 5; rows 267+ in hold 194.

## Numbering
Next free: ADD182 / row 267 / hold 194.
- 21:40Z SMOKE_DONE: pace 0.240 s/step, startup 226 s, ~946 GPU-s/run, projection 2,133 of 2,400 GPU-s; both selfchecks PASS, card control W ratio 2.310000; run_U2M77_s0 started 21:37Z; watcher re-armed --skip-smoke.
- pull_a181.sh + verify_a181_local.sh derived (bash -n ok); run pull_a181.sh at DONE in ONE background call without &.
- 22:0xZ reads stack built by a Sonnet agent (HANDOFF_A181_READS.md); coordinator re-ran tests with C:/Users/Admin/venvs/tanitad python: test_assemble_a181 30 pass, test_assemble_a180 29 pass (plain python lacks torch). Leftover own pytest basetemps C:/Users/Admin/pt_a181chk and pt_a180chk (small; delete refused by permission). Agent choices to read at assembly: suffixes on every non-INVALID FAIL name; own-probe on target = CI contains 1.0.
- 22:20Z A181_CHAIN.DONE: U2M77 900 + U2D3 900 + smoke 240 = 2,040 GPU-s of 2,400. pull_a181.sh started (log pull_a181.log).
- 22:26Z PULL_BANK_DONE (pull_a181.log rc 0; banked actcons_u2dose/{U2M77_s0,U2D3_s0}). Reads launched ZZA181-LAUNCHED (reads pid 55084, fam pid 24716); watch_a181_reads.sh armed; on ALLDONE run_assemble_a181.sh.
- 2026-12-09T00:01:17Z drive_a181 sat at step 1 for 1.5 h: A181_SHA.json was never written (the driver only checks; --write was not run after the pull). Ran mk_a181_sha.py --write -> WROTE 2, check OK 2. Driver proceeds on its next 120 s poll.
