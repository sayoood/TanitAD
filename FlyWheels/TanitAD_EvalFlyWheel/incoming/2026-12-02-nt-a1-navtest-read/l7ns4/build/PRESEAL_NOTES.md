# L7-NS-4: corrections the card takes BEFORE it is sealed (MM, 2026-12-04)

No Stage A fit, read or number exists yet. These are corrections of the draft card's description of A1, not changes of bars.

1. **Rank key.** A1 emits `sel_idx = argmax(e9_rank(blended))`, where `blended` = `sel_score` + the critic terms, and is stored as `sel_score_v3`. Source: `stack/tanitad/refs/refc_v3.py:2757-2784` at 14c7e4af. It is NOT the argmax of the base `sel_score` over the survivors. MEASURED by the build agent on 5 CPU tokens: the e9 reading matches `sel_idx` 5/5, the card's literal reading 3/5. The card's sec. 3.1 and sec. 10 C-MASK text is amended to the e9 reading. `--rank-key sel_score_v3` is a declared lever, checked by G-DVB. K = 16 and the top-32 training subset are unchanged. The 407 features keep the base `sel_score`, because L7-NS-3's feature builder is used unedited.
2. **Gate import.** `l7ns4_gate.py` now has NO default `launch_gate.py` directory. The old default silently imported the L7-NS-2 snapshot: 6,793 lines, against 12,526 at the tip. A mint sets `L7NS4_LAUNCH_GATE_DIR` to an export of the minting commit's `stack/scripts` and runs `l7ns4_gate.py selftest` there first. The tests name the snapshot explicitly (`tests/conftest.py`). After the change: 37/37 tests pass, and an unset variable is refused.
3. **Cross-device fans.** The 5-token CPU smoke's fan does NOT equal the bank's: sel_idx 4/5, max endpoint difference 45.6 m. The bank was dumped on the dev box's GPU, so this is the expected cross-device effect. C-FAN on the GPU re-dump decides it; until then it is UNVERIFIED.

Still to do before sealing: C-FAN and C-MASK PASS on the finished re-dump; `masked_known.py` values written into the card (sec. 15 item 1); the Stage B module list (item 3, Stage B build).
