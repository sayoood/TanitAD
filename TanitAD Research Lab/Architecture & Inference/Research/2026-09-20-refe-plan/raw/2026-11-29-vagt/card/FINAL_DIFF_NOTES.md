# VAGT-TRK card: substantive changes from `PREREG_VAGT_TRK_DRAFT.md` to `PREREG_VAGT_TRK.md` (2026-11-29)
One line per change, with the decision it implements (`MM_DECISIONS.md`). "Fix" = a citation or fact correction found while checking the draft against the build; no decision needed.

## Status, scope and validity
1. Header: "DRAFT / every bar is a proposal" removed; the card is final text for the MM to freeze by sha256 (task brief).
2. Header + §8: the card applies ONLY if `gate_f2.py` writes "OUTCOME 2 STANDS (map-free)"; F2's result is not stated (it was not read; `GATE_F2.json` absent at writing) (D1, brief).
3. Header + §15: PI go recorded verbatim, "Go for the GPU run once F2 clears", with its condition and scope (s0, s1, HA-SHUF on the dev-box GPU, behind ENS and VDAC-TRK; downloads and pods need their own go) (PI 2026-11-29, D10, D11).
4. Header: evidence-class / tier tag convention added (`[M·T1]`, `[M]`, `[I]`, `[E]`, `[H]`), and tags placed on every number (brief rule 4).

## Map (D1)
5. §2: MF-T is THE checker in every read arm; the "⚠ Needs PI confirmation: D1" line removed (D1).
6. §2/§3: the VA-MAP arm (head agents + HD map on HC40) is REMOVED: the PI declined "Both: HD map as a bound" on 2026-11-28 (D1, stricter reading; flagged in the hand-back).
7. §2/§6: the map stays only on the label side: the `vis` definition, CTRL-GT0 and CTRL-MONO (i); never an arm (D1).
8. §5: NEW control CTRL-NOMAP: the MF-T checker must run with the map object replaced by a raising stub; the map mode under the stub must raise (D1, to make "no map at inference" checkable).
9. §0 item 7 / §14 B3: recorded that `vagt_checker.py` has NO MF-T mode yet (`grep mapfree` = 0); B3 must add one matching `ttc_dump_mft.py:125`, `:173` (fix, D1).
10. §14 B3: the undefined mode "MF-F" removed; modes are MF-T (arms) and `map` (label side only) (D1).

## Gate F2 (§8)
11. §8 rewritten to the committed rule in `make_mft.py` / `gate_f2.py`: deciding cells `nc_ttc|{agg32, pdac*p_ep}|d0m`, bar CI-lo > 0 and point >= +0.8, outcomes STANDS / VOID / STOP AT THE MAP TERM (D1).
12. §8: the draft said F2 uses the head's BEV range and also runs on HC40; as built, d0m is the d0 agent set with NO BEV range (`ttc_dump_mft.py:239`) on navtest only. Disclosed as a looser ceiling than VA-GT0 (fix).
13. §8 / §11 outcome 2: the F2-STOP next arm is now the one committed in `make_mft.py` (VDAC-TRK's vision-predicted drivable area for NON_DRIVABLE_AREA, MULTIPLE_LANES / INTERSECTION still True); the "PI ruling on the at-fault logic" alternative dropped (D1).
14. §8 / §11: an F2 VOID is not an outcome of the card; F2 is fixed and re-run first (D1, `gate_f2.py`).
15. §7: the ranking F2 names is reported beside R* and does not set it (no decision covers this; flagged).
16. §14 B5: the F2 runner is recorded as built by the MM (`ART/ttcveto/mft/`) (fix).

## G, DAC, bars (D2, D6, D8)
17. §9 G: strict on NC, DAC, TTC, EP, C, with "no DAC margin and no DAC term" stated explicitly (D2).
18. §11 outcome 5 TRADE-DAC: "not ADOPT", every separated-worse row to the PI, next arm VT ∘ VA as a dated amendment (D2, D7).
19. §9 P2 = 0.2316: "the MM confirms" removed; gate F's +0.80 reported, not deciding (D8).
20. §9 R: the stronger form (VA-r meets P1 and G except DAC) recorded as decided, not proposed (D6).

## Heads, profiles, flags (D3, D10, D12, owed wording)
21. §3: heads tied to their profiles `refe_vagt_f8` (s0), `refe_vagt_f8_s1`, `refe_vagt_f8_shuf`; the draft's nonexistent `refe_vagt_f8_s0` removed (owed wording; `vagt_gate.py:61`).
22. §3/§13: `--vagt-label-derange` is REQUIRED, 0 = off, k >= 1 = Sattolo seed (HA-SHUF 1); the draft's `{0,1}` and "it does not exist" replaced (owed wording; `vagt_train.py:77`).
23. §3/§4: HA-SHUF = 5,000 updates, the s0 recipe, labels deranged only (D3).
24. §3/§15: three separate trainings, no merged s0 + SHUF pass; the shared-trunk option removed (D10).
25. §13/§15: the first real B1 smoke measures s/step and sizes the run; the 5x-disagreeing estimates kept as ESTIMATED only (D10).
26. §13 item 1: `mintable: True` for three profiles (s0, s1, shuf), not for `refe_vagt_f8` alone; `refe_vagt_f0` stays unmintable (owed wording).
27. §13 item 2: `--vagt-backbone` judged `built` (D12); recorded as OWED in the build: today `DVB` says `free` (`vagt_gate.py:73`) and G-DVB compares no backbone (`:230-235`) (D12; flagged).
28. §13 items 3-4: `--vagt-frames` stays free; G-CLOCK N/A accepted with the per-log-sha256 manifests as the reason (D12).
29. §4: the two label-store manifests pinned by file sha256 in the card (`1e5ca404...fddc`, `37a09dd8...f74b`; 252 and 27 logs) (D12).
30. §13 item 7: the token binds the data-manifest sha256s of the gate's `DATA_FLAGS`; the draft's claim that it binds the HC40 pickle-store manifest removed as unverified (fix).
31. §13: full flag table (argparse status, G-DVB judgement, pin) added; checked against source (consistency check).
32. §13: launch order added: VAGT patch lands only after the VDAC-TRK arms launch, then edits, gate tests, gate-minted tokens (owed wording).
33. §13: build status updated from the addendum (derange flag, profiles, 69 / 0 gate sweep; the diff not re-applied to a fresh export) (fix).
34. §4/§13: every `vagt_gate.py` line citation updated to the current file (`:45`, `:52`, `:61`, `:62-65`, `:66`, `:69-74`, `:87`, `:323-324`) (fix).

## HC40, D9, labels (D4, D5, D9, D11, D13)
35. §0 item 11 / §6: the token list is fixed: `HC40_VAGT_TOKENS.txt`, 3,482 tokens, 40 logs (13 DB, 27 pickle), sha256 `c952d509...7d50` (re-hashed), built after `DONE_all` (D4).
36. §6: the selection is stated as actually run (dump ∩ agent label ∩ tracked row; 0 + 0 dropped); the draft's separate frame-index membership test is implied by the dump, not run (D4, fix).
37. §6: one tau for all classes stated; the constants' reasons kept (D5).
38. §0 item 10 / §6 / §7 / §11 / §18: D9 answered: HC40 ship 95.917 vs navtest 92.555, likely in-sample; tau, guard and next-arm rule disclosed as calibrated in-sample (D9).
39. §11 TRANSFER-LIMITED: notes that D9 found HC40 is not an out-of-sample set (D9).
40. §4/§11: train on the 239 DB-labelled logs; the 524-log pickle relabel is the PERCEPTION-LIMITED next arm behind a separate PI go (D11).
41. §3 VA-GT0 / §5 CTRL-GT0 / §14 B3: navtest GT agents by the pickle route on the scorer's frame sequence; the DB route is excluded as UNVERIFIED (D13).

## K ledger, compute, structure
42. §12: F2's new navtest cells (d0m, a0m x 2 rankings = +4) are COUNTED; total K + 8. The draft left this to the MM, and no decision covers it (stricter reading; flagged).
43. §15: the CPU HC40 sweep is now 6 arms (VA-MAP removed) (follows 6).
44. §1: "d0 share 0.917" spelled out as share of ceiling (agg32 +2.262 of +2.466) (fix).
45. §0 item 2: the 78 % switch share now cites both d0 (9,521) and a0 (9,455); the draft attributed a0's count to "the oracle" (fix).
46. §17 "Decisions folded in" and §18 "Disclosed limitations" added (brief).
47. §16: registration also cites gate F2 and the HC40 token-list sha256 (D4, D1).
