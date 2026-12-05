# HIST_BUILD_REPORT (build agent, 2026-12-01)

PREREG_HIST.md verified unchanged: sha256 ed0c7918355586d7a41e7361511853bcf442541895625dc7ad627be33f3b5249. No file under `ttcveto/mft/` was modified. No git command was run.

## What was built
- `ttc_dump_hist.py`: copy of `mft/ttc_dump_mft.py` (source sha256 ed4ba45d...b8, recorded in its docstring). Variants per token, C1's 64 proposals: c, d0m, a0m, h1m, h2m, plus control variants h1m_id1, h2m_id2, h1sh. All but c are map-free.
- `ttc_analyse_hist.py`: IMPORTS `mft/ttc_analyse_f2.py` unmodified (runs it on a combined dump = banked F2 merged rows + the h variants) and uses its `Boot`, `agg32`, `prog`, `bits`, `pick_from`, `CHK`. Produces the PREREG s2 table, paired differences, closure rho, fallback shares, every separated-worse row, all s3 controls and the s4 outcome.
- `chain.cmd` + `launch_chain.ps1.txt`: detached serial chain (see HANDOFF.md).

## Facts of the build the reader needs
1. **Pose field:** the history frame's own `ego2global` 4x4. The full 3D rotation misaligns by up to 0.21 m (error correlates with box z, r = 0.70). The **planar yaw-only** transform `yaw = atan2(T10, T00)` aligns 1162/1162 objects within 0.035 m on the 20-token probe (`tmp/probe_align.py`). The dump uses planar.
2. **Interpretations I had to make (none changes a rule; flagged):**
   - CTRA integration is explicit Euler per 0.1 s step (s_k and theta_k at the start of the step); the prereg does not name the discretisation. Rotation is about the box's cache t0 centre.
   - The shuffle regression shuffles the observed **displacement vectors** p(t0)-p(t0-0.5) cyclically (sorted track-token order) across tracks that have a t0-0.5 history. Shuffling absolute positions gives absurd ~100 m/s velocities and would make the control trivial.
   - Shuffle PASS is operationalised as: dPDMS(h1sh) < dPDMS(h1m) for dac_nc_ttc under BOTH rankings (point estimates) AND the shuffle changes bits on at least one token.
   - ID1 replaces p(t0-0.5) for EVERY t0real agent (no fallback). ID2 replaces p(t0-1.0) and falls back only where t0-0.5 is absent (h1m then falls back too). Both compare exact nc/ttc scores over 64 proposals x all tokens.
   - nc_ttc rows use f2's own ranking names (agg32, `pdac*prog`); dac_nc_ttc rows use agg32 and `prog`. The decision rule uses dac_nc_ttc only.
   - A history frame counts as present only if it exists and is 0.45-0.55 s before the next one (0 rejected in the 200-token smoke).
   - Fallback-share denominator = t0real tracks of `AGENT_TYPES`.
3. **Cost:** 1.2-1.4 s/token measured (200 tokens in 275 s) with 8 variants per token (F2 ran 4), i.e. ~1.5 h per shard, as the prereg estimated.
4. **Memory:** peak commit charge of the dump process 603 MB (`PeakPagefileUsage`, in the 200-token DONE marker). Chain floor = max(4000, 603 + 2000) = 4000 MB.

## Smoke evidence (all under `smoke/`)
- `smoke/green` (20 tokens, shard 0/3, `--limit 60`) and `smoke/green200` (200 tokens, `--limit 600`). On the 200 tokens: c == banked table 12800/12800 for nc and for ttc; REF (a0m and d0m vs banked F2) 12800/12800 each; ALIGN 6308/6341 = 99.48 % (bar 99 %, max error 0.206 m, 33 outliers; the 20-token run was 679/679); ID1 0 mismatches; ID2 0 mismatches; shuffle PASS (dPDMS agg32 -0.98 vs h1m +1.47; prog -1.04 vs +2.54; bits changed on 134/200 tokens).
- Analyser run: `smoke/an_green200/HIST_RESULTS.md`: OUTCOME H2-WORTH, meaningless at n = 200 / 89 logs; it only proves the plumbing and the mechanical rule.
- The 20-token smoke's shuffle control FAILED (prog: shuffle +0.21 vs h1m -1.32): under-powered noise with 3-5 switched tokens; it passes at 200. On the full set it is a real gate: a FAIL there means INVALID.
- Red runs (20 tokens; dumps `smoke/red_<mode>`, analyses `smoke/an_red_<mode>`), each ended OUTCOME INVALID with the intended control red:
  - `align` (wrong yaw): ALIGN FAIL, 0/679 aligned.
  - `id1`: ID1 FAIL, 163 mismatched scores. `id2`: ID2 FAIL, 489.
  - `ref` (a0m at half velocity): REF FAIL (a0m nc 1136/1280, ttc 1069/1280) and ID1 FAIL (355).
  - `c` (c replaced by the t0real observation): C FAIL (nc 1276/1280, ttc 1266/1280).
  - `drop` (history dropped, every track falls back) and `noshuf` (shuffle = identity): SHUFFLE FAIL, h1sh == h1m exactly, 0 tokens changed.

## Risks for the full run (UNVERIFIED until it ends)
- ALIGN is a close call (99.48 % on smoke). The 33 outliers up to 0.2 m are unexplained (candidate: 2D vs 3D box-centre differences). Below 99 % on the full set the outcome is INVALID by the prereg; the instrument is then to be fixed, not the rule.
- h2m fallback share 8.4 % on smoke (FALLBACK-HEAVY above 10 %).
- ID1/ID2 exactness rests on float arithmetic on UTM coordinates (~1e-9 m noise); a knife-edge tie could give a rare mismatch on the full set (0 of 25,600 scores in smoke).
