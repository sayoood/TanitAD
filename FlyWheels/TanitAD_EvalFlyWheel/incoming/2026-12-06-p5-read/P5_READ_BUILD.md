# P5_READ_BUILD — how the read runs (all CPU, minutes)

Sealed spec: `PREREG_P5_READ.md` (+ `.sha256`). Check: `head -c` of the file above its final `sha256:` line hashes to the sealed digest (section SEAL).

## Inputs (all banked by the arms' own navtest reads; label pattern from the A1 runbook `RUNBOOK_X2X3.md`, step 8-10)
Per arm, per inference seed: `<S>/r8nt_<tag>_<arm>/r8nt_<tag>_<arm>.csv` (+ `.counts.json`, assert `status PASS` there, never an rc), with `<arm>` = `R8_LEGAL` (seed 0) and `R8_LEGAL_s1` (seed 1), `S = .../scores_navtest`.
| arm | tag (PROPOSED, UNVERIFIED: the arms' read scripts are not built) | files |
|---|---|---|
| control A1X-C | `a1xc` | `r8nt_a1xc_R8_LEGAL.csv`, `r8nt_a1xc_R8_LEGAL_s1.csv` |
| R10-SCR | `r10scr` | `r8nt_r10scr_R8_LEGAL.csv`, `..._s1.csv` |
| R10-BEV | `r10bev` | idem |
| R10-WPS | `r10wps` | idem |
Also: `navtest_inputs.json.gz` (token -> `log_name`, 12,146 tokens) and `p5_corridor_subset_navtest.json` (this package). The published CSV has `token` + `no_at_fault_collisions`, `drivable_area_compliance`, `ego_progress`, `time_to_collision_within_bound`, `comfort`, `score` (column map = `navsim_bars8.TERM_COLS`); PDMS v1 is single-stage (plain token mean), so the pre-CSV frame with `weight` is not needed.

## Run
1. Subset (already done; re-run only to verify): `python tools/p5_token_subset.py <openscene navsim_logs/test> navtest_inputs.json.gz out.json` ~1 s/log, ~2 min total; must give 341 / sha `082f5d78...e461`.
2. F_sub and headroom gate come out of step 3 (`F_inf_subset`; `headroom_gate_A1XC_corridor_NC_lt_1` in `p5_read.json`); read them BEFORE opening any arm delta.
3. `python tools/p5_read.py --ci-root <repo>/taniteval --inputs navtest_inputs.json.gz --subset p5_corridor_subset_navtest.json --control-s0 <a1xc s0 csv> --control-s1 <a1xc s1 csv> --arm R10-SCR=<s0 csv>,<s1 csv> --arm R10-BEV=... --arm R10-WPS=... --out p5_read.json`
   `--ci-root` = the directory whose child is the `taniteval` package (the repo's `taniteval/adapters/navsim_ci.py` and `taniteval/ci.py` must import). Output: per arm, seed, stratum (corridor / complement), metric (NC, DAC, TTC, EP, C, PDMS): the sealed paired interval + `n_discordant`.
4. Apply PREREG section 5 by hand to `p5_read.json`; write the verdict beside it. Families not computable from the CSV are named per family with reason and n (PREREG sec. 2).

## Tested / not tested
`tests/test_p5_token_subset_and_read.py` (6 pass, CPU): synthetic known-value geometry (cone on path / 1.5 m beside / far), a mutation control (same geometry as a vehicle -> out), ego-footprint drop, sha order-freeness, reader pairing refusals and sha refusal. The reader's plumbing is tested against a stand-in estimator; the real `navsim_ci` import was checked by hand on the tip's copy (import ok, MIN_CLUSTERS 8), but the reader has NOT been run on real arm CSVs: none exist. The headroom gate (`headroom_gate_A1XC_corridor_NC_lt_1`) and `n_discordant` are emitted by `p5_read.py`.
