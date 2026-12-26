# L7-NS-4 Stage A build (2026-12-04). NOT SEALED. NO FIT, NO READ, NO SEAL RUN.

Package root: `E:/Projects/TanitAD-artifacts/mm/l7ns4_build/` (`code/`, `tests/`, `HANDOFF.md`, `smoke_cpu_result.json`). Nothing is staged in git (MM override); the MM lands it.

## 0. HEADLINES (integration and decisions)

1. **CARD PREMISE CORRECTION (needs an MM amendment before sealing).** The card (sec. 2, 3.1, 10 C-MASK) says A1's emitted pick is `argmax(sel_score)` over the survivors. It is not.
   On A1's v3 build the emitted `sel_idx` is the argmax of `e9_rank(sel_score_v3)` (`refc_v3.py:2631-2638`, `e9_rank` at `:1025-1052`); `sel_score` is only the base score that `sel_idx_base` ranks.
   The dump therefore also stores **`sel_score_v3`**, and every mask/survivor/top-K step uses it. MEASURED on 5 CPU smoke tokens: e9 reading agrees with `sel_idx` 5/5, the card's literal reading (argmax of base `sel_score` over survivors) 3/5.
   The "0.895 unmasked agreement" in the card is the base-`sel_score` reading; its masked fix is not "apply the masks to `sel_score`". Built consequences: `--rank-key` is a declared lever (recipe literal `sel_score_v3`); K = 16 and the top-32 subset are unchanged; the 407 features still use the base `sel_score` (L7-NS-3's builder, unedited).
   Known values for card sec. 15 item 1 come from `code/masked_known.py` for BOTH keys, after the re-dump.
2. **Re-dump is QUEUED, not done.** REFe's `l2-train` holds the dev-box GPU lock; see `HANDOFF.md`. Everything that needs the masked bank (G-LIVE/G-CLOCK on real tokens, the trainer, the reader, masked known values) waits for `C:/Users/Admin/l7ns4_work/redump/REDUMP_DONE.json`.
3. **Gate route: the import route IS feasible** (`code/l7ns4_gate.py` imports `launch_gate`'s HMAC/argv/data-fingerprint machinery; `launch_gate.py` untouched). UNVERIFIED against the tip: the only copy I could import is the L7-NS-2 tree snapshot (6,793 lines); run `l7ns4_gate.py selftest` with `L7NS4_LAUNCH_GATE_DIR` pointing at the tip tree before minting.

## 1. What is built (all in `code/`)

| file | what |
|---|---|
| `fan_dump_mask.py` | wraps `fan_dump_q.py` (unchanged); adds `ceil_keep`, `r8_emit_keep`, `sel_score_v3` as REQUIRED keys (missing = refused, never all-true); in-roll invariant I5 (numpy mirror of `e9_rank`; abort in the first 20 tokens, record after) |
| `l7ns4_redump_locked.py` | `run` (queued, detached, lock-waiting, resumable, releases in `finally`; bank 10x500, sample s0/s1 4x525), `smoke-cpu N`, `verify`; C-FAN (bit-exact vs the banked dump) and C-MASK per dataset; chunk dirs deleted after the verified merge |
| `masked_known.py` | card sec. 15 item 1 values on the masked survivors (both rank keys) |
| `l7ns4_head.py` | `HeadCfg` (frozen, slots, no defaults, refuses unknown/missing keys), per-term `Head`, QFL (gamma 2), `expected_pdms`, `pick_positions` (K=16, margin m, ties to better rank, m=inf = identity), `fit_head`, A-PDMS single-output arm |
| `l7ns4_data.py` | e9 survivors, top-K, label array, folds, inner folds, Sattolo derangement, C-FOLD asserts, C-LEAKIN static check, features via L7-NS-3's `build_X32` (chunked) |
| `l7ns4_stats.py` | cv5m rule (eligible iff CI-lo(gain) > 0 and no term of NC/DAC/TTC/EP/C separated worse; largest gain, ties larger m then earlier epoch; none = identity), paired log-cluster bootstrap |
| `l7ns4_train_a.py` | trainer: every lever flag REQUIRED; nested CV (outer 5 x inner 4); arms a-sub / a-pdms / a-red; refuses to start without a matching gate token |
| `l7ns4_read.py` | reader: A-CV bars (a)-(d), A-HO bars (4 cells, floors, guard), outcome table with INVALID precedence, controls C-ID C-MASK C-FAN C-FORM C-RED C-UNTR C-REACH C-FOLD C-LEAKIN, L7-NS-3 HGB comparator pinned to git blob `fb9baeb26bd293cf3a40f93319b750bd43961d2f` (`l7ns3/code/l7ns3_bankcv.py` at `3f8559a1`; a different file is refused), families via the package `devfam.py`, tier stamp, estimator text. Refuses without the sealed-card sha256, and refuses a run record that carries no gate token |
| `l7ns4_gate.py` | runner + gate: profiles `l7ns4-a-s0/-a-s1/-a-red/-a-pdms-s0/-a-pdms-s1`; G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE, each with a deliberate-regression arm (the gate FAILS if an arm does not fail); `run` (mint), `verify`, `exec` |

## 2. Tests (each FILE run whole, CPU, `PYTHONDONTWRITEBYTECODE` not required)

`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/<file>` with `CUDA_VISIBLE_DEVICES=-1`. Last run 2026-12-04:

| file | result |
|---|---|
| `test_fan_dump_mask.py` | 4 passed |
| `test_l7ns4_data.py` | 8 passed (includes: numpy `e9_rank` mirror == the model's own `e9_rank`, extracted from `refc_v3.py` by AST, 300 random mask sets incl. dead-row fallbacks) |
| `test_l7ns4_head.py` | 7 passed |
| `test_reach_a.py` | 6 passed (T-REACH-A, T-FLAG) |
| `test_stats_read.py` | 7 passed |
| `test_train_cv.py` | 2 passed (nested CV end to end on a synthetic bank; held-out-model identity; A-RED selects identity) |
| `test_l7ns4_gate.py` | 3 passed (all 7 checks PASS and all 7 regression arms FAIL; mint -> verify round trip; tampered argv / token / data REFUSED). Skips itself inside G-SUITE (recursion) |

Reachability (CLAUDE.md "built, tested, unreachable"): non-zero gradient on every head group and every output row; ZERO controls read EXACTLY 0.0 (DDC logit's gradient through the pick path; a `--w-ep 0` row); mutation (delete the DAC loss line) -> row 1 reads 0.0 and G-LIVE FAILS; a lever missing from the argv fails the argv rule. Flag -> loss hops (file:line, `l7ns4_head.py` / `l7ns4_train_a.py`): `--w-*` `head.py:108`; `--gamma` `:106`; `--lr/--wd` `:132`; `--batch-tokens` `:152`; `--epochs` `:149`; `--saved-epochs` `:162`; `--hidden1/2, --dropout` `:76-77`; `--k-train` `train_a.py:116`; `--k-pick` `:76,94,103,119`; `--m-grid` `:94,103`; `--rank-key` `:115`. `test_reach_a.py::test_flag_trace...` re-finds each hop by source search.

## 3. The 5-token CPU smoke of the re-dump (`smoke_cpu_result.json`)

Ran (bank tokens `00048793445b527a`, `317b907e0f335487`, `65e6558011f65d3e`, `99459b5abbba5fa7`, `ccccca01a9915879`, CUDA hidden): dump OK, I5 5/5, masks all-true on these 5 (149 survivors each), keys present.
**Fan vs the bank's stored fan: NOT equal.** sel_idx 4/5 equal, max candidate endpoint difference 45.6 m. That is the K5 cross-device effect (the bank was dumped on the 4060, this ran on CPU), so the equality check the brief asked for CANNOT pass on CPU; it is UNVERIFIED until the GPU re-dump's C-FAN (bit-exact on the same device). Do not read the CPU numbers as a C-FAN verdict either way.

## 4. UNVERIFIED / not done

* The full re-dump, C-FAN and C-MASK on real data (queued). Whether masks bite anywhere on the bank: unknown until it runs.
* Trainer, reader `main`, and G-LIVE/G-CLOCK on real tokens: never run on the masked bank (does not exist yet). Wall time of the nested CV (ESTIMATED ~15-20 CPU-min per arm-seed) is unmeasured. Bootstrap cost with the real `navsim_ci` unmeasured (tests use a stand-in with the same two names).
* `l7ns4_read.main` is assembled but only its pure functions are tested; the families step shells out to the package `devfam.py` (not wired for L7-NS-4 before; picks files use its schema `picks_train{0,1}_s{0,1}.npz`).
* C-REACH / C-LEAKIN enter the verdict through `--control-json` (the sealed driver writes them from the gate evidence and `assert_no_scorer_imports`); no automatic writer exists yet.
* Stage B (card sec. 15 item 3, the module list pinned from `refc.py`) is NOT built. Not asked in this task.
* Token key: `load_key` creates a host key under `~/.config/tanitad/` on first mint; keys are never in the tree.

## 5. Remaining steps to seal and run

1. Wait for `C:/Users/Admin/l7ns4_work/redump/REDUMP_DONE.json`; confirm `C_FAN.json` bit-exact and `C_MASK.json` pass for `bank`, `sample_s0`, `sample_s1`. If C-FAN is not bit-exact: the bank must be re-dumped and re-scored on one device (card risk list).
2. `masked_known.py --fan C:/Users/Admin/l7ns4_work/redump/bank/fan_R8_LEGAL.npz --scores C:/Users/Admin/l7ns2_work/scores_bank --out MASKED_KNOWN.json`; write H_top16, random-in-top-16, the mutation level into card sec. 2 / 10 (item 1). Amend the card text for headline 1 (rank key `sel_score_v3`; C-MASK definition).
3. Item 2: the comparator pin is `fb9baeb26bd293cf3a40f93319b750bd43961d2f` (done in code). Item 3: Stage B module list (not part of Stage A).
4. Seal (the card file is `PREREG_L7NS4_TRAINHEAD.md` in the package folder):
   `sha256sum PREREG_L7NS4_TRAINHEAD.md | cut -d' ' -f1 > PREREG_L7NS4_TRAINHEAD.sha256.txt; date -u +%Y-%m-%dT%H:%M:%SZ >> PREREG_L7NS4_TRAINHEAD.sha256.txt`, then write both into the card header and `LOOP_STATE`. The hash is of the card BEFORE the header edit; follow the L7-NS-3 sealing convention (`l7ns3/PREREG_L7NS3_BANKCV.sha256.txt`).
5. Mint (per profile; ARGV.json = the sealed-recipe argv with the real paths, see `tests/test_reach_a.py::_argv` for the flag list; ~minutes on CPU, G-SUITE re-runs the tests):
   `set L7NS4_LAUNCH_GATE_DIR=<tip>/stack/scripts` then
   `python code/l7ns4_gate.py run --profile l7ns4-a-s0 --argv-file ARGV_s0.json --commit <40-hex landing commit> --out-dir gate/ --tests-dir tests` (same for `-a-s1`, `-a-red`, `-a-pdms-s0`, `-a-pdms-s1`).
6. Run: `python code/l7ns4_gate.py exec --token gate/PASS_l7ns4-a-s0_<c12>.json --argv-file ARGV_s0.json` (verifies, then starts `l7ns4_train_a.py` with `--token`; ~15-20 CPU-min per arm-seed ESTIMATED). Set `CUDA_VISIBLE_DEVICES=-1`.
7. Read: `python code/l7ns4_read.py --run-dir <train out> --redump-dir C:/Users/Admin/l7ns4_work/redump --bank-scores ... --seal-sha256 <card sha256> ...` (all flags required; see `--help`).

## 6. Temporary data (PI 2026-11-07)

Scratch under `C:/Users/Admin/l7ns4_work/` deleted at the end except the queued re-dump's work and output (`redump/`, `redump_run.log`, `redump_err.log`, `redump_launch.pid`); deletions are listed in the manifest of the hand-back.
