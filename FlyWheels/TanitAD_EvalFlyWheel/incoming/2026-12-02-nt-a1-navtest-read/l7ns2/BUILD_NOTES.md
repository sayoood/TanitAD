# L7-NS step 2: train-bank build kit (dev box), 2026-12-04

Classes: M = MEASURED (artifact named), E = ESTIMATED (arithmetic shown), U = UNVERIFIED. Nothing here is a model result.
Run tests: `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q tests --basetemp=<dir on C:>`  (28 tests, ~27 s; M this session).

## What is in the folder
| path | what |
|---|---|
| `code/pick_trainbank.py` | seeded log-stratified pick (seed 0, 200 logs x 25 tokens evenly spaced in time; check subset = first 84 drawn logs); K3 held-out assertion from two independent sources (+ navtest.yaml); self-test arm |
| `trainbank/TRAINBANK_TOKENS.json` (5,000, 200 logs, sha256_sorted `6105da44...`), `TRAINBANK_CHECK_TOKENS.json` (2,100, 84 logs, `106a93bd...`), `TRAINBANK_SMOKE_TOKENS.json` (20, 4 logs x 5, `46f2c5cd...`), `PICK_REPORT.json` | the pick, FIXED schema (M: both real loaders accept the first two, see below) |
| `code/v2ep_to_bank.py` | A1 `navtrain-<token>.v2ep.pt` t0 PNG -> `frame_bank` (sharded `frames_sNN.npy` + `index.json` + BUILD_REPORT/DONE), streaming, refuses on any mismatch |
| `code/run_cache_smoke.py` | calls the unchanged r8ns `navtrain_cache_score.py` with `MIN_TOKENS` lowered (smoke only; the 5,000 pick passes the real >= 1,000 floor) |
| `code/w3_ef/` | copy of W3's `run_v1.py`, `w3_agents_v1.py`, `navsim_v1_win.py`; ONLY `D:/Archive/devbox-C`->`F:/Archive/devbox-C` and `D:/Projects/TanitAD`->`E:/Projects/TanitAD` (+CRLF->LF from `sed -i`); original wrapper sha256 in `ORIGINAL_navsim_v1_win.sha256` |
| `code/devbox_qdump_smoke.sh`, `code/wait_idle_l7ns2.py` | stretch: q-tap dump under the shared GPU lock |
| `vendor_r8ns_navtrain/` | Thor `code/navtrain/*.py` copied byte for byte (sha256 equal to Thor's `CODE.sha256` lines) so tests and the pick use the REAL loaders |
| `tests/`, `pytest.ini` | 11 pick tests + 17 bank tests |
| `smoke_data/` | 20-token smoke inputs/outputs (~150 MB incl. 99 MB of 4 log pickles and a 16 MB external reference) |

## 1. The pick (M, `trainbank/PICK_REPORT.json`)
Pool = 99,400 manifest tokens (files exist), 878 logs have >= 25 of them (1,154 logs total). Seed 0 draws 200 of the 878; 25 tokens per log at indices `(i*(n-1))//24` of the time-sorted (log `pos`) list.
K3 (positive assertion, both empty sets): picked logs and tokens vs the 38 selection logs + 2,089 sample tokens (TOKENS_A1.held_out and NAVTRAIN_SAMPLE_TOKENS.per_log agree), and picked logs vs the 136 navtest logs read from the devkit's `navtest.yaml` (sha pinned by `navtrain_common`). Deliberate-regression arm: an injected selection log is REFUSED (a pytest and `--self-test` inside every run).
Real loaders: `navtrain_cache_score.load_sample` (>= 1,000, sha re-derived, token_log) and `export_navtrain_inputs.load_sample` accept TRAINBANK_TOKENS and TRAINBANK_CHECK_TOKENS unchanged. The 20-token smoke file is below the cache tool's 1,000 floor, hence `run_cache_smoke.py`.
Reproduce: `python code/pick_trainbank.py --pool TOKENS_A1.json --manifest MANIFEST_A1.jsonl --token-index TOKEN_INDEX_A1.json.gz --selection-sample NAVTRAIN_SAMPLE_TOKENS.json --navtest-filter-yaml <navtest.yaml> --out trainbank --smoke-logs 4 --smoke-per-log 5` (inputs copied from Thor to `C:/Users/Admin/l7ns2_work/thor_meta/`, 77 MB).

## 2. The bank adapter
**Bit-exactness (M):** (a) all 20 smoke v2ep files decode to the sha16 their own `nt.t0_frame_sha16` records; (b) EXTERNAL reference: Thor `navtrain/frame_bank` rows 8-11 of token `006feb5c...` (first 15.3 MB of the 3.8 GB npy via `head -c`) reproduce the bank index's stack sha `7ae413bd...`, and the t0 PNG of the DIFFERENT file `nt/k1_sel/navtrain-006feb5c...v2ep.pt` equals row 11 bit for bit (`tests/test_v2ep_to_bank.py::test_real_v2ep_t0_equals_...`); (c) manifest cross-check (file sha256, t0 sha16, rig_key) passes on the 20.
**Mutation arms (all red as required):** one flipped pixel -> REFUSED `t0_sha_mismatch`; sha check off lets a wrong recorded sha through (so the check is the detector); post-build bit flip in the npy -> `verify_bank` flags exactly that token; shifted rows -> round-trip refusal; wrong clip_id / nt.token / log -> refused; black frame (KB2) refused; wrong manifest rig / file sha refused; missing v2ep, unfixed sample, rebuild over DONE refused.
**Reader (M):** the 4-token synthetic bank and the 20-token real smoke bank load through the REAL `refcv6_bridge.BankNavtest416` (sha re-derived per load), and the ST slot sources `[3]*10` give identical `pack_rows` output for a bank whose rows 0-2 differ (so duplicated history is invisible to ST arms).
**Declared difference:** rows = `[r,r,r,r]` (t0 x4) because v2ep has only t0. Exact for ST arms (R8_LEGAL), WRONG for NT arms; `index.json` says `history: t0_x4_ST_only`. `mean_px` is the t0 mean (original: 4-frame mean), used only for the BLIND grey. `rigs/` src maps are not written unless `--rigs-dir` is given (the bridge rebuilds rigs from the log pickles for navtrain).
**Disk, 5,000 tokens (E):** 1,277,952 B per token = **6.4 GB** in `frames_s00..s03.npy` (1,500 frames/shard). E: has 4.8 GB free: write the bank to C: (37 GB free) or G:, not E:. Check subset alone = 2.7 GB.

## 3. Dev-box smoke, 20 train tokens (M, `smoke_data/SMOKE_MEASUREMENTS.json`)
| stage | s/token | notes |
|---|---|---|
| AgentInputs export (`export_navtrain_inputs.py`, navsim-crun venv) | **0.10** | 2 s for 20 tokens in 4 logs after ~48 s venv+devkit import; `smoke_data/inputs/` |
| `v2ep_to_bank.py` | **0.161** steady (first token 14.8 s = torch import) | decode 0.36/token with cold read, file sha256 + manifest check included; 5,000 tokens E ~13.4 min |
| `navtrain_cache_score.py cache` (metric cache) | **3.12** mean (sum of per-scene 62.3 s / 20; median ~1.4, max 13.1) + ~195 s one-off startup | peak RSS 481 MB; cache 328 KB/token => 5,000 tokens E ~1.6 GB; Thor's rate (INHERITED, scoping note) is 1.41 s/token, so this box is ~2x slower under contention; 5,000 tokens E ~4.3 h here |
Cache run needed: the offline archive is on **F:** not D: (`F:/Archive/devbox-C/navsim/navsim-3e8291bf...` v1.1 tree, nuplan-devkit), maps already on `C:/Users/Admin/navsim-crun/data/maps` (4 cities), and W3's code from the repo on **E:** (the `devbox` profile and W3's wrapper hard-code D:). No profile edit: the tool's own flags re-point everything (`--profile devbox --nv-py C:/Users/Admin/navsim-crun/venv/Scripts/python.exe --v11-tree F:/... --exp <smoke>/exp/r8sel_navtrain --data <smoke>/openscene --maps C:/.../navsim-crun/data/maps --wrap code/w3_ef/navsim_v1_win.py --w3-code code/w3_ef`), plus `code/w3_ef` for the three D: constants inside W3's wrapper.
Traps hit: (1) W3's RAM guard aborts below 2,000 MB available (3,000 MB floor); my first run died at 1,731 MB because other sessions held ~9 GB, the retry at 3-6 GB passed. A 5,000-token cache build needs >= 3 GB available for hours. (2) Windows `CreateProcess` limit: 5,000 tokens x ~20 chars = ~100k chars of Hydra overrides, over the tool's 30,000 guard, so the full cache needs `--chunk-tokens ~1000` (whole logs per chunk); each chunk pays the ~195 s startup. (3) `git add`-free: `sed -i` converted `w3_ef/navsim_v1_win.py` to LF (harmless, flagged).

## 4. Stretch: q-tap dump on the 4060
**GPU run: BLOCKED, not done.** `code/devbox_qdump_smoke.sh` (the pod `roll_q.sh` call, same flags, `fan_dump_q.py` unchanged) waited 600 s in `wait_idle_l7ns2.py`: VRAM was 1,671-1,680 MiB (< 3,500 bar) but the REFe trainer `l2_train.py` (2 processes, matches the `train.py` pattern of `_rlfan_work/wait_idle.py`) was on the card, and `gpu_lock.acquire` refuses with another python on the card. No CUDA was used, no lock taken (nothing to release; the lock dir holds only old `.stale_*` files). Staged for the rerun: A1 EMA-12,478 (md5 `0dcb5056...` verified) + config (md5 `4ce2c772...`) + the Thor launch tree and bridge pkg under `C:/Users/Admin/l7ns2_work/gpu/` (0.5 GB), battery shim `code/r8batt_ef/` (the remap json's `C:/lgs/Lfb47a58376` join-defect path re-pointed; r8_repoint.py unchanged). Rerun: `bash code/devbox_qdump_smoke.sh <outdir> smoke_data/smoke_tokens_list.json` when the GPU is free.
**CPU plumbing check, DONE (M, `smoke_data/qdump_cpu/`, 4 tokens, `DEVICE=cpu`, no CUDA):** the v2ep-built bank is read by the unchanged bridge `run_bridge8.py --bank1-kind navtest` + `fan_dump_q.py`: `R8_LEGAL: 4 refcv8 rows, 0 stand-ins, missing 0, KPR PASS`, `ZZFANDUMP verdict OK`, `ZZQDUMP d=384 n=4` (so q is 149 x **384** x 4 B = 229 KB/token, not d=256 as the L7-NS-1 README assumed), A1 step 12,478 loaded strict at 18 s. CPU forward = **17.8-19.9 s/token** (fp32, contended box; NOT the 4060's number). The 4060 s/token is UNMEASURED.

## Integration / next
* Full run order (all CPU except the dump): `pick` (done) -> export AgentInputs for the 5,000 (E ~8 min) -> `v2ep_to_bank` needs the 5,000 v2ep files on this box = **5.12 GB** from Thor (M: sum of MANIFEST `bytes` over the pick, 1.02 MB/token; check subset 2.15 GB; at the 10 MB/s throttle E ~9 min of transfer plus per-file scp overhead for 5,000 files, U ~10-25 min; use one tar-less scp -r per log batch) -> bank (13 min) -> `fan_dump_q.py` (GPU, below) -> cache (4.3 h, any time).
* Disk plan: v2ep 5.1 GB + bank 6.4 GB + cache 1.6 GB + q file (230 KB/token => 1.15 GB) + logs for 200 pickles (~2.2 GB; `smoke` logs avg 24 MB each, E) = ~17 GB on C:/G:, not E:.
* The 4 map cities are required by the cache tool even for 4 logs (`check_maps`).
