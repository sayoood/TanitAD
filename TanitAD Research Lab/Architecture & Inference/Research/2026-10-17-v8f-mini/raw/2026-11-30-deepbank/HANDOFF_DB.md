# HANDOFF — DEEPBANK (T6 arms), MM

## 2026-11-30 ~21:00Z — PI go "Deeper bank first" (memory pi-go-deepbank.md)

**State**
- Generator tree: `C:/Users/Admin/deepbank/tree_db` = copy of `C:/Users/Admin/lever3/tree_cdb` with the kit patch applied (`deepbank/kit/apply_patch.py`); `stack/scripts/v8f_dagger_bank.py` sha256 ed65cdb3… equals `kit/tree_patch`; `diff -rq` vs tree_cdb: that one file only.
- Inputs re-hashed equal to lever 3's bank s0 provenance: join 4d3d5169…, tracks 938bc572…, UE_s0/A 2fd4b747….
- kit2 (MM + agent): `db_bank_gen.py` (bank_gen.py with tree_db, required `--ticks`, 5.0 GiB/shard; derived by `mk_db_bank_gen.py`), `db_repro.py` (k-bank-repro; `--pilot` mode by chunk composition), `db_pilot_chain.py`, `db_bank_chain.py` (wait commit 6.6 GiB → bank s0 → repro s0 → bank s1 → repro s1; done files `C:/Users/Admin/deepbank/done_db/`), `run_db_chain.cmd` + `launch_db_chain_wmi.py` (detached). Agent gate port: `db_argv.py`, `patch_db.py` → `dscale10k_check_db.py` (T6 kind; C-BANK refuses T6 unless `common.ticks == [1,2,3]`; T6↔D3K pair check), `db_chk.py`, `db_arm_run.py`, `test_db_gate.py` 10 passed, mutants red.
- kit3 (agent): `db_kreach.py` (in-process trainer `--selfcheck-only`, modes count / only3 / drop3; keeps the argv's device = cuda, so it needs the GPU lock), `test_db_kreach.py` 8 passed, mutants red. Not run on real data.
- Read port: Sonnet agent writing `deepbank/read/` (identity control: T6 := D9K dumps must reproduce lever 3's numbers).

**Blocked on memory and GPU (not mine):** another session's VDAC-TRK training (`vdt_train.py`, seed 1, 10,000 updates at ~4 s, started 20:39Z) holds the GPU lock and ~14 GB; box free commit 0.6–4 GiB. Expected end ~07:40Z 12-01.
- Pilot (`db_pilot_chain.py`, background task in the MM session) waits for free commit ≥ 3.4 GiB twice, then 20 clips × 4 shards ticks 1,2,3 → `C:/Users/Admin/deepbank/pilot/s0_t123`, then `db_repro.py --pilot` vs lever 3's bank s0 → `pilot/PILOT_REPRO.json`, status `pilot/PILOT_CHAIN.done`.

**Next, in order**
1. On PILOT_DONE: read `pilot/s0_t123/BANK_CHECK.json`, `L3_BANK_CHECK.json` (both must PASS with the `ticks` key), `PILOT_REPRO.json` (tick-1/2 rows bitwise equal in chunks of identical composition; tick-3 ok share). Write the build facts into the card and FREEZE it as `deepbank/PREREG_V8F_DEEPBANK.md` + `.sha256` (sections 4 k-reach = db_kreach count/only3/drop3; gate = dscale10k_check_db). Land kit2, kit3, the card in one hold.
2. Launch `launch_db_chain_wmi.py` (banks, ~7.5 h per seed at max-par 2; starts when free commit ≥ 6.6 GiB).
3. After both banks + repro PASS: render T6 argv (`db_argv.py render`), GPU selfcheck per arm (l3_gpu_smoke path, `--sc-dir runs/T6_sK/selfcheck`), k-reach 3 modes per seed, mint (`db_chk.py mint T6_sK`), train (`db_arm_run.py T6_sK`), then delete lever 3's banks (`C:/Users/Admin/lever3/bank/s0`, `s1`, 2.0 GB each; tick-1/2 rows are inside the T6 banks bitwise) — log in DELETIONS.
4. Rollouts + read with `deepbank/read` against D3K's dumps; names; four families; registers; land.

**Temp left by agents (not deleted on their behalf):** `deepbank/kit/tmp_basetemp`, `kit/__pycache__`, `kit2/tmp_gate_basetemp{,2,3}`, `kit2/tmp_mutant/`, `kit3/tmp_basetemp`.

## 2026-11-30 ~21:40Z — read port done (Sonnet agent), chain extended
- `deepbank/read/`: thin wrappers over lever 3's read package (db_common, db_roll, db_aged, db_read, db_names, db_read_seq, db_identity_run, db_identity_compare, snap_l3); test_db_read.py 86 passed, 3 skipped (engine tests, 12 GB guard). Identity compare machinery checked on lever 3's real files (5,173 fields exact; a sign flip goes RED). The identity READ itself and its engine mutant are NOT run (free commit 2.8-3.3 GiB; the readers need more).
- `kit2/db_bank_chain.py` now also runs, after both banks and repro: identity read (wait 12.5 GiB) → swap-pair mutant (must be RED, checked by `db_chain_checks.py mutant-red`) → whole test_db_read.py with no skip (`db_chain_checks.py pytest-noskip`). All compile; not launched (waits for the pilot and the card freeze).
- T6 read, once the checkpoints exist: `cd deepbank/read; python -I db_read_seq.py` (4 rollouts aged-first, 12 GiB gate).

## 2026-11-30 21:50Z — pilot PASS, card FROZEN, banks launched (waiting for memory)
- Pilot PASS (records `pilot_records/`): BANK_CHECK (all but the by-design partial check) and l3_bank_check accept the `ticks` key; tick-3 ok share 0.513; tick-1/2 rows bitwise equal to lever 3 in every chunk of the same composition.
- Card frozen: `PREREG_V8F_DEEPBANK.md` sha256 0441c68d (21:45Z). AM1 (execution only, sha256 29da2f1a): the driver sheds even a lone shard below 2.5 GiB free.
- VDAC-TRK s1 (another session) died of commit exhaustion at 21:37:12Z (their commit 04c6b1ed); our pilot shards and the read agent's tests ran then: likely contributors by timing. Their chains now need 14 GB free to start an arm.
- Chain launched detached 21:45Z (`launch_db_chain_wmi.py`, pids 53020/51360); it waits in `wait_commit` for 6.6 GiB free (box at ~3-4 GiB while VAGT s0 trains, started 21:41:59Z, holding the GPU lock). Watcher: `kit2/watch_db_chain.sh` (MM background task) wakes the MM at repro_s1.done or chain end.
- Landing: hold_deepbank_a built on a8113dad (card, pilot records, kit2, kit3, read port); first try refused ZZABORT-TIP-NOT-REMOTE (mirror behind: 2c5f98e2 ancestor of a8113dad), CAS fast-forwarded, re-landing. AM1 + patched db_bank_gen.py go in the next hold.
- Pilot npz (`C:/Users/Admin/deepbank/pilot/s0_t123/shard_*.npz`, small) can be deleted once the hold is verified: records are landed, the npz is re-creatable.
