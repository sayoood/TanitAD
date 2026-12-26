# A1 extension to 4 epochs: launch prep (a1ext), 2026-12-03

Status: PREP ONLY. Nothing minted, gated, launched, committed. Sources read from mirror tip `a444631a` (origin/agent/arch-inf-20260803).
Base: A1 argv `stack/ops/runs.d/nt-a1-s0.argv.json` (nt_argv sha256 `3cc764d7...`, B1 guard dropped), trainer `stack/scripts/refc_v3_train.py`.

## 1. What the prereg commits (PREREG_NT_DECIDE.md)
* Sec. 4.1 UNDERTRAINED: P < L_D and the plateau rule fails; "next lever is extending to 4 epochs (PI compute)". DESIGN_AND_COSTING.md line 153 says "+31-34 GPU-h", which is the continue cost; it does not say continue or fresh.
* Sec. 5 registers only the 2-epoch snapshot set (1,560 / 3,120 / 6,239 / 9,359 / 12,478, EMA chosen by sample PDMS, RAW reported never chosen) and the plateau rule EMA(12,478) - EMA(6,239). **No 4-epoch snapshot set, selection or read is registered.** Sec. 8 forbids changing the snapshot set / selection / plateau rule after any A1 read, so a 4-epoch read needs an amendment.
* Recipe (A1 argv): `--lr 1e-4 --warmup 1000`, cosine to 0 over `--steps`, `--ema-decay 0.9998`, batch 16, seed 0, tf ratio 1.0 -> 0.25 linear in step/steps (`refcv8_train.py:353`).

## 2. Argv (both derived from A1's by the minimal edit; `mk_argv.py` in `_src/`)
| | `a1ext_continue.argv.json` | `a1ext_fresh.argv.json` |
|---|---|---|
| `--steps` | 24956 | 24956 |
| `--out` | `/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0` | `.../nt-a1x-fresh-s0` |
| `--snapshot-steps` | 15598,18717,21837,24956 | 0,1560,3120,6239,9359,12478,15598,18717,21837,24956 |
| `--grad-share-at` | 18700,24950 | 1000,6250,12450,18700,24950 |
Every other token equals A1's (test-pinned). The extra snapshot steps are my PROPOSAL (the 0.25-epoch grid continued: 2.5/3/3.5/4 ep); unregistered. Trainer also writes milestone files at 15,000 and 20,000 (`MILESTONES`, line 295).
Gate sha256 (gate convention, ensure_ascii False / compact): continue `a8d88a96...`, fresh `fd307067...` (records carry both conventions).

## 3. Can (a) resume from step 12,478, and what happens at step 12,479?
**Mechanics: yes, no trainer code change.** At `step == args.steps` the trainer writes `ckpt.pt` with model, opt, step, data_pos, param_names, EMA (`refc_v3_train.py:12171-12183`). A launch whose `--out` already holds `ckpt.pt` resumes: `_resume_ema_guard` (EMA 0.9998 state restored, 11260/5471), strict model + optimiser load, `step=12478`, data position (11264-11270), RNG if present (11273). `--init-from` is then ignored and stamped `applied: False` (11280-11285). **Stage, do not resume in place**: an in-place resume would overwrite A1's `model_ema.pt` (line 12194) and `ckpt.pt`. Stage `nt-a1-s0/ckpt.pt` into the new `--out` by `cp` + md5 verify (the `--wsd-branch-from` stager refuses a non-WSD source, so it cannot be used).
**Schedule: NOT a continuation.** A1's cosine ended at ~0 (factor 1.9e-8 at its last update, step 12,477). Options, MEASURED by calling `lr_schedule.py` (test pinned):
* cosine, `--steps 24956` (the argv above): `cosine_factor` (`lr_schedule.py:55`) gives **0.5328 at step 12,478**, i.e. LR jumps ~0 -> 5.3e-5 (a warm restart), falling to 0 at 24,956. The teacher-forcing ratio (`refcv8_train.py:353`, called at `refc_v3_train.py:11889`) also jumps **0.25 -> 0.625**. So "continue" re-enters the second half of a 4-epoch schedule from weights that already annealed; it is not the same arm as a fresh 4-epoch run.
* `--lr-schedule wsd --wsd-decay-steps N`: factor 1.0 at 12,478 (`lr_schedule.py:62`), a jump to the full 1e-4 peak. Not in the argv; the profile would need `--lr-schedule` literals.
* `--wsd-branch-from`: REFUSED (A1 is cosine, no stable-phase source).
* keeping `--steps 12478`: `while step < args.steps` (11859) exits at once; nothing trains.
* Holding the LR at A1's floor, or restarting at a chosen peak, needs a new schedule flag (plus a G-DVB entry). Not written: the argv above runs without code, the choice is the PI's.
Unverified edge: A1's saved `data_pos` is epoch 1, batch 6239, so the resumed sampler iterates an empty slice and `next_train_batch` (9249) rolls to epoch 2; read, not run. A1's ckpt may lack the `rng` key (RNG-RESUME is dated 2026-11-03, after A1's launch; ESTIMATED): then a loud warning, not bit-equal, harmless.

## 4. Checkpoints and the selection that applies
Continue writes `ckpt_{15598,18717,21837,24956}.pt` + `ckpt_ema_*.pt`, `ckpt.pt`, `model_ema.pt`; fresh the ten-step set above (step 0 = K0's input). The prereg applies **no selection to a 4-epoch arm** (sec. 1 above). Reading rule if the PI keeps the registered one by analogy: EMA snapshot with the highest 2-seed sample PDMS; plateau rule EMA(4 ep) - EMA(3 ep)? Both are amendment content, not mine to fix. There is no A1r-style seed-1 replicate of the extension (H-ESTIM-SEED-1: a separated gain over A1 is necessary, not sufficient).

## 5. Launch gate: what runs where, what blocks PASS
* **Hard block 1 (certain):** profile `refcv8-nt` pins `--steps 12478`, `--snapshot-steps`, `--grad-share-at` as literals (`launch_gate.py:1081-1086`), so both argv are refused. `launch_gate_a1ext.patch` (applies cleanly, `git apply --check`) adds profiles `refcv8-nt-x4c` / `refcv8-nt-x4f` (only those three literals differ, test pinned) and the open item `NT-X4-AMENDMENT` that keeps every token non-PASS until a PI amendment blob is written into `_NT_X4_AMENDMENT_BLOB`. Needs the Master Mind's landing and a new commit.
* No new trainer flag, so no new G-DVB entry is needed (the three G-DVB levers `steps`, `snapshot_steps`, `grad_share_at` are existing ones; I did not run G-DVB).
* **Block 2:** G-BOX-OVERFIT / G-MAP-OVERFIT records are bound to the launch argv sha and the code closure (`launch_gate.py:652-660`); A1's do not carry over. A reuse binding exists (`judge_overfit_reuse`, 11520) but whether its harness identity tolerates a changed `--steps` is UNVERIFIED; else re-run on Thor.
* **Block 3:** new commit means a new shipped tree on Thor. The argv's `nt_heldout.json` path (sha `4b5b1aee...`) lives in `/home/nvidia/r8ns/nt/launch_tree`; that tree must match the new commit or the literal moves.
* Where: dev box (CPU) G-HYG, G-DVB, G-EVAL, G-SUITE; Thor G-LIVE, G-CKPT, G-CLOCK (+ overfit records) per the generic stage table (`launch_gate.py:164`) and refcv7 (487-489). refcv8-nt's own stage table was NOT read. The dev box lacks the NT corpora, so whether G-DVB/G-EVAL run there for this profile is UNVERIFIED. Thor G-LIVE needs the GPU: wait for E3 to end (~12-04), never smoke on a training Thor.
* Supervisor post-run zero-grad gate FAILED for A1 for lack of an allow list; reuse `incoming/2026-10-26-nt-a1-zerograd/zg_allow_nt.json` (its README), or the same FAIL recurs.

## 6. Thor wall-clock and disk (ESTIMATED from A1: 31.7 h / 12,478 = 9.146 s/step MEASURED)
Continue 12,478 steps = **31.7 h**; fresh 24,956 steps = **63.4 h**; plus launch overhead. Disk, assuming 100.6 M params (refcv8 G-DVB count) fp32: model-only 0.40 GB, `ckpt.pt` ~1.6 GB. Continue ~8 GB new (4 snapshot pairs 3.2, milestones 1.6, staged ckpt 1.6, final 0.4+); fresh ~13 GB. A1's run dir untouched.

## 7. Is each a pre-registered lever? (honest note)
The prereg says "extending to 4 epochs" and nothing else. **Fresh 4-epoch** is the closest literal reading (same recipe, schedule spanning 4 epochs, same seed and init as A1), but its snapshot set, selection and plateau read are unregistered, so it still needs an amendment before any read. **Continue** is an extension of A1 yet a different trajectory (warm restart to 0.53 of peak, teacher forcing reset to 0.625, an EMA that carries over), so calling it "the 4-epoch arm" would be a reinterpretation; it needs an amendment stating exactly that schedule. Both also need the PI's compute approval (a new cost record like `PI_COST_APPROVAL_NT-A1_2026-10-25.json`). I make no recommendation between them.
