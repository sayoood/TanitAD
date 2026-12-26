# PRE-REGISTRATION: the committed lever if E3 fails FAM-1 on its lateral / headway margins

**MM 4a3d05, 2026-11-30 ~02:30Z.** Written BEFORE E3's final read; no E3 number exists. Register row: `H-R9-FAM1-LEVER-1`. Companions: `e3/boxlever/PREREG_BOX1_LEVER_2026-11-30.md`, `e3/maplever/PREREG_F1_MAP_LEVER_2026-11-30.md`.

## 1. Why

* **FAM-1 with the PI's margins** (`e3/SEAL_DECISIONS_PRE_DATA_2026-11-08.md:28-38`, PI amendment 2026-11-23). E3 is read against refcv8 at inference seeds 0 and 1. These three rows FAIL only above their margins:
  * `LAT_cross_mae_m` above **+0.0074 m**;
  * `LAT_cross_abs_final_m` above **+0.0165 m**;
  * `LON_dk_headway_abs_err_m` above **+0.0416 m**.
  * Every other FAM-1 row: none separated worse at both seeds.
* **The risk is measured, not guessed.** The seal note (:38) says E3's own recipe (K2DC02, seed-0 E2 tail) read **+0.0083 / +0.0198 / +0.0486** at its worst inference seed, above all three margins. That was against K0, not refcv8.
* §5.4 commits only *"FAM-1 row worse → attribute with K-PLAN-ID and E2 K0 vs K2"*. The attribution has already been done (§2). This document commits what follows it.

## 2. What is already MEASURED (E2 rig; T1 self-action open loop, DEV 70 episodes, paired episode-cluster bootstrap, inference seeds 0 and 1, one training run per arm)

* **Every zero-training lever is exhausted.**
  * `H-R9-E2-ABL`: zeroing the map, box or critic path on the trained K2 removes nothing. Knockout − K0 = K2 − K0 within the CI.
  * `H-R9-E2-WISE`: WISE-PLAN, WISE-ENC, WISE-BOTH (+0.0098), PLAN-RESET (+0.0113) and the W-MAP-2 / W-BOX wire-off (+0.0124) all FAIL clause (d).
  * ⇒ **The lateral deficit is TRAINED INTO THE SHARED TRUNK.** No inference-time or weight-interpolation fix exists.
* **The one measured dose-response.** Cutting the map-hires trunk-gradient share target 0.10 → 0.02 (K2DC → K2DC02, `H-R9-E2-K2DC02TAIL`) cut seed-0 tail cross-track from about +0.0124 to +0.0083 m. The s1 replicate (`H-R9-E2-K2DC02S1TAIL`) read +0.0074 / +0.0059.
  * K0 (no map-hires gradient) is the zero point by definition.
  * ⇒ The map term's gradient into the trunk is the measured cause class. Its dose moves the deficit.

## 3. The committed lever chain (each step only if the previous one fails; Rule Zero 5: measured effect first)

* **Rig for every step:** a **decayed branch from E3's final checkpoint** on D1's schedule (6,000 steps; `H-R9-D1-K2DC02`), nothing else changed. Each step gets the full launch gate.
* **Read:**
  * FAM-1 on the sealed instrument, at inference seeds 0 and 1, vs refcv8 AND vs the E3 final;
  * plus guards vs the E3 final, each NOT separated worse: the E1 map primary `nf_swedge_prec_lv_5_20`, box `ap2m_all`, and S6c sidewalk rate.
* **FL1: map-gradient stop into the trunk during the branch.** The map head keeps training, on trunk features detached from its loss. This is the endpoint of the measured dose-response (0.10 → 0.02 → 0).
  * **PASS** = every FAM-1 row within its margin at both seeds, and no guard separated worse.
  * **Disclosed cost risk:** the map term no longer shapes the trunk, so MAP-2 can only hold, never improve, in this branch. The guard catches a loss.
* **FL2: a trunk L2-SP anchor** toward the warm-start trunk (refcv8 EMA-48,852, E3's own init) during the branch. The map gradient stays at E3's dose. Literature lever (Li et al. 2018, L2-SP, PUBLISHED-SECONDARY, not banked). It differs from WISE-ENC in one way: the heads co-adapt to the anchored trunk while it trains.
  * **λ** is fixed by a pre-launch amendment from a CPU calibration on the gate smoke (the anchor term's share of the trunk gradient at branch step 0 = 0.02, the E3 map-share target). It is written as a literal into the argv, ⛔ never chosen from any FAM-1 number.
  * Same PASS rule as FL1.
* **Both fail.** The lateral cost is structural to sharing one trunk between the map and the planner. The next lever is ARCHITECTURAL: a map-own encoder fed by a detached trunk, i.e. M3 / R13 territory, closed in E1 on map quality (`H-R9-E1-M3`). ⛔ That is a **PI decision**: either accept the lateral cost again (as at E2, `H-R9-E2-ACCEPT`), or fund the architecture change.


## 3a. Amendment: the rig, fixed in the build review (MM 4a3d05, 2026-11-30 ~03:30Z, BEFORE any E3-final number)

**Why the rig in section 3 cannot run as written.**
* E3 writes a full-state checkpoint only at `--save-at 30000` (`stack/ops/runs.d/r9e3_K2DC02.argv.json`). Its final checkpoint is a decay-phase one (LR near 0).
* The trainer's `lr_schedule.branch_preflight` REFUSES a warm-up or decay-phase source. So "a decayed branch from E3's final checkpoint" has no admissible source.

**The rig, replacing the "Rig for every step" bullet of section 3.**
* **Source:** E3's rolling full-state `ckpt.pt` at step **60,500**. That is the last 500-step save before E3's decay starts at 73,280 − 12,458 = **60,822**, so it is a stable-phase checkpoint.
  * It is captured on Thor by a copy-only script (no python on the training box) into `/home/nvidia/r8ns/r9e3/fl_src/e3_s60500/`, with E3's `config.json` beside it.
  * Its sha256 is recorded at capture time and bound by the launch gate.
* **Schedule:** `--wsd-branch-from <that ckpt.pt> --wsd-branch-decay 12780 --steps 73280`.
  * The branch ends at E3's final step, on E3's data position, with a decay that starts **322 steps earlier** than E3's (disclosed).
  * ⇒ **E3 final is the matched no-lever control.** "vs the E3 final" then reads the lever, plus that 322-step shift.
* **FL1's fixed `--w-map-hires`** is the share controller's weight at the branch source (step 60,500). A tool reads it from the source checkpoint or E3's log. ⛔ It is never chosen from any FAM-1 number.
* **Fallback, only if the capture is MISSED** (the script writes `STATUS` = `MISSED` when step 61,000 is saved first):
  * The only other stable-phase full-state source is `ckpt_full_30000.pt`, D1's source. The rig is then D1's exactly (30,000 → 36,000), and **D1 is the matched no-lever control**.
  * The bar is read vs refcv8; the guards are read vs D1.
  * Disclosed: a 36,000-step model is not a refcv9 deliverable on its own. A PASS there proves the lever and calls for a full-length run, which is a PI decision.

**Reachability, found in the same review.**
* The launch gate admitted the lever flags as a branch delta (`optional_delta`), but the trainer's `BRANCH_EXEMPT` did not. ⇒ Neither branch could have started: the trainer refuses any argv that differs from the source's.
* The fix admits **exactly the active lever's flags**, and only when that lever is ON:
  * FL1: `--r9-map-hires-detach-trunk`, `--w-map-hires`, and the share-controller flags it drops;
  * FL2: `--w-trunk-l2sp` and `--r9-trunk-l2sp-ref`.
* Every other key must still equal E3's.

**Cost, superseding section 4's 17 Thor-h.**
* About **36 Thor-h per branch** (ESTIMATED: 12,780 steps at D1's MEASURED ~10.2 s/step, i.e. ~17 h for ~6,000 steps), plus about 8.6 h for its read (ESTIMATED).
* **FL1 runs first; FL2 runs only if FL1 fails.**
* ⛔ Not launched. It triggers on an E3 FAM-1 FAIL and needs a PI go.

**The pinned check.**
* The split pinned check (Thor + dev box) is admitted for `refcv9-full-d1` only (PI ruling 2026-11-28, `PINNED_SPLIT_PROFILES`).
* The FL profiles train on the same Thor-only data and need the same split. ⛔ That extension is the PI's; it is asked together with the go and is not built into the gate.

## 4. Build status and cost

* **Not built:**
  * FL1 needs a stop-gradient on the trunk features the map-hires branch reads, behind its own flag, with a G-DVB entry.
  * FL2 needs an L2-SP term on `core.encoder` vs a frozen copy of the init, with its own weight flag and G-LIVE entry.
  * Both are queued AFTER the F1 land (same trainer file).
* **Cost:** about 17 Thor-h per branch (D1 MEASURED ~6,000 steps on Thor), plus about 8.6 h for its read (ESTIMATED from the E3 read plan). ⛔ Not launched; it triggers on an E3 FAM-1 FAIL and needs a PI go.

## 5. Evidence class

* E2 numbers: MEASURED, T1, DEV, one training run per arm (training variance not estimated: `H-ESTIM-SEED-1`), read against inference seeds 0 and 1.
* L2-SP: PUBLISHED-SECONDARY, used only to rank.
