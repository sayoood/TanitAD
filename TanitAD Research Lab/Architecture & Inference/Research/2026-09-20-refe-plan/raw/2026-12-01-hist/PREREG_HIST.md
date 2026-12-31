# PREREG HIST: how much of the a0m → d0m forecast residual can 1 s of observed history reach? (MM, frozen 2026-12-01)

**Status: FROZEN by sha256 (`PREREG_HIST.sha256`) before any variant below has been computed.**
- Oracle-only, CPU, descriptive: no head, no training, no GPU.
- It decides one design choice of the temporal (forecast) arm: how many input frames it gets.

## 0. Why (the premise check that prompted it)
- **a0m is perfect perception PLUS the TRUE t0 velocity**, extrapolated at constant velocity.
  - `ttcveto/mft/ttc_dump_mft.py:228-231`: `v = o.velocity` of the tracked GT object; the box is translated along its heading.
- So the measured a0m → d0m residual (dac_nc_ttc: +1.476 agg32, +1.592 prog `[M·T1]`, `ttcveto/mft/TTC_RESULTS_AUTO.md`) is the real futures' deviation from CV: braking, accelerating, turning. **It is not velocity error.**
- A head given t0 and t0 − 0.5 s mainly gains an observable **velocity**, which moves it toward a0m. It does not obviously close a0m → d0m.
  - `AMENDMENT_D7_JOINT.md` §0/§6.4 and `PREREG_VAGT_TRK.md` (lines 29, 320) name "t0 and t0 − 0.5 s" as the lever for that residual. The numbers there are right; that inference is **unsupported**.
  - This card measures whether kinematic history can reach the residual at all, and with how many frames.

## 1. Variants (map-free MF-T checker, t0 agent set `t0real` as d0/a0, same 12,146 tokens, C1's 64 proposals)
All variants are perfect-perception oracles. They differ only in what the forecast knows.

| id | forecast for each t0 agent track | what it stands for |
|---|---|---|
| a0m | CV with the TRUE t0 velocity (banked) | reference: perfect velocity |
| **h1m** | CV with v = (p(t0) − p(t0 − 0.5 s)) / 0.5 s from GT centres; box translated, not rotated (as a0) | what 2 frames can observe |
| **h2m** | constant turn rate and acceleration (CTRA) from GT centres at t0 − 1.0, t0 − 0.5, t0 | what 3 frames can observe |
| d0m | the true future (banked) | reference: perfect forecast |

- **h2m details:**
  - v_a = (p(t0 − 0.5) − p(t0 − 1.0)) / 0.5, v_b = (p(t0) − p(t0 − 0.5)) / 0.5;
  - speed s = |v_b|, s' = (|v_b| − |v_a|) / 0.5, turn rate ω = wrap(atan2(v_b) − atan2(v_a)) / 0.5;
  - propagate per 0.1 s step with s clamped ≥ 0 and the heading changing by ω·0.1;
  - the box is translated to the propagated centre and rotated by the accumulated heading change;
  - |v_b| < 0.2 m/s ⇒ ω = 0 (heading from a near-zero displacement is noise).
- **History source:** the scene pickles `F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/<log>.pkl`.
  - Frames are 2 Hz: the t0 frame index minus 1 and minus 2.
  - `anns.track_tokens` + `anns.gt_boxes`, transformed to the metric cache's global frame with that frame's ego pose.
- **Missing history** (track absent at t0 − 0.5 s for h1m, or absent at t0 − 0.5 or t0 − 1.0 for h2m):
  - fall back to the a0m forecast for that track;
  - report the fallback share of agent-track instances per variant.
  - If it exceeds 10 %, the variant is reported as FALLBACK-HEAVY next to its number.
- Non-agent objects are held still exactly as in a0: only `AGENT_TYPES` move (`ttc_dump_mft.py:226-232`). No GT-velocity-based stationary rule enters h1m or h2m.

## 2. Readout (same estimator as the banked cells)
- Checkers: dac_nc_ttc (TRUE tracked DAC AND the variant's NC/TTC bits) and nc_ttc. Rankings: agg32 and prog.
- dPDMS × 100 vs C1, T1, paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs.
- Reported for every cell: switched (better/worse), dEP, dTTC, dNC, dDAC.
- **Closure:** ρ(h) = (h − a0m) / (d0m − a0m), per checker × ranking. The paired difference h − a0m is reported with its CI.
- **Evidence class:** every number is `[M·T1]`, an ORACLE ceiling. It is never a head result.

## 3. Controls (each can FAIL; a FAIL = INVALID; fix the instrument; no rule moves)
- **CTRL-H-C:** variant c equals the banked table's nc/ttc on 64/64 proposals for every token (as the mft dump).
- **CTRL-H-REF:** the re-dumped a0m and d0m bits equal the banked F2 dump bits on every token × proposal.
- **CTRL-H-ALIGN:** the pickle t0 position of each matched agent track, transformed to global, equals the metric cache's t0 centre within 0.05 m for ≥ 99 % of matched tracks. The match rate is reported.
- **CTRL-H-ID1 (construction identity):** h1m with p(t0 − 0.5) replaced by p(t0) − 0.5·dxy_a0 reproduces a0m's bits exactly.
  - dxy_a0 is a0's own per-second translation: |v_true| along the box heading, or along heading + π when the track moves backward (`ttc_dump_mft.py:229-231`).
  - This makes the control exact. h1m itself translates along the observed displacement, which is what 2 frames see.
- **CTRL-H-ID2:** h2m with p(t0 − 1.0) replaced by the point that makes s' = 0 and ω = 0 reproduces h1m's bits exactly.
- **Deliberate regression:** h1m with its history shuffled across tracks of the same token must lose against h1m (dPDMS lower). If not, the variant is not using the history.

## 4. Decision (committed now; applied to dac_nc_ttc under BOTH rankings)
1. **H2-WORTH (3 frames):**
   - *Condition:* h2m − h1m has paired CI-lo > 0 under both rankings, AND ρ(h2m) ≥ 0.25 under both.
   - *Then:* the temporal arm's card gives the head **three** frames (t0, t0 − 0.5, t0 − 1.0).
2. **H1-ONLY (2 frames):**
   - *Condition:* not (1), and ρ(h1m) ≥ −0.10 under both rankings, i.e. h1m is within a tenth of the residual of a0m or above it.
   - *Then:* the card gives the head **two** frames.
   - *And:* the a0m → d0m residual is recorded as **not reachable by kinematic history of ≤ 1 s**. Its next lever is a context-conditioned learned forecaster (scene and intent), named in that card, not more frames.
3. **HISTORY-WEAK:**
   - *Condition:* ρ(h1m) < −0.10 under either ranking, i.e. 2-frame differencing is clearly worse than the true velocity.
   - *Then:* three frames regardless, with the velocity estimated from the three-point fit.
   - *And:* this card's §1 h1m construction is reported as the limiter.
- **INVALID:** any §3 control fails. Fix the instrument; no rule above moves.
- **Every outcome reports:**
  - all four variants' cells;
  - the fallback shares;
  - the closure ρ for h1m and h2m;
  - every separated-worse sub-score row.

## 5. Build and compute
- **Build:** `ttc_dump_hist.py`, a copy of `ttcveto/mft/ttc_dump_mft.py` (sha256 recorded) with VARS c, d0m, a0m, h1m, h2m and the §3 control variants. Plus `ttc_analyse_hist.py`, which reuses `ttc_analyse_f2.py`'s `Boot`, `agg32`, `prog`, `pick_from` and rules by import, unmodified.
- **Compute:**
  - three shards, run serially through `mm/commitlog/cgate.py`, at about 1.5 h each (F2 measured about 1.3 s per token);
  - the navsim-crun venv;
  - CPU only, below-normal priority.
- No download, no pod, no GPU. ⛔ No change to any banked mft artifact.
