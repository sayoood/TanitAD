# HANDOFF: R10-SCR-SELFIX read kit (zero-training selector fix: G veto, P ep_geom). Build agent, MM 4a3d05, 2026-12-10. Staged in the export only; nothing committed, launched, shipped, no ssh/scp.

**Built:** (1) two new eval rank modes `veto` and `ep_geom` in `stack/tanitad/refs/refcv10_scorer.py` (default stays `heads`; unknown values still RAISE; training bit-identical in every mode; file keeps its CRLF endings, 314 -> 407 lines all CRLF);
(2) `stack/tests/test_r10_scorer_eval_rank_switch.py` extended; (3) this kit (derived pod launchers taking the arm `sv|sp`, patched-tree installer, per-mode reach check, threshold quote tool, rules, two-arm reader, dev pull, tests). Runbook: `RUNBOOK_SELFIX.md`. `PREREG_R10SCR_SELFIX.md` untouched.

## Where things come from (file:line in the payload `refcv10_scorer.py`; grep the names, lines move)
* Candidate fan for the path length: `out["anchor_traj"]` [B,N,S,2], set at `refc.py` `"anchor_traj": x` (line ~4014; the tensor the heads' own geometry reads, `refc.py:3916`), read back as `fan` at `refc_v3.py:2671`, 8 poses, ego frame (origin 0,0). Length = `refcv8_conditioning._path_len` (:274), the heads' own feature.
* Veto: `sigmoid(NC) >= 0.5 and sigmoid(DAC) >= 0.5` (`veto_pass`); survivors S are read from `e9_rank` itself (lazy import of `tanitad.refs.refc_v3.e9_rank`, same function and same `out` the forward calls next, `refc_v3.py:2763-2764`) on the UNVETOED `blended`; key = `blended` on S & pass only; a row with S & pass empty keeps `blended` unvetoed (fallback).
* Floor: `EP_GEOM_FLOOR_M = 5.0` constant with a TODO (see Q1).

## Verified (MEASURED, CPU, export of tip cbacf04e plus these files)
Counts are in the hand-back report. Covered: reach of each mode on the BUILT tiny model in eval on a seeded batch where the mode and `blended` disagree (asserted, and the batch is asserted to contain vetoed candidates), against an independent recomputation (no call into the scorer helpers for P);
G fallback on a constructed all-vetoed row AND a row whose only reach-survivors are vetoed (result == `blended`'s argmax, no all -inf row); P hand-computed EP_geom (straight and kinked fans) and the floor; veto threshold boundary (exactly 0.5 passes); training forward bit-identical in both new modes; no heads = identity; stamp carries the mode.
Deliberate-regression (RED) arms, each a copy of the module with ONE line deleted that must FAIL its check while the real module passes it: the veto line; the EP replacement; the fallback `where`; the floor line; a wrong normaliser.
Kit: rules (every outcome row incl. boundaries, a non-finite delta refused, read-level SELFIX-PASS with one or two PASS arms and the winner rule, every SELFIX-NONE combination); reader end to end on stand-in data (each outcome row driven through the whole reader, every failed or missing control withholds the verdict per arm, attr bank check, CLI exit codes);
reach tool (GREEN per mode, RED env unset / other mode / each mutation / scorer with the lever line deleted / attribution-tree scorer); scripts in a FAKE POD (derivation byte-equal to a rebuild, env per arm, installer, runners dry and live, every refusal by name, quote tool, dev pull with a fake `pod.sh`).

## NOT verified (stated plainly)
* Every pod script is only `bash -n` checked plus run in the fake pod; the first real execution is `--dry` on the pod. `r10_reach_selfix.py` was never run against a real `load_refcv8` build; its functional check is on a SEEDED SYNTHETIC batch at fan size 52 (real selector + real `e9_rank`), not a forward on real frames (same documented limit as the attribution kit; the full-model forward is the stack test).
* The reader ran on stand-in data only; the dev `diag`, `families`, `read` phases need pulled pod data. The attr seams are expected under `ATTR_W` (artifacts folder of the attribution read; they are not in the repo).
* `selfix_stats.json` (veto / fallback / floor counters) is written by an `atexit` hook in the scorer when `TANITAD_R10_SELFIX_STATS` names a file; the derived roll script exports it. It is pooled over the two seeds of one process and is a beside item only (the reader reports "NOT SUPPLIED" if absent; no control depends on it). Whether the bridge wrapper exits normally enough to fire `atexit` is untested.
* Not run: the export-wide suite; only the files named in the report.

## MM answers (MM 4a3d05, 2026-12-10, at the land review; pre-data)
* **Q1 floor:** accepted as built. 5.0 m is INHERITED; arm P REFUSES on the pod unless `quote_progress_threshold.py` quotes the same value from the pod's navsim source (`ZZREFUSE_progress_threshold`). A mismatch is fixed by a pre-data card amendment with the quoted file:line, never by editing the constant silently.
* **Q2 EQ per mode:** confirmed, one SMOKE20 EQ-A1XC per arm, each gating its own arm.
* **Q3 roll control:** confirmed as the card says (>= 1 token per seed). The fraction of tokens that differ is reported beside.
* **Q4 lazy `e9_rank` import:** accepted. MM review: `e9_rank` (refc_v3.py:1038-1065) is pure (it only reads `out` and returns telemetry), so the second call has no side effect, and importing the SAME function cannot drift the way a copy would.
* **Q5 go file:** one go file for both arms, written only from the PI's own words. If the PI approves one arm only, only that arm's chain (`sv` or `sp`) is launched.
* **Q6:** confirmed: EP_geom is a geometric proxy, not NAVSIM's route-centerline progress; the card says so.
* **Q7:** accepted (arm minus A1X-C for the shared machinery, arm minus attr for the card's beside item).

## MM questions (as asked by the build agent)
* **Q1 (floor value).** `progress_distance_threshold` is not in this repo. I set 5.0 from memory of NAVSIM's `PDMScorerConfig` (INHERITED, unverified) in a named constant with a TODO. The pod preflight (`quote_progress_threshold.py`) finds every assignment in the pod's navsim source, quotes file:line, and refuses arm P (`ZZREFUSE_progress_threshold`) unless all equal `$R10_SELFIX_EP_FLOOR_M` (= the constant, pinned by a test). Which pod directory holds the navsim source? Default `$NX:$NT/nsexp` plus `import navsim`; override `R10_NAVSIM_SRC_ROOTS`. If the real value differs, the constant, the env value, the payload pins and the card's text change together (an amendment before data).
* **Q2 (EQ per mode).** The card says EQ-A1XC "in BOTH new modes": two SMOKE20 runs, one per arm dir (cheap, and each arm is gated by its own). Confirm.
* **Q3 (roll control).** The card's `switch_reached_the_roll` is "differs on at least one token at each seed" (implemented as >= 1 token, `n_tokens_x_ne_attr_gt_1e-3`); the attribution kit used 1 % of tokens. I followed the card.
* **Q4 (veto fallback definition).** Implemented as in the card text: survivors of BOTH the veto and `e9_rank`'s own mask; `e9_rank` is imported lazily from `refc_v3` (not edited). Confirm that coupling is acceptable (the alternative is a copy of `e9_rank`'s mask logic inside the scorer).
* **Q5 (go file).** One go file `AMENDMENT_ACK_R10READ_R10SCR_SELFIX.txt` covers both arms (the card's sec. 6 costs them together). Confirm, or ask for one per arm.
* **Q6 (P is not NAVSIM's progress).** EP_geom uses the candidate's own path length over the fan max (the card), not NAVSIM's route-centerline progress; stated so nobody reads it as the scorer's EP.
* **Q7 (families).** Per arm the dev script runs the families tool twice (arm minus A1X-C for the arm-read machinery, arm minus attr for the card's beside item): 4 runs.
