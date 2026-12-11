# HANDOFF WP11 — R10S3-READKIT (this kit) + R10S3-MECH (X-TAC kit), 2026-12-11. CPU only; nothing committed, pushed, rolled or run on a pod.

## What was built (all opt-in; every S2 / A1 byte path unchanged)
* `code/r10_s3.py` (new): S3 arm entries `r10s3h` / `r10s3f` (in `r10_s3.ARMS`, NOT in `r10_read.ARMS`: `test_r10_read.py:268`'s S2 set is still exact); the C-RUN check; the S3 arm read tail; `pair_hf`; C-EQHF.
* `code/r10_read.py` (CRLF kept, 667 lines): 8 small hooks: import, arm lookup, `--train-seed`, the S3 tail call, `pair_hf` dispatch, `--glive-*` optional only for S3, verdict file name `R10_R10S3H_S<N>_VERDICT.json`.
* `code/r10_reach.py`: `check_s3` + `CHECKS["r10s3h"|"r10s3f"]`. `code/dry_run.py`: +1 S3 green case (arm read + H-F pair) +1 refusal case; the 21 S2 scenarios are byte-identical (compared old vs new, all 21 verdict files).
* `pod/r10_env.sh`, `pod/pod_r10_nt.sh`: arms `r10s3h|r10s3f`, `R10_TSEED` (0|1), run `nt-r10s3<h|f>-s<N>`, out dir / md5 list / go file per seed; finished check reads `--stop-at-step` from the run's config.json argv. S2 lines produce identical values.
* X-TAC kit: `tac_probe.py --s3-tgp` (F6 dump, K-SHUF of F6, O-TGP4), `build_xtac_gt.py --goal4`, `xtac_read.py read --s3-tgp` (+ `decide_tgp4`, `s3_stop_rule`, C6c), `PREREG_XTAC_AMENDMENT4_DRAFT.md`. `PREREG_XTAC.md` untouched.

## MM questions
1. **`summary.json` key.** The tip's trainer writes `"step": step` (`refc_v3_train.py:12920`), NOT `final_step`; the S2 reader (`r10_read.py:328`) and `pod_r10_nt.sh:33` read only `final_step`. A1X-C's real summary had `final_step 24956` (A1XC_READ_PLAN.md:8), so some writer adds it — verify on a real R10 summary before the first S2 read. The S3 check accepts `final_step` OR `step` (both must equal the stop if both are present) and requires `r10_stop`.
2. **`FEED_NAMES` is NOT extended** (that would change the sealed A1 read: K-SHUF would demand 13 fires on A1). S3 uses `FEED_NAMES_S3`. Confirm this reading of "TGP feed in FEED_NAMES".
3. **Pins the MM owns:** S3 launch commits (`pod/r10_env.sh` has none: an S3 read refuses `ZZREFUSE_no_arm_tree_commit` until pinned), `r10_s3.CARD_SEALED_SHA256` (None = no S3 number is `presentable`), the S3 `thor/*_items.tsv` + `dev/mk_r10_md5.sh` / `dev/r10_pull_read.sh` / `dev/r10_tree_lists.sh` arm cases (NOT built: they need the gate dir names), `build_r10_scripts.ARMS`.
4. **C-EQHF** is enforced in `pair_hf` from a PASS `eq_a1xc` record under F's tree (n 20, both seeds <= 1e-4 m, `tree_commit` == F's). `pod/pod_r10_eq.sh` is A1X-C-only: the pod step that re-rolls H's EMA-21,837 under F's tree is NOT built (needed only if H and F launch commits differ).
5. **Not in the reader (card sec. 3, needs both pairs + a sealed card):** H1-H4, F_train, the convergence guard, the family guard, the outcome table, C-D1 (D-1 on trained R10-F), s3_premises call, STRATEGIC-UNCONVERGED. `pair_hf` returns per-(t, i) Δ with log+drive CIs, each arm vs A1X-C, H-F guard metrics, per-arm inference-seed gaps.
6. An S3 arm `read` returns outcome `BESIDE-ONLY` (no S2 LEVER-PASS / dose / fail-build); C-ZG / C-UPLINK / C-LIVE are other instruments' (WP9 / WP10).
7. `check_s3` regexes name the wiring, verified against the tip (bc588869-era source in the export); re-verify at the S3 launch commit.
8. `b` kept (own) in O-TGP4; no X-TACO in S3 mode; no S3 pod chain (see Amendment 4 A4.8).

## Test environment
Kit tests need A1's sibling kits + `stack/` + `taniteval/` (`R10_EXPORT`, `XTAC_TREE`): I ran them in a staging tree `C:/Users/Admin/wp11/_ref2` (tip export + `2026-12-02-nt-a1-navtest-read`, `2026-10-19-refcv8-navsim`, `2026-12-06-a1xc-read` + my two kits), one file per process, `-p no:cacheprovider --basetemp=C:/Users/Admin/wp11/bt_<n>`.

## MM answers (MM 4a3d05, 2026-12-11)
1. **`final_step` comes from the SUPERVISOR.** `stack/ops/sup_refcv7.sh:296-318` (`write_done_marker`) REWRITES `summary.json` with `final_step` and
   `steps_requested` after the zero-gradient gate. MEASURED on Thor: `nt-r10scr-s0/summary.json` = `{"done": true, "final_step": 24956,
   "steps_requested": 24956, ... "zerograd_gate": {"status": "PASS" ...}}`. ⛔ That rewrite DROPS the trainer's `r10_stop`, and the supervisor judges
   completion by `--steps` (`:273-295`, `:692-708`), so an S3 run stopping at 21,837 would be relaunched, refused by `StopPlan` ("nothing to do",
   `r10_s3_run.py:248-249`) and end with NO done-marker. Defect `D-S3-SUP-1`; the supervisor fix is WP12 (the marker will record `stop_at_step` and carry
   `r10_stop`). Your C-RUN check stays as built (it requires `r10_stop`): it is the check that would have refused a run finalised by the tip's supervisor.
2. **Confirmed:** `FEED_NAMES_S3`, `FEED_NAMES` unchanged. The sealed A1 read must not move.
3. **Confirmed MM-owned:** the S3 launch commits, `CARD_SEALED_SHA256`, the S3 thor/dev arm cases and `build_r10_scripts.ARMS` are filled at the S3
   launch / card seal, never before (a pin filled before its fact exists is a hand-written fact).
4. **C-EQHF:** card sec. 9 item 8: both arms of a training-seed pair launch from ONE commit where the chain allows it; the pod re-roll step is open
   item `R10S3-EQHF`, built only if the two launch commits differ.
5. **Agreed:** the outcome logic needs both pairs and the sealed card; it is a later WP after the seal (`R10S3-OUTCOME`).
6-8. **Agreed** as written.
