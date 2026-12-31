# RUNBOOK SCR-REWEIGHT (DRAFT kit; the card `PREREG_SCR_REWEIGHT.md` is not sealed)

Nothing here has run on a pod, Thor or box 2. Every command below is for the MM / a fresh agent AFTER the card is sealed and the go files exist.

## 1. Files
| file | role |
|---|---|
| `PREREG_SCR_REWEIGHT.md` | the card (DRAFT) |
| `code/scr_core.py` | features, e9 survivor rule (numpy), loss, M1 / M2, folds, controls, `fit-eval`, `dump-check`, `freeze`, `pick`, `confirm-read`. numpy + scipy only, **no torch** |
| `code/fan_dump_scr.py` | DERIVED from `fanhead/code/fan_dump.py` (named edits; adds `sel_score_v3`, `r10_term_logits`, e9 masks, invariant I5) |
| `code/build_scr_scripts.py`, `SOURCES.json` | the derivation; `python -I code/build_scr_scripts.py` re-checks every derived file against its source blob (no `--write`) |
| `pod/roll_scr.sh` | DERIVED from `fanhead/pod/roll_fan.sh`: sample roll through the tap, R10-SCR attribution env |
| `pod/roll_scr_nt.sh` | DERIVED from `r10scr-attr/pod/r10_navtest_read_attr.sh`: navtest roll through the tap, its OWN go file |
| `pod/pod_scr_dump.sh` | stage A runner (refusals, SMOKE, rolls, scoring); `--dry` |
| `pod/pod_scr_confirm.sh` | stage C runner (refuses without the go, the pin and a stage-A PASS); `--dry` |
| `dev/scr_pull.sh` | dev-box md5-checked pull (A or C); host / key come from `$POD_SSH`, nothing is hard-coded |
| `tests/` | `test_scr_core.py` (43), `test_scr_scripts.py` (27), `test_ref_pins.py` (6); `_ref/` = verbatim taniteval copies, blob-pinned |

Pod layout: the kit is FLAT in `/workspace/r8ns/x2x3kit/scrrw/`: `code/*.py`, `pod/*.sh`, the card and its sha file side by side, plus `fan_headroom.py` copied UNCHANGED from
`fanhead/code/` (the runner refuses any other sha256 prefix than `b7916b4352ac44187f26`) and `refe/` (the same git-exported REFe subset the fanhead run used:
`cp -r /workspace/r8ns/x2x3kit/fanhead/refe /workspace/r8ns/x2x3kit/scrrw/refe`).

## 2. Before anything: the MM's three acts (this kit never does them)
1. Seal the card: `sha256sum PREREG_SCR_REWEIGHT.md > PREREG_SCR_REWEIGHT.sha256.txt` (next to the card, on the pod too). A DRAFT card never runs.
2. Write `$NTD/GO_SCRRW.txt` (= `/workspace/r8ns/nt/GO_SCRRW.txt`) for stage A (shared-pod GPU, ~0.3 h).
3. Stage C only: the PI's go in `/workspace/r8ns/nt/GO_SCRRW_CONFIRM.txt` and the weights pin in `scrrw/SCR_CONFIRM_PIN.txt` (see 6).

## 3. Stage A on the pod (GPU ~17.5 min + CPU ~14 min; MEASURED costs on A1's identical-shape run, card sec. 10)
```
cd /workspace/r8ns/x2x3kit/scrrw
bash pod_scr_dump.sh --dry                      # expect:  ZZDRY_END would_refuse=0   (anything else: read the DRY_WOULD_REFUSE lines; do not launch)
nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_scr_dump bash /workspace/r8ns/x2x3kit/scrrw/pod_scr_dump.sh \
   > /workspace/r8ns/nt/r10read/scr_reweight/pod_scr_dump.out 2>&1 < /dev/null &
```
Markers in order: `ZZSCRID_PASS`, `ZZSCRID_MUTATE_RED`, `ZZSCRDUMPCHECK_PASS`, `ZZSROLLED_sr21837_R8_LEGAL` / `_s1`, `ZZSCRSCORED_s0` / `_s1`, `ZZSCR_DUMP_ALL_DONE`. Any `ZZREFUSE_*` / `ZZFAIL_*` stops it.
The first token of the SMOKE roll aborts in seconds if the tap is not on the R10 model (`DumpRefused`: no `r10_term_logits` / I5). **Do not wait on it while alive** (4-minute rule): the runner is
resumable per stage and per token; write a HANDOFF.md and let a fresh agent continue from the markers.

## 4. Pull and fit (dev box, CPU; never import torch next to a launch gate)
```
export POD_SSH="ssh -n -o ConnectTimeout=20 -i <key> -p <port> root@<host>"; export SCR_OUT=<local folder, not E: / F:>
bash dev/scr_pull.sh A                           # md5-checked; expect "pulled N files, md5 equal"
PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
$PY -I code/scr_core.py fit-eval --sample-inputs <navtrain_sample_inputs.json.gz> \
  --fan-s0 $SCR_OUT/<...>/fan_R8_LEGAL.npz --fan-s1 .../fan_R8_LEGAL_s1.npz --scores-s0 .../scores_s0 --scores-s1 .../scores_s1 \
  --seam-s0 .../seam_R8_LEGAL.npz --seam-s1 .../seam_R8_LEGAL_s1.npz --bridge-py tests/_ref/taniteval/bench/navsim/bridge.py \
  --navsim-ci tests/_ref/taniteval/adapters/navsim_ci.py --nt-heldout <stack/tanitad/configs/refcv8_nt/nt_heldout.json> \
  --nt-heldout-sha256 4b5b1aee2be780026c3df58ffc7924f8220459e4d9aa603ef801d76d8af95652 --out-dir <out> --mlp
```
It prints `ZZSCRFIT {"outcome": ...}` and writes `<out>/SCR_FIT_VERDICT.json` (+ `seam_SCRPICK_*.npz` for the families beside). **Run it in the background** (CPU minutes: sec. 7).
Exit 3 = a control failed and no outcome is drawn (the JSON still lists every control). Then: families beside = `paired_families_navsim.py` (fanhead copy) on `seam_SCRPICK_<arm>.npz` (seam-b) vs the own seam (seam-a), per seed.
Land `SCR_FIT_VERDICT.json` with the card's sha, the md5 lists and `GOALS_AND_CLAIMS.md` in the same turn (CLAUDE.md register rule).

## 5. If PASS: freeze, then ONE navtest confirm (PI go)
```
$PY -I code/scr_core.py freeze --sample-inputs ... --fan-s0 ... --fan-s1 ... --scores-s0 ... --scores-s1 ... --out weights_frozen.json     # CPU, reads no navtest token
sha256sum weights_frozen.json                     # the MM records this in a card AMENDMENT before any navtest token is read, writes it to scrrw/SCR_CONFIRM_PIN.txt
```
Copy `weights_frozen.json`, `SCR_FIT_VERDICT.json` and `SCR_CONFIRM_PIN.txt` into the pod's `scrrw/`, the PI's go into `GO_SCRRW_CONFIRM.txt`, then `bash pod_scr_confirm.sh --dry`
(expect `would_refuse=0` only now; **before** the go it MUST read >= 1). Launch exactly as stage A with `pod_scr_confirm` (log `.../scr_reweight/pod_scr_confirm.out`). SMOKE20 reads navtest tokens, so it needs the go too.
**Q2 gate:** after the SMOKE20 stage, score ONE pick seam through `pc_score_all` before the FULL roll is committed (the runner scores the real pick seams in stage 4; if that stage fails on the seam
schema the FULL dump is still valid and re-scoring is CPU only).
Then `bash dev/scr_pull.sh C` and:
```
$PY -I code/scr_core.py confirm-read --inputs <navtest_inputs.json.gz> --go-file <the PI go> --navsim-ci tests/_ref/taniteval/adapters/navsim_ci.py --out-dir <out> \
  --new-s0 <r8nt_sc_SCRPICK_R8_LEGAL.csv> --new-s1 <..._s1.csv> --own-s0 <r8nt_sc_SCROWN_R8_LEGAL.csv> --own-s1 <..._s1.csv> \
  --attr-s0 <banked r8nt_ra_R8_LEGAL.csv> --attr-s1 <banked ..._s1.csv>
```
Sub-scores, the four families, CAP slices and every separated-worse row are read beside with the SELFIX reader's blocks (Q5 of the card).

## 6. What each outcome does next
See card sec. 5. In short: PASS -> freeze + PI go for the confirm; NULL / ADVERSE / NULL_NO_HEADROOM -> navtest stays closed, the named next arm is the heads' listwise-loss training arm (PI go), design input = the fitted weights.

## 7. Measured costs
* GPU dump and CPU scoring: card sec. 10 (A1's identical-shape run, `fanhead_chain.out`, `score_s0.out`).
* Fit-eval CPU time on the dev box (numpy/scipy, one CPU, no torch). MEASURED on SYNTHETIC data of the real shape (4,060 pooled rows = 2 seeds x 2,030 tokens, 149 candidates, 7 features,
  one leave-one-log-out fit): **M1 1.06 s per fit (15 L-BFGS iterations), M2 17.0 s per fit (116 iterations)**. The full `fit-eval` runs 667 M1 fits (30 primary + 7 drive + 300 C4 + 300 C4b + 30 leak) and,
  with `--mlp`, 90 M2 fits: ESTIMATED **~7 min for the M1 part and ~25 min more for M2** (the paired bootstraps add seconds). Real data may need more iterations (cap 200): worst case about 13 x the M1
  time. A full-shape run that did all of it in one process was stopped by me after ~12 min (it was in the M2 part); its outputs are not used for anything.
  Run `fit-eval` in the background and poll with a script, never with turns.

## 8. Temporary data this kit creates (rule 7 of the operating standard)
Pod: `scrrw/` dumps are the only copy of the fans until pulled: do NOT delete before the pull is md5-verified and the fans are banked (a stage-A fan npz is ~28 MB per seed, measured on the real shape; a stage-C navtest fan is ~165 MB per seed, estimated by the same arithmetic, and `scr_pull.sh C` does not pull it). Dev box: `$SCR_OUT` pulled copies (source still on the pod) may be deleted by literal path after the verdict is landed; log each deletion in the handoff.
